"""PostgreSQL task persistence, admission notifications and terminal receipts."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Coroutine, Iterable, Sequence
from contextlib import suppress
from datetime import datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any, ClassVar, Literal, LiteralString, TypeVar, cast
from uuid import uuid4
from weakref import ReferenceType, ref

from cayu._resource_store_surface import model_store_surface
from cayu.storage import _postgres_base as postgres_base
from cayu.storage import _postgres_support as pg_support
from cayu.storage._dispatch_order_schema import (
    DISPATCH_ORDER_REVISION,
    EARLIEST_DISPATCH_SQL,
    dispatch_ahead_sql,
)
from cayu.tasks._series_store import (
    advance_series_async,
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
from cayu.tasks.deletion import require_deletion_access
from cayu.tasks.series import TaskSeries, TaskSeriesReconciliation, TaskSeriesState
from cayu.tasks.single_worker import SingleWorkerDeclaration
from cayu.tasks.worker_stops import TaskWorkerStop

if TYPE_CHECKING:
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
try:
    from psycopg import AsyncConnection, sql
    from psycopg.errors import UniqueViolation
    from psycopg.types.json import Jsonb
    from psycopg_pool import AsyncConnectionPool  # noqa: TC002 — keep runtime annotation resolution
except ModuleNotFoundError as exc:
    raise RuntimeError(
        'Cayu\'s Postgres stores require the optional psycopg packages. Install them with `pip install "cayu[postgres]"`.'
    ) from exc
from cayu._clock import normalize_utc_datetime, utc_clock
from cayu._validation import copy_durable_json_object, require_nonblank, revalidate_model_input
from cayu._validation import require_durable_clean_nonblank as require_clean_nonblank
from cayu.budgets.aggregates import EXACT_AGGREGATE
from cayu.runtime._task_admission_wakeup import TaskAdmissionWakeup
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
    prepare_local_execution_attempt_record,
    require_local_execution_recovery_eligible,
    require_local_execution_task_authority,
    settle_local_execution_attempt_record,
)
from cayu.runtime.service_manifest import RuntimeStoreDurability
from cayu.sessions.invocation import SessionInvocationBinding, TaskInvocation
from cayu.storage import migrations as schema
from cayu.storage._postgres_verified_work import (
    PostgresVerifiedWorkMixin,
    _PostgresMutationConnectionOwner,
    _require_quiescent_postgres_mutation_pool,
)
from cayu.tasks import _verified_work_policy as verified_work_support
from cayu.tasks._active_keys import (
    TaskKeyActive,
    active_key_pointer,
    active_key_row,
    key_holder,
    unscoped_active_key,
)
from cayu.tasks._cancellation import (
    _accepts_cancellation_request,
    _allows_live_claim_cancellation_reconciliation,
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
from cayu.tasks._concurrency_keys import is_dispatch_key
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
    _can_attach_claimed_task_state,
    _copy_optional_status_payload,
    _copy_optional_status_reason,
    _copy_release_reason,
    _ensure_can_hold_task,
    _ensure_can_resume_task,
    _ensure_can_transition,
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
from cayu.tasks.access import runtime_collection_read, runtime_task_creation, runtime_task_mutation
from cayu.tasks.admission import WorkAttemptExecutionClaimLost
from cayu.tasks.cancellation import (
    _TASK_CANCELLATION_REQUESTED_REASON,
    _TASK_RETRY_CANCELLATION_REQUESTED_REASON,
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
from cayu.tasks.contracts import WorkCompletionConflict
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
from cayu.tasks.graphs import (
    TaskGraphCreate,
    TaskGraphCreationReceipt,
    TaskGraphEvent,
    TaskGraphSnapshot,
)
from cayu.tasks.groups import TaskGroupConflict
from cayu.tasks.handoff import (
    _TASK_INTERRUPTED_HANDOFF_RECOVERY_MAX_PAGE_SIZE,
    InterruptedTaskContinuationClaimPage,
    TaskInterruptedHandoffConflict,
    TaskInterruptedHandoffReceipt,
    TaskInterruptedHandoffRequest,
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
    TaskCountsCheck,
    TaskIndexPredicate,
    TaskIndexQuery,
    TaskIndexResult,
    TaskSearchMatch,
    compare_task_counts,
    require_task_identities,
    require_unbounded_task_counts,
)
from cayu.tasks.queries import (
    TaskAggregateFilter,
    TaskOperationalSnapshot,
    TaskOrder,
    TaskQuery,
    TaskStatusCounts,
    _ensure_claim_query_supported,
    _task_matches_claim_filter,
    copy_task_aggregate_filter,
    copy_task_query,
    latest_tasks_key_path,
    task_query_from_aggregate_filter,
    task_query_types,
)
from cayu.tasks.records import (
    Task,
    TaskClaimLost,
    TaskRetrySeriesDisposition,
    TaskSessionClosureClaim,
    TaskStatus,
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
    _UNSETTLED_TASK_STATUSES,
    TaskRetryKeyState,
    admit_task_retry_key,
    expire_task_retry_key,
    observe_task_retry_key_transition,
    raise_task_retry_key_closed,
    retry_key_task_holds,
    stored_task_retry_key_state,
    task_event_retry_refusal,
    task_retry_key_request,
    unscoped_task_retry_key,
    warn_implicit_event_budget,
)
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
    TASK_TOPOLOGY_MAX_IDENTIFIER_BYTES,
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


def _busy_concurrency_key_sql(prefix: Literal["", "busy."] = "") -> str:
    return (
        f"{prefix}status IN ('claimed', 'running') AND {prefix}worker_id IS NOT NULL "
        f"AND {prefix}lease_expires_at > clock_timestamp()"
    )


_POSTGRES_TASK_MIN_REQUIRED_REVISION = DISPATCH_ORDER_REVISION
_CONTINUATION_CANDIDATE_SAVEPOINT = "cayu_continuation_candidate"
# Statuses whose unadmitted schedule the expiry sweep settles; the wakeup
# observation must report exactly these.
_UNADMITTED_SCHEDULE_STATUS_SQL = (
    "status IN ('pending', 'paused', 'blocked', 'needs_attention', "
    "'waiting_dependencies', 'waiting_group')"
)
_TASK_ADMISSION_NOTIFY_CHANNEL = "cayu_task_admission_v1"
_TASK_ADMISSION_LISTENER_INITIAL_RECONNECT_DELAY_S = 0.1
_TASK_ADMISSION_LISTENER_MAX_RECONNECT_DELAY_S = 5.0
_TASK_RETURNING_COLUMNS = (
    "task.id, task.type, task.title, task.description, task.status, task.session_id, "
    "task.session_instance_id, task.parent_task_id, task.assigned_agent_name, "
    "task.available_at, task.worker_id, task.lease_expires_at, task.interrupted_handoff_id, "
    "task.status_reason, task.status_payload, task.input, task.result, task.error, task.metadata, "
    "task.created_at, task.updated_at, task.started_at, task.completed_at, task.invocation, "
    "task.retry_series, task.work_contract, task.schedule, task.graph_id, task.prerequisite_task_ids, "
    "task.restartable, task.restart_count, task.concurrency_key, task.max_restarts, "
    "task.restart_history, task.claim_generation, task.first_started_at"
)


def _ilike_contains_pattern(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _append_label_clauses(query: TaskQuery, clauses: list[str], params: list[object]) -> None:
    """``TaskQuery.labels``: each must be one of the task's invocation access labels."""

    if query.labels:
        clauses.append("COALESCE(invocation->'access_labels', '{}'::jsonb) @> %s::jsonb")
        params.append(json.dumps(query.labels))


_SeriesT = TypeVar("_SeriesT")


class _TaskSeriesMoved(Exception):
    """A series changed between reading and locking it, or needs another task locked."""


@model_store_surface("tasks")
class PostgresTaskStore(PostgresVerifiedWorkMixin, postgres_base._PostgresStoreBase, TaskStore):
    """Postgres-backed task store for durable multi-tenant work items.

    Task-admission wakeups use one dedicated ``LISTEN`` connection outside the
    connection pool. A store that owns its DSN listens on that DSN, or on
    ``task_admission_listener_conninfo`` when given (for example a direct server
    address behind a transaction-pooling proxy). A store built on a caller-owned
    ``pool`` listens only when ``task_admission_listener_conninfo`` is supplied;
    otherwise workers fall back to bounded claim polling.
    """

    task_access_version: ClassVar[int | None] = 1

    @runtime_collection_read
    async def task_replay_sources_for_session(
        self,
        session_id: str,
        session_instance_id: str,
        root_invocation_id: str,
    ) -> list[Task]:
        from cayu.tasks.operations import checked_replay_sources

        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                f"SELECT {pg_support.TASK_COLUMNS} FROM cayu_tasks "
                "WHERE session_id = %s AND session_instance_id = %s "
                "AND invocation->>'root_invocation_id' = %s ORDER BY id LIMIT 2",
                (session_id, session_instance_id, root_invocation_id),
            )
            rows = await cur.fetchall()
            return checked_replay_sources([pg_support.task_from_row(row) for row in rows])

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
        from cayu.storage._postgres_task_groups import reconciliation_candidates

        return await reconciliation_candidates(self, after_group_id=after_group_id, limit=limit)

    async def _settle_task_group_execution(self, task: Task) -> None:
        from cayu.storage._postgres_task_groups import settle_execution

        await settle_execution(self, task)

    async def _task_group_cancellation_requested(self, task_id: str) -> bool:
        from cayu.storage._postgres_task_groups import cancellation_requested

        return await cancellation_requested(self, task_id)

    async def _task_group_retains_execution(self, task_id: str) -> bool:
        from cayu.storage._postgres_task_groups import retains_execution

        return await retains_execution(self, task_id)

    async def _observe_task_group_invocation(
        self, invocation: TaskGroupInvocationObligation
    ) -> None:
        from cayu.storage._postgres_task_groups import observe_invocation

        await observe_invocation(self, invocation)

    async def _observe_task_group_result_resolution(
        self, task_id: str, decision_id: str, owner_id: str, *, settled: bool
    ) -> None:
        from cayu.storage._postgres_task_groups import observe_result_resolution

        await observe_result_resolution(self, task_id, decision_id, owner_id, settled=settled)

    async def reconcile_task_group(self, group_id: str) -> TaskGroupSnapshot:
        from cayu.storage._postgres_task_groups import reconcile

        return await reconcile(self, group_id)

    async def resolve_task_group_quiescence(
        self,
        request: TaskGroupQuiescenceResolution,
    ) -> TaskGroupSnapshot:
        from cayu.storage._postgres_task_groups import reconcile

        return await reconcile(self, request.group_id, resolution=request)

    @runtime_task_creation
    async def create_task_group(self, request: TaskGroupCreate) -> TaskGroupCreationReceipt:
        from cayu.storage._postgres_task_groups import create_group

        return await create_group(self, request)

    @runtime_collection_read
    async def load_task_group(self, group_id: str) -> TaskGroupSnapshot | None:
        from cayu.storage._postgres_task_groups import load_group

        return await load_group(self, group_id)

    @runtime_collection_read
    async def list_task_group_events(
        self, group_id: str, *, after_sequence: int = 0, limit: int = 100
    ) -> list[TaskGroupEvent]:
        from cayu.storage._postgres_task_groups import list_events

        return await list_events(self, group_id, after_sequence=after_sequence, limit=limit)

    async def list_task_groups(
        self,
        *,
        quiescence_statuses: Sequence[TaskGroupQuiescenceStatus] | None = None,
        after_group_id: str | None = None,
        limit: int = 100,
    ) -> list[TaskGroupSnapshot]:
        from cayu.storage._postgres_task_groups import list_groups

        return await list_groups(
            self,
            quiescence_statuses=quiescence_statuses,
            after_group_id=after_group_id,
            limit=limit,
        )

    @runtime_collection_read
    async def find_task_group_id(self, task_id: str) -> str | None:
        from cayu.storage._postgres_task_groups import find_group_id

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
    # `cayu task` opens the store read-only: every connection's transaction is then
    # READ ONLY, so the database itself refuses any write.
    _supports_read_only = True
    supports_session_closure_claims: ClassVar[bool] = True
    supports_session_retention_epochs: ClassVar[bool] = True
    supports_session_retention_plan_release: ClassVar[bool] = True
    verified_work_mutations_are_cancellation_quiescent: ClassVar[bool] = True
    service_durability: RuntimeStoreDurability = RuntimeStoreDurability.DURABLE
    _min_required_revision = _POSTGRES_TASK_MIN_REQUIRED_REVISION

    @runtime_task_creation
    async def create_task_graph(self, request: TaskGraphCreate) -> TaskGraphCreationReceipt:
        from cayu.storage._postgres_task_graphs import create_graph

        return await create_graph(self, request)

    @runtime_collection_read
    async def load_task_graph(self, graph_id: str) -> TaskGraphSnapshot | None:
        from cayu.storage._postgres_task_graphs import load_graph

        return await load_graph(self, graph_id)

    @runtime_collection_read
    async def list_task_graph_events(
        self, graph_id: str, *, after_sequence: int = 0, limit: int = 100
    ) -> list[TaskGraphEvent]:
        from cayu.storage._postgres_task_graphs import list_events

        return await list_events(self, graph_id, after_sequence=after_sequence, limit=limit)

    def __init__(
        self,
        conninfo: str | None = None,
        *,
        pool: AsyncConnectionPool | None = None,
        min_size: int = 1,
        max_size: int = 8,
        clock: Callable[[], datetime] | None = None,
        schema_mode: schema.SchemaMode = schema.SchemaMode.VALIDATE,
        read_only: bool = False,
        task_admission_listener_conninfo: str | None = None,
    ) -> None:
        if task_admission_listener_conninfo is not None:
            if type(task_admission_listener_conninfo) is not str:
                raise TypeError("task_admission_listener_conninfo must be a string.")
            task_admission_listener_conninfo = require_nonblank(
                task_admission_listener_conninfo,
                "task_admission_listener_conninfo",
            )
        if pool is not None:
            _require_quiescent_postgres_mutation_pool(pool)
        super().__init__(
            conninfo,
            pool=pool,
            min_size=min_size,
            max_size=max_size,
            schema_mode=schema_mode,
            read_only=read_only,
        )
        self.service_durability = (
            RuntimeStoreDurability.READ_ONLY if read_only else RuntimeStoreDurability.DURABLE
        )
        self._postgres_mutation_allowed_configure = (
            None if pool is not None else postgres_base._configure_store_connection
        )
        _require_quiescent_postgres_mutation_pool(
            self._pool,
            allowed_configure=self._postgres_mutation_allowed_configure,
        )
        self._clock = utc_clock(clock)
        self._clock_is_injected = clock is not None
        self._enable_task_admission_wakeups()
        # A caller-owned pool has no DSN of its own, so shared-pool callers pass
        # the address for one dedicated LISTEN connection outside that pool.
        self._task_admission_listener_conninfo = (
            task_admission_listener_conninfo
            if task_admission_listener_conninfo is not None
            else self._conninfo
        )
        self._task_admission_listener_task: asyncio.Task[None] | None = None
        self._task_admission_listener_first_attempt: asyncio.Event | None = None
        self._task_admission_listener_connection: Any | None = None
        self._task_admission_listener_closing = False
        self._task_admission_notification_senders: dict[int, tuple[ReferenceType[Any], int]] = {}

    async def _task_admission_wakeup(
        self,
        queries: Iterable[TaskQuery | None],
    ) -> TaskAdmissionWakeup | None:
        self._ensure_task_admission_listener()
        return await TaskStore._task_admission_wakeup(self, queries)

    def _ensure_task_admission_listener(self) -> None:
        """Start one empty-payload LISTEN connection when a listener DSN is known."""

        if self._task_admission_listener_conninfo is None or self._task_admission_listener_closing:
            return
        listener = self._task_admission_listener_task
        if listener is None or listener.done():
            first_attempt = asyncio.Event()
            self._task_admission_listener_first_attempt = first_attempt
            listener = asyncio.create_task(
                self._run_task_admission_listener(first_attempt),
                name="cayu-postgres-task-admission-listener",
            )
            self._task_admission_listener_task = listener

    async def _run_task_admission_listener(self, first_attempt: asyncio.Event) -> None:
        conninfo = self._task_admission_listener_conninfo
        if conninfo is None:
            first_attempt.set()
            return
        reconnect_delay = _TASK_ADMISSION_LISTENER_INITIAL_RECONNECT_DELAY_S
        while not self._task_admission_listener_closing:
            connection: Any | None = None
            try:
                connection = await AsyncConnection.connect(
                    conninfo,
                    autocommit=True,
                )
                connection.prepare_threshold = None
                await connection.execute(
                    sql.SQL("LISTEN {}").format(sql.Identifier(_TASK_ADMISSION_NOTIFY_CHANNEL))
                )
                self._task_admission_listener_connection = connection
                first_attempt.set()
                reconnect_delay = _TASK_ADMISSION_LISTENER_INITIAL_RECONNECT_DELAY_S
                async for notification in connection.notifies():
                    if (
                        notification.channel == _TASK_ADMISSION_NOTIFY_CHANNEL
                        and notification.payload == ""
                        and not self._task_admission_notification_is_self(notification.pid)
                    ):
                        self._publish_task_admission_broadcast()
                    if self._task_admission_listener_closing:
                        return
            except asyncio.CancelledError:
                raise
            except Exception:
                # Notifications are an optimization. Do not surface listener
                # failures into worker authority; bounded claim polling remains.
                first_attempt.set()
            finally:
                if self._task_admission_listener_connection is connection:
                    self._task_admission_listener_connection = None
                if connection is not None:
                    with suppress(Exception):
                        await connection.close()
            if not self._task_admission_listener_closing:
                await asyncio.sleep(reconnect_delay)
                reconnect_delay = min(
                    reconnect_delay * 2,
                    _TASK_ADMISSION_LISTENER_MAX_RECONNECT_DELAY_S,
                )

    async def close(self) -> None:
        self._task_admission_listener_closing = True
        listener = self._task_admission_listener_task
        if listener is not None and not listener.done():
            listener.cancel()
            with suppress(asyncio.CancelledError):
                await listener
        self._task_admission_listener_task = None
        self._task_admission_listener_connection = None
        self._task_admission_notification_senders.clear()
        await super().close()

    def _register_task_admission_notification_sender(self, connection: Any) -> int | None:
        """Count one content-free NOTIFY expected from this store's connection."""

        sender_pid = connection.info.backend_pid
        if type(sender_pid) is not int or sender_pid <= 0:
            return None
        existing = self._task_admission_notification_senders.get(sender_pid)
        count = 0
        if existing is not None and existing[0]() is connection:
            count = existing[1]
        self._task_admission_notification_senders[sender_pid] = (ref(connection), count + 1)
        return sender_pid

    def _discard_task_admission_notification_sender(
        self,
        sender_pid: int,
        connection: Any,
    ) -> None:
        existing = self._task_admission_notification_senders.get(sender_pid)
        if existing is None or existing[0]() is not connection:
            return
        if existing[1] > 1:
            self._task_admission_notification_senders[sender_pid] = (
                existing[0],
                existing[1] - 1,
            )
        else:
            self._task_admission_notification_senders.pop(sender_pid, None)

    def _task_admission_notification_is_self(self, sender_pid: int) -> bool:
        existing = self._task_admission_notification_senders.get(sender_pid)
        if existing is None:
            return False
        connection_ref, count = existing
        connection = connection_ref()
        if connection is None or connection.closed:
            self._task_admission_notification_senders.pop(sender_pid, None)
            return False
        try:
            is_self = connection.info.backend_pid == sender_pid
        except Exception:
            is_self = False
        if not is_self:
            self._task_admission_notification_senders.pop(sender_pid, None)
            return False
        if count > 1:
            self._task_admission_notification_senders[sender_pid] = (
                connection_ref,
                count - 1,
            )
        else:
            self._task_admission_notification_senders.pop(sender_pid, None)
        return True

    async def _ensure_ready(self) -> None:
        # Re-authenticate before every store entrance so private configuration
        # drift cannot run an extension callback during lazy readiness.
        _require_quiescent_postgres_mutation_pool(
            self._pool,
            allowed_configure=self._postgres_mutation_allowed_configure,
        )
        await super()._ensure_ready()

    async def _load_local_execution_attempt_row(
        self,
        cur: Any,
        attempt_id: str,
        *,
        for_update: bool = False,
    ) -> LocalExecutionAttemptRecord | None:
        await cur.execute(
            "SELECT attempt_id, task_id, retry_series_id, effect_lineage_id, "
            "request_sha256, phase, quiescence, retry_admissible, "
            "recovery_generation, recovery_owner_id, recovery_owner_expires_at, "
            "record_json, created_at, updated_at "
            "FROM cayu_local_execution_attempts WHERE attempt_id = %s"
            + (" FOR UPDATE" if for_update else ""),
            (attempt_id,),
        )
        row = await cur.fetchone()
        if row is None:
            return None
        try:
            record = LocalExecutionAttemptRecord.model_validate(pg_support._json_obj(row[11]))
        except (TypeError, ValueError):
            raise LocalExecutionAttemptConflict(
                "Stored local execution attempt content is malformed."
            ) from None
        if (
            record.authority.attempt_id != row[0]
            or record.authority.task_id != row[1]
            or record.authority.retry_series_id != row[2]
            or record.authority.effect_lineage_id != row[3]
            or record.authority.request_sha256 != row[4]
            or record.phase.value != row[5]
            or record.quiescence.value != row[6]
            or record.retry_admissible is not row[7]
            or record.recovery_generation != row[8]
            or record.recovery_owner_id != row[9]
            or record.recovery_owner_expires_at != pg_support.to_utc_optional(row[10])
            or record.created_at != pg_support.to_utc(row[12])
            or record.updated_at != pg_support.to_utc(row[13])
        ):
            raise LocalExecutionAttemptConflict(
                "Stored local execution attempt indexes conflict with canonical content."
            )
        return record

    async def _latest_local_execution_attempt_row(
        self,
        cur: Any,
        authority: LocalExecutionAttemptAuthority,
    ) -> LocalExecutionAttemptRecord | None:
        if authority.retry_series_id is None:
            await cur.execute(
                "SELECT attempt_id FROM cayu_local_execution_attempts "
                "WHERE retry_series_id IS NULL AND task_id = %s "
                "AND effect_lineage_id = %s "
                "ORDER BY retry_admissible ASC, created_at DESC, attempt_id DESC LIMIT 1",
                (authority.task_id, authority.effect_lineage_id),
            )
        else:
            await cur.execute(
                "SELECT attempt_id FROM cayu_local_execution_attempts "
                "WHERE retry_series_id = %s AND effect_lineage_id = %s "
                "ORDER BY retry_admissible ASC, created_at DESC, attempt_id DESC LIMIT 1",
                (authority.retry_series_id, authority.effect_lineage_id),
            )
        row = await cur.fetchone()
        return None if row is None else await self._load_local_execution_attempt_row(cur, row[0])

    async def _store_local_execution_attempt_row(
        self,
        cur: Any,
        record: LocalExecutionAttemptRecord,
        *,
        insert: bool,
    ) -> None:
        values = (
            record.authority.attempt_id,
            record.authority.task_id,
            record.authority.retry_series_id,
            record.authority.effect_lineage_id,
            record.authority.request_sha256,
            record.phase.value,
            record.quiescence.value,
            record.retry_admissible,
            record.recovery_generation,
            record.recovery_owner_id,
            record.recovery_owner_expires_at,
            pg_support._dumps(record.model_dump(mode="json", warnings=False)),
            record.created_at,
            record.updated_at,
        )
        if insert:
            await cur.execute(
                "INSERT INTO cayu_local_execution_attempts ("
                "attempt_id, task_id, retry_series_id, effect_lineage_id, request_sha256, "
                "phase, quiescence, retry_admissible, recovery_generation, "
                "recovery_owner_id, recovery_owner_expires_at, record_json, created_at, "
                "updated_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, "
                "%s, %s, %s)",
                values,
            )
            return
        await cur.execute(
            "UPDATE cayu_local_execution_attempts SET task_id = %s, "
            "retry_series_id = %s, effect_lineage_id = %s, request_sha256 = %s, "
            "phase = %s, quiescence = %s, retry_admissible = %s, "
            "recovery_generation = %s, recovery_owner_id = %s, "
            "recovery_owner_expires_at = %s, record_json = %s, created_at = %s, "
            "updated_at = %s WHERE attempt_id = %s AND request_sha256 = %s",
            (*values[1:], values[0], values[4]),
        )
        if cur.rowcount != 1:
            raise LocalExecutionAttemptConflict(
                "Local execution attempt changed during durable publication."
            )

    @staticmethod
    def _local_execution_retry_fence_scope(task: Task) -> str:
        retry_series = task.retry_series
        return f"retry:{retry_series.series_id}" if retry_series is not None else f"task:{task.id}"

    async def _lock_local_execution_retry_fence(self, cur: Any, task: Task) -> None:
        await self._lock_verified_work_identity(
            cur,
            "local-execution-retry-admission",
            self._local_execution_retry_fence_scope(task),
        )

    async def _locked_local_execution_blocked(self, cur: Any, task: Task) -> bool:
        # A separate READ COMMITTED statement sees commits made during either lock wait.
        await self._lock_local_execution_retry_fence(cur, task)
        return await self._local_execution_attempt_fences_task(cur, task)

    async def _local_execution_attempt_fences_task(
        self,
        cur: Any,
        task: Task,
    ) -> bool:
        retry_series = task.retry_series
        if retry_series is None:
            await cur.execute(
                "SELECT 1 FROM cayu_local_execution_attempts "
                "WHERE task_id = %s AND NOT retry_admissible LIMIT 1",
                (task.id,),
            )
        else:
            await cur.execute(
                "SELECT 1 FROM cayu_local_execution_attempts "
                "WHERE NOT retry_admissible AND (task_id = %s OR retry_series_id = %s) "
                "LIMIT 1",
                (task.id, retry_series.series_id),
            )
        return await cur.fetchone() is not None

    async def _require_no_competing_local_execution_task_owner(
        self,
        cur: Any,
        task: Task,
    ) -> None:
        retry_series = task.retry_series
        if retry_series is None:
            return
        await cur.execute(
            "SELECT 1 FROM cayu_tasks WHERE id <> %s AND retry_series IS NOT NULL "
            "AND retry_series->>'series_id' = %s AND status IN (%s, %s) LIMIT 1",
            (
                task.id,
                retry_series.series_id,
                str(TaskStatus.CLAIMED),
                str(TaskStatus.RUNNING),
            ),
        )
        if await cur.fetchone() is not None:
            raise LocalExecutionAttemptConflict(
                "Local execution attempt conflicts with another active retry-series task."
            )

    async def prepare_local_execution_attempt(
        self,
        authority: LocalExecutionAttemptAuthority,
    ) -> LocalExecutionAttemptRecord:
        authority = _copy_local_execution_attempt_authority(authority)
        await self._ensure_ready()

        async def mutation(_conn: Any, cur: Any) -> LocalExecutionAttemptRecord:
            await self._lock_verified_work_identity(
                cur,
                "local-execution-attempt",
                authority.attempt_id,
            )
            scope = (
                f"retry:{authority.retry_series_id}"
                if authority.retry_series_id is not None
                else f"task:{authority.task_id}"
            )
            await self._lock_verified_work_identity(
                cur,
                "local-execution-lineage",
                f"{scope}:{authority.effect_lineage_id}",
            )
            existing = await self._load_local_execution_attempt_row(
                cur,
                authority.attempt_id,
                for_update=True,
            )
            task = (
                None
                if existing is not None
                else await self._load_task_locked(cur, authority.task_id)
            )
            if task is not None:
                # PostgreSQL statements retain their original READ COMMITTED
                # snapshot after a row-lock wait.  Share one transaction-scoped
                # fence with lease reclamation and task claiming, then inspect
                # retry-series ownership again before publishing the attempt.
                await self._lock_local_execution_retry_fence(cur, task)
                await self._require_no_competing_local_execution_task_owner(cur, task)
            prior = await self._latest_local_execution_attempt_row(cur, authority)
            now = await self._database_now(cur)
            record = prepare_local_execution_attempt_record(
                authority=authority,
                task=task,
                existing=existing,
                prior=prior,
                evidence_now=now,
                lease_now=now,
            )
            if existing is None:
                await self._store_local_execution_attempt_row(cur, record, insert=True)
            return record.model_copy(deep=True)

        return await self._run_owned_mutation(mutation)

    async def start_local_execution_attempt(
        self,
        start: LocalExecutionAttemptStart,
    ) -> LocalExecutionAttemptRecord:
        start = _copy_local_execution_attempt_start(start)
        await self._ensure_ready()

        async def mutation(_conn: Any, cur: Any) -> LocalExecutionAttemptRecord:
            await self._lock_verified_work_identity(
                cur,
                "local-execution-attempt",
                start.attempt_id,
            )
            record = await self._load_local_execution_attempt_row(
                cur,
                start.attempt_id,
                for_update=True,
            )
            if record is None:
                raise LocalExecutionAttemptConflict(
                    "Local execution start has no prepared attempt."
                )
            authority_task = None
            if record.start is None:
                authority_task = await self._load_task_locked(
                    cur,
                    record.authority.task_id,
                )
            now = await self._database_now(cur)
            if authority_task is not None:
                require_local_execution_task_authority(
                    authority_task,
                    record.authority,
                    now=now,
                )
            updated = advance_local_execution_attempt_start(
                record,
                start,
                evidence_now=now,
                lease_now=now,
            )
            if updated != record:
                await self._store_local_execution_attempt_row(cur, updated, insert=False)
            return updated.model_copy(deep=True)

        return await self._run_owned_mutation(mutation)

    async def settle_local_execution_attempt(
        self,
        settlement: LocalExecutionAttemptSettlement,
    ) -> LocalExecutionAttemptRecord:
        settlement = _copy_authenticated_local_execution_attempt_settlement(settlement)
        await self._ensure_ready()

        async def mutation(_conn: Any, cur: Any) -> LocalExecutionAttemptRecord:
            await self._lock_verified_work_identity(
                cur,
                "local-execution-attempt",
                settlement.attempt_id,
            )
            record = await self._load_local_execution_attempt_row(
                cur,
                settlement.attempt_id,
                for_update=True,
            )
            if record is None:
                raise LocalExecutionAttemptConflict(
                    "Local execution settlement has no prepared attempt."
                )
            now = await self._database_now(cur)
            updated = settle_local_execution_attempt_record(
                record,
                settlement,
                evidence_now=now,
                lease_now=now,
            )
            if updated != record:
                await self._store_local_execution_attempt_row(cur, updated, insert=False)
            return updated.model_copy(deep=True)

        return await self._run_owned_mutation(mutation)

    async def load_local_execution_attempt(
        self,
        attempt_id: str,
    ) -> LocalExecutionAttemptRecord | None:
        attempt_id = require_clean_nonblank(attempt_id, "attempt_id")
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            record = await self._load_local_execution_attempt_row(cur, attempt_id)
        return None if record is None else record.model_copy(deep=True)

    async def _local_execution_blocked_task_ids(self, task_ids: Sequence[str]) -> frozenset[str]:
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT DISTINCT task_id FROM cayu_local_execution_attempts "
                "WHERE NOT retry_admissible AND task_id = ANY(%s)",
                (list(task_ids),),
            )
            return frozenset(row[0] for row in await cur.fetchall())

    async def list_unsettled_local_execution_attempts(
        self,
        *,
        limit: int = 100,
        after: LocalExecutionAttemptListCursor | None = None,
    ) -> tuple[LocalExecutionAttemptRecord, ...]:
        limit = _validate_task_positive_int(limit, "limit")
        after = _copy_local_execution_attempt_list_cursor(after)
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            predicate = "(phase <> %s OR quiescence IN (%s, %s))"
            parameters: list[Any] = [
                "terminal",
                "terminal_not_quiescent",
                "unavailable",
            ]
            if after is not None:
                predicate += " AND (created_at > %s OR (created_at = %s AND attempt_id > %s))"
                parameters.extend(
                    (
                        after.created_at,
                        after.created_at,
                        after.attempt_id,
                    )
                )
            parameters.append(limit)
            await cur.execute(
                "SELECT attempt_id FROM cayu_local_execution_attempts WHERE "
                f"{predicate} "
                "ORDER BY created_at ASC, attempt_id ASC LIMIT %s",
                parameters,
            )
            rows = await cur.fetchall()
            records = [await self._load_local_execution_attempt_row(cur, row[0]) for row in rows]
        return tuple(record.model_copy(deep=True) for record in records if record is not None)

    async def claim_local_execution_attempt_recovery(
        self,
        claim: LocalExecutionAttemptRecoveryClaim,
    ) -> LocalExecutionAttemptRecord:
        claim = _copy_local_execution_attempt_recovery_claim(claim)
        await self._ensure_ready()

        async def mutation(_conn: Any, cur: Any) -> LocalExecutionAttemptRecord:
            await self._lock_verified_work_identity(
                cur,
                "local-execution-attempt",
                claim.attempt_id,
            )
            record = await self._load_local_execution_attempt_row(
                cur,
                claim.attempt_id,
                for_update=True,
            )
            if record is None:
                raise LocalExecutionAttemptConflict(
                    "Local execution recovery attempt was not found."
                )
            task = await self._load_task_locked(cur, record.authority.task_id)
            now = await self._database_now(cur)
            require_local_execution_recovery_eligible(
                task,
                record,
                now=now,
            )
            updated = claim_local_execution_attempt_recovery_record(
                record,
                claim,
                evidence_now=now,
                lease_now=now,
            )
            if updated != record:
                await self._store_local_execution_attempt_row(cur, updated, insert=False)
            return updated.model_copy(deep=True)

        return await self._run_owned_mutation(mutation)

    @runtime_task_creation
    async def create_task_operation(
        self, request: TaskCreate, operation: TaskCreationOperation
    ) -> Task:
        from cayu.tasks.operations import copy_creation_operation

        request = copy_task_create(request)
        operation = copy_creation_operation(operation)
        await self._ensure_ready()
        return await self._insert_task(request, running=False, creation_operation=operation)

    @runtime_task_creation
    async def create_task(self, request: TaskCreate) -> Task:
        request = copy_task_create(request)
        if request.schedule_policy is not None and not self.supports_task_scheduling:
            raise NotImplementedError("This store does not support managed task scheduling.")
        await self._ensure_ready()
        task = await self._insert_task(request, running=False)
        return task.model_copy(deep=True)

    @runtime_task_creation
    async def create_running_task(
        self,
        request: TaskCreate,
        *,
        session_invocation: SessionInvocationBinding,
    ) -> Task:
        request = copy_task_create(request)
        session_binding = _copy_required_session_binding(session_invocation)
        await self._ensure_ready()
        task = await self._insert_task(
            request,
            running=True,
            session_invocation=session_binding,
        )
        return task.model_copy(deep=True)

    async def _insert_task(
        self,
        request: TaskCreate,
        *,
        running: bool,
        session_invocation: SessionInvocationBinding | None = None,
        creation_operation: TaskCreationOperation | None = None,
    ) -> Task:
        from cayu.tasks.operations import (
            creation_operation_digest,
            prepare_creation_operation,
            verify_creation_receipt,
        )

        digest = (
            None
            if creation_operation is None
            else creation_operation_digest(request, creation_operation)
        )
        task_id = request.task_id or str(uuid4())
        notification_sender_pid: int | None = None
        notification_sender_connection: Any | None = None

        warning_state: TaskRetryKeyState | None = None
        warning_request = request

        async def operation(conn: Any, cur: Any) -> tuple[Task | TaskRetryKeyState, bool]:
            nonlocal notification_sender_connection, notification_sender_pid
            nonlocal warning_state, warning_request
            warning_state = None
            selected_request = request
            if request._active_key is not None:
                # Only this path takes the lock, and before any other, so it can't deadlock.
                await self._lock_verified_work_identity(cur, "active-key", request._active_key)
                active = await self._load_active_task(cur, request._active_key)
                if active is not None:
                    raise TaskKeyActive(active)
            await self._lock_verified_work_task(cur, task_id)
            await cur.execute(
                "SELECT request_sha256 FROM cayu_task_creation_operations WHERE task_id = %s",
                (task_id,),
            )
            retained = await cur.fetchone()
            if retained is not None:
                return verify_creation_receipt(
                    retained[0], digest, await self._load_task(cur, task_id)
                ), False
            if creation_operation is not None:
                source = None
                if creation_operation.replay_source is not None:
                    source_id = creation_operation.replay_source.task_id
                    await cur.execute(
                        "SELECT id FROM cayu_tasks WHERE id = %s FOR UPDATE", (source_id,)
                    )
                    await cur.fetchone()
                    source = await self._load_task(cur, source_id)
                selected_request = prepare_creation_operation(request, creation_operation, source)
            from cayu.storage._postgres_task_graphs import require_unreserved_identity

            await require_unreserved_identity(cur, task_id)
            if selected_request.schedule_policy is not None:
                existing = await self._load_task(cur, task_id)
                if existing is not None:
                    if (
                        existing.schedule is None
                        or existing.schedule.creation_sha256 != schedule_creation_digest(request)
                    ):
                        raise TaskScheduleConflict("Task creation identity has different content.")
                    return existing, False
            retry_started_at = await self._verified_evidence_now(cur)
            parent: TaskInvocationSnapshot | None = None
            if selected_request.parent_task_id is not None:
                if selected_request.parent_task_id == task_id:
                    raise ValueError("Task cannot be its own parent.")
                await cur.execute(
                    """
                    SELECT id, session_id, session_instance_id, invocation
                    FROM cayu_tasks
                    WHERE id = %s
                    FOR KEY SHARE
                    """,
                    (selected_request.parent_task_id,),
                )
                row = await cur.fetchone()
                if row is None:
                    raise ValueError(f"Parent task not found: {selected_request.parent_task_id}")
                invocation_value = row[3]
                if isinstance(invocation_value, str):
                    invocation_value = json.loads(invocation_value)
                parent = TaskInvocationSnapshot(
                    id=row[0],
                    session_id=row[1],
                    session_instance_id=row[2],
                    invocation=TaskInvocation.model_validate(invocation_value),
                )
            if selected_request.work_contract is not None:
                contract = await self._load_work_contract_row(
                    cur,
                    selected_request.work_contract,
                    for_update=True,
                )
                verified_work_support.require_contract_reference(
                    contract,
                    selected_request.work_contract,
                )
                if selected_request.session_id is not None:
                    await self._ensure_session_authority(
                        cur,
                        selected_request.session_id,
                        "contracted",
                    )
            if running:
                if session_invocation is None:
                    raise AssertionError(
                        "Running task insertion requires session invocation provenance."
                    )
                task = _running_task_from_create(
                    selected_request,
                    task_id=task_id,
                    parent_task=parent,
                    session_invocation=session_invocation,
                    retry_started_at=retry_started_at,
                    supports_verified_work_contracts=True,
                )
            else:
                task = _task_from_create(
                    selected_request,
                    task_id=task_id,
                    parent_task=parent,
                    retry_started_at=retry_started_at,
                    supports_verified_work_contracts=True,
                    event_budget=True,
                )
            key_state, admitted = await self._admit_task_retry_key(cur, selected_request, task)
            if not admitted:
                assert key_state is not None
                # Committed by the caller, then raised, so the given-up state is durable.
                return key_state, False
            await cur.execute(
                f"""
                INSERT INTO cayu_tasks ({pg_support.TASK_COLUMNS})
                VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s
                )
                """,
                pg_support.task_insert_values(task),
            )
            await self._record_task_transition(cur, None, task)
            if request._active_key is not None:
                await cur.execute(
                    "INSERT INTO cayu_task_retry_keys (retry_key, state_json) VALUES (%s, %s) "
                    "ON CONFLICT (retry_key) DO UPDATE SET state_json = EXCLUDED.state_json",
                    (active_key_row(request._active_key), active_key_pointer(task)),
                )
            if creation_operation is not None:
                await cur.execute(
                    "INSERT INTO cayu_task_creation_operations (task_id, request_sha256) VALUES (%s, %s)",
                    (task_id, digest),
                )
            publish_admission_wakeup = not running and (
                task.available_at is None or task.available_at <= retry_started_at
            )
            if publish_admission_wakeup:
                notification_sender_connection = conn
                notification_sender_pid = self._register_task_admission_notification_sender(conn)
                await cur.execute(
                    "SELECT pg_notify(%s, %s)",
                    (_TASK_ADMISSION_NOTIFY_CHANNEL, ""),
                )
            warning_state = key_state
            warning_request = selected_request
            return task, publish_admission_wakeup

        try:
            outcome, publish_admission_wakeup = await self._run_owned_mutation(operation)
        except BaseException as exc:
            if notification_sender_pid is not None:
                self._discard_task_admission_notification_sender(
                    notification_sender_pid,
                    notification_sender_connection,
                )
            if isinstance(exc, UniqueViolation):
                raise ValueError(f"Task already exists: {task_id}") from exc
            raise
        if isinstance(outcome, TaskRetryKeyState):
            raise_task_retry_key_closed(outcome)
        task = outcome
        warn_implicit_event_budget(warning_request, warning_state)
        if publish_admission_wakeup:
            self._publish_task_admission_wakeup(
                task,
                now=task.available_at or task.created_at,
            )
        return task

    async def _admit_task_retry_key(
        self, cur: Any, request: TaskCreate, task: Task
    ) -> tuple[TaskRetryKeyState | None, bool]:
        """Count a keyed task inside its insert transaction; return state and admission."""
        keyed = task_retry_key_request(request, task)
        if keyed is None:
            return None, True
        # The caller holds the task identity lock, so this check is exact.
        await cur.execute("SELECT 1 FROM cayu_tasks WHERE id = %s", (task.id,))
        if await cur.fetchone() is not None:
            raise ValueError(f"Task already exists: {task.id}")
        await self._lock_verified_work_identity(cur, "retry-key", keyed[0])
        prior = await self._load_task_retry_key_row(cur, keyed[0])
        held = (
            request._one_task_per_retry_key
            and prior is not None
            and retry_key_task_holds(request, await self._load_task(cur, prior.latest_task_id))
        )
        # Store time sampled after the key lock wait, right before the decision.
        now = await self._verified_evidence_now(cur)
        state, admitted = admit_task_retry_key(
            prior,
            retry_key=keyed[0],
            budget=keyed[1],
            task_id=task.id,
            now=now,
            budget_is_explicit=request.retry_budget is not None
            and not request._one_task_per_retry_key,
            implicit_budget=request.retry_budget is None and request.retry_policy is None,
            held=held,
        )
        if state is not prior:
            await cur.execute(
                "INSERT INTO cayu_task_retry_keys (retry_key, state_json) VALUES (%s, %s) "
                "ON CONFLICT (retry_key) DO UPDATE SET state_json = EXCLUDED.state_json",
                (state.retry_key, state.model_dump_json()),
            )
        return state, admitted

    async def _load_task_retry_key_row(self, cur: Any, retry_key: str) -> TaskRetryKeyState | None:
        await cur.execute(
            "SELECT state_json FROM cayu_task_retry_keys WHERE retry_key = %s", (retry_key,)
        )
        row = await cur.fetchone()
        return None if row is None else stored_task_retry_key_state(row[0], retry_key)

    async def task_event_remaining_seconds(self, retry_key: str) -> float | None:
        retry_key = await unscoped_task_retry_key(retry_key)
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            state = await self._load_task_retry_key_row(cur, retry_key)
            if state is None:
                raise RuntimeError("Task event association has no durable budget record.")
            if state.status.value != "active":
                return 0.0
            deadline = state.elapsed_deadline
            now = await self._verified_evidence_now(cur)
            return None if deadline is None else max(0.0, (deadline - now).total_seconds())

    async def check_claimed_task_event(self, opened: Task) -> tuple[Task, TaskRetryKeyState]:
        key = await dispatch_event_key(opened)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> tuple[Task, TaskRetryKeyState]:
            del conn
            await self._lock_verified_work_task(cur, opened.id)
            current = await self._load_task_locked(cur, opened.id)
            fence = require_dispatch_claim(opened, current)
            await self._lock_verified_work_identity(cur, "retry-key", key)
            # The owned transaction gives this statement a fresh snapshot after the wait.
            state = await self._load_task_retry_key_row(cur, key)
            now = await self._database_now(cur)
            updated = checked_dispatch_event(
                fence,
                current,
                state,
                event_now=self._clock() if self._clock_is_injected else now,
                lease_now=now,
            )
            await self._persist_event_expiry(cur, state, updated)
            return current, updated

        return await self._run_owned_mutation(operation)

    async def refresh_task_retry_key(self, retry_key: str) -> TaskRetryKeyState | None:
        retry_key = await unscoped_task_retry_key(retry_key)
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            await self._lock_verified_work_identity(cur, "retry-key", retry_key)
            state = await self._load_task_retry_key_row(cur, retry_key)
            if state is None:
                return None
            updated = expire_task_retry_key(state, now=await self._verified_evidence_now(cur))
            await self._persist_event_expiry(cur, state, updated)
            await conn.commit()
            return updated

    async def _persist_event_expiry(
        self, cur: Any, state: TaskRetryKeyState | None, updated: TaskRetryKeyState
    ) -> None:
        if updated is not state:
            await cur.execute(
                "UPDATE cayu_task_retry_keys SET state_json = %s WHERE retry_key = %s",
                (updated.model_dump_json(), updated.retry_key),
            )

    async def expired_task_event_ids(self, *, limit: int = 100) -> list[str]:
        await unscoped_task_retry_key("maintenance")
        limit = _validate_task_positive_int(limit, "limit")
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            now = await self._verified_evidence_now(cur)
            await cur.execute(
                """SELECT t.id FROM cayu_tasks t JOIN cayu_task_retry_keys k
                   ON t.invocation->>'event_retry_key' = k.retry_key
                   WHERE t.status = ANY(%s)
                   AND (t.status NOT IN ('claimed', 'running')
                       OR t.status_reason IS NULL OR t.status_reason NOT IN
                       ('cancellation_requested', 'retry_cancellation_requested'))
                   AND (k.state_json::jsonb->>'status' != 'active' OR
                       (k.state_json::jsonb->>'first_attempt_at')::timestamptz +
                       (k.state_json::jsonb->'budget'->>'max_elapsed_seconds')::double precision
                       * interval '1 second' <= %s)
                   ORDER BY t.created_at, t.id LIMIT %s""",
                (list(_UNSETTLED_TASK_STATUSES), now, limit),
            )
            return [row[0] for row in await cur.fetchall()]

    async def load_task_retry_key(self, retry_key: str) -> TaskRetryKeyState | None:
        retry_key = await unscoped_task_retry_key(retry_key)
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            return await self._load_task_retry_key_row(cur, retry_key)

    async def load_active_task(self, key: str) -> Task | None:
        key = await unscoped_active_key(key)
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            return await self._load_active_task(cur, key)

    async def load_blocking_task(self, task: Task, *, _access_bounds=None) -> Task | None:
        from cayu.tasks.access import visible_blocking_task

        key = task.concurrency_key
        if key is None or task.status is not TaskStatus.PENDING:
            return None
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                f"SELECT {pg_support.TASK_COLUMNS} FROM cayu_tasks "
                "WHERE concurrency_key = %s AND id != %s AND "
                + _busy_concurrency_key_sql()
                + " LIMIT 1",
                (key, task.id),
            )
            row = await cur.fetchone()
            if row is None and is_dispatch_key(key):
                await cur.execute(
                    f"SELECT {pg_support.TASK_COLUMNS} FROM cayu_tasks WHERE "
                    + dispatch_ahead_sql("%s"),
                    (key, task.created_at, task.id),
                )
                row = await cur.fetchone()
        blocking = None if row is None else pg_support.task_from_row(row)
        return visible_blocking_task(blocking, _access_bounds)

    async def _load_active_task(self, cur: Any, key: str) -> Task | None:
        # One statement, so one snapshot: a retry replaces the key's failed attempt with the
        # next one in one commit, and two reads could see the attempt fail and no next one.
        await cur.execute(
            f"SELECT event.retry_key, event.state_json, {_TASK_RETURNING_COLUMNS} "
            "FROM cayu_task_retry_keys AS held LEFT JOIN cayu_task_retry_keys AS event "
            "ON event.retry_key = held.state_json::jsonb->>'event_key' "
            "LEFT JOIN cayu_tasks AS task "
            "ON task.id = event.state_json::jsonb->>'latest_task_id' "
            "WHERE held.retry_key = %s",
            (active_key_row(key),),
        )
        row = await cur.fetchone()
        if row is None:
            return None
        event_key, event_state, *task = row
        return key_holder(
            key,
            None if event_key is None else stored_task_retry_key_state(event_state, event_key),
            None if task[0] is None else pg_support.task_from_row(tuple(task)),
        )

    async def _record_task_transition(
        self,
        cur: Any,
        prior: Task | None,
        current: Task,
        *,
        event_admission: bool = False,
        event_now: datetime | None = None,
        operation_id: str | None = None,
        settled_execution: Task | None = None,
    ) -> None:
        from cayu.storage._postgres_task_graphs import record_transition

        event_key = current.invocation.event_retry_key
        if event_key is not None:
            await self._lock_verified_work_identity(cur, "retry-key", event_key)
            state = await self._load_task_retry_key_row(cur, event_key)
            if state is not None:
                updated = observe_task_retry_key_transition(
                    state,
                    None if event_admission else prior,
                    current,
                    now=await self._verified_evidence_now(cur) if event_now is None else event_now,
                )
                if updated is not state:
                    await cur.execute(
                        "UPDATE cayu_task_retry_keys SET state_json = %s WHERE retry_key = %s",
                        (updated.model_dump_json(), event_key),
                    )
        await record_transition(self, cur, prior, current, settled_execution=settled_execution)
        await self._record_schedule_transition(cur, prior, current, operation_id=operation_id)
        finished = finished_occurrence(prior, current)
        if finished is not None:
            state = await self._load_task_series_row(cur, finished.series_id, lock=True)
            if state is not None:
                next_task = (
                    None
                    if state.next_task_id is None
                    else await self._load_task(cur, state.next_task_id)
                )
                if advances_after(state, current, next_task):
                    await self._advance_task_series(
                        cur, state, after=finished.at, ran_at=finished.ran_at
                    )

    async def _load_task_series_row(
        self, cur: Any, series_id: str, *, lock: bool = False
    ) -> TaskSeriesState | None:
        if lock:
            await self._lock_verified_work_identity(cur, "task-series", series_id)
        await cur.execute(
            "SELECT state_json FROM cayu_task_series WHERE series_id = %s", (series_id,)
        )
        row = await cur.fetchone()
        return None if row is None else TaskSeriesState.model_validate_json(row[0])

    async def _save_task_series_row(self, cur: Any, state: TaskSeriesState) -> None:
        await cur.execute(
            "INSERT INTO cayu_task_series (series_id, state_json) VALUES (%s, %s) "
            "ON CONFLICT (series_id) DO UPDATE SET state_json = EXCLUDED.state_json",
            (state.series.series_id, state.model_dump_json()),
        )

    async def _advance_task_series(
        self,
        cur: Any,
        state: TaskSeriesState,
        *,
        after: datetime | None,
        ran_at: datetime | None = None,
    ) -> TaskSeriesState:
        state, created = await advance_series_async(
            state,
            after=after,
            now=await self._verified_evidence_now(cur),
            load=lambda task_id: self._load_task(cur, task_id),
            ran_at=ran_at,
        )
        if created is not None:
            await self._insert_task_occurrence(cur, created)
        await self._save_task_series_row(cur, state)
        return state

    async def _insert_task_occurrence(self, cur: Any, created: Task) -> None:
        # A caller publishing the same occurrence at once may insert it first.
        await cur.execute(
            f"""
            INSERT INTO cayu_tasks ({pg_support.TASK_COLUMNS})
            VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s
            )
            ON CONFLICT (id) DO NOTHING
            """,
            pg_support.task_insert_values(created),
        )
        if cur.rowcount == 1:
            await self._record_task_transition(cur, None, created)

    async def _settle_task_series(
        self, cur: Any, state: TaskSeriesState, *, after: datetime | None
    ) -> TaskSeriesState:
        next_task = (
            None if state.next_task_id is None else await self._load_task(cur, state.next_task_id)
        )
        if needs_occurrence(state, next_task):
            return await self._advance_task_series(cur, state, after=after)
        await self._save_task_series_row(cur, state)
        return state

    async def _requeue_task_series(
        self,
        cur: Any,
        existing: TaskSeriesState,
        state: TaskSeriesState,
        queued: Task,
        now: datetime,
        *,
        withdrawn: list[str] | None = None,
    ) -> TaskSeriesState:
        """Move a saved series' queued occurrence, one nothing started, to its definition."""

        async def load(task_id: str) -> Task | None:
            return await self._load_task(cur, task_id)

        async def load_withdrawn(task_id: str) -> Task | None:
            return as_withdrawn(queued) if task_id == queued.id else await load(task_id)

        if queued.available_at is not None and queued.available_at > now:
            planned, following = await advance_series_async(state, after=now, now=now, load=load)
            if keeps_queued(state, planned, following, queued, now=now):
                if state.series == existing.series:
                    return existing
                await self._save_task_series_row(cur, state)
                return state
        created = None
        if not state.paused:
            state, created = await advance_series_async(
                state, after=now, now=now, load=load_withdrawn
            )
        if created is not None:
            await self._insert_task_occurrence(cur, created)
        # Stored first, so the cancellation finds the series already past ``queued``.
        await self._save_task_series_row(cur, state)
        request, error = withdrawal(queued)
        await self._cancel_scheduled_task(cur, request, error=error)
        if withdrawn is not None:
            withdrawn.append(queued.id)
        return state

    async def _lock_task_series(
        self, cur: Any, series_ids: Iterable[str], *, also_tasks: set[str]
    ) -> tuple[dict[str, TaskSeriesState], dict[str, Task]]:
        """Lock these series and the occurrences they queued last; return both.

        A transition that ends an occurrence holds the task, then its event budget, and
        takes the series last. Taking every task, then every budget, then every series,
        each sorted, can't deadlock with it or with another caller of this method.
        Raises ``_TaskSeriesMoved`` when a series changed before it was locked.
        """
        ids = sorted(set(series_ids))
        seen = {}
        for series_id in ids:
            state = await self._load_task_series_row(cur, series_id)
            if state is not None:
                seen[series_id] = state
        queued_ids = {state.next_task_id for state in seen.values()} - {None} | also_tasks
        tasks: dict[str, Task] = {}
        for task_id in sorted(cast("set[str]", queued_ids)):
            await self._lock_verified_work_task(cur, task_id)
            await cur.execute(
                f"SELECT {pg_support.TASK_COLUMNS} FROM cayu_tasks WHERE id = %s FOR UPDATE",
                (task_id,),
            )
            row = await cur.fetchone()
            if row is not None:
                tasks[task_id] = pg_support.task_from_row(row)
        budgets = {task.invocation.event_retry_key for task in tasks.values()} - {None}
        for key in sorted(cast("set[str]", budgets)):
            await self._lock_verified_work_identity(cur, "retry-key", key)
        states: dict[str, TaskSeriesState] = {}
        for series_id in ids:
            state = await self._load_task_series_row(cur, series_id, lock=True)
            before = seen.get(series_id)
            if (state is None) != (before is None) or (
                state is not None
                and before is not None
                and state.next_task_id != before.next_task_id
            ):
                raise _TaskSeriesMoved
            if state is not None:
                states[series_id] = state
        return states, tasks

    async def _run_task_series_mutation(
        self, operation: Callable[[Any, Any], Coroutine[Any, Any, _SeriesT]]
    ) -> _SeriesT:
        while True:
            try:
                return await self._run_owned_mutation(operation)
            except _TaskSeriesMoved:
                # Another transaction got in between; read and lock again.
                continue

    async def _save_task_series_requeued(
        self,
        cur: Any,
        series: TaskSeries,
        existing: TaskSeriesState | None,
        tasks: dict[str, Task],
        now: datetime,
        also_tasks: set[str],
        *,
        withdraw_due: bool = False,
        withdrawn: list[str] | None = None,
    ) -> TaskSeriesState:
        """Save a series locked by ``_lock_task_series``, moving its queued occurrence."""
        state = saved_series_state(existing, series, now=now)
        if existing is None:
            planned, created = await advance_series_async(
                state, after=None, now=now, load=lambda task_id: self._load_task(cur, task_id)
            )
            if created is None and planned.next_task_id is not None:
                found = await self._load_task(cur, planned.next_task_id)
                if found is not None and leftover_occurrence(state, created, found, now=now):
                    if found.id not in tasks:
                        # Start over with it locked before any series.
                        also_tasks.add(found.id)
                        raise _TaskSeriesMoved
                    return await self._requeue_task_series(
                        cur, state, state, found, now, withdrawn=withdrawn
                    )
            return await self._settle_task_series(cur, state, after=None)
        queued = tasks.get(existing.next_task_id or "")
        if queued is not None and withdrawable(
            queued, now=now, withdraw_due=withdraw_due, series=state.series
        ):
            return await self._requeue_task_series(
                cur, existing, state, queued, now, withdrawn=withdrawn
            )
        if state.series == existing.series and not needs_occurrence(existing, queued):
            return existing
        return await self._settle_task_series(cur, state, after=now)

    async def save_task_series(
        self, series: TaskSeries, *, requeue: bool = False, withdraw_due: bool = False
    ) -> TaskSeriesState:
        if withdraw_due and not requeue:
            raise ValueError("withdraw_due requires requeue=True.")
        await self._ensure_ready()
        series_id = series.series_id
        also_tasks: set[str] = set()

        async def operation(_conn: Any, cur: Any) -> TaskSeriesState:
            if requeue:
                states, tasks = await self._lock_task_series(
                    cur, (series_id,), also_tasks=also_tasks
                )
                now = await self._verified_evidence_now(cur)
                return await self._save_task_series_requeued(
                    cur,
                    series,
                    states.get(series_id),
                    tasks,
                    now,
                    also_tasks,
                    withdraw_due=withdraw_due,
                )
            existing = await self._load_task_series_row(cur, series_id, lock=True)
            now = await self._verified_evidence_now(cur)
            state = saved_series_state(existing, series, now=now)
            return await self._settle_task_series(
                cur, state, after=None if existing is None else now
            )

        return await self._run_task_series_mutation(operation)

    async def load_task_series(self, series_id: str) -> TaskSeriesState | None:
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            return await self._load_task_series_row(cur, series_id)

    async def set_task_series_paused(self, series_id: str, paused: bool) -> TaskSeriesState:
        await self._ensure_ready()

        async def operation(_conn: Any, cur: Any) -> TaskSeriesState:
            existing = await self._load_task_series_row(cur, series_id, lock=True)
            if existing is None:
                raise KeyError(f"No task series {series_id!r}.")
            now = await self._verified_evidence_now(cur)
            state = paused_series_state(existing, paused=paused, now=now)
            return await self._settle_task_series(cur, state, after=now)

        return await self._run_owned_mutation(operation)

    async def _delete_task_series(
        self,
        cur: Any,
        series_id: str,
        queued: Task | None,
        *,
        withdraw_due: bool = False,
        now: datetime | None = None,
        withdrawn: list[str] | None = None,
    ) -> bool:
        """Delete a locked series and cancel ``queued`` (locked too) if nothing started it."""
        await cur.execute("DELETE FROM cayu_task_series WHERE series_id = %s", (series_id,))
        existed = cur.rowcount == 1
        if queued is not None and withdrawable(
            queued,
            now=await self._verified_evidence_now(cur) if now is None else now,
            withdraw_due=withdraw_due,
        ):
            request, error = withdrawal(queued)
            await self._cancel_scheduled_task(cur, request, error=error)
            if withdrawn is not None:
                withdrawn.append(queued.id)
        return existed

    async def delete_task_series(self, series_id: str, *, withdraw_queued: bool = False) -> bool:
        await self._ensure_ready()

        async def operation(_conn: Any, cur: Any) -> bool:
            if not withdraw_queued:
                await self._lock_verified_work_identity(cur, "task-series", series_id)
                return await self._delete_task_series(cur, series_id, None)
            states, tasks = await self._lock_task_series(cur, (series_id,), also_tasks=set())
            state = states.get(series_id)
            queued = None if state is None else tasks.get(state.next_task_id or "")
            return await self._delete_task_series(cur, series_id, queued)

        return await self._run_task_series_mutation(operation)

    async def reconcile_task_series(
        self, wanted: tuple[TaskSeries, ...], *, prefix: str, withdraw_due: bool = False
    ) -> TaskSeriesReconciliation:
        await self._ensure_ready()
        kept = {series.series_id for series in wanted}
        also_tasks: set[str] = set()

        async def operation(_conn: Any, cur: Any) -> TaskSeriesReconciliation:
            # First, so calls for one prefix take turns and the last one decides.
            await self._lock_verified_work_identity(cur, "task-series-prefix", prefix)
            await cur.execute(
                "SELECT series_id FROM cayu_task_series WHERE starts_with(series_id, %s)",
                (prefix,),
            )
            stored = {row[0] for row in await cur.fetchall()}
            states, tasks = await self._lock_task_series(cur, stored | kept, also_tasks=also_tasks)
            now = await self._verified_evidence_now(cur)
            withdrawn: list[str] = []
            saved = [
                await self._save_task_series_requeued(
                    cur,
                    series,
                    states.get(series.series_id),
                    tasks,
                    now,
                    also_tasks,
                    withdraw_due=withdraw_due,
                    withdrawn=withdrawn,
                )
                for series in wanted
            ]
            retired = tuple(sorted(states.keys() - kept))
            for series_id in retired:
                queued = tasks.get(states[series_id].next_task_id or "")
                await self._delete_task_series(
                    cur,
                    series_id,
                    queued,
                    withdraw_due=withdraw_due,
                    now=now,
                    withdrawn=withdrawn,
                )
            return TaskSeriesReconciliation(
                series=tuple(saved), retired=retired, withdrawn=tuple(sorted(withdrawn))
            )

        return await self._run_task_series_mutation(operation)

    async def list_task_series(self, *, limit: int = 100, offset: int = 0) -> list[TaskSeriesState]:
        limit, offset = series_page(limit, offset)
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT state_json FROM cayu_task_series ORDER BY series_id LIMIT %s OFFSET %s",
                (limit, offset),
            )
            return [TaskSeriesState.model_validate_json(row[0]) for row in await cur.fetchall()]

    async def save_single_worker_declaration(self, declaration: SingleWorkerDeclaration) -> None:
        await self._ensure_ready()

        async def operation(_conn: Any, cur: Any) -> None:
            await cur.execute(
                "INSERT INTO cayu_task_single_workers (scope_key, declaration_json) "
                "VALUES (%s, %s) ON CONFLICT (scope_key) DO UPDATE "
                "SET declaration_json = EXCLUDED.declaration_json",
                (declaration.scope.key, declaration.model_dump_json()),
            )

        await self._run_owned_mutation(operation)

    async def delete_single_worker_declaration(self, scope_key: str) -> bool:
        await self._ensure_ready()

        async def operation(_conn: Any, cur: Any) -> bool:
            await cur.execute(
                "DELETE FROM cayu_task_single_workers WHERE scope_key = %s", (scope_key,)
            )
            return cur.rowcount == 1

        return await self._run_owned_mutation(operation)

    async def list_single_worker_declarations(self) -> list[SingleWorkerDeclaration]:
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT declaration_json FROM cayu_task_single_workers ORDER BY scope_key"
            )
            return [
                SingleWorkerDeclaration.model_validate_json(row[0]) for row in await cur.fetchall()
            ]

    async def save_task_worker_stop(self, stop: TaskWorkerStop) -> None:
        await self._ensure_ready()

        async def operation(_conn: Any, cur: Any) -> None:
            await cur.execute(
                "INSERT INTO cayu_task_worker_stops (task_id, stop_json) VALUES (%s, %s) "
                "ON CONFLICT (task_id) DO UPDATE SET stop_json = EXCLUDED.stop_json",
                (stop.task_id, stop.model_dump_json()),
            )

        await self._run_owned_mutation(operation)

    async def delete_task_worker_stop(self, task_id: str) -> None:
        await self._ensure_ready()

        async def operation(_conn: Any, cur: Any) -> None:
            await cur.execute("DELETE FROM cayu_task_worker_stops WHERE task_id = %s", (task_id,))

        await self._run_owned_mutation(operation)

    async def load_task_worker_stops(self, task_ids: Sequence[str]) -> list[TaskWorkerStop]:
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT stop_json FROM cayu_task_worker_stops WHERE task_id = ANY(%s)",
                (list(task_ids),),
            )
            return [TaskWorkerStop.model_validate_json(row[0]) for row in await cur.fetchall()]

    async def _record_schedule_transition(
        self, cur: Any, prior: Task | None, current: Task, *, operation_id: str | None = None
    ) -> None:
        """Append evidence while the caller owns the task's native transaction lock."""
        if current.schedule is None:
            return
        await cur.execute(
            "SELECT COALESCE(MAX(sequence), 0) FROM cayu_task_schedule_events WHERE task_id = %s",
            (current.id,),
        )
        row = await cur.fetchone()
        events = schedule_transition_events(
            prior, current, first_sequence=row[0] + 1, operation_id=operation_id
        )
        for event in events:
            await cur.execute(
                "INSERT INTO cayu_task_schedule_events (task_id, sequence, event_json) "
                "VALUES (%s, %s, %s)",
                (event.task_id, event.sequence, json.dumps(event.model_dump(mode="json"))),
            )

    async def reschedule_task(self, request: TaskRescheduleRequest) -> TaskScheduleReceipt:
        if type(request) is not TaskRescheduleRequest:
            raise TypeError("A typed task reschedule request is required.")
        request = revalidate_model_input(request, TaskRescheduleRequest)
        digest = schedule_mutation_digest(request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> TaskScheduleReceipt:
            del conn
            await self._lock_verified_work_task(cur, request.task_id)
            await cur.execute(
                "SELECT receipt_json FROM cayu_task_schedule_receipts "
                "WHERE task_id = %s AND operation_id = %s",
                (request.task_id, request.operation_id),
            )
            row = await cur.fetchone()
            if row is not None:
                retained = TaskScheduleReceipt.model_validate(
                    json.loads(row[0]) if isinstance(row[0], str) else row[0]
                )
                if retained.request_sha256 != digest:
                    raise TaskScheduleConflict("Schedule operation identity has different content.")
                return retained
            current = await self._load_task_locked(cur, request.task_id)
            await cur.execute(
                "SELECT 1 FROM cayu_local_execution_attempts "
                "WHERE task_id = %s AND retry_admissible = FALSE LIMIT 1",
                (current.id,),
            )
            if await cur.fetchone() is not None:
                raise TaskScheduleConflict("Task has unsettled execution authority.")
            now = await self._database_now(cur)
            updated = rescheduled_task(current, request, now=now)
            receipt = schedule_receipt(
                updated, request, now=now, kind=TaskScheduleEventType.RESCHEDULED
            )
            await self._update_task_snapshot(cur, updated)
            await self._record_task_transition(
                cur, current, updated, operation_id=request.operation_id
            )
            await cur.execute(
                "INSERT INTO cayu_task_schedule_receipts (task_id, operation_id, receipt_json) "
                "VALUES (%s, %s, %s)",
                (
                    request.task_id,
                    request.operation_id,
                    json.dumps(receipt.model_dump(mode="json")),
                ),
            )
            await cur.execute("SELECT pg_notify(%s, %s)", (_TASK_ADMISSION_NOTIFY_CHANNEL, ""))
            return receipt

        receipt = await self._run_owned_mutation(operation)
        self._publish_task_admission_broadcast()
        return receipt

    async def cancel_scheduled_task(
        self, request: TaskScheduleCancelRequest
    ) -> TaskScheduleReceipt:
        if type(request) is not TaskScheduleCancelRequest:
            raise TypeError("A typed task schedule cancellation is required.")
        request = revalidate_model_input(request, TaskScheduleCancelRequest)
        await self._ensure_ready()

        async def operation(_conn: Any, cur: Any) -> TaskScheduleReceipt:
            return await self._cancel_scheduled_task(cur, request, error=None)

        return await self._run_owned_mutation(operation)

    async def _cancel_scheduled_task(
        self, cur: Any, request: TaskScheduleCancelRequest, *, error: dict[str, Any] | None
    ) -> TaskScheduleReceipt:
        digest = schedule_mutation_digest(request)
        await self._lock_verified_work_task(cur, request.task_id)
        await cur.execute(
            "SELECT receipt_json FROM cayu_task_schedule_receipts "
            "WHERE task_id = %s AND operation_id = %s",
            (request.task_id, request.operation_id),
        )
        row = await cur.fetchone()
        if row is not None:
            retained = TaskScheduleReceipt.model_validate(
                json.loads(row[0]) if isinstance(row[0], str) else row[0]
            )
            if retained.request_sha256 != digest:
                raise TaskScheduleConflict("Schedule operation identity has different content.")
            return retained
        prior = await self._load_task_locked(cur, request.task_id)
        state = require_schedule_mutation(prior, request.expected_revision, cancel=True)
        updated = await self._finish_task_in_transaction(
            cur, prior.id, TaskStatus.CANCELLED, result=None, error=error
        )
        updated = updated.model_copy(
            update={
                "schedule": state.model_copy(update={"revision": schedule_revision_after(state)})
            }
        )
        await self._update_task_snapshot(cur, updated)
        if updated.retry_series is not None and updated.status is TaskStatus.CANCELLED:
            assert updated.status_payload is not None
            settlement_key = updated.status_payload["settlement_idempotency_key"]
            await cur.execute(
                "SELECT receipt_json FROM cayu_task_retry_settlements "
                "WHERE task_id = %s AND idempotency_key = %s",
                (updated.id, settlement_key),
            )
            row = await cur.fetchone()
            if row is None:
                raise TaskScheduleConflict("Retry cancellation has no settlement evidence.")
            settled = TaskRetrySettlementResult.model_validate(
                json.loads(row[0]) if isinstance(row[0], str) else row[0]
            )
            if settled.task.model_copy(update={"schedule": updated.schedule}) != updated:
                raise TaskScheduleConflict("Retry settlement has contradictory authority.")
            settled = settled.model_copy(update={"task": updated})
            await cur.execute(
                "UPDATE cayu_task_retry_settlements SET receipt_json = %s "
                "WHERE task_id = %s AND idempotency_key = %s",
                (json.dumps(settled.model_dump(mode="json")), updated.id, settlement_key),
            )
        receipt = schedule_receipt(
            updated,
            request,
            now=updated.updated_at,
            kind=TaskScheduleEventType.CANCELLED
            if updated.status is TaskStatus.CANCELLED
            else TaskScheduleEventType.CANCELLATION_REQUESTED,
        )
        await self._record_task_transition(cur, prior, updated, operation_id=request.operation_id)
        await cur.execute(
            "INSERT INTO cayu_task_schedule_receipts (task_id, operation_id, receipt_json) "
            "VALUES (%s, %s, %s)",
            (
                request.task_id,
                request.operation_id,
                json.dumps(receipt.model_dump(mode="json")),
            ),
        )
        return receipt

    async def list_task_schedule_events(
        self, task_id: str, *, after_sequence: int = 0, limit: int = 100
    ) -> list[TaskScheduleEvent]:
        task_id = require_clean_nonblank(task_id, "task_id")
        if type(after_sequence) is not int or not 0 <= after_sequence <= 9007199254740991:
            raise ValueError("after_sequence must be a bounded nonnegative integer.")
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("Schedule event limit must be between 1 and 1000.")
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT event_json FROM cayu_task_schedule_events "
                "WHERE task_id = %s AND sequence > %s ORDER BY sequence LIMIT %s",
                (task_id, after_sequence, limit),
            )
            return [
                TaskScheduleEvent.model_validate(
                    json.loads(row[0]) if isinstance(row[0], str) else row[0]
                )
                for row in await cur.fetchall()
            ]

    async def next_task_schedule_wakeup(self, query: TaskQuery | None = None) -> TaskScheduleWakeup:
        query = copy_task_query(query)
        _ensure_claim_query_supported(query)
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            now = self._clock() if self._clock_is_injected else await self._database_now(cur)
            if query.status is not None and query.status is not TaskStatus.PENDING:
                return TaskScheduleWakeup(as_of=now)
            clauses, params = self._task_filter_clauses(query)
            scope = " AND ".join(
                [
                    "session_id IS NULL",
                    "NOT EXISTS (SELECT 1 FROM cayu_local_execution_attempts AS attempt "
                    "WHERE NOT attempt.retry_admissible AND (attempt.task_id = cayu_tasks.id OR "
                    "(cayu_tasks.retry_series IS NOT NULL AND attempt.retry_series_id = "
                    "cayu_tasks.retry_series->>'series_id')))",
                    *clauses,
                ]
            )
            await cur.execute(
                cast(
                    "LiteralString",
                    f"SELECT MIN(available_at) FROM cayu_tasks WHERE {scope} "
                    "AND status = 'pending' AND available_at > %s "
                    "AND (schedule IS NULL OR schedule->>'admitted_at' IS NULL) "
                    "AND (retry_series IS NULL OR retry_series->>'elapsed_deadline' IS NULL "
                    "OR (retry_series->>'elapsed_deadline')::timestamptz > %s)",
                ),
                [*params, now, now],
            )
            due = (await cur.fetchone())[0]
            await cur.execute(
                cast(
                    "LiteralString",
                    "SELECT MIN(CASE WHEN (schedule->'policy'->>'expires_at')::timestamptz > %s "
                    "THEN (schedule->'policy'->>'expires_at')::timestamptz END), "
                    "COALESCE(BOOL_OR((schedule->'policy'->>'expires_at')::timestamptz <= %s "
                    "OR (schedule->'policy'->>'misfire_policy' = 'skip' AND "
                    "EXTRACT(EPOCH FROM (%s::timestamptz - available_at)) > "
                    "(schedule->'policy'->>'misfire_grace_seconds')::bigint)), FALSE) "
                    f"FROM cayu_tasks WHERE {scope} AND {_UNADMITTED_SCHEDULE_STATUS_SQL} "
                    "AND schedule IS NOT NULL AND schedule->>'admitted_at' IS NULL",
                ),
                [now, now, now, *params],
            )
            expiry, maintenance = await cur.fetchone()
            return TaskScheduleWakeup(
                as_of=now,
                next_available_at=due,
                next_expiry_at=expiry,
                maintenance_required=maintenance,
            )

    async def lease_clock(self) -> datetime:
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            # Leases expire by the database clock, whatever clock the store was given.
            return await self._database_now(cur)

    async def load_task(self, task_id: str, *, _access_bounds=None) -> Task | None:
        if _access_bounds is None:
            from cayu.resource_access import current_data_bounds

            _access_bounds = await current_data_bounds("tasks")
        task_id = require_clean_nonblank(task_id, "task_id")
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            task = await self._load_task(cur, task_id)
            if _access_bounds is not None:
                from cayu.tasks.access import require_read

                require_read(task, _access_bounds)
            return task

    async def load_task_stop_request(self, task_id: str) -> TaskStopRequest | None:
        from cayu.tasks.restart import _task_stop_request

        task_id = require_clean_nonblank(task_id, "task_id")
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT status, status_reason, status_payload, error FROM cayu_tasks WHERE id = %s",
                (task_id,),
            )
            row = await cur.fetchone()
        if row is None:
            return None
        return _task_stop_request(
            TaskStatus(row[0]),
            row[1],
            pg_support._loads(row[2]),
            pg_support._loads(row[3]),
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
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            task = await self._load_task(cur, task_id)
            now = await self._database_now(cur)
        if task is None:
            raise KeyError(f"Task not found: {task_id}")
        return _require_active_attached_task_worker(
            task,
            worker_id=worker_id,
            session_id=session_id,
            session_instance_id=session_instance_id,
            now=now,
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
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            task = await self._load_task(cur, task_id)
        if task is None:
            raise KeyError(f"Task not found: {task_id}")
        return _require_direct_attached_task_resume(
            task,
            session_id=session_id,
            session_instance_id=session_instance_id,
        )

    async def load_invocation_snapshot(
        self,
        task_id: str,
    ) -> TaskInvocationSnapshot | None:
        task_id = require_clean_nonblank(task_id, "task_id")
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id, session_id, session_instance_id, invocation "
                "FROM cayu_tasks WHERE id = %s",
                (task_id,),
            )
            row = await cur.fetchone()
            if row is None:
                return None
            invocation_value = row[3]
            if isinstance(invocation_value, str):
                invocation_value = json.loads(invocation_value)
            return TaskInvocationSnapshot(
                id=row[0],
                session_id=row[1],
                session_instance_id=row[2],
                invocation=TaskInvocation.model_validate(invocation_value),
            )

    async def list_tasks(
        self, query: TaskQuery | None = None, *, _access_bounds=None
    ) -> list[Task]:
        if _access_bounds is None:
            from cayu.resource_access import current_data_bounds

            _access_bounds = await current_data_bounds("tasks")
        query = copy_task_query(query)
        clauses, params = self._task_list_clauses(query, _access_bounds)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order_sql = pg_support.task_order_sql(query.order_by)
        params.extend([query.limit, query.offset])

        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            # Interpolations are trusted: TASK_COLUMNS is a constant, order_sql is an
            # enum-derived literal, where_sql is hard-coded clauses; values bind via %s.
            await cur.execute(
                cast(
                    "LiteralString",
                    f"""
                    SELECT {pg_support.TASK_COLUMNS}
                    FROM cayu_tasks
                    {where_sql}
                    ORDER BY {order_sql}, id ASC
                    LIMIT %s OFFSET %s
                    """,
                ),
                params,
            )
            rows = await cur.fetchall()
            return [pg_support.task_from_row(row) for row in rows]

    def _task_list_clauses(self, query: TaskQuery, access_bounds) -> tuple[list[str], list[object]]:
        """The WHERE clauses ``list_tasks`` and ``latest_tasks`` select tasks with."""

        clauses: list[str] = []
        params: list[object] = []
        if access_bounds is not None:
            from cayu.tasks.access import sql_predicate

            access_sql, access_params = sql_predicate(access_bounds, postgres=True)
            clauses.append(access_sql)
            params.extend(access_params)

        if query.q is not None:
            like = _ilike_contains_pattern(query.q)
            clauses.append(
                """
                (
                    id ILIKE %s ESCAPE '\\'
                    OR type ILIKE %s ESCAPE '\\'
                    OR title ILIKE %s ESCAPE '\\'
                    OR description ILIKE %s ESCAPE '\\'
                    OR status ILIKE %s ESCAPE '\\'
                    OR session_id ILIKE %s ESCAPE '\\'
                    OR parent_task_id ILIKE %s ESCAPE '\\'
                    OR assigned_agent_name ILIKE %s ESCAPE '\\'
                    OR worker_id ILIKE %s ESCAPE '\\'
                    OR status_reason ILIKE %s ESCAPE '\\'
                )
                """
            )
            params.extend([like] * 10)
        if query.status is not None:
            clauses.append("status = %s")
            params.append(str(query.status))
        types = task_query_types(query)
        if types is not None:
            clauses.append(f"type IN ({', '.join(['%s'] * len(types))})")
            params.extend(types)
        if query.session_id is not None:
            clauses.append("session_id = %s")
            params.append(query.session_id)
        if query.parent_task_id is not None:
            clauses.append("parent_task_id = %s")
            params.append(query.parent_task_id)
        if query.assigned_agent_name is not None:
            clauses.append("assigned_agent_name = %s")
            params.append(query.assigned_agent_name)
        _append_label_clauses(query, clauses, params)

        if query.has_work_contract is not None:
            clauses.append(
                "work_contract IS NOT NULL" if query.has_work_contract else "work_contract IS NULL"
            )
        if query.fenced_after_worker_loss is not None:
            # A cancellation fence, or a started ordinary claim that expired-claim
            # reclamation will fence (see ``is_fenced_after_worker_loss``). Every
            # operand is non-null when the conjunction is evaluated, so NOT is exact.
            fenced_sql = (
                "(status IN (%s, %s) AND worker_id IS NOT NULL AND lease_expires_at IS NOT NULL "
                "AND lease_expires_at <= clock_timestamp() AND ("
                "(status_reason IS NOT NULL AND status_reason IN (%s, %s)) "
                "OR (status = %s AND session_id IS NULL AND started_at IS NOT NULL)))"
            )
            clauses.append(fenced_sql if query.fenced_after_worker_loss else f"NOT {fenced_sql}")
            params.extend(
                [
                    str(TaskStatus.CLAIMED),
                    str(TaskStatus.RUNNING),
                    _TASK_CANCELLATION_REQUESTED_REASON,
                    _TASK_RETRY_CANCELLATION_REQUESTED_REASON,
                    str(TaskStatus.CLAIMED),
                ]
            )
        return clauses, params

    async def latest_tasks(
        self, query: TaskQuery | None = None, *, by: str | None = None, _access_bounds=None
    ) -> list[Task]:
        path = None if by is None else latest_tasks_key_path(by)
        if _access_bounds is None:
            from cayu.resource_access import current_data_bounds

            _access_bounds = await current_data_bounds("tasks")
        query = copy_task_query(query)
        clauses, params = self._task_list_clauses(query, _access_bounds)
        clauses.append("completed_at IS NOT NULL")
        if path is None:
            sql = f"""
                SELECT {pg_support.TASK_COLUMNS}
                FROM cayu_tasks
                WHERE {" AND ".join(clauses)}
                ORDER BY completed_at DESC, id ASC
                LIMIT %s OFFSET %s
            """
        else:
            # One row per distinct string at the path: the newest by completion.
            clauses.append("jsonb_typeof(input #> %s::text[]) = 'string'")
            params = [list(path), *params, list(path)]
            sql = f"""
                SELECT {pg_support.TASK_COLUMNS}
                FROM (
                    SELECT DISTINCT ON (latest_key) {pg_support.TASK_COLUMNS}
                    FROM (
                        SELECT {pg_support.TASK_COLUMNS}, input #>> %s::text[] AS latest_key
                        FROM cayu_tasks
                        WHERE {" AND ".join(clauses)}
                    ) AS keyed
                    ORDER BY latest_key, completed_at DESC, id ASC
                ) AS latest
                ORDER BY completed_at DESC, id ASC
                LIMIT %s OFFSET %s
            """
        params.extend([query.limit, query.offset])

        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            # Interpolations are trusted: TASK_COLUMNS is a constant and the clauses are
            # hard-coded; values, the input path included, bind via %s.
            await cur.execute(cast("LiteralString", sql), params)
            rows = await cur.fetchall()
            return [pg_support.task_from_row(row) for row in rows]

    async def _current_retention_floor(self, cur: Any, session_id: str) -> tuple[str, int] | None:
        await cur.execute(
            "SELECT session_instance_id, run_epoch FROM cayu_task_session_retention_epochs "
            "WHERE session_id = %s AND NOT retired",
            (session_id,),
        )
        row = await cur.fetchone()
        return None if row is None else (row[0], row[1])

    async def load_session_retention_epoch(self, session_id: str) -> tuple[str, int] | None:
        session_id = require_clean_nonblank(session_id, "session_id")
        async with self._ready_connection() as conn, conn.cursor() as cur:
            return await self._current_retention_floor(cur, session_id)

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
        async with self._ready_connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    ("cayu-task-session-closure:" + session_id,),
                )
                await cur.execute(
                    "SELECT run_epoch, retired FROM cayu_task_session_retention_epochs WHERE session_id = %s AND session_instance_id = %s",
                    (session_id, session_instance_id),
                )
                floor = await cur.fetchone()
                if floor is not None and floor[1]:
                    raise ValueError("Task retention epoch belongs to a retired session instance.")
                current = await self._current_retention_floor(cur, session_id)
                require_retention_predecessor(
                    current,
                    session_instance_id,
                    expected_session_instance_id,
                )
                floor_epoch = max(run_epoch, 0 if floor is None else floor[0])
                await cur.execute(
                    "UPDATE cayu_task_session_retention_epochs SET retired = TRUE "
                    "WHERE session_id = %s AND session_instance_id != %s AND NOT retired",
                    (session_id, session_instance_id),
                )
                await cur.execute(
                    "INSERT INTO cayu_task_session_retention_epochs (session_id, session_instance_id, run_epoch) VALUES (%s, %s, %s) "
                    "ON CONFLICT(session_id, session_instance_id) DO UPDATE SET run_epoch=excluded.run_epoch",
                    (session_id, session_instance_id, floor_epoch),
                )
                await cur.execute(
                    "SELECT claim_json FROM cayu_task_session_closure_claims WHERE session_id = %s",
                    (session_id,),
                )
                row = await cur.fetchone()
                if row is not None:
                    retained = TaskSessionClosureClaim.model_validate(row[0])
                    remaining = remaining_retention_claim(
                        retained, session_instance_id, run_epoch, release_plan_id=release_plan_id
                    )
                    if remaining is None:
                        await cur.execute(
                            "DELETE FROM cayu_task_session_closure_claims WHERE session_id = %s",
                            (session_id,),
                        )
                    elif remaining != retained:
                        await cur.execute(
                            "UPDATE cayu_task_session_closure_claims "
                            "SET plan_id = %s, claim_json = %s WHERE session_id = %s",
                            (
                                remaining.plan_id,
                                Jsonb(remaining.model_dump(mode="json")),
                                session_id,
                            ),
                        )
            await conn.commit()

    async def load_session_closure_claim(self, session_id: str) -> TaskSessionClosureClaim | None:
        session_id = require_clean_nonblank(session_id, "session_id")
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT plan_id, claim_json FROM cayu_task_session_closure_claims "
                "WHERE session_id = %s",
                (session_id,),
            )
            row = await cur.fetchone()
            if row is None:
                return None
            claim = TaskSessionClosureClaim.model_validate(row[1])
            if claim.session_id != session_id or claim.plan_id != row[0]:
                raise ValueError("Task closure claim conflicts with its retained authority.")
            return claim

    async def claim_session_closure(
        self, claim: TaskSessionClosureClaim
    ) -> TaskSessionClosureClaim:
        claim = copy_task_session_closure_claim(claim)
        await self._ensure_ready()
        async with self._connection() as conn:
            async with conn.cursor() as cur:
                from cayu.storage._postgres_task_graphs import (
                    lock_task_graphs,
                    require_deletion_ready,
                )

                await lock_task_graphs(cur, claim.task_ids)
                if claim.purpose == "deletion":
                    await require_deletion_ready(cur, claim.task_ids)
                # Writers acquire a shared lock in their INSERT/UPDATE trigger;
                # closure exclusively excludes all of them before inspecting.
                # Do not take task row locks here: a writer can already own one
                # while waiting in that trigger. The claim excludes its commit.
                await cur.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    ("cayu-task-session-closure:" + claim.session_id,),
                )
                from cayu.tasks._session_retention_fence import (
                    admit_retained_claim,
                    require_current_retention_claim,
                )

                if claim.retention_run_epoch is not None:
                    floor = await self._current_retention_floor(cur, claim.session_id)
                    require_current_retention_claim(claim, floor)
                await cur.execute(
                    "SELECT plan_id, claim_json FROM cayu_task_session_closure_claims "
                    "WHERE session_id = %s",
                    (claim.session_id,),
                )
                row = await cur.fetchone()
                if row is not None:
                    existing = TaskSessionClosureClaim.model_validate(row[1])
                    if row[0] != existing.plan_id:
                        raise ValueError(
                            "Task closure claim conflicts with its retained authority."
                        )
                    admitted = admit_retained_claim(
                        existing, claim, plan_release=self.supports_session_retention_plan_release
                    )
                    if existing != admitted:
                        await cur.execute(
                            "UPDATE cayu_task_session_closure_claims "
                            "SET plan_id = %s, claim_json = %s WHERE session_id = %s",
                            (
                                admitted.plan_id,
                                Jsonb(admitted.model_dump(mode="json")),
                                claim.session_id,
                            ),
                        )
                else:
                    if claim.additional_plan_ids:
                        raise ValueError("Cannot create a closure with multiple plans.")
                    await cur.execute(
                        "SELECT id, status, worker_id, lease_expires_at FROM cayu_tasks "
                        "WHERE session_id = %s LIMIT %s",
                        (claim.session_id, len(claim.task_ids) + 1),
                    )
                    rows = await cur.fetchall()
                    if {row[0] for row in rows} != set(claim.task_ids):
                        raise ValueError("Task closure set changed before admission.")
                    if any(
                        row[1] not in {"completed", "failed", "cancelled", "dependency_skipped"}
                        or row[2] is not None
                        or row[3] is not None
                        for row in rows
                    ):
                        raise ValueError("Task closure requires quiescent terminal tasks.")
                    await cur.execute(
                        "INSERT INTO cayu_task_session_closure_claims "
                        "(session_id, plan_id, claim_json) VALUES (%s, %s, %s)",
                        (claim.session_id, claim.plan_id, Jsonb(claim.model_dump(mode="json"))),
                    )
                if claim.retention_run_epoch is not None and floor is None:
                    await cur.execute(
                        "INSERT INTO cayu_task_session_retention_epochs "
                        "(session_id, session_instance_id, run_epoch) VALUES (%s, %s, %s)",
                        (claim.session_id, claim.retention_instance_id, claim.retention_run_epoch),
                    )
            await conn.commit()
        return claim

    async def delete_session_tasks(
        self,
        session_id: str,
        *,
        task_ids: tuple[str, ...],
        policy: Any,
    ) -> None:
        """Delete a bounded, quiescent session task graph transactionally."""
        from cayu.storage._postgres_task_graphs import lock_task_graphs, require_deletion_ready
        from cayu.storage._task_deletion import delete_task_rows_postgres

        session_id = require_clean_nonblank(session_id, "session_id")
        await self._ensure_ready()
        async with self._connection() as conn:
            async with conn.cursor() as cur:
                await lock_task_graphs(cur, task_ids)
                await require_deletion_ready(cur, task_ids)
                await cur.execute(
                    "SELECT plan_id, claim_json FROM cayu_task_session_closure_claims "
                    "WHERE session_id = %s",
                    (session_id,),
                )
                claim_row = await cur.fetchone()
                claim = None
                if claim_row is not None:
                    claim = TaskSessionClosureClaim.model_validate(claim_row[1])
                    if (
                        claim.session_id != session_id
                        or claim.plan_id != claim_row[0]
                        or set(task_ids) != set(claim.task_ids)
                    ):
                        raise ValueError("Task deletion conflicts with the retained closure set.")
                if not task_ids:
                    return
                await cur.execute(
                    "SELECT id, status, worker_id, lease_expires_at, session_id "
                    "FROM cayu_tasks WHERE id = ANY(%s) "
                    "FOR UPDATE",
                    (list(task_ids),),
                )
                rows = await cur.fetchall()
                if (claim is None and {row[0] for row in rows} != set(task_ids)) or any(
                    row[4] != session_id for row in rows
                ):
                    raise ValueError("Task closure authority changed during deletion.")
                if any(
                    row[1]
                    not in {
                        TaskStatus.COMPLETED.value,
                        TaskStatus.FAILED.value,
                        TaskStatus.CANCELLED.value,
                        TaskStatus.DEPENDENCY_SKIPPED.value,
                    }
                    or row[2] is not None
                    or row[3] is not None
                    for row in rows
                ):
                    raise ValueError("Task closure requires quiescent terminal tasks.")
                await delete_task_rows_postgres(cur, [row[0] for row in rows])
            await conn.commit()

    async def delete_task(
        self, task_id: str, *, allow_repeat: bool = False, check_only: bool = False
    ) -> tuple[str, ...]:
        from cayu.storage._task_deletion import delete_task_postgres

        await require_deletion_access()
        task_id = require_clean_nonblank(task_id, "task_id")
        await self._ensure_ready()

        async def operation(_conn: Any, cur: Any) -> tuple[str, ...]:
            return await delete_task_postgres(
                self, cur, task_id, allow_repeat=allow_repeat, check_only=check_only
            )

        return await self._run_task_series_mutation(operation)

    async def query_task_topology(
        self,
        query: TaskTopologyQuery,
    ) -> TaskTopologyStoreResult:
        if type(query) is not TaskTopologyQuery:
            raise TypeError("Task topology queries must be TaskTopologyQuery instances.")
        query = TaskTopologyQuery.model_validate(query.model_dump(mode="python"))
        session_branch_limits, child_branch_limits = _allocate_task_topology_branch_limits(query)
        await self._ensure_ready()
        async with self._connection() as conn:
            try:
                async with conn.cursor() as cur:
                    await cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                    await cur.execute("SELECT transaction_timestamp()")
                    observed_row = await cur.fetchone()
                    if observed_row is None:
                        raise RuntimeError("Postgres did not return a topology snapshot timestamp.")

                    expanded_parents: list[TaskTopologyNode] = []
                    if query.expanded_parent_ids:
                        await cur.execute(
                            cast(
                                "LiteralString",
                                f"""
                                SELECT {pg_support.TASK_TOPOLOGY_COLUMNS}
                                FROM cayu_tasks
                                WHERE id = ANY(%s)
                                """,
                            ),
                            (list(query.expanded_parent_ids),),
                        )
                        parents_by_id = {
                            row[0]: pg_support.task_topology_node_from_row(row)
                            for row in await cur.fetchall()
                        }
                        for parent_id in query.expanded_parent_ids:
                            parent = parents_by_id.get(parent_id)
                            if parent is None:
                                raise KeyError(f"Task not found: {parent_id}")
                            expanded_parents.append(parent)

                    async def read_branch_candidates(
                        *,
                        branch_ids: tuple[str, ...],
                        cursors: dict[str, str],
                        scope_kind: Literal["session", "parent_task"],
                        scope_column: Literal["session_id", "parent_task_id"],
                        branch_limits: tuple[int, ...],
                    ) -> list[list[TaskTopologyNode]]:
                        candidates: list[list[TaskTopologyNode]] = [[] for _ in branch_ids]
                        if not branch_ids:
                            return candidates
                        cursor_created_ats: list[datetime | None] = []
                        cursor_ids: list[str | None] = []
                        for branch_id in branch_ids:
                            cursor = cursors.get(branch_id)
                            if cursor is None:
                                cursor_created_ats.append(None)
                                cursor_ids.append(None)
                                continue
                            cursor_created_at, cursor_id = decode_task_topology_cursor(
                                cursor,
                                scope_kind=scope_kind,
                                scope_id=branch_id,
                            )
                            cursor_created_ats.append(cursor_created_at)
                            cursor_ids.append(cursor_id)
                        branch_sql: LiteralString = f"""
                                WITH requested_branches AS (
                                    SELECT branch_id, cursor_created_at, cursor_id,
                                           candidate_limit, branch_order
                                    FROM unnest(
                                        %s::text[],
                                        %s::timestamptz[],
                                        %s::text[],
                                        %s::integer[]
                                    ) WITH ORDINALITY AS requested(
                                        branch_id,
                                        cursor_created_at,
                                        cursor_id,
                                        candidate_limit,
                                        branch_order
                                    )
                                )
                                SELECT requested.branch_order, candidate.*
                                FROM requested_branches AS requested
                                CROSS JOIN LATERAL (
                                    SELECT {pg_support.TASK_TOPOLOGY_COLUMNS}
                                    FROM cayu_tasks
                                    WHERE cayu_tasks.{scope_column} = requested.branch_id
                                      AND (
                                          requested.cursor_created_at IS NULL
                                          OR cayu_tasks.created_at >
                                             requested.cursor_created_at
                                          OR (
                                              cayu_tasks.created_at =
                                                  requested.cursor_created_at
                                              AND cayu_tasks.id COLLATE "C" >
                                                  requested.cursor_id COLLATE "C"
                                          )
                                      )
                                    ORDER BY cayu_tasks.created_at ASC,
                                             cayu_tasks.id COLLATE "C" ASC
                                    LIMIT requested.candidate_limit
                                ) AS candidate
                                ORDER BY requested.branch_order ASC,
                                         candidate.topology_created_at ASC,
                                         candidate.topology_id COLLATE "C" ASC
                                """
                        await cur.execute(
                            branch_sql,
                            (
                                list(branch_ids),
                                cursor_created_ats,
                                cursor_ids,
                                [limit + 1 for limit in branch_limits],
                            ),
                        )
                        for row in await cur.fetchall():
                            branch_index = int(row[0]) - 1
                            candidates[branch_index].append(
                                pg_support.task_topology_node_from_row(row[1:])
                            )
                        return candidates

                    session_candidates = await read_branch_candidates(
                        branch_ids=query.linked_session_ids,
                        cursors=query.session_cursors,
                        scope_kind="session",
                        scope_column="session_id",
                        branch_limits=session_branch_limits,
                    )
                    child_candidates = await read_branch_candidates(
                        branch_ids=query.expanded_parent_ids,
                        cursors=query.child_cursors,
                        scope_kind="parent_task",
                        scope_column="parent_task_id",
                        branch_limits=child_branch_limits,
                    )

                    async def load_parent_links(
                        task_ids: tuple[str, ...],
                    ) -> dict[str, str | None]:
                        await cur.execute(
                            cast(
                                "LiteralString",
                                f"""
                                SELECT
                                    id,
                                    CASE
                                        WHEN parent_task_id IS NULL
                                          OR octet_length(parent_task_id)
                                             <= {TASK_TOPOLOGY_MAX_IDENTIFIER_BYTES}
                                        THEN parent_task_id
                                    END AS topology_parent_task_id,
                                    parent_task_id IS NOT NULL
                                      AND octet_length(parent_task_id)
                                          > {TASK_TOPOLOGY_MAX_IDENTIFIER_BYTES}
                                        AS topology_parent_task_id_oversized
                                FROM cayu_tasks
                                WHERE id = ANY(%s)
                                """,
                            ),
                            (list(task_ids),),
                        )
                        links: dict[str, str | None] = {}
                        for task_id, parent_task_id, parent_id_oversized in await cur.fetchall():
                            if parent_id_oversized:
                                raise TaskTopologyInconsistent(
                                    "A task topology ancestor contains an oversized "
                                    "parent identifier."
                                )
                            links[task_id] = _bounded_optional_task_topology_parent_id(
                                parent_task_id
                            )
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
                        observed_at=observed_row[0],
                        linked_session_ids=query.linked_session_ids,
                        session_branch_candidates=session_candidates,
                        session_branch_limits=session_branch_limits,
                        expanded_parents=expanded_parents,
                        child_branch_candidates=child_candidates,
                        child_branch_limits=child_branch_limits,
                        session_task_limit=query.session_task_limit,
                        child_limit=query.child_limit,
                    )
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise
        return result

    async def query_task_index(
        self,
        query: TaskIndexQuery,
        *,
        matches: TaskIndexPredicate | None = None,
        search: TaskSearchMatch | None = None,
    ) -> TaskIndexResult:
        from cayu.storage._postgres_task_index import query_index

        return await query_index(self, query, matches=matches, search=search)

    async def load_tasks(self, task_ids: Sequence[str]) -> list[Task]:
        from cayu.resource_access import current_data_bounds
        from cayu.storage._postgres_task_index import load_tasks

        identities = require_task_identities(task_ids)
        return await load_tasks(self, identities, await current_data_bounds("tasks"))

    async def check_task_counts(self) -> TaskCountsCheck:
        from cayu.storage._postgres_task_index import task_counts

        await require_unbounded_task_counts()
        return compare_task_counts(*await task_counts(self))

    async def aggregate_operational_snapshot(
        self,
        filters: TaskAggregateFilter | None = None,
    ) -> TaskOperationalSnapshot:
        filters = copy_task_aggregate_filter(filters)
        query = task_query_from_aggregate_filter(filters)
        clauses: list[str] = []
        params: list[object] = []
        for column, value in (
            ("type", query.type),
            ("session_id", query.session_id),
            ("parent_task_id", query.parent_task_id),
            ("assigned_agent_name", query.assigned_agent_name),
        ):
            if value is not None:
                clauses.append(f"{column} = %s")
                params.append(value)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        await self._ensure_ready()
        async with self._connection() as conn:
            try:
                async with conn.cursor() as cur:
                    await cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                    await cur.execute("SELECT transaction_timestamp()")
                    as_of_row = await cur.fetchone()
                    if as_of_row is None:
                        raise RuntimeError("Postgres did not return a snapshot timestamp.")
                    as_of = self._clock() if self._clock_is_injected else as_of_row[0]
                    await cur.execute(
                        cast(
                            "LiteralString",
                            f"""
                            WITH
                            matching_tasks AS (
                                SELECT id, status, session_id, available_at, retry_series
                                FROM cayu_tasks
                                {where_sql}
                            ),
                            status_counts AS (
                                SELECT status, COUNT(*) AS status_count
                                FROM matching_tasks
                                GROUP BY status
                            ),
                            pending_counts AS (
                                SELECT
                                    COUNT(*) FILTER (
                                        WHERE status = 'pending'
                                          AND session_id IS NULL
                                          AND (available_at IS NULL OR available_at <= %s)
                                          AND NOT EXISTS (
                                              SELECT 1
                                              FROM cayu_local_execution_attempts AS attempt
                                              WHERE NOT attempt.retry_admissible
                                                AND (
                                                    attempt.task_id = matching_tasks.id
                                                    OR (
                                                        matching_tasks.retry_series IS NOT NULL
                                                        AND attempt.retry_series_id =
                                                            matching_tasks.retry_series->>'series_id'
                                                    )
                                                )
                                          )
                                    ) AS claimable_pending_count,
                                    COUNT(*) FILTER (
                                        WHERE status = 'pending'
                                          AND available_at > %s
                                    ) AS scheduled_pending_count
                                FROM matching_tasks
                            )
                            SELECT
                                status_counts.status,
                                status_counts.status_count,
                                pending_counts.claimable_pending_count,
                                pending_counts.scheduled_pending_count
                            FROM pending_counts
                            LEFT JOIN status_counts ON TRUE
                            """,
                        ),
                        [*params, as_of, as_of],
                    )
                    rows = await cur.fetchall()
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise

        counts = {status: 0 for status in TaskStatus}
        for row in rows:
            if row[0] is not None:
                counts[TaskStatus(row[0])] = row[1]
        return TaskOperationalSnapshot(
            as_of=as_of,
            total_count=sum(counts.values()),
            counts_by_status=TaskStatusCounts.model_validate(counts),
            claimable_pending_count=rows[0][2],
            scheduled_pending_count=rows[0][3],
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
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> Task:
            del conn
            await self._lock_verified_work_task(cur, task_id)
            task = await self._load_task_locked(cur, task_id)
            _ensure_retry_series_queue_attempt(task.retry_series)
            _ensure_can_transition(task, TaskStatus.RUNNING)
            effective_session_id = _task_session_id_for_start(
                task_id=task_id,
                stored_session_id=task.session_id,
                requested_session_id=session_id,
            )
            if task.work_contract is not None:
                await self._require_task_contract(cur, task, task.work_contract)
                if effective_session_id is None:
                    raise WorkCompletionConflict(
                        "Contracted tasks require a session binding before starting."
                    )
                await self._ensure_session_authority(
                    cur,
                    effective_session_id,
                    "contracted",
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
            now = await self._database_now(cur)
            updated = task.model_copy(
                update={
                    "status": TaskStatus.RUNNING,
                    "session_id": effective_session_id,
                    "session_instance_id": session_instance_id,
                    "started_at": task.started_at or now,
                    "updated_at": now,
                }
            )
            await self._update_task_snapshot(cur, updated)
            await self._record_task_transition(cur, task, updated)
            return updated.model_copy(deep=True)

        return await self._run_owned_mutation(operation)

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
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> Task:
            del conn
            await self._lock_verified_work_task(cur, task_id)
            task = await self._load_task_locked(cur, task_id)
            _ensure_retry_series_queue_attempt(task.retry_series)
            if task.work_contract is not None:
                await self._require_task_contract(cur, task, task.work_contract)
                await self._ensure_session_authority(cur, session_id, "contracted")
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
            # Contract and session-authority lookups may wait behind another
            # transaction.  Sample ownership time only after those locks so an
            # expired queue worker cannot attach using a stale pre-wait value.
            now = await self._database_now(cur)
            if not _can_attach_claimed_task_state(
                status=task.status,
                session_id=task.session_id,
                worker_id=task.worker_id,
                lease_expires_at=task.lease_expires_at,
                expected_worker_id=worker_id,
                now=now,
            ):
                await self._raise_task_claim_attach_error(
                    cur,
                    task_id,
                    worker_id,
                    now=now,
                )
            if expected_lease is None and claim_generation is None:
                raise TaskClaimLost("Task attachment requires its exact worker lease.")
            fenced_claim_lease(
                task,
                worker_id,
                lease_expires_at=expected_lease,
                claim_generation=claim_generation,
                now=now,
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
            await self._update_task_snapshot(cur, updated)
            await self._record_task_transition(cur, task, updated)
            return updated.model_copy(deep=True)

        return await self._run_owned_mutation(operation)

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
        async with managed_task_lease_mutation(
            task_id=task_id,
            worker_id=worker_id,
            handoff_id=handoff_id,
            presented_lease_expires_at=lease_expires_at,
            presented_claim_generation=claim_generation,
        ) as managed:
            return await self._finish_task(
                task_id,
                TaskStatus.COMPLETED,
                result=result,
                error=None,
                worker_id=worker_id,
                expected_lease_expires_at=managed.lease_expires_at,
                handoff_id=handoff_id,
                claim_generation=managed.claim_generation,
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
        async with managed_task_lease_mutation(
            task_id=task_id,
            worker_id=worker_id,
            handoff_id=handoff_id,
            presented_lease_expires_at=lease_expires_at,
            presented_claim_generation=claim_generation,
        ) as managed:
            return await self._finish_task(
                task_id,
                TaskStatus.FAILED,
                result=None,
                error=error,
                worker_id=worker_id,
                expected_lease_expires_at=managed.lease_expires_at,
                handoff_id=handoff_id,
                claim_generation=managed.claim_generation,
            )

    async def terminalize_task(self, request: TaskTerminalizationRequest) -> Task:
        return await self._terminalize_task(request, deferred=False)

    async def _terminalize_task(
        self, request: TaskTerminalizationRequest, *, deferred: bool
    ) -> Task:
        request, request_sha256 = prepare_task_terminalization(request)
        await self._ensure_ready()
        async with self._connection() as conn:
            try:
                async with conn.cursor() as cur:
                    task = await self._load_task_locked(cur, request.task_id)

                    await cur.execute(
                        "SELECT request_sha256, worker_id, terminal_kind, "
                        "task_json, committed_at "
                        "FROM cayu_task_terminalization_receipts "
                        "WHERE task_id = %s AND idempotency_key = %s",
                        (request.task_id, request.idempotency_key),
                    )
                    receipt_row = await cur.fetchone()
                    if receipt_row is not None:
                        receipt = _postgres_task_terminalization_receipt(
                            task_id=request.task_id,
                            idempotency_key=request.idempotency_key,
                            row=receipt_row,
                        )
                        replayed = _replay_task_terminalization_receipt(
                            request=request,
                            request_sha256=request_sha256,
                            receipt=receipt,
                            current_task=task,
                        )
                        await conn.commit()
                        return replayed

                    await cur.execute(
                        "SELECT 1 FROM cayu_work_attempt_admissions WHERE task_id = %s LIMIT 1",
                        (request.task_id,),
                    )
                    if await cur.fetchone() is not None:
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
                    if deferred:
                        blocked = await self._locked_local_execution_blocked(cur, task)
                    now = await self._database_now(cur)
                    if deferred:
                        recovery = deferred_recovery(task, request, blocked=blocked, now=now)
                        if recovery is not None:
                            if recovery is not task:
                                await self._update_task_snapshot(cur, recovery)
                                await self._record_task_transition(cur, task, recovery)
                            await conn.commit()
                            return recovery
                    _ensure_task_terminalization_lease_authority(task, request, now=now)
                    fenced_handoff_id = (
                        request.handoff_id
                        if request.claim_generation is None
                        else task.interrupted_handoff_id
                    )
                    _ensure_task_handoff_authority(task, fenced_handoff_id)
                    _validate_ordinary_task_terminalization_against_cancellation(task, request)
                    status = TaskStatus(request.kind.value)
                    verified_work_support.require_contracted_completion_authority(
                        task,
                        status,
                    )
                    await cur.execute(
                        f"""
                        UPDATE cayu_tasks
                        SET status = %s,
                            status_reason = NULL,
                            status_payload = NULL,
                            result = %s,
                            error = %s,
                            worker_id = NULL,
                            lease_expires_at = NULL,
                            interrupted_handoff_id = NULL,
                            started_at = COALESCE(started_at, %s),
                            completed_at = %s,
                            updated_at = %s
                        WHERE id = %s
                          AND status IN (%s, %s)
                          AND worker_id = %s
                          AND interrupted_handoff_id IS NOT DISTINCT FROM %s
                          AND lease_expires_at IS NOT NULL
                          AND lease_expires_at > %s
                        RETURNING {pg_support.TASK_COLUMNS}
                        """,
                        (
                            str(status),
                            None if request.result is None else pg_support._dumps(request.result),
                            None if request.error is None else pg_support._dumps(request.error),
                            None if status is TaskStatus.CANCELLED else now,
                            now,
                            now,
                            request.task_id,
                            str(TaskStatus.CLAIMED),
                            str(TaskStatus.RUNNING),
                            request.worker_id,
                            fenced_handoff_id,
                            now,
                        ),
                    )
                    terminal_row = await cur.fetchone()
                    if terminal_row is None:
                        await self._raise_task_active_lease_error(
                            cur,
                            request.task_id,
                            request.worker_id,
                            now=now,
                        )
                    assert terminal_row is not None
                    terminal_task = pg_support.task_from_row(terminal_row)
                    await self._record_task_transition(cur, task, terminal_task)
                    await cur.execute(
                        "INSERT INTO cayu_task_terminalization_receipts "
                        "(task_id, idempotency_key, request_sha256, worker_id, "
                        "terminal_kind, task_json, committed_at) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                        (
                            request.task_id,
                            request.idempotency_key,
                            request_sha256,
                            request.worker_id,
                            request.kind.value,
                            pg_support._dumps(terminal_task.model_dump(mode="json")),
                            now,
                        ),
                    )
                await conn.commit()
                return terminal_task.model_copy(deep=True)
            except BaseException:
                await conn.rollback()
                raise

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
        await self._ensure_ready()
        async with self._connection() as conn:
            try:
                async with conn.cursor() as cur:
                    task = await self._load_task_locked(cur, request.task_id)
                    await cur.execute(
                        "SELECT request_sha256, worker_id, terminal_kind, "
                        "task_json, committed_at "
                        "FROM cayu_task_terminalization_receipts "
                        "WHERE task_id = %s AND idempotency_key = %s",
                        (request.task_id, request.idempotency_key),
                    )
                    receipt_row = await cur.fetchone()
                    if receipt_row is not None:
                        receipt = _postgres_task_terminalization_receipt(
                            task_id=request.task_id,
                            idempotency_key=request.idempotency_key,
                            row=receipt_row,
                        )
                        replayed = _replay_task_terminalization_receipt(
                            request=request,
                            request_sha256=request_sha256,
                            receipt=receipt,
                            current_task=task,
                        )
                        _ensure_recovered_attached_task_session(
                            replayed,
                            session_id=session_id,
                            session_instance_id=session_instance_id,
                        )
                        await conn.commit()
                        return replayed

                    await cur.execute(
                        "SELECT 1 FROM cayu_work_attempt_admissions WHERE task_id = %s LIMIT 1",
                        (request.task_id,),
                    )
                    if await cur.fetchone() is not None:
                        raise WorkAttemptExecutionClaimLost(
                            "Admitted work attempts cannot use attached-task recovery "
                            "terminalization."
                        )
                    now = await self._database_now(cur)
                    _ensure_recovered_attached_task_authority(
                        task,
                        request,
                        session_id=session_id,
                        session_instance_id=session_instance_id,
                        now=now,
                    )
                    verified_work_support.require_contracted_completion_authority(
                        task,
                        terminal_status,
                    )
                    await cur.execute(
                        f"""
                        UPDATE cayu_tasks
                        SET status = %s,
                            status_reason = NULL,
                            status_payload = NULL,
                            result = %s,
                            error = %s,
                            worker_id = NULL,
                            lease_expires_at = NULL,
                            interrupted_handoff_id = NULL,
                            started_at = COALESCE(started_at, %s),
                            completed_at = %s,
                            updated_at = %s
                        WHERE id = %s
                          AND status = %s
                          AND session_id = %s
                          AND session_instance_id = %s
                          AND worker_id = %s
                          AND lease_expires_at = %s
                          AND lease_expires_at <= %s
                          AND interrupted_handoff_id IS NOT DISTINCT FROM %s
                        RETURNING {pg_support.TASK_COLUMNS}
                        """,
                        (
                            str(terminal_status),
                            None if request.result is None else pg_support._dumps(request.result),
                            None if request.error is None else pg_support._dumps(request.error),
                            None if terminal_status is TaskStatus.CANCELLED else now,
                            now,
                            now,
                            request.task_id,
                            str(TaskStatus.RUNNING),
                            session_id,
                            session_instance_id,
                            request.worker_id,
                            # The locked row the authority check accepted: a
                            # generation-fenced request presents no lease.
                            task.lease_expires_at,
                            now,
                            task.interrupted_handoff_id,
                        ),
                    )
                    terminal_row = await cur.fetchone()
                    if terminal_row is None:
                        raise TaskClaimLost(
                            "Attached-task recovery lost its exact durable authority."
                        )
                    terminal_task = pg_support.task_from_row(terminal_row)
                    await self._record_task_transition(
                        cur,
                        task,
                        terminal_task,
                        settled_execution=recovered_completion_execution(task, terminal_status),
                    )
                    await cur.execute(
                        "INSERT INTO cayu_task_terminalization_receipts "
                        "(task_id, idempotency_key, request_sha256, worker_id, "
                        "terminal_kind, task_json, committed_at) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                        (
                            request.task_id,
                            request.idempotency_key,
                            request_sha256,
                            request.worker_id,
                            request.kind.value,
                            pg_support._dumps(terminal_task.model_dump(mode="json")),
                            now,
                        ),
                    )
                await conn.commit()
                return terminal_task.model_copy(deep=True)
            except BaseException:
                await conn.rollback()
                raise

    async def load_task_terminalization_receipt(
        self,
        task_id: str,
        idempotency_key: str,
    ) -> TaskTerminalizationReceipt | None:
        task_id, idempotency_key = prepare_task_terminalization_receipt_lookup(
            task_id,
            idempotency_key,
        )
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT request_sha256, worker_id, terminal_kind, task_json, committed_at "
                "FROM cayu_task_terminalization_receipts "
                "WHERE task_id = %s AND idempotency_key = %s",
                (task_id, idempotency_key),
            )
            row = await cur.fetchone()
        if row is None:
            return None
        return _postgres_task_terminalization_receipt(
            task_id=task_id,
            idempotency_key=idempotency_key,
            row=row,
        )

    async def release_interrupted_task_worker(
        self,
        request: TaskInterruptedHandoffRequest,
    ) -> TaskInterruptedHandoffReceipt:
        return await self._settle_interrupted_task_handoff(
            request,
            recover_expired=False,
        )

    async def recover_interrupted_task_worker(
        self,
        request: TaskInterruptedHandoffRequest,
    ) -> TaskInterruptedHandoffReceipt:
        return await self._settle_interrupted_task_handoff(
            request,
            recover_expired=True,
        )

    async def _settle_interrupted_task_handoff(
        self,
        request: TaskInterruptedHandoffRequest,
        *,
        recover_expired: bool,
    ) -> TaskInterruptedHandoffReceipt:
        request, request_sha256 = prepare_interrupted_task_handoff(request)
        await self._ensure_ready()
        async with self._connection() as conn:
            try:
                async with conn.cursor() as cur:
                    await cur.execute(
                        "SELECT request_sha256, request_json, task_json, committed_at "
                        "FROM cayu_task_interrupted_handoff_receipts "
                        "WHERE task_id = %s AND handoff_id = %s",
                        (request.task_id, request.handoff_id),
                    )
                    receipt_row = await cur.fetchone()
                    if receipt_row is not None:
                        receipt = _postgres_interrupted_task_handoff_receipt(
                            task_id=request.task_id,
                            handoff_id=request.handoff_id,
                            row=receipt_row,
                        )
                        replayed = _replay_interrupted_task_handoff_receipt(
                            request=request,
                            request_sha256=request_sha256,
                            receipt=receipt,
                        )
                        await conn.commit()
                        return replayed

                    task = await self._load_task_locked(cur, request.task_id)
                    # A concurrent exact publisher can commit while this caller
                    # waits for the task row. Re-read after acquiring that lock
                    # so acknowledgement-loss replay converges instead of
                    # misclassifying the released task as conflicting authority.
                    await cur.execute(
                        "SELECT request_sha256, request_json, task_json, committed_at "
                        "FROM cayu_task_interrupted_handoff_receipts "
                        "WHERE task_id = %s AND handoff_id = %s",
                        (request.task_id, request.handoff_id),
                    )
                    receipt_row = await cur.fetchone()
                    if receipt_row is not None:
                        receipt = _postgres_interrupted_task_handoff_receipt(
                            task_id=request.task_id,
                            handoff_id=request.handoff_id,
                            row=receipt_row,
                        )
                        replayed = _replay_interrupted_task_handoff_receipt(
                            request=request,
                            request_sha256=request_sha256,
                            receipt=receipt,
                        )
                        await conn.commit()
                        return replayed
                    await cur.execute(
                        "SELECT 1 FROM cayu_work_attempt_admissions WHERE task_id = %s LIMIT 1",
                        (request.task_id,),
                    )
                    if await cur.fetchone() is not None:
                        raise TaskInterruptedHandoffConflict(
                            "Admitted work attempts do not use interrupted-task handoff release."
                        )
                    now = await self._database_now(cur)
                    fenced_lease = _require_interrupted_task_handoff_authority(
                        task,
                        request,
                        now=now,
                        recover_expired=recover_expired,
                    )
                    lease_comparison = "<=" if recover_expired else ">"
                    await cur.execute(
                        f"""
                        UPDATE cayu_tasks
                        SET worker_id = NULL,
                            lease_expires_at = NULL,
                            claim_generation = claim_generation + 1,
                            interrupted_handoff_id = %s,
                            updated_at = %s
                        WHERE id = %s
                          AND status = %s
                          AND session_id = %s
                          AND session_instance_id = %s
                          AND worker_id = %s
                          AND lease_expires_at = %s
                          AND lease_expires_at {lease_comparison} %s
                        RETURNING {pg_support.TASK_COLUMNS}
                        """,
                        (
                            request.handoff_id,
                            now,
                            request.task_id,
                            str(TaskStatus.RUNNING),
                            request.session_id,
                            request.session_instance_id,
                            request.worker_id,
                            fenced_lease,
                            now,
                        ),
                    )
                    released_row = await cur.fetchone()
                    if released_row is None:
                        raise TaskInterruptedHandoffConflict(
                            "Interrupted-task handoff lost its exact durable authority."
                        )
                    released = pg_support.task_from_row(released_row)
                    receipt = TaskInterruptedHandoffReceipt(
                        request=request,
                        request_sha256=request_sha256,
                        task=released,
                        committed_at=now,
                    )
                    await cur.execute(
                        "INSERT INTO cayu_task_interrupted_handoff_receipts "
                        "(task_id, handoff_id, request_sha256, request_json, "
                        "task_json, committed_at) VALUES (%s, %s, %s, %s, %s, %s)",
                        (
                            request.task_id,
                            request.handoff_id,
                            request_sha256,
                            pg_support._dumps(request.model_dump(mode="json")),
                            pg_support._dumps(released.model_dump(mode="json")),
                            now,
                        ),
                    )
                await conn.commit()
                return receipt
            except BaseException:
                await conn.rollback()
                raise

    async def load_interrupted_task_handoff_receipt(
        self,
        task_id: str,
        handoff_id: str,
    ) -> TaskInterruptedHandoffReceipt | None:
        task_id, handoff_id = prepare_interrupted_task_handoff_receipt_lookup(
            task_id,
            handoff_id,
        )
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT request_sha256, request_json, task_json, committed_at "
                "FROM cayu_task_interrupted_handoff_receipts "
                "WHERE task_id = %s AND handoff_id = %s",
                (task_id, handoff_id),
            )
            row = await cur.fetchone()
        return (
            None
            if row is None
            else _postgres_interrupted_task_handoff_receipt(
                task_id=task_id,
                handoff_id=handoff_id,
                row=row,
            )
        )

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
        query_clauses, query_params = self._task_filter_clauses(query)
        query_sql = "".join(f"AND {clause} " for clause in query_clauses)
        after_clause = ""
        after_params: tuple[datetime, str] | tuple[()] = ()
        if after is not None:
            after_clause = "AND (lease_expires_at, id) > (%s, %s)"
            after_params = after
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            now = await self._database_now(cur)
            await cur.execute(
                f"""
                SELECT {pg_support.TASK_COLUMNS}
                FROM cayu_tasks
                WHERE status = %s
                  AND session_id IS NOT NULL
                  AND session_instance_id IS NOT NULL
                  AND worker_id IS NOT NULL
                  AND lease_expires_at IS NOT NULL
                  AND lease_expires_at <= %s
                  AND (status_reason IS NULL OR status_reason = %s)
                  AND NOT EXISTS (
                      SELECT 1 FROM cayu_work_attempt_admissions
                      WHERE cayu_work_attempt_admissions.task_id = cayu_tasks.id
                  )
                  {after_clause}
                  {query_sql}
                ORDER BY lease_expires_at ASC, id ASC
                LIMIT %s
                """,
                (
                    str(TaskStatus.RUNNING),
                    now,
                    _TASK_CANCELLATION_REQUESTED_REASON,
                    *after_params,
                    *query_params,
                    limit,
                ),
            )
            rows = await cur.fetchall()
        return [pg_support.task_from_row(row) for row in rows]

    async def load_expired_interrupted_task_handoff_candidate(
        self,
        task_id: str,
    ) -> Task | None:
        task_id = require_clean_nonblank(task_id, "task_id")
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                cast(
                    "LiteralString",
                    f"""
                        SELECT {_TASK_RETURNING_COLUMNS}
                        FROM cayu_tasks AS task
                        WHERE task.id = %s
                          AND task.status = %s
                          AND task.session_id IS NOT NULL
                          AND task.session_instance_id IS NOT NULL
                          AND task.worker_id IS NOT NULL
                          AND task.lease_expires_at IS NOT NULL
                          AND task.lease_expires_at <= transaction_timestamp()
                          AND task.status_reason IS NULL
                          AND NOT EXISTS (
                              SELECT 1 FROM cayu_work_attempt_admissions
                              WHERE cayu_work_attempt_admissions.task_id = task.id
                          )
                    """,
                ),
                (task_id, str(TaskStatus.RUNNING)),
            )
            row = await cur.fetchone()
        return None if row is None else pg_support.task_from_row(row)

    async def list_parked_interrupted_task_handoffs(
        self,
        *,
        after: str | None = None,
        limit: int = 100,
    ) -> list[TaskInterruptedHandoffReceipt]:
        after, limit = prepare_parked_handoff_page(after=after, limit=limit)
        await self._ensure_ready()
        receipts: list[TaskInterruptedHandoffReceipt] = []
        async with self._connection() as conn, conn.cursor() as cur:
            while True:
                missing = limit - len(receipts)
                await cur.execute(
                    "SELECT receipt.request_sha256, receipt.request_json, receipt.task_json, "
                    "receipt.committed_at, receipt.task_id, receipt.handoff_id "
                    "FROM cayu_task_interrupted_handoff_receipts AS receipt "
                    "JOIN cayu_tasks AS task ON task.id = receipt.task_id "
                    "AND task.interrupted_handoff_id = receipt.handoff_id "
                    "WHERE receipt.request_json ? 'parked' "
                    "AND task.status = %s AND task.worker_id IS NULL "
                    "AND task.lease_expires_at IS NULL AND receipt.task_id > %s "
                    "ORDER BY receipt.task_id LIMIT %s",
                    (str(TaskStatus.RUNNING), after or "", missing),
                )
                rows = await cur.fetchall()
                for row in rows:
                    after = row[4]
                    try:
                        receipts.append(
                            _postgres_interrupted_task_handoff_receipt(
                                task_id=row[4], handoff_id=row[5], row=row
                            )
                        )
                    except TaskInterruptedHandoffConflict:
                        # A malformed receipt is left to the claim that rejects it.
                        continue
                # Read on past malformed rows: a short page tells the caller it was the last.
                if len(rows) < missing or len(receipts) == limit:
                    return receipts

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
        expected, expected_sha256 = prepare_continuation_expectation(expected, task_id=task_id)
        query = copy_task_query(query)
        _ensure_claim_query_supported(query)
        lease_seconds = _validate_task_positive_int(lease_seconds, "lease_seconds")
        after, scan_limit = prepare_interrupted_task_continuation_claim_page(
            after=after,
            limit=scan_limit,
        )
        # A claim lost during its commit isn't undone: a repeat with the same handoff id gets
        # it back, and otherwise the task is offered again when the lease ends.
        await self._ensure_ready()
        connection_owner = _PostgresMutationConnectionOwner(
            self._pool,
            allowed_configure=self._postgres_mutation_allowed_configure,
        )
        return await self._await_owned_store_mutation(
            self._claim_interrupted_task_continuation_unowned(
                worker_id,
                query=query,
                handoff_id=handoff_id,
                task_id=task_id,
                expected=expected,
                expected_sha256=expected_sha256,
                lease_seconds=lease_seconds,
                after=after,
                scan_limit=scan_limit,
                connection_owner=connection_owner,
            ),
            connection_owner=connection_owner,
        )

    async def _claim_interrupted_task_continuation_unowned(
        self,
        worker_id: str,
        *,
        query: TaskQuery,
        handoff_id: str,
        task_id: str | None,
        expected: TaskContinuationExpectation | None,
        expected_sha256: str | None,
        lease_seconds: int,
        after: tuple[datetime, str] | None,
        scan_limit: int,
        connection_owner: _PostgresMutationConnectionOwner,
    ) -> InterruptedTaskContinuationClaimPage:
        handoff_id_sha256 = _interrupted_task_continuation_handoff_id_sha256(handoff_id)
        async with self._owned_store_connection(connection_owner) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    (handoff_id_sha256,),
                )
                await cur.execute(
                    "SELECT task_id, worker_id, expected_sha256 "
                    "FROM cayu_task_interrupted_continuation_claims "
                    "WHERE handoff_id_sha256 = %s",
                    (handoff_id_sha256,),
                )
                prior_claim_row = await cur.fetchone()
                if prior_claim_row is not None:
                    await cur.execute(
                        cast(
                            "LiteralString",
                            f"SELECT {_TASK_RETURNING_COLUMNS} FROM cayu_tasks AS task "
                            "WHERE task.id = %s FOR UPDATE OF task",
                        ),
                        (prior_claim_row[0],),
                    )
                    existing_row = await cur.fetchone()
                    existing = (
                        None if existing_row is None else pg_support.task_from_row(existing_row)
                    )
                    now = await self._database_now(cur)
                    if (
                        prior_claim_row[1] != worker_id
                        or prior_claim_row[2] != expected_sha256
                        or existing is None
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
                    await conn.commit()
                    return InterruptedTaskContinuationClaimPage(
                        task=existing,
                        next_after=(existing.created_at, existing.id),
                        scanned_candidates=0,
                        rejected_candidates=0,
                        replayed=True,
                        exhausted=False,
                    )
                await cur.execute(
                    cast(
                        "LiteralString",
                        "SELECT 1 FROM cayu_tasks AS task "
                        "WHERE task.interrupted_handoff_id = %s LIMIT 1 FOR UPDATE OF task",
                    ),
                    (handoff_id,),
                )
                existing_row = await cur.fetchone()
                if existing_row is not None:
                    raise TaskClaimLost(
                        "Interrupted-task continuation claim generation is already in use."
                    )
                if query.status is not None and query.status is not TaskStatus.RUNNING:
                    await conn.commit()
                    return InterruptedTaskContinuationClaimPage(
                        scanned_candidates=0,
                        rejected_candidates=0,
                        exhausted=True,
                    )
                cursor = after
                after_sql = ""
                after_params: list[object] = []
                if cursor is not None:
                    after_sql = "AND (created_at, id) > (%s, %s)"
                    after_params = [cursor[0], cursor[1]]
                task_id_sql = "" if task_id is None else "AND task.id = %s"
                task_id_params: list[object] = [] if task_id is None else [task_id]
                # A parked handoff is continued only by its own bound trigger.
                parked_sql = "" if expected is not None else _POSTGRES_UNPARKED_HANDOFF_SQL
                candidate_sql = f"""
                        FROM cayu_tasks AS task
                        WHERE status = %s
                          AND session_id IS NOT NULL
                          AND session_instance_id IS NOT NULL
                          AND status_reason IS NULL
                          AND worker_id IS NULL
                          AND lease_expires_at IS NULL
                          AND interrupted_handoff_id IS NOT NULL
                          {parked_sql}
                          {task_id_sql}
                          {after_sql}
                        """
                candidate_params = [str(TaskStatus.RUNNING), *task_id_params, *after_params]
                from cayu.storage._postgres_task_graphs import (
                    TaskCandidateQuery,
                    select_graph_scopes,
                )

                # A continuation claim records a group transition, so it owns the
                # candidates' graphs before any task row.
                (candidate_ids,) = await select_graph_scopes(
                    cur,
                    (
                        TaskCandidateQuery(
                            f"SELECT task.id {candidate_sql} "
                            "ORDER BY created_at ASC, id ASC LIMIT %s",
                            (*candidate_params, scan_limit),
                        ),
                    ),
                )
                await cur.execute(
                    f"SELECT {_TASK_RETURNING_COLUMNS} {candidate_sql} "
                    "AND task.id = ANY(%s) ORDER BY created_at ASC, id ASC "
                    "FOR UPDATE OF task LIMIT %s",
                    [*candidate_params, list(candidate_ids), scan_limit],
                )
                rows = await cur.fetchall()
                # A candidate claimed concurrently between the two selections drops
                # out of ``rows``; only the unlocked selection says the scan is done.
                selection_exhausted = len(candidate_ids) < scan_limit
                rejected = 0
                group_waiting: list[str] = []
                filtered = 0
                result: InterruptedTaskContinuationClaimPage | None = None
                last_observed: Task | None = None
                for index, row in enumerate(rows):
                    observed = pg_support.task_from_row(row)
                    last_observed = observed
                    if not _task_matches_claim_filter(observed, query):
                        filtered += 1
                        continue
                    if not await self._claim_concurrency_key(cur, observed):
                        filtered += 1
                        continue
                    require_expected_continuation(observed, expected)
                    candidate_handoff_id = observed.interrupted_handoff_id
                    if candidate_handoff_id is None:
                        raise AssertionError("Continuation candidate lost its handoff generation.")
                    await cur.execute(
                        "SELECT 1 FROM cayu_work_attempt_admissions WHERE task_id = %s LIMIT 1",
                        (observed.id,),
                    )
                    if await cur.fetchone() is not None:
                        rejected += 1
                        continue
                    await cur.execute(
                        "SELECT request_sha256, request_json, task_json, committed_at "
                        "FROM cayu_task_interrupted_handoff_receipts "
                        "WHERE task_id = %s AND handoff_id = %s",
                        (observed.id, candidate_handoff_id),
                    )
                    receipt_row = await cur.fetchone()
                    try:
                        receipt = (
                            None
                            if receipt_row is None
                            else _postgres_interrupted_task_handoff_receipt(
                                task_id=observed.id,
                                handoff_id=candidate_handoff_id,
                                row=receipt_row,
                            )
                        )
                    except TaskInterruptedHandoffConflict:
                        receipt = None
                    if receipt is None or receipt.task != observed:
                        rejected += 1
                        continue
                    require_parked_continuation_trigger(
                        receipt, None if expected is None else expected.parked_wait
                    )
                    # A group refusal rejects only this candidate and its writes.
                    await cur.execute(f"SAVEPOINT {_CONTINUATION_CANDIDATE_SAVEPOINT}")
                    await cur.execute(
                        "INSERT INTO cayu_task_interrupted_continuation_claims ("
                        "handoff_id_sha256, task_id, worker_id, claimed_at, expected_sha256"
                        ") VALUES (%s, %s, %s, transaction_timestamp(), %s)",
                        (handoff_id_sha256, observed.id, worker_id, expected_sha256),
                    )
                    await cur.execute(
                        cast(
                            "LiteralString",
                            f"""
                            UPDATE cayu_tasks AS task
                            SET worker_id = %s,
                                lease_expires_at = clock_timestamp()
                                    + (%s * INTERVAL '1 second'),
                                interrupted_handoff_id = %s,
                                claim_generation = task.claim_generation + 1,
                                updated_at = transaction_timestamp()
                            WHERE task.id = %s
                              AND task.status = %s
                              AND task.worker_id IS NULL
                              AND task.lease_expires_at IS NULL
                              AND task.interrupted_handoff_id = %s
                            RETURNING {_TASK_RETURNING_COLUMNS}
                            """,
                        ),
                        (
                            worker_id,
                            lease_seconds,
                            handoff_id,
                            observed.id,
                            str(TaskStatus.RUNNING),
                            observed.interrupted_handoff_id,
                        ),
                    )
                    claimed_row = await cur.fetchone()
                    if claimed_row is None:
                        raise RuntimeError(
                            "PostgreSQL continuation claim lost its locked candidate."
                        )
                    claimed = pg_support.task_from_row(claimed_row)
                    try:
                        # A continuation is a new claim; its group execution is its own.
                        await self._record_task_transition(cur, observed, claimed)
                    except TaskGroupConflict:
                        await cur.execute(
                            f"ROLLBACK TO SAVEPOINT {_CONTINUATION_CANDIDATE_SAVEPOINT}"
                        )
                        await cur.execute(f"RELEASE SAVEPOINT {_CONTINUATION_CANDIDATE_SAVEPOINT}")
                        group_waiting.append(observed.id)
                        continue
                    await cur.execute(f"RELEASE SAVEPOINT {_CONTINUATION_CANDIDATE_SAVEPOINT}")
                    result = InterruptedTaskContinuationClaimPage(
                        task=claimed,
                        next_after=(observed.created_at, observed.id),
                        scanned_candidates=index + 1,
                        rejected_candidates=rejected,
                        filtered_candidates=filtered,
                        group_waiting_task_ids=tuple(group_waiting),
                        exhausted=index == len(rows) - 1 and selection_exhausted,
                    )
                    break
                if result is None:
                    result = InterruptedTaskContinuationClaimPage(
                        next_after=(
                            (last_observed.created_at, last_observed.id)
                            if last_observed is not None
                            else None
                        ),
                        scanned_candidates=len(rows),
                        rejected_candidates=rejected,
                        filtered_candidates=filtered,
                        group_waiting_task_ids=tuple(group_waiting),
                        exhausted=not rows or selection_exhausted,
                    )
            await conn.commit()
        return result

    async def reconcile_task_cancellation(
        self,
        request: TaskCancellationReconciliationRequest,
    ) -> TaskCancellationReconciliationResult:
        return await self._reconcile_task_cancellation(request, observed=None)

    async def _reconcile_task_cancellation(
        self, request: TaskCancellationReconciliationRequest, *, observed: Task | None
    ) -> TaskCancellationReconciliationResult:
        request, request_sha256 = prepare_task_cancellation_reconciliation(request)
        from cayu.storage._postgres_task_graphs import lock_task_graphs

        await self._ensure_ready()
        async with self._connection() as conn:
            try:
                async with conn.cursor() as cur:
                    await lock_task_graphs(cur, (request.task_id,))
                    await cur.execute(
                        f"SELECT {pg_support.TASK_COLUMNS} FROM cayu_tasks "
                        "WHERE id = %s FOR UPDATE",
                        (request.task_id,),
                    )
                    task_row = await cur.fetchone()
                    task = None if task_row is None else pg_support.task_from_row(task_row)
                    await cur.execute(
                        "SELECT request_sha256, record_json "
                        "FROM cayu_task_retry_reconciliation_rejections "
                        "WHERE task_id = %s AND reconciliation_idempotency_key = %s",
                        (request.task_id, request.reconciliation_idempotency_key),
                    )
                    rejection_row = await cur.fetchone()
                    await cur.execute(
                        "SELECT request_sha256, worker_id, terminal_kind, "
                        "task_json, committed_at "
                        "FROM cayu_task_terminalization_receipts "
                        "WHERE task_id = %s AND idempotency_key = %s",
                        (request.task_id, request.cancellation_idempotency_key),
                    )
                    receipt_row = await cur.fetchone()
                    now = await self._database_now(cur)
                    if rejection_row is not None:
                        rejection = _TaskCancellationReconciliationRejectionRecord.model_validate(
                            pg_support._json_obj(rejection_row[1])
                        )
                        if rejection.request_sha256 != rejection_row[0]:
                            raise RuntimeError(
                                "Postgres cancellation reconciliation rejection contains "
                                "invalid durable material."
                            )
                        raise _replay_task_cancellation_reconciliation_rejection(
                            request,
                            request_sha256=request_sha256,
                            record=rejection,
                        )
                    if receipt_row is not None:
                        receipt = _postgres_task_terminalization_receipt(
                            task_id=request.task_id,
                            idempotency_key=request.cancellation_idempotency_key,
                            row=receipt_row,
                        )
                        replayed = _replay_task_cancellation_reconciliation(
                            request=request,
                            request_sha256=request_sha256,
                            receipt=receipt,
                            current_task=task,
                        )
                        await conn.commit()
                        return replayed
                    if task is None:
                        raise _task_cancellation_reconciliation_conflict(
                            request,
                            "Task cancellation reconciliation task was not found.",
                        )
                    await cur.execute(
                        "SELECT 1 FROM cayu_work_attempt_admissions WHERE task_id = %s LIMIT 1",
                        (request.task_id,),
                    )
                    if await cur.fetchone() is not None:
                        raise WorkAttemptExecutionClaimLost(
                            "Admitted work attempts cannot use ordinary cancellation "
                            "reconciliation."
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
                        await cur.execute(
                            "INSERT INTO cayu_task_retry_reconciliation_rejections "
                            "(task_id, reconciliation_idempotency_key, request_sha256, "
                            "record_json, recorded_at) VALUES (%s, %s, %s, %s, %s)",
                            (
                                rejection.task_id,
                                rejection.reconciliation_idempotency_key,
                                rejection.request_sha256,
                                pg_support._dumps(rejection.model_dump(mode="json")),
                                rejection.recorded_at,
                            ),
                        )
                        await conn.commit()
                        raise _rejected_task_cancellation_reconciliation(rejection)

                    blocked = False
                    if observed is not None:
                        blocked = await self._locked_local_execution_blocked(cur, task)
                        now = await self._database_now(cur)
                    result = _reconciled_task_cancellation(
                        task,
                        request,
                        request_sha256=request_sha256,
                        observed=observed,
                        blocked=blocked,
                        committed_at=now,
                    )
                    settled = result.task
                    fence_clause, fence_param = (
                        ("claim_generation = %s", request.claim_generation)
                        if _allows_live_claim_cancellation_reconciliation(task, request)
                        else ("lease_expires_at <= %s", now)
                    )
                    await cur.execute(
                        f"""
                        UPDATE cayu_tasks
                        SET status = %s, status_reason = NULL, status_payload = %s,
                            result = NULL, error = %s, worker_id = NULL,
                            lease_expires_at = NULL, interrupted_handoff_id = NULL,
                            started_at = %s, completed_at = %s, updated_at = %s
                        WHERE id = %s AND status IN (%s, %s) AND status_reason = %s
                          AND worker_id = %s AND lease_expires_at = %s
                          AND {fence_clause} AND retry_series IS NULL
                        RETURNING {pg_support.TASK_COLUMNS}
                        """,
                        (
                            str(settled.status),
                            pg_support._dumps(settled.status_payload),
                            pg_support._dumps(settled.error),
                            settled.started_at,
                            settled.completed_at,
                            settled.updated_at,
                            request.task_id,
                            str(TaskStatus.CLAIMED),
                            str(TaskStatus.RUNNING),
                            request.expected_status_reason,
                            request.original_worker_id,
                            request.original_lease_expires_at,
                            fence_param,
                        ),
                    )
                    durable_row = await cur.fetchone()
                    if durable_row is None:
                        raise _task_cancellation_reconciliation_conflict(
                            request,
                            "Task cancellation reconciliation lost its fenced transition.",
                        )
                    durable_task = pg_support.task_from_row(durable_row)
                    receipt = result.terminalization_receipt.model_copy(
                        # The corresponding journal entry is committed below
                        # with this exact returned task snapshot.
                        update={"task": durable_task},
                        deep=True,
                    )
                    durable_result = TaskCancellationReconciliationResult(
                        request_sha256=request_sha256,
                        task=durable_task,
                        terminalization_receipt=receipt,
                        reconciliation=result.reconciliation,
                        committed_at=now,
                    )
                    await self._record_task_transition(
                        cur,
                        task,
                        durable_task,
                        settled_execution=claimed_execution(task),
                    )
                    await cur.execute(
                        "INSERT INTO cayu_task_terminalization_receipts "
                        "(task_id, idempotency_key, request_sha256, worker_id, "
                        "terminal_kind, task_json, committed_at) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                        (
                            receipt.task_id,
                            receipt.idempotency_key,
                            receipt.request_sha256,
                            receipt.worker_id,
                            receipt.kind.value,
                            pg_support._dumps(receipt.task.model_dump(mode="json")),
                            receipt.committed_at,
                        ),
                    )
                await conn.commit()
                return _copy_task_cancellation_reconciliation_result(durable_result)
            except BaseException:
                await conn.rollback()
                raise

    async def settle_task_retry_attempt(
        self,
        request: TaskRetrySettlementRequest,
    ) -> TaskRetrySettlementResult:
        request, request_sha256 = prepare_task_retry_settlement(request)
        await self._ensure_ready()
        notification_sender_pid: int | None = None
        notification_sender_connection: Any | None = None
        async with self._connection() as conn:
            try:
                async with conn.cursor() as cur:
                    task = await self._load_task_locked(cur, request.task_id)
                    await cur.execute(
                        "SELECT request_sha256, receipt_json "
                        "FROM cayu_task_retry_settlements "
                        "WHERE task_id = %s AND idempotency_key = %s",
                        (request.task_id, request.idempotency_key),
                    )
                    receipt_row = await cur.fetchone()
                    if receipt_row is not None:
                        receipt = TaskRetrySettlementResult.model_validate(
                            pg_support._json_obj(receipt_row[1])
                        )
                        replayed = _replay_task_retry_settlement(
                            request=request,
                            request_sha256=request_sha256,
                            receipt=receipt,
                            current_task=task,
                        )
                        await conn.commit()
                        return replayed

                    event_state = None
                    if task.invocation.event_retry_key is not None:
                        await self._lock_verified_work_identity(
                            cur, "retry-key", task.invocation.event_retry_key
                        )
                        event_state = await self._load_task_retry_key_row(
                            cur, task.invocation.event_retry_key
                        )
                    now = await self._database_now(cur)
                    series_now = self._clock() if self._clock_is_injected else now
                    if request.lease_expires_at is None and request.claim_generation is None:
                        raise TaskClaimLost(
                            "Task retry settlement requires its exact worker lease."
                        )
                    fenced_claim_lease(
                        task,
                        request.worker_id,
                        lease_expires_at=request.lease_expires_at,
                        claim_generation=request.claim_generation,
                        now=now,
                    )
                    settled, successor = _settled_task_retry_attempt(
                        task,
                        request,
                        now=now,
                        series_now=series_now,
                        event_refusal=task_event_retry_refusal(event_state, now=series_now),
                    )
                    assert settled.retry_series is not None
                    await cur.execute(
                        f"""
                        UPDATE cayu_tasks
                        SET status = %s, status_reason = %s, status_payload = %s,
                            result = %s, error = %s, worker_id = NULL,
                            lease_expires_at = NULL, started_at = %s,
                            completed_at = %s, updated_at = %s, retry_series = %s
                        WHERE id = %s AND status IN (%s, %s) AND worker_id = %s
                          AND lease_expires_at IS NOT NULL AND lease_expires_at > %s
                        RETURNING {pg_support.TASK_COLUMNS}
                        """,
                        (
                            str(settled.status),
                            settled.status_reason,
                            pg_support._dumps(settled.status_payload),
                            None if settled.result is None else pg_support._dumps(settled.result),
                            None if settled.error is None else pg_support._dumps(settled.error),
                            settled.started_at,
                            settled.completed_at,
                            settled.updated_at,
                            pg_support._dumps(settled.retry_series.model_dump(mode="json")),
                            request.task_id,
                            str(TaskStatus.CLAIMED),
                            str(TaskStatus.RUNNING),
                            request.worker_id,
                            now,
                        ),
                    )
                    settled_row = await cur.fetchone()
                    if settled_row is None:
                        await self._raise_task_active_lease_error(
                            cur,
                            request.task_id,
                            request.worker_id,
                            now=now,
                        )
                    assert settled_row is not None
                    durable_task = pg_support.task_from_row(settled_row)
                    if successor is not None:
                        await cur.execute(
                            f"""
                            INSERT INTO cayu_tasks ({pg_support.TASK_COLUMNS})
                            VALUES (
                                %s, %s, %s, %s, %s, %s, %s, %s,
                                %s, %s, %s, %s, %s, %s, %s, %s,
                                %s, %s, %s, %s, %s, %s, %s, %s,
                                %s, %s, %s, %s, %s, %s, %s, %s,
                                %s, %s, %s, %s
                            )
                            """,
                            pg_support.task_insert_values(successor),
                        )
                        from cayu.storage._postgres_task_graphs import register_retry_successor

                        await register_retry_successor(cur, durable_task, successor)
                        if successor.available_at is None or successor.available_at <= series_now:
                            notification_sender_connection = conn
                            notification_sender_pid = (
                                self._register_task_admission_notification_sender(conn)
                            )
                            await cur.execute(
                                "SELECT pg_notify(%s, %s)",
                                (_TASK_ADMISSION_NOTIFY_CHANNEL, ""),
                            )
                    await self._record_task_transition(
                        cur, task, durable_task, event_now=series_now
                    )
                    if successor is not None:
                        current_successor = await self._load_task(cur, successor.id)
                        assert current_successor is not None
                        await self._record_task_transition(
                            cur,
                            successor,
                            current_successor,
                            event_admission=True,
                            event_now=series_now,
                        )
                    receipt = TaskRetrySettlementResult(
                        task_id=request.task_id,
                        idempotency_key=request.idempotency_key,
                        request_sha256=request_sha256,
                        task=durable_task,
                        successor=successor,
                        events=_task_retry_events(durable_task, occurred_at=now),
                        committed_at=now,
                    )
                    await cur.execute(
                        "INSERT INTO cayu_task_retry_settlements "
                        "(task_id, idempotency_key, request_sha256, receipt_json, committed_at) "
                        "VALUES (%s, %s, %s, %s, %s)",
                        (
                            request.task_id,
                            request.idempotency_key,
                            request_sha256,
                            pg_support._dumps(receipt.model_dump(mode="json")),
                            receipt.committed_at,
                        ),
                    )
                await conn.commit()
                committed = receipt.model_copy(deep=True)
            except BaseException:
                if notification_sender_pid is not None:
                    self._discard_task_admission_notification_sender(
                        notification_sender_pid,
                        notification_sender_connection,
                    )
                await conn.rollback()
                raise
        if successor is not None:
            self._publish_task_admission_wakeup(successor, now=series_now)
        return committed

    async def load_task_retry_settlement(
        self,
        task_id: str,
        idempotency_key: str,
    ) -> TaskRetrySettlementResult | None:
        task_id, idempotency_key = prepare_task_terminalization_receipt_lookup(
            task_id,
            idempotency_key,
        )
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT receipt_json FROM cayu_task_retry_settlements "
                "WHERE task_id = %s AND idempotency_key = %s",
                (task_id, idempotency_key),
            )
            row = await cur.fetchone()
        if row is None:
            return None
        return TaskRetrySettlementResult.model_validate(pg_support._json_obj(row[0]))

    async def reconcile_task_retry_cancellation(
        self,
        request: TaskRetryCancellationReconciliationRequest,
    ) -> TaskRetrySettlementResult:
        request, request_sha256 = prepare_task_retry_cancellation_reconciliation(request)
        from cayu.storage._postgres_task_graphs import lock_task_graphs, register_retry_successor

        await self._ensure_ready()
        notification_sender_pid: int | None = None
        async with self._connection() as conn:
            try:
                async with conn.cursor() as cur:
                    await lock_task_graphs(cur, (request.task_id,))
                    await cur.execute(
                        f"SELECT {pg_support.TASK_COLUMNS} FROM cayu_tasks "
                        "WHERE id = %s FOR UPDATE",
                        (request.task_id,),
                    )
                    task_row = await cur.fetchone()
                    task = None if task_row is None else pg_support.task_from_row(task_row)
                    await cur.execute(
                        "SELECT request_sha256, record_json "
                        "FROM cayu_task_retry_reconciliation_rejections "
                        "WHERE task_id = %s AND reconciliation_idempotency_key = %s",
                        (request.task_id, request.reconciliation_idempotency_key),
                    )
                    rejection_row = await cur.fetchone()
                    await cur.execute(
                        "SELECT request_sha256, receipt_json "
                        "FROM cayu_task_retry_settlements "
                        "WHERE task_id = %s AND idempotency_key = %s",
                        (request.task_id, request.cancellation_idempotency_key),
                    )
                    receipt_row = await cur.fetchone()
                    now = await self._database_now(cur)
                    if rejection_row is not None:
                        rejection = (
                            _TaskRetryCancellationReconciliationRejectionRecord.model_validate(
                                pg_support._json_obj(rejection_row[1])
                            )
                        )
                        if rejection.request_sha256 != rejection_row[0]:
                            raise RuntimeError(
                                "Postgres retry reconciliation rejection contains invalid "
                                "durable material."
                            )
                        raise _replay_task_retry_cancellation_reconciliation_rejection(
                            request,
                            request_sha256=request_sha256,
                            record=rejection,
                        )
                    if receipt_row is not None:
                        receipt = TaskRetrySettlementResult.model_validate(
                            pg_support._json_obj(receipt_row[1])
                        )
                        replayed = _replay_task_retry_cancellation_reconciliation(
                            request=request,
                            request_sha256=request_sha256,
                            receipt=receipt,
                            current_task=task,
                        )
                        await conn.commit()
                        return replayed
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
                        await cur.execute(
                            "INSERT INTO cayu_task_retry_reconciliation_rejections "
                            "(task_id, reconciliation_idempotency_key, request_sha256, "
                            "record_json, recorded_at) VALUES (%s, %s, %s, %s, %s)",
                            (
                                rejection.task_id,
                                rejection.reconciliation_idempotency_key,
                                rejection.request_sha256,
                                pg_support._dumps(rejection.model_dump(mode="json")),
                                rejection.recorded_at,
                            ),
                        )
                        await conn.commit()
                        raise _rejected_task_retry_cancellation_reconciliation(rejection)

                    event_refusal = None
                    event_key = task.invocation.event_retry_key
                    if request.retry_lost_attempt and event_key is not None:
                        await self._lock_verified_work_identity(cur, "retry-key", event_key)
                        event_refusal = task_event_retry_refusal(
                            await self._load_task_retry_key_row(cur, event_key),
                            now=self._clock() if self._clock_is_injected else now,
                        )
                    receipt = _reconciled_task_retry_cancellation(
                        task,
                        request,
                        request_sha256=request_sha256,
                        committed_at=now,
                        event_refusal=event_refusal,
                    )
                    settled = receipt.task
                    assert settled.retry_series is not None
                    await cur.execute(
                        f"""
                        UPDATE cayu_tasks
                        SET status = %s, status_reason = %s, status_payload = %s,
                            result = NULL, error = %s, worker_id = NULL,
                            lease_expires_at = NULL, started_at = %s,
                            completed_at = %s, updated_at = %s, retry_series = %s
                        WHERE id = %s AND status IN (%s, %s) AND status_reason = %s
                          AND worker_id = %s AND lease_expires_at = %s
                          AND lease_expires_at <= %s
                        RETURNING {pg_support.TASK_COLUMNS}
                        """,
                        (
                            str(settled.status),
                            settled.status_reason,
                            pg_support._dumps(settled.status_payload),
                            pg_support._dumps(settled.error),
                            settled.started_at,
                            settled.completed_at,
                            settled.updated_at,
                            pg_support._dumps(settled.retry_series.model_dump(mode="json")),
                            request.task_id,
                            str(TaskStatus.CLAIMED),
                            str(TaskStatus.RUNNING),
                            request.expected_status_reason,
                            request.original_worker_id,
                            request.original_lease_expires_at,
                            now,
                        ),
                    )
                    durable_row = await cur.fetchone()
                    if durable_row is None:
                        raise _task_retry_cancellation_reconciliation_conflict(
                            request,
                            "Task retry cancellation reconciliation lost its fenced transition.",
                        )
                    durable_task = pg_support.task_from_row(durable_row)
                    receipt = TaskRetrySettlementResult(
                        task_id=request.task_id,
                        idempotency_key=request.cancellation_idempotency_key,
                        request_sha256=request_sha256,
                        task=durable_task,
                        successor=receipt.successor,
                        reconciliation=receipt.reconciliation,
                        events=_task_retry_events(durable_task, occurred_at=now),
                        committed_at=now,
                    )
                    successor = receipt.successor
                    if successor is not None:
                        await cur.execute(
                            f"""
                            INSERT INTO cayu_tasks ({pg_support.TASK_COLUMNS})
                            VALUES (
                                %s, %s, %s, %s, %s, %s, %s, %s,
                                %s, %s, %s, %s, %s, %s, %s, %s,
                                %s, %s, %s, %s, %s, %s, %s, %s,
                                %s, %s, %s, %s, %s, %s, %s, %s,
                                %s, %s, %s, %s
                            )
                            """,
                            pg_support.task_insert_values(successor),
                        )
                        await register_retry_successor(cur, durable_task, successor)
                    await self._record_task_transition(
                        cur,
                        task,
                        durable_task,
                        settled_execution=claimed_execution(task),
                    )
                    if successor is not None:
                        current_successor = await self._load_task(cur, successor.id)
                        assert current_successor is not None
                        await self._record_task_transition(
                            cur, successor, current_successor, event_admission=True
                        )
                        if successor.available_at is None or successor.available_at <= now:
                            notification_sender_pid = (
                                self._register_task_admission_notification_sender(conn)
                            )
                            await cur.execute(
                                "SELECT pg_notify(%s, %s)", (_TASK_ADMISSION_NOTIFY_CHANNEL, "")
                            )
                    await cur.execute(
                        "INSERT INTO cayu_task_retry_settlements "
                        "(task_id, idempotency_key, request_sha256, receipt_json, committed_at) "
                        "VALUES (%s, %s, %s, %s, %s)",
                        (
                            request.task_id,
                            request.cancellation_idempotency_key,
                            request_sha256,
                            pg_support._dumps(receipt.model_dump(mode="json")),
                            receipt.committed_at,
                        ),
                    )
                await conn.commit()
                committed = receipt.model_copy(deep=True)
            except BaseException:
                if notification_sender_pid is not None:
                    self._discard_task_admission_notification_sender(notification_sender_pid, conn)
                await conn.rollback()
                raise
        if committed.successor is not None:
            self._publish_task_admission_wakeup(committed.successor, now=committed.committed_at)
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
        presented_lease = (
            None
            if lease_expires_at is None
            else normalize_utc_datetime(lease_expires_at, "lease_expires_at")
        )
        claim_generation = validate_claim_generation(claim_generation)
        token_count, estimated_cost = _validated_task_retry_terminal_accounting(
            token_count=token_count,
            estimated_cost=estimated_cost,
        )
        from cayu.storage._postgres_task_graphs import lock_task_graphs

        await self._ensure_ready()
        async with self._connection() as conn:
            try:
                async with conn.cursor() as cur:
                    await lock_task_graphs(cur, (task_id,))
                    await cur.execute(
                        f"SELECT {pg_support.TASK_COLUMNS} FROM cayu_tasks "
                        "WHERE id = %s FOR UPDATE",
                        (task_id,),
                    )
                    row = await cur.fetchone()
                    if row is None:
                        raise KeyError(f"Task not found: {task_id}")
                    await cur.execute("SELECT clock_timestamp()")
                    timestamp_row = await cur.fetchone()
                    if timestamp_row is None:
                        raise RuntimeError("Postgres did not return a current timestamp.")
                    lease_now = timestamp_row[0]
                    series_now = self._clock() if self._clock_is_injected else lease_now
                    task = pg_support.task_from_row(row)
                    expected_lease, _ = fenced_claim_lease(
                        task,
                        worker_id,
                        lease_expires_at=presented_lease,
                        claim_generation=claim_generation,
                        now=lease_now,
                    )
                    if not _claimed_task_retry_attempt_elapsed(task, series_now=series_now):
                        await conn.commit()
                        return None
                    receipt = _elapsed_claimed_task_retry_settlement(
                        task,
                        committed_at=lease_now,
                        token_count=token_count,
                        estimated_cost=estimated_cost,
                    )
                    settled = receipt.task
                    assert settled.retry_series is not None
                    await cur.execute(
                        f"""
                        UPDATE cayu_tasks
                        SET status = %s, status_reason = %s, status_payload = %s,
                            result = NULL, error = %s, worker_id = NULL,
                            lease_expires_at = NULL, started_at = %s,
                            completed_at = %s, updated_at = %s, retry_series = %s
                        WHERE id = %s AND status IN (%s, %s) AND worker_id = %s
                          AND lease_expires_at = %s AND lease_expires_at > %s
                        RETURNING {pg_support.TASK_COLUMNS}
                        """,
                        (
                            str(settled.status),
                            settled.status_reason,
                            pg_support._dumps(settled.status_payload),
                            pg_support._dumps(settled.error),
                            settled.started_at,
                            settled.completed_at,
                            settled.updated_at,
                            pg_support._dumps(settled.retry_series.model_dump(mode="json")),
                            task_id,
                            str(TaskStatus.CLAIMED),
                            str(TaskStatus.RUNNING),
                            worker_id,
                            expected_lease,
                            lease_now,
                        ),
                    )
                    if await cur.fetchone() is None:
                        await self._raise_task_active_lease_error(
                            cur,
                            task_id,
                            worker_id,
                            now=lease_now,
                        )
                    await self._record_task_transition(cur, task, settled)
                    await cur.execute(
                        "INSERT INTO cayu_task_retry_settlements "
                        "(task_id, idempotency_key, request_sha256, receipt_json, committed_at) "
                        "VALUES (%s, %s, %s, %s, %s)",
                        (
                            receipt.task_id,
                            receipt.idempotency_key,
                            receipt.request_sha256,
                            pg_support._dumps(receipt.model_dump(mode="json")),
                            receipt.committed_at,
                        ),
                    )
                await conn.commit()
                return receipt.model_copy(deep=True)
            except BaseException:
                await conn.rollback()
                raise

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
        await self._ensure_ready()
        async with self._connection() as conn:
            try:
                async with conn.cursor() as cur:
                    await cur.execute(
                        f"SELECT {pg_support.TASK_COLUMNS} FROM cayu_tasks "
                        "WHERE id = %s FOR UPDATE",
                        (task_id,),
                    )
                    row = await cur.fetchone()
                    if row is None:
                        raise KeyError(f"Task not found: {task_id}")
                    await cur.execute("SELECT clock_timestamp()")
                    timestamp_row = await cur.fetchone()
                    if timestamp_row is None:
                        raise RuntimeError("Postgres did not return a current timestamp.")
                    lease_now = timestamp_row[0]
                    series_now = self._clock() if self._clock_is_injected else lease_now
                    task = pg_support.task_from_row(row)
                    fenced_claim_lease(
                        task,
                        worker_id,
                        lease_expires_at=expected_lease,
                        claim_generation=claim_generation,
                        now=lease_now,
                    )
                    elapsed = _claimed_task_retry_attempt_elapsed(
                        task,
                        series_now=series_now,
                    )
                await conn.commit()
                return task, elapsed
            except BaseException:
                await conn.rollback()
                raise

    @runtime_task_mutation
    async def scrub_task_failure_text(
        self, task_id: str, scrub: TaskFailureScrub
    ) -> TaskFailureScrubResult:
        task_id = require_clean_nonblank(task_id, "task_id")
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> TaskFailureScrubResult:
            del conn
            task = await self._load_task_locked(cur, task_id)
            skipped = scrub_skip_reason(task)
            if skipped is not None:
                return TaskFailureScrubResult(task_id=task_id, skipped_reason=skipped)
            scrubbed, fields, masked = scrub_task_failure(task, scrub)
            writes: list[tuple[str, tuple[Any, ...]]] = []
            for table, key_column in (
                ("cayu_task_terminalization_receipts", "idempotency_key"),
                ("cayu_task_interrupted_handoff_receipts", "handoff_id"),
            ):
                await cur.execute(
                    f"SELECT {key_column}, task_json FROM {table} WHERE task_id = %s FOR UPDATE",
                    (task_id,),
                )
                for key, task_json in await cur.fetchall():
                    snapshot = scrub_snapshot(
                        Task.model_validate(pg_support._json_obj(task_json)), scrub
                    )
                    if snapshot is not None:
                        writes.append(
                            (
                                f"UPDATE {table} SET task_json = %s "
                                f"WHERE task_id = %s AND {key_column} = %s",
                                (
                                    pg_support._dumps(snapshot.model_dump(mode="json")),
                                    task_id,
                                    key,
                                ),
                            )
                        )
            await cur.execute(
                "SELECT idempotency_key, receipt_json FROM cayu_task_retry_settlements "
                "WHERE task_id = %s FOR UPDATE",
                (task_id,),
            )
            for key, receipt_json in await cur.fetchall():
                settled = TaskRetrySettlementResult.model_validate(
                    pg_support._json_obj(receipt_json)
                )
                snapshot = scrub_snapshot(settled.task, scrub)
                if snapshot is not None:
                    writes.append(
                        (
                            "UPDATE cayu_task_retry_settlements SET receipt_json = %s "
                            "WHERE task_id = %s AND idempotency_key = %s",
                            (
                                json.dumps(
                                    settled.model_copy(update={"task": snapshot}).model_dump(
                                        mode="json"
                                    )
                                ),
                                task_id,
                                key,
                            ),
                        )
                    )
            applied = not scrub.dry_run and bool(fields or writes)
            if applied:
                if fields:
                    await self._update_task_snapshot(cur, scrubbed)
                for statement, parameters in writes:
                    await cur.execute(cast("LiteralString", statement), parameters)
            return TaskFailureScrubResult(
                task_id=task_id,
                fields=fields,
                masked_values=masked,
                receipts=len(writes),
                applied=applied,
            )

        return await self._run_owned_mutation(operation)

    async def list_task_ids_with_failure_text(
        self, *, after_task_id: str | None = None, limit: int = 100
    ) -> list[str]:
        from cayu.resource_access import current_data_bounds
        from cayu.tasks.access import sql_predicate

        limit = _failure_scrub_page_limit(limit)
        bounds = await current_data_bounds("tasks")
        clauses = ["(error IS NOT NULL OR jsonb_typeof(status_payload -> 'error') = 'object')"]
        params: list[Any] = []
        if after_task_id is not None:
            clauses.append('id COLLATE "C" > %s')
            params.append(after_task_id)
        if bounds is not None:
            clause, values = sql_predicate(bounds, postgres=True)
            clauses.append(clause)
            params.extend(values)
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                cast(
                    "LiteralString",
                    f"SELECT id FROM cayu_tasks WHERE {' AND '.join(clauses)} "
                    'ORDER BY id COLLATE "C" LIMIT %s',
                ),
                (*params, limit),
            )
            return [row[0] for row in await cur.fetchall()]

    @runtime_task_mutation
    async def cancel_task(
        self,
        task_id: str,
        error: dict[str, Any] | None = None,
    ) -> Task:
        task_id = require_clean_nonblank(task_id, "task_id")
        copied_error = None if error is None else copy_durable_json_object(error, "error")
        return await self._finish_task(
            task_id, TaskStatus.CANCELLED, result=None, error=copied_error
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
        if lease_expires_at is None and claim_generation is None:
            raise TaskClaimLost("Claimed-task cancellation requires its claim generation.")
        expected_lease = (
            None
            if lease_expires_at is None
            else normalize_utc_datetime(lease_expires_at, "lease_expires_at")
        )
        copied_error = None if error is None else copy_durable_json_object(error, "error")
        return await self._finish_task(
            task_id,
            TaskStatus.CANCELLED,
            result=None,
            error=copied_error,
            worker_id=worker_id,
            expected_lease_expires_at=expected_lease,
            claim_generation=claim_generation,
            request_claimed_cancellation=True,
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
        if lease_expires_at is None and claim_generation is None:
            raise TaskClaimLost("Claimed-task execution requires its claim generation.")
        expected_lease = (
            None
            if lease_expires_at is None
            else normalize_utc_datetime(lease_expires_at, "lease_expires_at")
        )
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> Task:
            del conn
            await self._lock_verified_work_task(cur, task_id)
            current = await self._load_task_locked(cur, task_id)
            now = await self._database_now(cur)
            if claim_generation is not None:
                ensure_claim_fence(current, TaskClaimFence(worker_id, claim_generation), now=now)
            else:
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
            await self._update_task_snapshot(cur, started)
            await self._record_task_transition(cur, current, started)
            return (await self._require_task(cur, task_id)).model_copy(deep=True)

        return await self._run_owned_mutation(operation)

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
        await self._ensure_ready()
        async with self._connection() as conn:
            async with conn.cursor() as cur:
                prior = await self._load_task_locked(cur, task_id)
                await cur.execute(
                    "SELECT 1 FROM cayu_work_attempt_admissions WHERE task_id = %s LIMIT 1",
                    (task_id,),
                )
                if await cur.fetchone() is not None:
                    raise WorkAttemptExecutionClaimLost(
                        "Admitted work attempts cannot use ordinary task resumption."
                    )
                now = await self._database_now(cur)
                await cur.execute(
                    f"""
                    UPDATE cayu_tasks
                    SET status = %s,
                        status_reason = NULL,
                        status_payload = NULL,
                        worker_id = NULL,
                        lease_expires_at = NULL,
                        updated_at = %s
                    WHERE id = %s
                      AND status IN (%s, %s, %s)
                    RETURNING {pg_support.TASK_COLUMNS}
                    """,
                    (
                        str(TaskStatus.PENDING),
                        now,
                        task_id,
                        str(TaskStatus.PAUSED),
                        str(TaskStatus.BLOCKED),
                        str(TaskStatus.NEEDS_ATTENTION),
                    ),
                )
                row = await cur.fetchone()
                if row is None:
                    task = await self._require_task(cur, task_id)
                    _ensure_can_resume_task(task)
                    raise ValueError(f"Task {task.id} cannot resume from {task.status}")
                updated = pg_support.task_from_row(row)
                await self._record_task_transition(cur, prior, updated)
                updated = await self._require_task(cur, task_id)
            await conn.commit()
            return updated.model_copy(deep=True)

    async def claim_task(
        self,
        worker_id: str,
        query: TaskQuery | None = None,
        *,
        lease_seconds: int = 300,
    ) -> Task | None:
        worker_id = require_clean_nonblank(worker_id, "worker_id")
        query = copy_task_query(query)
        _ensure_claim_query_supported(query)
        lease_seconds = _validate_task_positive_int(lease_seconds, "lease_seconds")
        if query.status is not None and query.status is not TaskStatus.PENDING:
            return None
        # Finish lazy readiness before creating the bounded mutation owner so
        # a first-use schema wait cannot be mistaken for an already-dispatched
        # task claim or escape as a detached mutation owner.
        await self._ensure_ready()
        connection_owner = _PostgresMutationConnectionOwner(
            self._pool,
            allowed_configure=self._postgres_mutation_allowed_configure,
        )

        async def claim_available() -> Task | None:
            excluded_keys: set[str] = set()
            # A bounded pass skips whole contended key backlogs without imposing
            # a worker poll delay on unrelated jobs behind them.
            for _ in range(100):
                task, blocked_key = await self._claim_task_unowned(
                    worker_id,
                    query,
                    lease_seconds=lease_seconds,
                    connection_owner=connection_owner,
                    excluded_keys=excluded_keys,
                )
                if blocked_key is None:
                    return task
                excluded_keys.add(blocked_key)
            return None

        return await self._await_owned_store_mutation(
            claim_available(),
            connection_owner=connection_owner,
        )

    async def _settle_schedule_nonexecution(
        self, cur: Any, task: Task, *, eligibility: TaskScheduleEligibility, now: datetime
    ) -> None:
        settled, cancellation = _scheduled_task_nonexecution(task, eligibility=eligibility, now=now)
        await self._update_task_snapshot(cur, settled)
        await self._record_task_transition(cur, task, settled)
        if cancellation is not None:
            await cur.execute(
                "INSERT INTO cayu_task_retry_settlements "
                "(task_id, idempotency_key, request_sha256, receipt_json, committed_at) "
                "VALUES (%s, %s, %s, %s, %s)",
                (
                    cancellation.task_id,
                    cancellation.idempotency_key,
                    cancellation.request_sha256,
                    pg_support._dumps(cancellation.model_dump(mode="json")),
                    cancellation.committed_at,
                ),
            )

    def _held_schedule_scope(self, query: TaskQuery, *, now: datetime) -> tuple[str, list[Any]]:
        clauses, params = self._task_filter_clauses(query.model_copy(update={"status": None}))
        scope = " AND ".join(
            [
                _UNADMITTED_SCHEDULE_STATUS_SQL,
                "session_id IS NULL",
                "worker_id IS NULL",
                "(status != 'pending' OR (concurrency_key IS NOT NULL AND EXISTS ("
                "SELECT 1 FROM cayu_tasks AS busy WHERE busy.concurrency_key = cayu_tasks.concurrency_key AND "
                + _busy_concurrency_key_sql("busy.")
                + ")))",
                "(status != 'pending' OR retry_series IS NULL "
                "OR retry_series->>'elapsed_deadline' IS NULL "
                "OR (retry_series->>'elapsed_deadline')::timestamptz > %s)",
                "schedule IS NOT NULL AND schedule->>'admitted_at' IS NULL",
                "((schedule->'policy'->>'expires_at')::timestamptz <= %s OR "
                "(schedule->'policy'->>'misfire_policy' = 'skip' AND "
                "EXTRACT(EPOCH FROM (%s::timestamptz - available_at)) > "
                "(schedule->'policy'->>'misfire_grace_seconds')::bigint))",
                "NOT EXISTS (SELECT 1 FROM cayu_local_execution_attempts AS attempt "
                "WHERE NOT attempt.retry_admissible AND (attempt.task_id = cayu_tasks.id OR "
                "(cayu_tasks.retry_series IS NOT NULL AND attempt.retry_series_id = "
                "cayu_tasks.retry_series->>'series_id')))",
                *clauses,
            ]
        )
        return scope, [now, now, now, *params]

    async def _expire_held_schedules(
        self, cur: Any, query: TaskQuery, *, now: datetime, candidate_ids: tuple[str, ...]
    ) -> None:
        scope, params = self._held_schedule_scope(query, now=now)
        await cur.execute(
            cast(
                "LiteralString",
                f"SELECT {pg_support.TASK_COLUMNS} FROM cayu_tasks WHERE {scope} AND id = ANY(%s) "
                "ORDER BY created_at ASC, id ASC FOR UPDATE SKIP LOCKED LIMIT 100",
            ),
            [*params, list(candidate_ids)],
        )
        tasks = [pg_support.task_from_row(row) for row in await cur.fetchall()]
        by_scope = {self._local_execution_retry_fence_scope(task): task for task in tasks}
        for scope_id in sorted(by_scope):
            await self._lock_local_execution_retry_fence(cur, by_scope[scope_id])
        for task in tasks:
            # Earlier source outcomes may already have terminalized descendants.
            task = await self._require_task(cur, task.id)
            if task.status not in {
                TaskStatus.PENDING,
                TaskStatus.PAUSED,
                TaskStatus.BLOCKED,
                TaskStatus.NEEDS_ATTENTION,
                TaskStatus.WAITING_DEPENDENCIES,
                TaskStatus.WAITING_GROUP,
            }:
                continue
            if await self._local_execution_attempt_fences_task(cur, task):
                continue
            assert task.schedule is not None and task.available_at is not None
            eligibility = task_schedule_eligibility(
                available_at=task.available_at, policy=task.schedule.policy, as_of=now
            )
            if eligibility in {TaskScheduleEligibility.EXPIRED, TaskScheduleEligibility.SKIPPED}:
                await self._settle_schedule_nonexecution(
                    cur, task, eligibility=eligibility, now=now
                )

    async def _lock_concurrency_key_for_renewal(self, cur: Any, task_id: str) -> None:
        # The key is immutable. Wait before taking a task/admission row lock so
        # ordinary key contention cannot masquerade as lost execution ownership.
        await cur.execute("SELECT concurrency_key FROM cayu_tasks WHERE id = %s", (task_id,))
        row = await cur.fetchone()
        if row is None:
            raise KeyError(f"Task not found: {task_id}")
        if row[0] is not None:
            await cur.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                ("cayu-task-concurrency:" + row[0],),
            )

    async def _concurrency_key_available(self, cur: Any, task: Task) -> bool:
        await cur.execute(
            "SELECT 1 FROM cayu_tasks WHERE concurrency_key = %s AND id != %s AND "
            + _busy_concurrency_key_sql()
            + " LIMIT 1",
            (task.concurrency_key, task.id),
        )
        return await cur.fetchone() is None

    async def _claim_concurrency_key(self, cur: Any, task: Task) -> bool:
        if task.concurrency_key is None:
            return True
        if not await self._concurrency_key_available(cur, task):
            return False
        # Never wait with a candidate row locked. A fresh statement after taking
        # the transaction lock sees any same-key claim that just committed.
        await cur.execute(
            "SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0))",
            ("cayu-task-concurrency:" + task.concurrency_key,),
        )
        row = await cur.fetchone()
        if row is None or not row[0]:
            return False
        return await self._concurrency_key_available(cur, task)

    async def _claim_task_unowned(
        self,
        worker_id: str,
        query: TaskQuery,
        *,
        lease_seconds: int = 300,
        connection_owner: _PostgresMutationConnectionOwner,
        excluded_keys: set[str],
    ) -> tuple[Task | None, str | None]:
        clauses, params = self._task_filter_clauses(query)
        if excluded_keys:
            clauses.append("(concurrency_key IS NULL OR concurrency_key != ALL(%s))")
            params.append(sorted(excluded_keys))
        retry_worker_id_is_bounded = _task_retry_reconciliation_identity_is_bounded(worker_id)
        if self._clock_is_injected:
            series_now = self._clock()
            availability_clause = "(available_at IS NULL OR available_at <= %s)"
            availability_params: list[Any] = [series_now]
            retry_deadline_clause = (
                "(retry_series IS NULL "
                "OR retry_series->>'elapsed_deadline' IS NULL "
                "OR (retry_series->>'elapsed_deadline')::timestamptz > %s)"
            )
            retry_deadline_params: list[Any] = [series_now]
            expiration_deadline_clause = "(retry_series->>'elapsed_deadline')::timestamptz <= %s"
            expiration_deadline_params: list[Any] = [series_now]
        else:
            # Production eligibility and lease timestamps share PostgreSQL's
            # transaction clock. A skewed worker clock must never make a
            # future task claimable before the authoritative store says so.
            availability_clause = (
                "(available_at IS NULL OR available_at <= transaction_timestamp())"
            )
            availability_params = []
            retry_deadline_clause = (
                "(retry_series IS NULL "
                "OR retry_series->>'elapsed_deadline' IS NULL "
                "OR (retry_series->>'elapsed_deadline')::timestamptz "
                "> transaction_timestamp())"
            )
            retry_deadline_params = []
            expiration_deadline_clause = (
                "(retry_series->>'elapsed_deadline')::timestamptz <= transaction_timestamp()"
            )
            expiration_deadline_params = []
        if not retry_worker_id_is_bounded:
            retry_deadline_clause = "retry_series IS NULL"
            retry_deadline_params = []
        lease_expires_sql = "transaction_timestamp() + (%s * INTERVAL '1 second')"
        updated_at_sql = "transaction_timestamp()"
        mutation_params = [lease_seconds]
        where_sql = " AND ".join(
            [
                "status = %s",
                "session_id IS NULL",
                "(concurrency_key IS NULL OR NOT EXISTS (SELECT 1 FROM cayu_tasks AS busy "
                "WHERE busy.concurrency_key = cayu_tasks.concurrency_key AND "
                + _busy_concurrency_key_sql("busy.")
                + "))",
                EARLIEST_DISPATCH_SQL,
                availability_clause,
                retry_deadline_clause,
                "NOT EXISTS (SELECT 1 FROM cayu_local_execution_attempts AS attempt "
                "WHERE NOT attempt.retry_admissible AND ("
                "attempt.task_id = cayu_tasks.id OR (cayu_tasks.retry_series IS NOT NULL "
                "AND attempt.retry_series_id = cayu_tasks.retry_series->>'series_id')))",
                *clauses,
            ]
        )
        order_sql = (
            "COALESCE(available_at, created_at) ASC, created_at ASC"
            if query._claim_by_readiness
            else pg_support.task_order_sql(TaskOrder.CREATED_AT_ASC)
        )
        expiration_scope = (
            "status = %s AND session_id IS NULL AND retry_series IS NOT NULL "
            "AND retry_series->>'disposition' = %s "
            "AND retry_series->>'elapsed_deadline' IS NOT NULL "
            f"AND {expiration_deadline_clause} AND NOT EXISTS ("
            "SELECT 1 FROM cayu_local_execution_attempts AS attempt "
            "WHERE NOT attempt.retry_admissible AND (attempt.task_id = cayu_tasks.id "
            "OR attempt.retry_series_id = retry_series->>'series_id'))"
        )
        async with self._owned_store_connection(connection_owner) as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT transaction_timestamp()")
                transaction_timestamp_row = await cur.fetchone()
                if transaction_timestamp_row is None:
                    raise RuntimeError("Postgres did not return a transaction timestamp.")
                now = transaction_timestamp_row[0]
                authoritative_series_now = series_now if self._clock_is_injected else now
                from cayu.storage._postgres_task_graphs import (
                    TaskCandidateQuery,
                    select_graph_scopes,
                )

                held_scope, held_params = self._held_schedule_scope(
                    query, now=authoritative_series_now
                )
                held_ids, expired_ids, pending_ids = await select_graph_scopes(
                    cur,
                    (
                        TaskCandidateQuery(
                            cast(
                                "LiteralString",
                                f"SELECT id FROM cayu_tasks WHERE {held_scope} ORDER BY created_at, id LIMIT 100",
                            ),
                            tuple(held_params),
                        ),
                        TaskCandidateQuery(
                            f"SELECT id FROM cayu_tasks WHERE {expiration_scope} ORDER BY created_at, id LIMIT 100",
                            (
                                str(TaskStatus.PENDING),
                                str(TaskRetrySeriesDisposition.ACTIVE),
                                *expiration_deadline_params,
                            ),
                        ),
                        TaskCandidateQuery(
                            cast(
                                "LiteralString",
                                f"SELECT id FROM cayu_tasks WHERE {where_sql} ORDER BY {order_sql}, id ASC LIMIT 1",
                            ),
                            (
                                str(TaskStatus.PENDING),
                                *availability_params,
                                *retry_deadline_params,
                                *params,
                            ),
                        ),
                    ),
                )
                await self._expire_held_schedules(
                    cur, query, now=authoritative_series_now, candidate_ids=held_ids
                )
                await cur.execute(
                    f"""
                        SELECT {pg_support.TASK_COLUMNS}
                        FROM cayu_tasks
                        WHERE {expiration_scope} AND id = ANY(%s)
                        ORDER BY created_at ASC, id ASC
                        FOR UPDATE SKIP LOCKED
                        LIMIT 100
                        """,
                    [
                        str(TaskStatus.PENDING),
                        str(TaskRetrySeriesDisposition.ACTIVE),
                        *expiration_deadline_params,
                        list(expired_ids),
                    ],
                )
                expired_rows = await cur.fetchall()
                for expired_row in expired_rows:
                    # Earlier group transitions may already have cancelled this member.
                    expired_task = await self._require_task(cur, expired_row[0])
                    if not _task_retry_attempt_elapsed(
                        expired_task, series_now=authoritative_series_now
                    ):
                        continue
                    expiration = _expired_task_retry_settlement(
                        expired_task,
                        committed_at=now,
                        series_now=authoritative_series_now,
                    )
                    assert expiration.task.retry_series is not None
                    await cur.execute(
                        """
                        UPDATE cayu_tasks
                        SET status = %s, status_reason = %s, status_payload = %s,
                            result = NULL, error = %s, worker_id = NULL,
                            lease_expires_at = NULL, started_at = %s, completed_at = %s,
                            updated_at = %s, retry_series = %s
                        WHERE id = %s AND status = %s AND session_id IS NULL
                        """,
                        (
                            str(expiration.task.status),
                            expiration.task.status_reason,
                            pg_support._dumps(expiration.task.status_payload),
                            pg_support._dumps(expiration.task.error),
                            expiration.task.started_at,
                            expiration.task.completed_at,
                            expiration.task.updated_at,
                            pg_support._dumps(expiration.task.retry_series.model_dump(mode="json")),
                            expiration.task_id,
                            str(TaskStatus.PENDING),
                        ),
                    )
                    if cur.rowcount != 1:
                        raise TaskTerminalizationConflict(
                            "Elapsed task retry attempt changed during claim admission."
                        )
                    await self._record_task_transition(cur, expired_task, expiration.task)
                    await cur.execute(
                        "INSERT INTO cayu_task_retry_settlements "
                        "(task_id, idempotency_key, request_sha256, receipt_json, committed_at) "
                        "VALUES (%s, %s, %s, %s, %s)",
                        (
                            expiration.task_id,
                            expiration.idempotency_key,
                            expiration.request_sha256,
                            pg_support._dumps(expiration.model_dump(mode="json")),
                            expiration.committed_at,
                        ),
                    )
                await cur.execute(
                    cast(
                        "LiteralString",
                        f"""
                        WITH candidate AS (
                            SELECT id, status AS prior_status, worker_id AS prior_worker_id,
                                   lease_expires_at AS prior_lease, updated_at AS prior_updated_at
                            FROM cayu_tasks
                            WHERE {where_sql} AND (
                                (graph_id IS NULL AND NOT EXISTS (
                                    SELECT 1 FROM cayu_task_group_retry_lineage lineage
                                    WHERE lineage.task_id = cayu_tasks.id
                                )) OR COALESCE(graph_id, (
                                    SELECT lineage.graph_id FROM cayu_task_group_retry_lineage lineage
                                    WHERE lineage.task_id = cayu_tasks.id
                                )) IN (
                                    SELECT member.graph_id FROM cayu_task_graph_members AS member
                                    WHERE member.task_id = ANY(%s)
                                    UNION SELECT lineage.graph_id FROM cayu_task_group_retry_lineage lineage
                                    WHERE lineage.task_id = ANY(%s)
                                )
                            )
                            ORDER BY {order_sql}, id ASC
                            FOR UPDATE SKIP LOCKED
                            LIMIT 1
                        )
                        UPDATE cayu_tasks AS task
                        SET status = %s,
                            status_reason = NULL,
                            worker_id = %s,
                            lease_expires_at = {lease_expires_sql},
                            claim_generation = task.claim_generation + 1,
                            updated_at = {updated_at_sql}
                        FROM candidate
                        WHERE task.id = candidate.id
                        RETURNING {_TASK_RETURNING_COLUMNS}, candidate.prior_status,
                                  candidate.prior_worker_id, candidate.prior_lease,
                                  candidate.prior_updated_at
                        """,
                    ),
                    [
                        str(TaskStatus.PENDING),
                        *availability_params,
                        *retry_deadline_params,
                        *params,
                        list(pending_ids),
                        list(pending_ids),
                        str(TaskStatus.CLAIMED),
                        worker_id,
                        *mutation_params,
                    ],
                )
                row = await cur.fetchone()
                claimed = None if row is None else pg_support.task_from_row(row)
                prior = (
                    None
                    if claimed is None
                    else claimed.model_copy(
                        update={
                            "status": TaskStatus(row[-4]),
                            "worker_id": row[-3],
                            "lease_expires_at": row[-2],
                            "updated_at": row[-1],
                        }
                    )
                )
                fenced = False
                blocked_key = None
                if claimed is not None:
                    await self._lock_local_execution_retry_fence(cur, claimed)
                    # Recheck in a fresh statement after the advisory-lock wait.
                    # The candidate CTE's snapshot may predate an attempt that
                    # committed while its task row was locked by preparation.
                    fenced = await self._local_execution_attempt_fences_task(
                        cur,
                        claimed,
                    )
                    if not fenced:
                        fenced = not await self._claim_concurrency_key(cur, claimed)
                        if fenced:
                            blocked_key = claimed.concurrency_key
                    if not fenced:
                        post_fence_now = await self._database_now(cur)
                        post_fence_series_now = (
                            self._clock() if self._clock_is_injected else post_fence_now
                        )
                        retry_elapsed = _claimed_task_retry_attempt_elapsed(
                            claimed,
                            series_now=post_fence_series_now,
                        )
                    else:
                        retry_elapsed = False
                    schedule_eligibility = None
                    if (
                        not fenced
                        and claimed.schedule is not None
                        and claimed.schedule.admitted_at is None
                    ):
                        assert claimed.available_at is not None
                        schedule_eligibility = task_schedule_eligibility(
                            available_at=claimed.available_at,
                            policy=claimed.schedule.policy,
                            as_of=post_fence_series_now,
                        )
                    if not retry_elapsed and schedule_eligibility in {
                        TaskScheduleEligibility.EXPIRED,
                        TaskScheduleEligibility.SKIPPED,
                    }:
                        assert prior is not None
                        await self._settle_schedule_nonexecution(
                            cur, prior, eligibility=schedule_eligibility, now=post_fence_series_now
                        )
                        claimed = None
                    elif retry_elapsed:
                        expiration = _elapsed_claimed_task_retry_settlement(
                            claimed,
                            committed_at=post_fence_now,
                        )
                        settled = expiration.task
                        assert settled.retry_series is not None
                        await cur.execute(
                            """
                            UPDATE cayu_tasks
                            SET status = %s, status_reason = %s, status_payload = %s,
                                result = NULL, error = %s, worker_id = NULL,
                                lease_expires_at = NULL, started_at = %s,
                                completed_at = %s, updated_at = %s, retry_series = %s
                            WHERE id = %s AND status = %s AND worker_id = %s
                            """,
                            (
                                str(settled.status),
                                settled.status_reason,
                                pg_support._dumps(settled.status_payload),
                                pg_support._dumps(settled.error),
                                settled.started_at,
                                settled.completed_at,
                                settled.updated_at,
                                pg_support._dumps(settled.retry_series.model_dump(mode="json")),
                                claimed.id,
                                str(TaskStatus.CLAIMED),
                                worker_id,
                            ),
                        )
                        if cur.rowcount != 1:
                            raise TaskTerminalizationConflict(
                                "Elapsed task retry attempt changed during claim admission."
                            )
                        await self._record_task_transition(cur, prior, settled)
                        await cur.execute(
                            "INSERT INTO cayu_task_retry_settlements "
                            "(task_id, idempotency_key, request_sha256, receipt_json, "
                            "committed_at) VALUES (%s, %s, %s, %s, %s)",
                            (
                                expiration.task_id,
                                expiration.idempotency_key,
                                expiration.request_sha256,
                                pg_support._dumps(expiration.model_dump(mode="json")),
                                expiration.committed_at,
                            ),
                        )
                        claimed = None
                    elif not fenced:
                        # ``transaction_timestamp()`` used by the claim statement is
                        # frozen before the advisory-lock wait.  Restamp the newly
                        # acquired lease only after the retry fence is known clear so
                        # the returned ownership cannot already be expired at commit.
                        await cur.execute(
                            f"""
                            WITH authority AS (
                                SELECT %s::timestamptz AS now
                            )
                            UPDATE cayu_tasks AS task
                            SET lease_expires_at = authority.now
                                    + (%s * INTERVAL '1 second'),
                                updated_at = authority.now
                            FROM authority
                            WHERE task.id = %s
                              AND task.status = %s
                              AND task.worker_id = %s
                            RETURNING {_TASK_RETURNING_COLUMNS}
                            """,
                            (
                                post_fence_now,
                                lease_seconds,
                                claimed.id,
                                str(TaskStatus.CLAIMED),
                                worker_id,
                            ),
                        )
                        refreshed_row = await cur.fetchone()
                        if refreshed_row is None:
                            raise RuntimeError(
                                "Task claim changed while its retry fence was acquired."
                            )
                        claimed = pg_support.task_from_row(refreshed_row)
                        if claimed.schedule is not None:
                            claimed = claimed.model_copy(
                                update={
                                    "schedule": admitted_schedule(
                                        claimed, now=post_fence_series_now
                                    )
                                }
                            )
                            await self._update_task_snapshot(cur, claimed)
                        await self._record_task_transition(cur, prior, claimed)
            if fenced:
                await conn.rollback()
                return None, blocked_key
            await conn.commit()
        return (None if claimed is None else claimed.model_copy(deep=True)), None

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
        if lease_expires_at is None and claim_generation is None:
            raise TaskClaimLost("Task heartbeat requires its claim generation.")
        presented_lease = (
            None
            if lease_expires_at is None
            else normalize_utc_datetime(lease_expires_at, "lease_expires_at")
        )
        extend_seconds = _validate_task_positive_int(extend_seconds, "extend_seconds")

        await self._ensure_ready()
        async with self._connection() as conn:
            async with conn.cursor() as cur:
                await self._lock_concurrency_key_for_renewal(cur, task_id)
                task = await self._load_task_locked(cur, task_id)
                if task.concurrency_key is not None and not await self._concurrency_key_available(
                    cur, task
                ):
                    raise TaskClaimLost("Task concurrency key is no longer available to renew.")
                now = await self._database_now(cur)
                _ensure_owned_active_task_lease(task, worker_id, now=now)
                if claim_generation is not None:
                    expected_lease = ensure_claim_fence(
                        task, TaskClaimFence(worker_id, claim_generation), now=now
                    )
                    handoff_id = task.interrupted_handoff_id
                else:
                    expected_lease = presented_lease
                    if task.lease_expires_at != expected_lease:
                        raise TaskClaimLost(
                            "Task heartbeat no longer owns the expected worker lease."
                        )
                    _ensure_task_handoff_authority(task, handoff_id)
                await cur.execute(
                    "SELECT 1 FROM cayu_work_attempt_admissions WHERE task_id = %s LIMIT 1",
                    (task_id,),
                )
                if await cur.fetchone() is not None:
                    raise WorkAttemptExecutionClaimLost(
                        "Admitted work attempts require claim-fenced lease renewal."
                    )
                lease_expires_at = now + timedelta(seconds=extend_seconds)
                await cur.execute(
                    f"""
                    UPDATE cayu_tasks
                    SET lease_expires_at = %s,
                        updated_at = %s
                    WHERE id = %s AND worker_id = %s
                      AND interrupted_handoff_id IS NOT DISTINCT FROM %s
                      AND status IN (%s, %s)
                      AND lease_expires_at = %s AND lease_expires_at > %s
                    RETURNING {pg_support.TASK_COLUMNS}
                    """,
                    (
                        lease_expires_at,
                        now,
                        task_id,
                        worker_id,
                        handoff_id,
                        str(TaskStatus.CLAIMED),
                        str(TaskStatus.RUNNING),
                        expected_lease,
                        now,
                    ),
                )
                row = await cur.fetchone()
                if row is None:
                    await self._raise_task_active_lease_error(
                        cur,
                        task_id,
                        worker_id,
                        now=now,
                    )
                assert row is not None
                updated = pg_support.task_from_row(row)
            await conn.commit()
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
        await self._ensure_ready()
        async with self._connection() as conn:
            async with conn.cursor() as cur:
                task = await self._load_task_locked(cur, task_id)
                await cur.execute(
                    "SELECT 1 FROM cayu_work_attempt_admissions WHERE task_id = %s LIMIT 1",
                    (task_id,),
                )
                if await cur.fetchone() is not None:
                    raise WorkAttemptExecutionClaimLost("Admitted work attempts cannot restart.")
                updated = _restarted_task(
                    task,
                    worker_id,
                    expected_lease,
                    claim_generation=claim_generation,
                    now=await self._database_now(cur),
                )
                if task.session_id is not None:
                    await cur.execute(
                        "INSERT INTO cayu_retired_task_sessions (session_id, task_id) VALUES (%s, %s)",
                        (task.session_id, task.id),
                    )
                await self._update_task_snapshot(cur, updated)
                await self._record_task_transition(cur, task, updated)
            await conn.commit()
        return updated.model_copy(deep=True)

    async def restart_abandoned_task(self, request: AbandonedTaskRestartRequest) -> Task:
        from cayu.tasks.restart import (
            _abandoned_restarted_task,
            copy_abandoned_task_restart_request,
        )

        request = copy_abandoned_task_restart_request(request)
        await self._ensure_ready()
        async with self._connection() as conn:
            async with conn.cursor() as cur:
                task = await self._load_task_locked(cur, request.task_id)
                await cur.execute(
                    "SELECT 1 FROM cayu_work_attempt_admissions WHERE task_id = %s LIMIT 1",
                    (request.task_id,),
                )
                if await cur.fetchone() is not None:
                    raise WorkAttemptExecutionClaimLost("Admitted work attempts cannot restart.")
                updated = _abandoned_restarted_task(
                    task,
                    request,
                    blocked=await self._locked_local_execution_blocked(cur, task),
                    now=await self._database_now(cur),
                )
                if updated is not task:
                    await self._update_task_snapshot(cur, updated)
                    await self._record_task_transition(cur, task, updated)
            await conn.commit()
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
        presented_lease = (
            None
            if lease_expires_at is None
            else normalize_utc_datetime(lease_expires_at, "lease_expires_at")
        )
        claim_generation = validate_claim_generation(claim_generation)

        await self._ensure_ready()
        async with self._connection() as conn:
            async with conn.cursor() as cur:
                task = await self._load_task_locked(cur, task_id)
                available_at = event_now = event = first_started_at = None
                fenced = False
                if defer_seconds is not None:
                    fenced = await self._locked_local_execution_blocked(cur, task)
                    key = task.invocation.event_retry_key
                    if key is not None:
                        await self._lock_verified_work_identity(cur, "retry-key", key)
                        event = await self._load_task_retry_key_row(cur, key)
                # Sample both clocks after the task, attempt and event lock waits.
                now = await self._database_now(cur)
                if fenced:
                    refuse_fenced_deferral(
                        task,
                        worker_id,
                        claim_generation,
                        self._clock() if self._clock_is_injected else now,
                        event,
                    )
                _ensure_owned_active_task_lease(task, worker_id, now=now)
                expected_lease = released_claim_lease(
                    task,
                    worker_id,
                    presented_lease,
                    claim_generation,
                    now=now,
                    message="Task release no longer owns the expected worker lease.",
                )
                await cur.execute(
                    "SELECT 1 FROM cayu_work_attempt_admissions WHERE task_id = %s LIMIT 1",
                    (task_id,),
                )
                if await cur.fetchone() is not None:
                    raise WorkAttemptExecutionClaimLost(
                        "Admitted work attempts release ownership through proposal publication."
                    )
                if defer_seconds is not None:
                    event_now = self._clock() if self._clock_is_injected else now
                    available_at = deferred_availability(
                        task,
                        claim_generation=claim_generation,
                        delay_seconds=defer_seconds,
                        now=event_now,
                        event=event,
                    )
                    # A plain release may undo a claim whose handler never ran.
                    first_started_at = task.first_started_at or task.started_at
                await cur.execute(
                    f"""
                    UPDATE cayu_tasks
                    SET status = %s,
                        status_reason = COALESCE(%s, status_reason),
                        worker_id = NULL,
                        lease_expires_at = NULL,
                        claim_generation = claim_generation + 1,
                        first_started_at = COALESCE(%s, first_started_at),
                        started_at = NULL,
                        available_at = COALESCE(%s, available_at),
                        updated_at = %s
                    WHERE id = %s AND worker_id = %s AND status = %s
                      AND session_id IS NULL
                      AND status_reason IS DISTINCT FROM %s
                      AND status_reason IS DISTINCT FROM %s
                      AND lease_expires_at = %s AND lease_expires_at > %s
                    RETURNING {pg_support.TASK_COLUMNS}
                    """,
                    (
                        str(TaskStatus.PENDING),
                        status_reason,
                        first_started_at,
                        available_at,
                        now,
                        task_id,
                        worker_id,
                        str(TaskStatus.CLAIMED),
                        _TASK_RETRY_CANCELLATION_REQUESTED_REASON,
                        _TASK_CANCELLATION_REQUESTED_REASON,
                        expected_lease,
                        now,
                    ),
                )
                row = await cur.fetchone()
                if row is None:
                    await self._raise_task_release_error(
                        cur,
                        task_id,
                        worker_id,
                        now=now,
                    )
                assert row is not None
                updated = pg_support.task_from_row(row)
                await self._record_task_transition(cur, task, updated, event_now=event_now)
            await conn.commit()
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
        presented_lease = (
            None
            if lease_expires_at is None
            else normalize_utc_datetime(lease_expires_at, "lease_expires_at")
        )
        claim_generation = validate_claim_generation(claim_generation)

        await self._ensure_ready()
        async with self._connection() as conn:
            async with conn.cursor() as cur:
                task = await self._load_task_locked(cur, task_id)
                now = await self._database_now(cur)
                _ensure_owned_active_task_lease(task, worker_id, now=now)
                expected_lease = released_claim_lease(
                    task,
                    worker_id,
                    presented_lease,
                    claim_generation,
                    now=now,
                    message="Attached-task release no longer owns the expected worker lease.",
                )
                if task.interrupted_handoff_id is not None:
                    raise TaskInterruptedHandoffConflict(
                        "Recovery-owned attached tasks must publish an interrupted handoff."
                    )
                await cur.execute(
                    "SELECT 1 FROM cayu_work_attempt_admissions WHERE task_id = %s LIMIT 1",
                    (task_id,),
                )
                if await cur.fetchone() is not None:
                    raise WorkAttemptExecutionClaimLost(
                        "Admitted work attempts release ownership through proposal publication."
                    )
                await cur.execute(
                    f"""
                    UPDATE cayu_tasks
                    SET worker_id = NULL,
                        lease_expires_at = NULL,
                        claim_generation = claim_generation + 1,
                        updated_at = %s
                    WHERE id = %s AND worker_id = %s AND status = %s
                      AND session_id IS NOT NULL
                      AND status_reason IS DISTINCT FROM %s
                      AND lease_expires_at = %s AND lease_expires_at > %s
                    RETURNING {pg_support.TASK_COLUMNS}
                    """,
                    (
                        now,
                        task_id,
                        worker_id,
                        str(TaskStatus.RUNNING),
                        _TASK_CANCELLATION_REQUESTED_REASON,
                        expected_lease,
                        now,
                    ),
                )
                row = await cur.fetchone()
                if row is None:
                    await self._raise_attached_task_worker_release_error(
                        cur,
                        task_id,
                        worker_id,
                        now=now,
                    )
                assert row is not None
                updated = pg_support.task_from_row(row)
            await conn.commit()
            return updated.model_copy(deep=True)

    async def reclaim_expired(
        self,
        *,
        query: TaskQuery | None = None,
        max_reclaims: int = 100,
    ) -> list[Task]:
        query = copy_task_query(query)
        _ensure_claim_query_supported(query)
        max_reclaims = _validate_task_positive_int(max_reclaims, "max_reclaims")
        if query.status is not None and query.status is not TaskStatus.CLAIMED:
            return []
        # Keep lazy schema reconciliation outside the mutation owner for the
        # same first-use cancellation contract as claim_task().
        await self._ensure_ready()
        connection_owner = _PostgresMutationConnectionOwner(
            self._pool,
            allowed_configure=self._postgres_mutation_allowed_configure,
        )
        return await self._await_owned_store_mutation(
            self._reclaim_expired_unowned(
                query=query,
                max_reclaims=max_reclaims,
                connection_owner=connection_owner,
            ),
            connection_owner=connection_owner,
        )

    async def _reclaim_expired_unowned(
        self,
        *,
        query: TaskQuery,
        max_reclaims: int = 100,
        connection_owner: _PostgresMutationConnectionOwner,
    ) -> list[Task]:
        clauses, params = self._task_filter_clauses(query)
        where_sql = " AND ".join(
            [
                "status = %s",
                "session_id IS NULL",
                "lease_expires_at IS NOT NULL",
                "lease_expires_at <= timing.now",
                "status_reason IS DISTINCT FROM %s",
                "status_reason IS DISTINCT FROM %s",
                "NOT EXISTS (SELECT 1 FROM cayu_local_execution_attempts AS attempt "
                "WHERE NOT attempt.retry_admissible AND ("
                "attempt.task_id = task.id OR (task.retry_series IS NOT NULL "
                "AND attempt.retry_series_id = task.retry_series->>'series_id')))",
                *clauses,
            ]
        )

        async with self._owned_store_connection(connection_owner) as conn:
            async with conn.cursor() as cur:
                from cayu.storage._postgres_task_graphs import (
                    TaskCandidateQuery,
                    select_graph_scopes,
                )

                (candidate_ids,) = await select_graph_scopes(
                    cur,
                    (
                        TaskCandidateQuery(
                            cast(
                                "LiteralString",
                                f"WITH timing AS MATERIALIZED (SELECT clock_timestamp() AS now) "
                                f"SELECT task.id FROM cayu_tasks AS task CROSS JOIN timing WHERE {where_sql} "
                                "ORDER BY task.lease_expires_at ASC, task.id ASC LIMIT %s",
                            ),
                            (
                                str(TaskStatus.CLAIMED),
                                _TASK_RETRY_CANCELLATION_REQUESTED_REASON,
                                _TASK_CANCELLATION_REQUESTED_REASON,
                                *params,
                                max_reclaims,
                            ),
                        ),
                    ),
                )
                await cur.execute(
                    cast(
                        "LiteralString",
                        f"""
                        WITH timing AS MATERIALIZED (
                            SELECT clock_timestamp() AS now
                        )
                        SELECT {_TASK_RETURNING_COLUMNS}, timing.now
                        FROM cayu_tasks AS task
                        CROSS JOIN timing
                        WHERE {where_sql} AND task.id = ANY(%s)
                        ORDER BY task.lease_expires_at ASC, task.id ASC
                        FOR UPDATE OF task SKIP LOCKED
                        LIMIT %s
                        """,
                    ),
                    [
                        str(TaskStatus.CLAIMED),
                        _TASK_RETRY_CANCELLATION_REQUESTED_REASON,
                        _TASK_CANCELLATION_REQUESTED_REASON,
                        *params,
                        list(candidate_ids),
                        max_reclaims,
                    ],
                )
                rows = await cur.fetchall()
                expired = [pg_support.task_from_row(row) for row in rows]
                # Acquire scope locks in canonical order so a multi-row reclaim
                # cannot deadlock another reclaimer.  Every eligibility check is
                # then repeated in a new statement after any lock wait.
                tasks_by_scope = {
                    self._local_execution_retry_fence_scope(task): task for task in expired
                }
                for scope in sorted(tasks_by_scope):
                    await self._lock_local_execution_retry_fence(
                        cur,
                        tasks_by_scope[scope],
                    )
                fenced = any(
                    [await self._local_execution_attempt_fences_task(cur, task) for task in expired]
                )
                reclaimed: list[Task] = []
                if not fenced:
                    # Transitions retain shared event-budget locks until commit.
                    # Prelock them in canonical order across filtered batches.
                    event_keys = {
                        task.invocation.event_retry_key
                        for task in expired
                        if task.invocation.event_retry_key is not None
                    }
                    for event_key in sorted(event_keys):
                        await self._lock_verified_work_identity(cur, "retry-key", event_key)
                    now = rows[0][-1] if rows else None
                    for task in expired:
                        assert now is not None
                        if task.started_at is not None:
                            # The lost holder no longer owns the claim it may still drain.
                            updated = _reclaim_dispatched_task(task, updated_at=now)
                        else:
                            updated = task.model_copy(
                                update={
                                    "status": TaskStatus.PENDING,
                                    "worker_id": None,
                                    "lease_expires_at": None,
                                    "claim_generation": task.claim_generation + 1,
                                    "updated_at": now,
                                }
                            )
                            reclaimed.append(updated)
                        await self._update_task_snapshot(cur, updated)
                        await self._record_task_transition(cur, task, updated)
            if fenced:
                # Roll back every row selected by this batch.  A later reclaim
                # starts from a fresh snapshot and can still settle unrelated
                # expired tasks without ever publishing a stale retry window.
                await conn.rollback()
                return []
            await conn.commit()
        return TaskReclaimResult(
            (task.model_copy(deep=True) for task in reclaimed),
            processed_count=len(expired),
        )

    # -- internal helpers -------------------------------------------------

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
        await self._ensure_ready()
        async with self._connection() as conn:
            async with conn.cursor() as cur:
                prior = await self._load_task_locked(cur, task_id)
                await cur.execute(
                    "SELECT 1 FROM cayu_work_attempt_admissions WHERE task_id = %s LIMIT 1",
                    (task_id,),
                )
                if await cur.fetchone() is not None:
                    raise WorkAttemptExecutionClaimLost(
                        "Admitted work attempts cannot use ordinary task holds."
                    )
                _ensure_can_hold_task(prior, status)
                now = await self._database_now(cur)
                # The fence texts are a fence only on a claimed or running task;
                # on a held one they are the caller's reason.
                await cur.execute(
                    f"""
                    UPDATE cayu_tasks
                    SET status = %s,
                        status_reason = %s,
                        status_payload = %s,
                        worker_id = NULL,
                        lease_expires_at = NULL,
                        updated_at = %s
                    WHERE id = %s
                      AND (
                        status = %s
                        OR status = %s
                        OR status = %s
                        OR status = %s
                        OR status = %s
                        OR (status = %s AND session_id IS NULL)
                        OR status IN ('waiting_dependencies', 'waiting_group')
                      )
                      AND (
                        status NOT IN (%s, %s)
                        OR (
                          status_reason IS DISTINCT FROM %s
                          AND status_reason IS DISTINCT FROM %s
                        )
                      )
                    RETURNING {pg_support.TASK_COLUMNS}
                    """,
                    (
                        str(status),
                        reason,
                        None if payload is None else pg_support._dumps(payload),
                        now,
                        task_id,
                        str(TaskStatus.PENDING),
                        str(TaskStatus.CLAIMED),
                        str(TaskStatus.PAUSED),
                        str(TaskStatus.BLOCKED),
                        str(TaskStatus.NEEDS_ATTENTION),
                        str(TaskStatus.RUNNING),
                        str(TaskStatus.CLAIMED),
                        str(TaskStatus.RUNNING),
                        _TASK_RETRY_CANCELLATION_REQUESTED_REASON,
                        _TASK_CANCELLATION_REQUESTED_REASON,
                    ),
                )
                row = await cur.fetchone()
                if row is None:
                    task = await self._require_task(cur, task_id)
                    _ensure_can_hold_task(task, status)
                    raise ValueError(f"Task {task.id} cannot transition to {status}")
                updated = pg_support.task_from_row(row)
                await self._record_task_transition(cur, prior, updated)
            await conn.commit()
            return updated.model_copy(deep=True)

    async def _finish_task(
        self,
        task_id: str,
        status: TaskStatus,
        *,
        result: dict[str, Any] | None,
        error: dict[str, Any] | None,
        worker_id: str | None = None,
        handoff_id: str | None = None,
        expected_lease_expires_at: datetime | None = None,
        claim_generation: int | None = None,
        request_claimed_cancellation: bool = False,
    ) -> Task:
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> Task:
            del conn
            await self._lock_verified_work_task(cur, task_id)
            prior = await self._load_task_locked(cur, task_id)
            if prior.schedule is not None and status is TaskStatus.CANCELLED and worker_id is None:
                raise TaskScheduleConflict("Managed cancellation requires its schedule revision.")
            updated = await self._finish_task_in_transaction(
                cur,
                task_id,
                status,
                result=result,
                error=error,
                worker_id=worker_id,
                handoff_id=handoff_id,
                expected_lease_expires_at=expected_lease_expires_at,
                claim_generation=claim_generation,
                request_claimed_cancellation=request_claimed_cancellation,
            )
            await self._record_task_transition(cur, prior, updated)
            return updated

        return await self._run_owned_mutation(operation)

    async def _finish_task_in_transaction(
        self,
        cur: Any,
        task_id: str,
        status: TaskStatus,
        *,
        result: dict[str, Any] | None,
        error: dict[str, Any] | None,
        worker_id: str | None = None,
        handoff_id: str | None = None,
        expected_lease_expires_at: datetime | None = None,
        claim_generation: int | None = None,
        request_claimed_cancellation: bool = False,
    ) -> Task:
        if expected_lease_expires_at is not None:
            expected_lease_expires_at = normalize_utc_datetime(
                expected_lease_expires_at,
                "lease_expires_at",
            )
        # When a worker_id is given, only terminalize if that worker still owns an active
        # lease — a worker that lost its lease must not clobber a task another has reclaimed.
        owner_clause = ""
        owner_params: list[Any] = []
        effective_handoff_id = handoff_id
        if worker_id is not None:
            owner_clause = (
                "\n                      AND worker_id = %s"
                "\n                      AND lease_expires_at IS NOT NULL AND lease_expires_at > %s"
                "\n                      AND interrupted_handoff_id IS NOT DISTINCT FROM %s"
            )
        task = await self._load_task_locked(cur, task_id)
        now = await self._database_now(cur)
        if worker_id is not None and claim_generation is not None:
            # The generation decides; the write is bound to this locked row's claim.
            ensure_claim_fence(
                task,
                TaskClaimFence(worker_id, claim_generation),
                now=now,
                require_live=not request_claimed_cancellation,
            )
            expected_lease_expires_at = task.lease_expires_at
            handoff_id = task.interrupted_handoff_id
        if (
            worker_id is not None
            and expected_lease_expires_at is not None
            and (task.worker_id != worker_id or task.lease_expires_at != expected_lease_expires_at)
        ):
            raise TaskClaimLost("Task terminalization no longer owns the expected worker lease.")
        await cur.execute(
            "SELECT 1 FROM cayu_work_attempt_admissions WHERE task_id = %s LIMIT 1",
            (task_id,),
        )
        if await cur.fetchone() is not None:
            raise WorkAttemptExecutionClaimLost(
                "Admitted work attempts cannot use ordinary terminalization."
            )
        verified_work_support.require_contracted_completion_authority(task, status)
        if request_claimed_cancellation and (
            _task_cancellation_requested(task) or _task_retry_cancellation_requested(task)
        ):
            return task.model_copy(deep=True)
        if worker_id is not None:
            if not (request_claimed_cancellation and task.started_at is not None):
                _ensure_owned_active_task_lease(task, worker_id, now=now)
            effective_handoff_id = (
                task.interrupted_handoff_id if request_claimed_cancellation else handoff_id
            )
            _ensure_task_handoff_authority(task, effective_handoff_id)
            owner_params = [worker_id, now, effective_handoff_id]
        cancellation = None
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
                await cur.execute(
                    f"""
                    UPDATE cayu_tasks
                    SET status_reason = %s, status_payload = %s, updated_at = %s
                    WHERE id = %s AND status IN (%s, %s)
                    RETURNING {pg_support.TASK_COLUMNS}
                    """,
                    (
                        cancellation_requested.status_reason,
                        pg_support._dumps(cancellation_requested.status_payload),
                        cancellation_requested.updated_at,
                        task_id,
                        str(TaskStatus.CLAIMED),
                        str(TaskStatus.RUNNING),
                    ),
                )
                row = await cur.fetchone()
                if row is None:
                    raise TaskTerminalizationConflict(
                        "Task retry cancellation lost active ownership."
                    )
                updated = pg_support.task_from_row(row)
                return updated.model_copy(deep=True)
            cancellation = _cancelled_task_retry_settlement(
                task,
                error=error,
                committed_at=now,
            )
            terminal_task = cancellation.task
        elif (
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
            await cur.execute(
                f"""
                UPDATE cayu_tasks
                SET status_reason = %s, status_payload = %s, updated_at = %s
                WHERE id = %s AND status IN (%s, %s)
                RETURNING {pg_support.TASK_COLUMNS}
                """,
                (
                    cancellation_requested.status_reason,
                    pg_support._dumps(cancellation_requested.status_payload),
                    cancellation_requested.updated_at,
                    task_id,
                    str(TaskStatus.CLAIMED),
                    str(TaskStatus.RUNNING),
                ),
            )
            row = await cur.fetchone()
            if row is None:
                raise TaskTerminalizationConflict("Task cancellation lost active ownership.")
            updated = pg_support.task_from_row(row)
            return updated.model_copy(deep=True)
        else:
            if _task_cancellation_requested(task):
                raise TaskTerminalizationConflict(
                    "Task cancellation is still draining under its current owner."
                )
            terminal_task = task.model_copy(
                update={
                    "status": status,
                    "status_reason": None,
                    "status_payload": None,
                    "result": result,
                    "error": error,
                    "started_at": (
                        task.started_at
                        if status is TaskStatus.CANCELLED
                        else (task.started_at or now)
                    ),
                    "completed_at": now,
                    "updated_at": now,
                    "interrupted_handoff_id": None,
                }
            )
        await cur.execute(
            f"""
            UPDATE cayu_tasks
            SET status = %s,
                status_reason = %s,
                status_payload = %s,
                result = %s,
                error = %s,
                worker_id = NULL,
                lease_expires_at = NULL,
                interrupted_handoff_id = NULL,
                started_at = COALESCE(started_at, %s),
                completed_at = %s,
                updated_at = %s,
                retry_series = %s
            WHERE id = %s
              AND status NOT IN (%s, %s, %s){owner_clause}
            """,
            (
                str(status),
                terminal_task.status_reason,
                (
                    None
                    if terminal_task.status_payload is None
                    else pg_support._dumps(terminal_task.status_payload)
                ),
                None if terminal_task.result is None else pg_support._dumps(terminal_task.result),
                None if terminal_task.error is None else pg_support._dumps(terminal_task.error),
                terminal_task.started_at,
                terminal_task.completed_at,
                terminal_task.updated_at,
                (
                    None
                    if terminal_task.retry_series is None
                    else pg_support._dumps(terminal_task.retry_series.model_dump(mode="json"))
                ),
                task_id,
                str(TaskStatus.COMPLETED),
                str(TaskStatus.FAILED),
                str(TaskStatus.CANCELLED),
                *owner_params,
            ),
        )
        if cur.rowcount != 1:
            if worker_id is not None:
                await self._raise_task_active_lease_error(
                    cur,
                    task_id,
                    worker_id,
                    now=now,
                )
                current = await self._require_task(cur, task_id)
                _ensure_task_handoff_authority(current, effective_handoff_id)
            task = await self._require_task(cur, task_id)
            _ensure_can_transition(task, status)
            raise ValueError(f"Task {task.id} cannot transition from {task.status}")
        if cancellation is not None:
            await cur.execute(
                "INSERT INTO cayu_task_retry_settlements "
                "(task_id, idempotency_key, request_sha256, receipt_json, committed_at) "
                "VALUES (%s, %s, %s, %s, %s)",
                (
                    cancellation.task_id,
                    cancellation.idempotency_key,
                    cancellation.request_sha256,
                    pg_support._dumps(cancellation.model_dump(mode="json")),
                    cancellation.committed_at,
                ),
            )
        updated = await self._require_task(cur, task_id)
        return updated.model_copy(deep=True)

    async def _load_task(self, cur: Any, task_id: str) -> Task | None:
        await cur.execute(
            f"SELECT {pg_support.TASK_COLUMNS} FROM cayu_tasks WHERE id = %s",
            (task_id,),
        )
        row = await cur.fetchone()
        if row is None:
            return None
        return pg_support.task_from_row(row)

    async def _require_task(self, cur: Any, task_id: str) -> Task:
        task = await self._load_task(cur, task_id)
        from cayu.tasks.access import require_mutation

        require_mutation(task)
        if task is None:
            raise KeyError(f"Task not found: {task_id}")
        return task

    def _task_filter_clauses(self, query: TaskQuery) -> tuple[list[str], list[object]]:
        clauses: list[str] = []
        params: list[object] = []
        if query._pass_over_ids:
            clauses.append("id != ALL(%s)")
            params.append(sorted(query._pass_over_ids))
        if query.has_work_contract is not None:
            clauses.append(
                "work_contract IS NOT NULL" if query.has_work_contract else "work_contract IS NULL"
            )
        types = task_query_types(query)
        if types is not None:
            clauses.append(f"type IN ({', '.join(['%s'] * len(types))})")
            params.extend(types)
        if query.session_id is not None:
            clauses.append("session_id = %s")
            params.append(query.session_id)
        if query.parent_task_id is not None:
            clauses.append("parent_task_id = %s")
            params.append(query.parent_task_id)
        if query.assigned_agent_name is not None:
            clauses.append("assigned_agent_name = %s")
            params.append(query.assigned_agent_name)
        _append_label_clauses(query, clauses, params)
        return clauses, params

    async def _raise_task_active_lease_error(
        self,
        cur: Any,
        task_id: str,
        worker_id: str,
        *,
        now: datetime,
    ) -> None:
        task = await self._require_task(cur, task_id)
        _ensure_owned_active_task_lease(task, worker_id, now=now)
        raise RuntimeError(f"Task {task.id} active-lease mutation did not update a row.")

    async def _raise_task_release_error(
        self,
        cur: Any,
        task_id: str,
        worker_id: str,
        *,
        now: datetime,
    ) -> None:
        task = await self._require_task(cur, task_id)
        _ensure_owned_active_task_lease(task, worker_id, now=now)
        if task.session_id is not None:
            raise ValueError(f"Task {task.id} is already attached to session {task.session_id}.")
        if task.status is not TaskStatus.CLAIMED:
            raise ValueError(f"Task {task.id} is not claimed.")
        if task.status_reason in {
            _TASK_RETRY_CANCELLATION_REQUESTED_REASON,
            _TASK_CANCELLATION_REQUESTED_REASON,
        }:
            raise TaskTerminalizationConflict(
                "Task cancellation is still draining under its current owner."
            )
        raise RuntimeError(f"Task {task.id} active claim could not be released.")

    async def _raise_attached_task_worker_release_error(
        self,
        cur: Any,
        task_id: str,
        worker_id: str,
        *,
        now: datetime,
    ) -> None:
        task = await self._require_task(cur, task_id)
        _ensure_owned_active_task_lease(task, worker_id, now=now)
        if task.status is not TaskStatus.RUNNING:
            raise ValueError(f"Task {task.id} is not running.")
        if task.session_id is None:
            raise ValueError(f"Task {task.id} is not attached to a session.")
        if _task_cancellation_requested(task):
            raise TaskTerminalizationConflict(
                "Task cancellation is still draining under its current owner."
            )
        raise RuntimeError(f"Task {task.id} active attached claim could not be released.")

    async def _raise_task_claim_attach_error(
        self,
        cur: Any,
        task_id: str,
        worker_id: str,
        *,
        now: datetime,
    ) -> None:
        task = await self._require_task(cur, task_id)
        _raise_task_claim_attach_error(task, worker_id, now=now)


def _postgres_task_terminalization_receipt(
    *,
    task_id: str,
    idempotency_key: str,
    row: Any,
) -> TaskTerminalizationReceipt:
    try:
        return TaskTerminalizationReceipt(
            task_id=task_id,
            idempotency_key=idempotency_key,
            request_sha256=row[0],
            worker_id=row[1],
            kind=row[2],
            task=Task.model_validate(pg_support._json_obj(row[3])),
            committed_at=pg_support.to_utc(row[4]),
        )
    except Exception as exc:
        raise TaskTerminalizationConflict("Task terminalization receipt is malformed.") from exc


_POSTGRES_UNPARKED_HANDOFF_SQL = (
    "AND NOT EXISTS (SELECT 1 FROM cayu_task_interrupted_handoff_receipts AS parked "
    "WHERE parked.task_id = task.id "
    "AND parked.handoff_id = task.interrupted_handoff_id "
    "AND parked.request_json ? 'parked')"
)


def _postgres_interrupted_task_handoff_receipt(
    *,
    task_id: str,
    handoff_id: str,
    row: Any,
) -> TaskInterruptedHandoffReceipt:
    try:
        receipt = TaskInterruptedHandoffReceipt(
            request=TaskInterruptedHandoffRequest.model_validate(pg_support._json_obj(row[1])),
            request_sha256=row[0],
            task=Task.model_validate(pg_support._json_obj(row[2])),
            committed_at=pg_support.to_utc(row[3]),
        )
        if receipt.request.task_id != task_id or receipt.request.handoff_id != handoff_id:
            raise ValueError("Interrupted-task handoff receipt conflicts with its storage key.")
        return receipt
    except Exception as exc:
        raise TaskInterruptedHandoffConflict(
            "Interrupted-task handoff receipt is malformed."
        ) from exc


def _validate_task_positive_int(value: int, field_name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{field_name} must be an integer.")
    if value < 1:
        raise ValueError(f"{field_name} must be >= 1.")
    return value
