"""PostgreSQL implementation of the durable verified-work task lifecycle."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeVar

from psycopg import AsyncConnection as PsycopgAsyncConnection
from psycopg import AsyncCursor
from psycopg.errors import DeadlockDetected, LockNotAvailable
from psycopg.rows import tuple_row
from psycopg_pool import AsyncConnectionPool

from cayu._clock import normalize_utc_datetime
from cayu._validation import require_durable_clean_nonblank as require_clean_nonblank
from cayu.runtime._work_attempt_lifecycle_policy import (
    plan_work_attempt_execution_entry,
    plan_work_attempt_execution_stop,
    plan_work_attempt_lifecycle_settlement,
    plan_work_attempt_preparation_hold,
)
from cayu.runtime.work_attempt_lifecycle import (
    WorkAttemptLifecycleSettlement,
    WorkAttemptPreparationHold,
    copy_work_attempt_lifecycle_settlement,
    copy_work_attempt_preparation_hold,
    work_attempt_lifecycle_settlement_sha256,
    work_attempt_preparation_hold_sha256,
)
from cayu.storage import _postgres_support as pg_support
from cayu.storage._phase_timing import PostgresTimingScope, timed_postgres_connection
from cayu.tasks import _verified_work_policy as verified_work_support
from cayu.tasks._lifecycle import (
    _ensure_exact_owned_active_task_lease,
    work_attempt_claim_execution,
)
from cayu.tasks._scheduling import admitted_schedule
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
from cayu.tasks.completion_evaluations import (
    CompletionEvaluationRun,
    CompletionEvaluationRunRequest,
    CompletionEvaluationSettlementRequest,
    completion_evaluation_run_document,
    completion_evaluation_run_from_document,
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
    completion_verifier_dispatch_document,
    completion_verifier_dispatch_from_document,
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
    completion_verifier_profile_record_from_document,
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
    work_attempt_request_sha256,
)
from cayu.tasks.creation import (
    _task_invocation_for_attachment,
    _task_session_instance_for_attachment,
)
from cayu.tasks.queries import TaskAggregateFilter, TaskQuery, _work_attempt_discovery_query
from cayu.tasks.records import Task, TaskClaimLost, TaskStatus, copy_task
from cayu.tasks.topology import TaskTopologyInconsistent
from cayu.tasks.work_receipts import (
    CompletionDecisionApplicationReceipt,
    WorkAttemptLifecycleReceipt,
    WorkAttemptPreparationHoldReceipt,
)

_T = TypeVar("_T")
_POSTGRES_MUTATION_CANCELLATION_GRACE_SECONDS = 1.0
_POSTGRES_MUTATION_UNWIND_GRACE_SECONDS = 1.0
_RETAINED_POSTGRES_MUTATION_TASKS: set[asyncio.Task[Any]] = set()
_POSTGRES_CONNECTION_BEHAVIOR_KWARGS = frozenset(("context", "cursor_factory", "row_factory"))


def _require_quiescent_postgres_mutation_pool(
    pool: Any,
    *,
    allowed_configure: Any = None,
    boundary_name: str = "verified-work",
) -> None:
    """Authenticate the driver behavior used by bounded mutation settlement."""

    boundary = f"Postgres {boundary_name} mutations"
    if type(pool) is not AsyncConnectionPool:
        raise TypeError(f"{boundary} require the built-in AsyncConnectionPool implementation.")
    if pool.connection_class is not PsycopgAsyncConnection:
        raise TypeError(f"{boundary} require the built-in psycopg AsyncConnection implementation.")
    if pool._configure is not allowed_configure:
        raise TypeError(f"{boundary} do not accept an unverified pool configure callback.")
    if pool._check is not None and pool._check is not AsyncConnectionPool.check_connection:
        raise TypeError(f"{boundary} do not accept an unverified pool check callback.")
    if pool._reset is not None:
        raise TypeError(f"{boundary} do not accept a pool reset callback.")
    if pool._reconnect_failed is not None:
        raise TypeError(f"{boundary} do not accept a pool reconnect callback.")
    if type(pool.conninfo) is not str:
        raise TypeError(f"{boundary} require a static pool connection string.")
    kwargs = pool.kwargs
    if kwargs is not None:
        if type(kwargs) is not dict:
            raise TypeError(f"{boundary} require static pool connection options.")
        if _POSTGRES_CONNECTION_BEHAVIOR_KWARGS.intersection(kwargs):
            raise TypeError(f"{boundary} do not accept connection behavior factories in options.")
        if kwargs.get("autocommit", False) is not False:
            raise TypeError(f"{boundary} require transactional connections.")


def _require_quiescent_postgres_mutation_connection(
    connection: Any,
    *,
    boundary_name: str = "verified-work",
) -> None:
    """Verify that checkout preserved the pool's authenticated connection type."""

    boundary = f"Postgres {boundary_name} mutation checkout"
    if type(connection) is not PsycopgAsyncConnection:
        raise TypeError(f"{boundary} returned an unsupported connection implementation.")
    if connection.autocommit is not False:
        raise TypeError(f"{boundary} returned an autocommit connection.")
    if connection.cursor_factory is not AsyncCursor or connection.row_factory is not tuple_row:
        raise TypeError(f"{boundary} returned unsupported cursor behavior.")


class _PostgresMutationOwnerCancellation:
    """Private marker for cancellation injected into the mutation owner."""


_POSTGRES_MUTATION_OWNER_CANCELLATION = _PostgresMutationOwnerCancellation()


class _PostgresMutationConnectionOwner:
    """Keep exact mutation authority reachable and synchronously revocable."""

    def __init__(self, pool: Any, *, allowed_configure: Any = None) -> None:
        _require_quiescent_postgres_mutation_pool(
            pool,
            allowed_configure=allowed_configure,
        )
        self.connection: Any | None = None
        self._revoked = False

    def acquire(self, connection: Any) -> None:
        if self.connection is not None:
            raise RuntimeError("Postgres mutation already owns a connection.")
        if self._revoked:
            _abort_postgres_connection(connection)
            raise RuntimeError("Cancelled Postgres mutation cannot acquire new authority.")
        _require_quiescent_postgres_mutation_connection(connection)
        if not callable(getattr(getattr(connection, "pgconn", None), "finish", None)):
            raise TypeError("Postgres mutation connections must expose psycopg pgconn.finish().")
        self.connection = connection

    def release(self, connection: Any) -> None:
        if self.connection is connection:
            self.connection = None

    def revoke(self) -> tuple[BaseException, ...]:
        """Fence future acquisition and synchronously abort current DB authority."""

        self._revoked = True
        connection = self.connection
        if connection is None or connection.closed:
            return ()
        try:
            _abort_postgres_connection(connection)
        except BaseException as failure:
            failure.__context__ = None
            return (failure,)
        return ()

    @property
    def revocation_is_proven(self) -> bool:
        connection = self.connection
        return connection is None or connection.closed


def _abort_postgres_connection(connection: Any) -> None:
    """Synchronously revoke one checked-out psycopg connection's authority."""

    if connection.closed:
        return
    finish = getattr(getattr(connection, "pgconn", None), "finish", None)
    if not callable(finish):
        raise TypeError("Postgres mutation connection cannot be synchronously aborted.")
    finish()
    if not connection.closed:
        raise RuntimeError("Postgres mutation connection remained open after abort.")


def _without_injected_owner_cancellation(
    failure: BaseException,
) -> BaseException | None:
    """Remove only the cancellation propagated from the public caller."""

    if isinstance(failure, asyncio.CancelledError):
        if len(failure.args) == 1 and failure.args[0] is _POSTGRES_MUTATION_OWNER_CANCELLATION:
            return None
        return failure
    if isinstance(failure, BaseExceptionGroup):
        remaining = tuple(
            retained
            for child in failure.exceptions
            if (retained := _without_injected_owner_cancellation(child)) is not None
        )
        return None if not remaining else failure.derive(remaining)
    return failure


def _ordered_postgres_mutation_failure(
    failures: list[BaseException],
) -> BaseException | None:
    if not failures:
        return None
    if len(failures) == 1:
        return failures[0]
    return BaseExceptionGroup(
        "Postgres mutation cancellation encountered settlement failures",
        failures,
    )


def _retain_postgres_mutation_task(task: asyncio.Task[Any]) -> None:
    """Keep a closed-connection owner alive until its Python cleanup settles."""

    _RETAINED_POSTGRES_MUTATION_TASKS.add(task)

    def consume(completed: asyncio.Task[Any]) -> None:
        _RETAINED_POSTGRES_MUTATION_TASKS.discard(completed)
        with suppress(BaseException):
            completed.exception()

    task.add_done_callback(consume)


async def _wait_for_postgres_mutation_task(
    task: asyncio.Task[Any],
    *,
    timeout_seconds: float,
) -> bool:
    """Wait to one fixed deadline without losing repeated caller cancellation."""

    deadline = asyncio.get_running_loop().time() + timeout_seconds
    while not task.done():
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            return False
        try:
            done, _ = await asyncio.wait((task,), timeout=remaining)
        except asyncio.CancelledError:
            # The first cancellation remains authoritative in the caller. A
            # repeated delivery must not extend the settlement deadline.
            continue
        if task in done:
            return True
    return True


def _json_document(value: object) -> object:
    return json.loads(value) if isinstance(value, str) else value


class PostgresMutationMixin:
    """Own transactional dispatch, bounded cancellation and connection revocation."""

    if TYPE_CHECKING:
        _pool: Any
        _postgres_mutation_allowed_configure: Any

    async def _await_owned_store_mutation(
        self,
        operation: Coroutine[Any, Any, _T],
        *,
        connection_owner: _PostgresMutationConnectionOwner,
    ) -> _T:
        """Bound cancellation while retaining exact database mutation ownership."""

        owner = asyncio.create_task(operation, name="cayu-postgres-store-mutation")
        cancellation: asyncio.CancelledError | None = None
        settlement_failures: list[BaseException] = []
        while not owner.done():
            try:
                await asyncio.wait((owner,))
            except asyncio.CancelledError as exc:
                if cancellation is None:
                    cancellation = exc
                    owner.cancel(_POSTGRES_MUTATION_OWNER_CANCELLATION)
                    settled = await _wait_for_postgres_mutation_task(
                        owner,
                        timeout_seconds=_POSTGRES_MUTATION_CANCELLATION_GRACE_SECONDS,
                    )
                    if settled:
                        break

                    settlement_failures.extend(connection_owner.revoke())
                    settled = await _wait_for_postgres_mutation_task(
                        owner,
                        timeout_seconds=_POSTGRES_MUTATION_UNWIND_GRACE_SECONDS,
                    )
                    if not settled:
                        if not connection_owner.revocation_is_proven:
                            # A broken extension boundary left live database
                            # authority. Fail closed and keep ownership until
                            # the operation itself proves settlement.
                            while not owner.done():
                                try:
                                    await asyncio.wait((owner,))
                                except asyncio.CancelledError:
                                    continue
                        else:
                            _retain_postgres_mutation_task(owner)
                            settlement_failures.append(
                                TimeoutError(
                                    "Postgres mutation did not finish Python cleanup "
                                    "after its database authority was revoked."
                                )
                            )
                    break

        if owner.done():
            try:
                owner.result()
            except BaseException as failure:
                if cancellation is None:
                    raise
                retained = _without_injected_owner_cancellation(failure)
                if retained is not None:
                    settlement_failures.insert(0, retained)
        if cancellation is not None:
            cause = _ordered_postgres_mutation_failure(settlement_failures)
            if cause is not None:
                raise cancellation from cause
            raise cancellation
        assert owner.done()
        return owner.result()

    @asynccontextmanager
    async def _owned_store_connection(
        self,
        connection_owner: _PostgresMutationConnectionOwner,
    ) -> AsyncIterator[Any]:
        """Keep the checked-out connection reachable through pool return."""

        connection: Any | None = None
        try:
            async with PostgresTimingScope(
                self._pool.connection(), raw=True
            ) as checked_out_connection:
                connection = checked_out_connection
                connection_owner.acquire(connection)
                # Key admission rechecks require a fresh statement snapshot,
                # including behind transaction pools and nondefault DB roles.
                await connection.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
                if getattr(self, "_read_only", False):
                    await connection.execute("SET TRANSACTION READ ONLY")
                yield timed_postgres_connection(connection)
        finally:
            if connection is not None:
                connection_owner.release(connection)

    async def _run_owned_mutation(
        self,
        operation: Callable[[Any, Any], Coroutine[Any, Any, _T]],
    ) -> _T:
        """Defer caller cancellation until the owned DB transaction settles."""

        connection_owner = _PostgresMutationConnectionOwner(
            self._pool,
            allowed_configure=getattr(
                self,
                "_postgres_mutation_allowed_configure",
                None,
            ),
        )

        async def transact() -> _T:
            async with self._owned_store_connection(connection_owner) as conn:
                try:
                    async with conn.cursor() as cur:
                        result = await operation(conn, cur)
                    await conn.commit()
                    return result
                except BaseException as primary:
                    try:
                        await conn.rollback()
                    except BaseException as rollback_failure:
                        rollback_failure.__context__ = None
                        failures = [primary, rollback_failure]
                        try:
                            # AsyncConnection.close() may return a connection to
                            # a close_returns pool. Revoke the libpq authority
                            # directly so the enclosing pool context owns the
                            # only return and must discard this connection.
                            _abort_postgres_connection(conn)
                        except BaseException as abort_failure:
                            abort_failure.__context__ = None
                            failures.append(abort_failure)
                        raise BaseExceptionGroup(
                            "Postgres mutation transaction failed and rollback could not be proven",
                            failures,
                        ) from None
                    raise

        return await self._await_owned_store_mutation(
            transact(),
            connection_owner=connection_owner,
        )


class PostgresVerifiedWorkMixin(PostgresMutationMixin):
    """Transactional verified-work behavior mixed into ``PostgresTaskStore``."""

    verified_work_mutations_are_cancellation_quiescent: ClassVar[bool] = True

    if TYPE_CHECKING:
        _clock_is_injected: bool
        _clock: Callable[[], datetime]

        async def _ensure_ready(self) -> None: ...

        async def _claim_concurrency_key(self, cur: Any, task: Task) -> bool: ...
        async def _lock_concurrency_key_for_renewal(self, cur: Any, task_id: str) -> None: ...
        async def _concurrency_key_available(self, cur: Any, task: Task) -> bool: ...

        async def _record_task_transition(
            self,
            cur: Any,
            prior: Task | None,
            current: Task,
            *,
            operation_id: str | None = None,
            settled_execution: Task | None = None,
        ) -> None: ...

        def _task_filter_clauses(self, query: TaskQuery) -> tuple[list[str], list[object]]: ...

    async def _database_now(self, cur: Any) -> datetime:
        # Lease authority must be evaluated after any preceding row-lock wait.
        # ``transaction_timestamp()`` is frozen before that wait and can make an
        # already-expired worker or verifier appear live under contention.
        await cur.execute("SELECT clock_timestamp()")
        row = await cur.fetchone()
        if row is None:
            raise RuntimeError("Postgres did not return a current database timestamp.")
        return pg_support.to_utc(row[0])

    async def _lock_verified_work_identity(
        self,
        cur: Any,
        namespace: str,
        identity: str,
    ) -> None:
        """Serialize one bounded verified-work identity for this transaction."""

        await cur.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 449))",
            (f"cayu:verified-work:{namespace}:{identity}",),
        )

    async def _lock_verified_work_task(self, cur: Any, task_id: str) -> None:
        """Give every mutation for one task the same first authority lock."""

        from cayu.storage._postgres_task_graphs import lock_task_graphs

        await lock_task_graphs(cur, (task_id,))

        await self._lock_verified_work_identity(cur, "task", task_id)

    async def _verified_evidence_now(self, cur: Any) -> datetime:
        if self._clock_is_injected:
            return self._clock()
        return await self._database_now(cur)

    async def _verified_lease_now(self, cur: Any) -> datetime:
        return await self._database_now(cur)

    async def _load_work_contract_row(
        self,
        cur: Any,
        reference: WorkContractRef,
        *,
        for_update: bool = False,
    ) -> WorkContract | None:
        await cur.execute(
            "SELECT contract_id, version, fingerprint, contract_json "
            "FROM cayu_work_contracts WHERE contract_id = %s AND version = %s"
            + (" FOR UPDATE" if for_update else ""),
            (reference.contract_id, reference.version),
        )
        row = await cur.fetchone()
        if row is None:
            return None
        contract = WorkContract.model_validate(_json_document(row[3]))
        if (
            contract.contract_id != row[0]
            or contract.version != row[1]
            or contract.fingerprint != row[2]
        ):
            raise WorkContractConflict(
                "Stored work-contract indexes conflict with canonical content."
            )
        return verified_work_support.require_contract_reference(contract, reference)

    async def _load_task_locked(self, cur: Any, task_id: str) -> Task:
        from cayu.storage._postgres_task_graphs import lock_task_graphs

        await lock_task_graphs(cur, (task_id,))
        await cur.execute(
            f"SELECT {pg_support.TASK_COLUMNS} FROM cayu_tasks WHERE id = %s FOR UPDATE",
            (task_id,),
        )
        row = await cur.fetchone()
        task = None if row is None else pg_support.task_from_row(row)
        from cayu.tasks.access import require_mutation

        require_mutation(task)
        if task is None:
            raise KeyError(f"Task not found: {task_id}")
        return task

    async def _load_attempt_row(
        self,
        cur: Any,
        attempt_id: str,
        *,
        for_update: bool = False,
    ) -> WorkAttempt | None:
        await cur.execute(
            "SELECT attempt_id, task_id, ordinal, request_sha256, started_at, attempt_json "
            "FROM cayu_work_attempts WHERE attempt_id = %s" + (" FOR UPDATE" if for_update else ""),
            (attempt_id,),
        )
        row = await cur.fetchone()
        if row is None:
            return None
        attempt = WorkAttempt.model_validate(_json_document(row[5]))
        if (
            attempt.attempt_id != row[0]
            or attempt.task_id != row[1]
            or attempt.ordinal != row[2]
            or attempt.request_sha256 != row[3]
            or attempt.started_at != pg_support.to_utc(row[4])
        ):
            raise WorkCompletionConflict(
                "Stored work-attempt indexes conflict with canonical content."
            )
        return attempt

    async def _load_work_attempt_admission_row(
        self,
        cur: Any,
        admission_id: str,
        *,
        for_update: bool = False,
    ) -> WorkAttemptAdmission | None:
        await cur.execute(
            "SELECT admission.admission_id, admission.attempt_id, admission.task_id, "
            "admission.session_id, admission.interaction_id, admission.state, "
            "admission.prepare_request_sha256, admission.current_claim_id, "
            "admission.current_generation, admission.lease_expires_at, "
            "admission.admission_json, claim.claim_id, claim.admission_id, "
            "claim.generation, claim.request_sha256, claim.lease_expires_at, "
            "claim.is_current, claim.claim_json "
            "FROM cayu_work_attempt_admissions AS admission "
            "LEFT JOIN cayu_work_attempt_execution_claims AS claim "
            "ON claim.admission_id = admission.admission_id AND claim.is_current "
            "WHERE admission.admission_id = %s"
            + (" FOR UPDATE OF admission" if for_update else ""),
            (admission_id,),
        )
        row = await cur.fetchone()
        if row is None:
            return None
        admission = WorkAttemptAdmission.model_validate(_json_document(row[10]))
        if (
            admission.admission_id != row[0]
            or admission.attempt_id != row[1]
            or admission.task_id != row[2]
            or admission.session_id != row[3]
            or admission.interaction_id != row[4]
            or admission.state.value != row[5]
            or admission.prepare_request_sha256 != row[6]
            or admission.claim.claim_id != row[7]
            or admission.claim.generation != row[8]
            or admission.claim.lease_expires_at != pg_support.to_utc(row[9])
        ):
            raise WorkAttemptAdmissionConflict(
                "Stored work-attempt admission indexes conflict with canonical content."
            )
        if row[17] is None:
            raise WorkAttemptAdmissionConflict(
                "Stored admission has no durable current execution claim."
            )
        durable_claim = WorkAttemptExecutionClaim.model_validate(_json_document(row[17]))
        if (
            durable_claim != admission.claim
            or durable_claim.claim_id != row[11]
            or durable_claim.admission_id != row[12]
            or durable_claim.generation != row[13]
            or durable_claim.request_sha256 != row[14]
            or durable_claim.lease_expires_at != pg_support.to_utc(row[15])
            or row[16] is not True
        ):
            raise WorkAttemptAdmissionConflict(
                "Stored execution-claim authority conflicts with its admission."
            )
        return admission

    async def _load_work_attempt_admission_for_attempt(
        self,
        cur: Any,
        attempt_id: str,
        *,
        for_update: bool = False,
    ) -> WorkAttemptAdmission | None:
        await cur.execute(
            "SELECT admission_id FROM cayu_work_attempt_admissions WHERE attempt_id = %s"
            + (" FOR UPDATE" if for_update else ""),
            (attempt_id,),
        )
        row = await cur.fetchone()
        return (
            None
            if row is None
            else await self._load_work_attempt_admission_row(
                cur,
                row[0],
                for_update=for_update,
            )
        )

    async def _load_work_attempt_execution_claim_row(
        self,
        cur: Any,
        claim_id: str,
    ) -> WorkAttemptExecutionClaim | None:
        await cur.execute(
            "SELECT claim_id, admission_id, generation, request_sha256, "
            "lease_expires_at, claim_json FROM cayu_work_attempt_execution_claims "
            "WHERE claim_id = %s",
            (claim_id,),
        )
        row = await cur.fetchone()
        if row is None:
            return None
        claim = WorkAttemptExecutionClaim.model_validate(_json_document(row[5]))
        if (
            claim.claim_id != row[0]
            or claim.admission_id != row[1]
            or claim.generation != row[2]
            or claim.request_sha256 != row[3]
            or claim.lease_expires_at != pg_support.to_utc(row[4])
        ):
            raise WorkAttemptAdmissionConflict(
                "Stored execution-claim indexes conflict with canonical content."
            )
        return claim

    async def _update_work_attempt_admission_row(
        self,
        cur: Any,
        admission: WorkAttemptAdmission,
    ) -> None:
        await cur.execute(
            "UPDATE cayu_work_attempt_admissions SET state = %s, current_claim_id = %s, "
            "current_generation = %s, lease_expires_at = %s, admission_json = %s "
            "WHERE admission_id = %s",
            (
                admission.state.value,
                admission.claim.claim_id,
                admission.claim.generation,
                admission.claim.lease_expires_at,
                json.dumps(admission.model_dump(mode="json", warnings=False)),
                admission.admission_id,
            ),
        )
        if cur.rowcount != 1:
            raise KeyError(f"Work-attempt admission not found: {admission.admission_id}")

    async def _insert_work_attempt_execution_claim_row(
        self,
        cur: Any,
        claim: WorkAttemptExecutionClaim,
    ) -> None:
        await cur.execute(
            "INSERT INTO cayu_work_attempt_execution_claims "
            "(claim_id, admission_id, generation, request_sha256, lease_expires_at, "
            "is_current, claim_json) VALUES (%s, %s, %s, %s, %s, TRUE, %s)",
            (
                claim.claim_id,
                claim.admission_id,
                claim.generation,
                claim.request_sha256,
                claim.lease_expires_at,
                json.dumps(claim.model_dump(mode="json", warnings=False)),
            ),
        )

    @staticmethod
    def _ensure_live_work_attempt_admission_claim(
        admission: WorkAttemptAdmission,
        *,
        now: datetime,
    ) -> None:
        if admission.claim.lease_expires_at <= now:
            raise WorkAttemptExecutionClaimLost("Work-attempt execution claim has expired.")

    async def _latest_attempt_id(self, cur: Any, task_id: str) -> str | None:
        await cur.execute(
            "SELECT attempt_id FROM cayu_work_attempts "
            "WHERE task_id = %s ORDER BY ordinal DESC LIMIT 1",
            (task_id,),
        )
        row = await cur.fetchone()
        return None if row is None else row[0]

    async def _load_proposal_row(
        self,
        cur: Any,
        proposal_id: str,
        *,
        for_update: bool = False,
    ) -> CompletionProposal | None:
        await cur.execute(
            "SELECT proposal_id, attempt_id, task_id, request_sha256, proposed_at, "
            "proposal_json FROM cayu_completion_proposals WHERE proposal_id = %s"
            + (" FOR UPDATE" if for_update else ""),
            (proposal_id,),
        )
        row = await cur.fetchone()
        if row is None:
            return None
        proposal = CompletionProposal.model_validate(_json_document(row[5]))
        if (
            proposal.proposal_id != row[0]
            or proposal.attempt_id != row[1]
            or proposal.task_id != row[2]
            or proposal.request_sha256 != row[3]
            or proposal.proposed_at != pg_support.to_utc(row[4])
        ):
            raise WorkCompletionConflict(
                "Stored completion-proposal indexes conflict with canonical content."
            )
        return proposal

    async def _load_verifier_profile_row(
        self,
        cur: Any,
        proposal_id: str,
        *,
        for_update: bool = False,
    ) -> CompletionVerifierProfileRecord | None:
        await cur.execute(
            "SELECT proposal_id, task_id, attempt_id, profile_fingerprint, "
            "request_sha256, prepared_at, profile_json "
            "FROM cayu_completion_verifier_profiles WHERE proposal_id = %s"
            + (" FOR UPDATE" if for_update else ""),
            (proposal_id,),
        )
        row = await cur.fetchone()
        if row is None:
            return None
        profile = completion_verifier_profile_record_from_document(_json_document(row[6]))
        if (
            profile.proposal_id != row[0]
            or profile.task_id != row[1]
            or profile.attempt_id != row[2]
            or profile.profile.fingerprint != row[3]
            or profile.request_sha256 != row[4]
            or profile.prepared_at != pg_support.to_utc(row[5])
        ):
            raise WorkCompletionConflict(
                "Stored completion-verifier profile indexes conflict with canonical content."
            )
        return profile

    async def _load_verifier_profile_adoption_row(
        self,
        cur: Any,
        *,
        task_id: str,
        idempotency_key: str,
    ) -> CompletionVerifierProfileRecord | None:
        await cur.execute(
            "SELECT proposal_id FROM cayu_completion_verifier_profiles "
            "WHERE task_id = %s "
            "AND profile_json #>> '{adoption,idempotency_key}' = %s "
            "ORDER BY proposal_id LIMIT 2",
            (task_id, idempotency_key),
        )
        rows = await cur.fetchall()
        if not rows:
            return None
        if len(rows) != 1:
            raise WorkCompletionConflict(
                "Stored completion-verifier adoption idempotency authority is ambiguous."
            )
        profile = await self._load_verifier_profile_row(cur, rows[0][0], for_update=True)
        if (
            profile is None
            or profile.task_id != task_id
            or profile.adoption is None
            or profile.adoption.idempotency_key != idempotency_key
        ):
            raise WorkCompletionConflict(
                "Stored completion-verifier adoption idempotency authority is invalid."
            )
        return profile

    async def _load_prior_verifier_profile_row(
        self,
        cur: Any,
        proposal: CompletionProposal,
        *,
        for_update: bool = False,
    ) -> CompletionVerifierProfileRecord | None:
        await cur.execute(
            "SELECT prior_proposal.proposal_id "
            "FROM cayu_work_attempts AS current_attempt "
            "JOIN cayu_work_attempts AS prior_attempt "
            "ON prior_attempt.task_id = current_attempt.task_id "
            "AND prior_attempt.ordinal = current_attempt.ordinal - 1 "
            "LEFT JOIN cayu_completion_proposals AS prior_proposal "
            "ON prior_proposal.attempt_id = prior_attempt.attempt_id "
            "WHERE current_attempt.attempt_id = %s",
            (proposal.attempt_id,),
        )
        row = await cur.fetchone()
        if row is None:
            return None
        if row[0] is None:
            raise WorkCompletionConflict("Prior work attempt has no completion proposal authority.")
        profile = await self._load_verifier_profile_row(
            cur,
            row[0],
            for_update=for_update,
        )
        if profile is None:
            raise WorkCompletionConflict("Prior work attempt has no verifier-profile authority.")
        return profile

    @staticmethod
    def _claim_from_row(row: Any) -> CompletionVerificationClaim:
        claim = CompletionVerificationClaim.model_validate(_json_document(row[6]))
        if (
            claim.claim_id != row[0]
            or claim.proposal_id != row[1]
            or claim.attempt_number != row[2]
            or claim.verifier_profile_fingerprint != row[3]
            or claim.request_sha256 != row[4]
            or claim.lease_expires_at != pg_support.to_utc(row[5])
        ):
            raise WorkCompletionConflict(
                "Stored verification-claim indexes conflict with canonical content."
            )
        return claim

    async def _load_current_claim(
        self,
        cur: Any,
        proposal_id: str,
        *,
        for_update: bool = False,
    ) -> CompletionVerificationClaim | None:
        await cur.execute(
            "SELECT claim_id, proposal_id, attempt_number, verifier_profile_fingerprint, request_sha256, "
            "lease_expires_at, claim_json FROM cayu_completion_verification_claims "
            "WHERE proposal_id = %s AND is_current" + (" FOR UPDATE" if for_update else ""),
            (proposal_id,),
        )
        row = await cur.fetchone()
        return None if row is None else self._claim_from_row(row)

    async def _load_claim_by_id(
        self,
        cur: Any,
        claim_id: str,
        *,
        for_update: bool = False,
    ) -> CompletionVerificationClaim | None:
        await cur.execute(
            "SELECT claim_id, proposal_id, attempt_number, verifier_profile_fingerprint, request_sha256, "
            "lease_expires_at, claim_json FROM cayu_completion_verification_claims "
            "WHERE claim_id = %s" + (" FOR UPDATE" if for_update else ""),
            (claim_id,),
        )
        row = await cur.fetchone()
        return None if row is None else self._claim_from_row(row)

    @staticmethod
    def _decision_from_row(row: Any) -> CompletionDecision:
        decision = CompletionDecision.model_validate(_json_document(row[10]))
        if (
            decision.decision_id != row[0]
            or decision.proposal_id != row[1]
            or decision.task_id != row[2]
            or decision.attempt_id != row[3]
            or decision.claim_id != row[4]
            or decision.verifier_profile_fingerprint != row[5]
            or decision.verdict.value != row[6]
            or decision.gap_fingerprint != row[7]
            or decision.request_sha256 != row[8]
            or decision.decided_at != pg_support.to_utc(row[9])
        ):
            raise WorkCompletionConflict(
                "Stored completion-decision indexes conflict with canonical content."
            )
        return decision

    async def _load_decision_row(
        self,
        cur: Any,
        decision_id: str,
        *,
        for_update: bool = False,
    ) -> CompletionDecision | None:
        await cur.execute(
            "SELECT decision_id, proposal_id, task_id, attempt_id, claim_id, "
            "verifier_profile_fingerprint, verdict, "
            "gap_fingerprint, request_sha256, decided_at, decision_json "
            "FROM cayu_completion_decisions WHERE decision_id = %s"
            + (" FOR UPDATE" if for_update else ""),
            (decision_id,),
        )
        row = await cur.fetchone()
        return None if row is None else self._decision_from_row(row)

    async def _load_decision_for_proposal(
        self,
        cur: Any,
        proposal_id: str,
        *,
        for_update: bool = False,
    ) -> CompletionDecision | None:
        await cur.execute(
            "SELECT decision_id, proposal_id, task_id, attempt_id, claim_id, "
            "verifier_profile_fingerprint, verdict, "
            "gap_fingerprint, request_sha256, decided_at, decision_json "
            "FROM cayu_completion_decisions WHERE proposal_id = %s"
            + (" FOR UPDATE" if for_update else ""),
            (proposal_id,),
        )
        row = await cur.fetchone()
        return None if row is None else self._decision_from_row(row)

    async def _load_application_receipt(
        self,
        cur: Any,
        task_id: str,
        idempotency_key: str,
        *,
        for_update: bool = False,
    ) -> CompletionDecisionApplicationReceipt | None:
        await cur.execute(
            "SELECT task_id, idempotency_key, decision_id, request_sha256, applied_at, "
            "receipt_json FROM cayu_completion_decision_application_receipts "
            "WHERE task_id = %s AND idempotency_key = %s" + (" FOR UPDATE" if for_update else ""),
            (task_id, idempotency_key),
        )
        row = await cur.fetchone()
        if row is None:
            return None
        receipt = CompletionDecisionApplicationReceipt.model_validate(_json_document(row[5]))
        if (
            receipt.task_id != row[0]
            or receipt.idempotency_key != row[1]
            or receipt.decision_id != row[2]
            or receipt.request_sha256 != row[3]
            or receipt.applied_at != pg_support.to_utc(row[4])
        ):
            raise WorkCompletionConflict(
                "Stored decision-application receipt indexes conflict with canonical content."
            )
        return receipt

    async def _ensure_session_authority(
        self,
        cur: Any,
        session_id: str,
        authority_kind: Literal["ordinary", "contracted"],
    ) -> None:
        now = await self._database_now(cur)
        await cur.execute(
            "INSERT INTO cayu_task_session_execution_authority "
            "(session_id, authority_kind, committed_at) VALUES (%s, %s, %s) "
            "ON CONFLICT (session_id) DO NOTHING",
            (session_id, authority_kind, now),
        )
        await cur.execute(
            "SELECT authority_kind FROM cayu_task_session_execution_authority "
            "WHERE session_id = %s FOR UPDATE",
            (session_id,),
        )
        row = await cur.fetchone()
        if row is None:
            raise TaskTopologyInconsistent("Session execution authority was not persisted.")
        if row[0] != authority_kind:
            if authority_kind == "ordinary":
                raise TaskCompletionDecisionRequired(
                    "Contracted tasks require the verifier-aware execution entrance."
                )
            raise WorkCompletionConflict(
                "Work-contract attachment conflicts with prior ordinary session execution."
            )

    async def _require_task_contract(
        self,
        cur: Any,
        task: Task,
        reference: WorkContractRef,
    ) -> WorkContract:
        contract = await self._load_work_contract_row(cur, reference, for_update=True)
        return verified_work_support.require_task_contract(task, reference, contract)

    async def _update_task_snapshot(self, cur: Any, task: Task) -> None:
        if task.work_contract is not None:
            task = copy_task(task)
        await cur.execute(
            """
            UPDATE cayu_tasks
            SET status = %s, session_id = %s, session_instance_id = %s,
                worker_id = %s, lease_expires_at = %s,
                status_reason = %s, status_payload = %s, result = %s, error = %s,
                updated_at = %s, started_at = %s, completed_at = %s, retry_series = %s,
                work_contract = %s, available_at = %s, schedule = %s, restart_count = %s,
                restart_history = %s, claim_generation = %s, first_started_at = COALESCE(%s, first_started_at)
            WHERE id = %s
            """,
            (
                str(task.status),
                task.session_id,
                task.session_instance_id,
                task.worker_id,
                pg_support.to_utc_optional(task.lease_expires_at),
                task.status_reason,
                None if task.status_payload is None else json.dumps(task.status_payload),
                None if task.result is None else json.dumps(task.result),
                None if task.error is None else json.dumps(task.error),
                pg_support.to_utc(task.updated_at),
                pg_support.to_utc_optional(task.started_at),
                pg_support.to_utc_optional(task.completed_at),
                None
                if task.retry_series is None
                else json.dumps(task.retry_series.model_dump(mode="json")),
                None
                if task.work_contract is None
                else json.dumps(task.work_contract.model_dump(mode="json", warnings=False)),
                pg_support.to_utc_optional(task.available_at),
                None
                if task.schedule is None
                else json.dumps(task.schedule.model_dump(mode="json")),
                task.restart_count,
                pg_support.restart_history_json(task),
                task.claim_generation,
                pg_support.to_utc_optional(task.first_started_at),
                task.id,
            ),
        )
        if cur.rowcount != 1:
            raise KeyError(f"Task not found: {task.id}")

    async def publish_work_contract(self, contract: WorkContract) -> WorkContract:
        contract = copy_work_contract(contract)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> WorkContract:
            del conn
            await self._lock_verified_work_identity(
                cur,
                "contract",
                contract.contract_id,
            )
            await cur.execute(
                "SELECT contract_id, version, fingerprint, contract_json "
                "FROM cayu_work_contracts WHERE contract_id = %s AND version = %s "
                "FOR UPDATE",
                (contract.contract_id, contract.version),
            )
            row = await cur.fetchone()
            if row is not None:
                existing = WorkContract.model_validate(_json_document(row[3]))
                if (
                    existing.contract_id != row[0]
                    or existing.version != row[1]
                    or existing.fingerprint != row[2]
                    or existing != contract
                ):
                    raise WorkContractConflict(
                        "Work-contract identity is already bound to different content."
                    )
                return copy_work_contract(existing)
            if contract.supersedes is not None:
                predecessor = await self._load_work_contract_row(
                    cur,
                    contract.supersedes,
                    for_update=True,
                )
                verified_work_support.require_contract_reference(
                    predecessor,
                    contract.supersedes,
                )
            await cur.execute(
                "INSERT INTO cayu_work_contracts "
                "(contract_id, version, fingerprint, contract_json) VALUES (%s, %s, %s, %s)",
                (
                    contract.contract_id,
                    contract.version,
                    contract.fingerprint,
                    json.dumps(contract.model_dump(mode="json", warnings=False)),
                ),
            )
            return copy_work_contract(contract)

        return await self._run_owned_mutation(operation)

    async def load_work_contract(self, reference: WorkContractRef) -> WorkContract | None:
        copied = copy_work_contract_ref(reference)
        if copied is None:
            raise TypeError("reference must be a WorkContractRef.")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            contract = await self._load_work_contract_row(cur, copied)
            return None if contract is None else copy_work_contract(contract)

    async def load_active_work_contract_task_for_session(
        self,
        session_id: str,
    ) -> Task | None:
        session_id = require_clean_nonblank(session_id, "session_id")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT authority_kind FROM cayu_task_session_execution_authority "
                "WHERE session_id = %s",
                (session_id,),
            )
            authority = await cur.fetchone()
            if authority is None or authority[0] == "ordinary":
                return None
            await cur.execute(
                f"SELECT {pg_support.TASK_COLUMNS} FROM cayu_tasks "
                "WHERE session_id = %s AND work_contract IS NOT NULL "
                "AND NOT EXISTS (SELECT 1 FROM cayu_work_attempt_lifecycle_receipts AS receipt "
                "WHERE receipt.task_id = cayu_tasks.id AND receipt.retired_contract_binding) "
                'ORDER BY created_at, id COLLATE "C" LIMIT 1',
                (session_id,),
            )
            row = await cur.fetchone()
            if row is None:
                raise TaskTopologyInconsistent(
                    "Contracted session authority has no matching durable task."
                )
            return pg_support.task_from_row(row)

    async def admit_ordinary_session_execution(self, session_id: str) -> None:
        await self._admit_ordinary_session(session_id, cleanup_only=False)

    async def _raise_if_retired_task_session(self, cur: Any, session_id: str) -> None:
        await cur.execute(
            "SELECT 1 FROM cayu_retired_task_sessions WHERE session_id = %s", (session_id,)
        )
        if await cur.fetchone() is not None:
            raise TaskClaimLost("A retired task session cannot execute again.")

    async def require_unretired_task_session(self, session_id: str) -> None:
        session_id = require_clean_nonblank(session_id, "session_id")
        await self._ensure_ready()
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await self._raise_if_retired_task_session(cur, session_id)

    async def admit_ordinary_session_cleanup(self, session_id: str) -> None:
        await self._admit_ordinary_session(session_id, cleanup_only=True)

    async def _admit_ordinary_session(self, session_id: str, *, cleanup_only: bool) -> None:
        session_id = require_clean_nonblank(session_id, "session_id")
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> None:
            del conn
            if not cleanup_only:
                await self._raise_if_retired_task_session(cur, session_id)
            await self._ensure_session_authority(cur, session_id, "ordinary")

        await self._run_owned_mutation(operation)

    async def hold_claimed_work_contract_task(
        self,
        task_id: str,
        *,
        worker_id: str,
        lease_expires_at: datetime | None = None,
        claim_generation: int | None = None,
        contract: WorkContractRef,
    ) -> Task:
        from cayu.tasks._claim_fence import fenced_claim_lease, validate_claim_generation

        task_id = require_clean_nonblank(task_id, "task_id")
        worker_id = require_clean_nonblank(worker_id, "worker_id")
        expected_lease = (
            None
            if lease_expires_at is None
            else normalize_utc_datetime(lease_expires_at, "lease_expires_at")
        )
        claim_generation = validate_claim_generation(claim_generation)
        copied_contract = copy_work_contract_ref(contract)
        if copied_contract is None:
            raise TypeError("contract must be a WorkContractRef.")
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> Task:
            del conn
            await self._lock_verified_work_task(cur, task_id)
            task = await self._load_task_locked(cur, task_id)
            if task.status is not TaskStatus.CLAIMED or task.session_id is not None:
                raise TaskClaimLost("Only the current worker may park its unattached claimed task.")
            await self._require_task_contract(cur, task, copied_contract)
            # The shared contract row can be locked by another verifier
            # transaction.  Revalidate worker ownership after that wait.
            now = await self._database_now(cur)
            if expected_lease is None and claim_generation is None:
                raise TaskClaimLost("Contracted task parking requires its exact worker lease.")
            fenced_claim_lease(
                task,
                worker_id,
                lease_expires_at=expected_lease,
                claim_generation=claim_generation,
                now=now,
            )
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
            await self._update_task_snapshot(cur, updated)
            await self._record_task_transition(cur, task, updated)
            return updated.model_copy(deep=True)

        return await self._run_owned_mutation(operation)

    async def _work_attempt_continuation_context(
        self,
        cur: Any,
        task: Task,
        contract: WorkContract,
        request: WorkAttemptAdmissionPrepare,
    ) -> WorkAttemptContinuationContext | None:
        prior_attempt_id = await self._latest_attempt_id(cur, task.id)
        if prior_attempt_id is None:
            return None
        prior_admission = await self._load_work_attempt_admission_for_attempt(
            cur,
            prior_attempt_id,
            for_update=True,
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
        if prior_admission.run_semantics != request.run_semantics:
            raise WorkAttemptAdmissionConflict(
                "Continuation admission cannot change the source run settings."
            )
        await cur.execute(
            "SELECT proposal.proposal_id, decision.decision_id, "
            "receipt.idempotency_key FROM cayu_completion_proposals AS proposal "
            "LEFT JOIN cayu_completion_decisions AS decision "
            "ON decision.proposal_id = proposal.proposal_id "
            "LEFT JOIN cayu_completion_decision_application_receipts AS receipt "
            "ON receipt.decision_id = decision.decision_id "
            "WHERE proposal.attempt_id = %s",
            (prior_attempt_id,),
        )
        row = await cur.fetchone()
        if row is None:
            raise WorkAttemptAdmissionConflict(
                "The latest work attempt has no durable completion proposal."
            )
        if row[1] is None:
            raise WorkAttemptAdmissionConflict(
                "The latest work attempt has no durable completion decision."
            )
        if row[2] is None:
            raise WorkAttemptAdmissionConflict(
                "The latest completion decision has not been applied durably."
            )
        decision = await self._load_decision_row(cur, row[1], for_update=True)
        if decision is None:
            raise WorkAttemptAdmissionConflict(
                "The latest work-attempt decision index is incomplete."
            )
        receipt = await self._load_application_receipt(
            cur,
            task.id,
            row[2],
            for_update=True,
        )
        if receipt is None or receipt.decision_id != decision.decision_id or receipt.task != task:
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
            proposal_id=row[0],
            decision=decision,
            application_idempotency_key=row[2],
            gap_fingerprint=decision.gap_fingerprint,
        )

    async def prepare_work_attempt_admission(
        self,
        request: WorkAttemptAdmissionPrepare,
    ) -> WorkAttemptAdmission:
        from cayu.storage._postgres_task_groups import read_cancellation_requested

        request = copy_work_attempt_admission_prepare(request)
        if request.generation != 1:
            raise WorkAttemptAdmissionConflict(
                "A new work-attempt admission must start at execution generation 1."
            )
        request_sha256 = work_attempt_admission_prepare_sha256(request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> WorkAttemptAdmission:
            del conn
            await self._lock_verified_work_identity(
                cur,
                "admission",
                request.admission_id,
            )
            await self._lock_verified_work_identity(cur, "attempt", request.attempt_id)
            existing = await self._load_work_attempt_admission_row(
                cur,
                request.admission_id,
                for_update=True,
            )
            if existing is not None:
                if not work_attempt_admission_prepare_matches_sha256(
                    request,
                    existing.prepare_request_sha256,
                ):
                    raise WorkAttemptAdmissionConflict(
                        "Work-attempt admission identity is bound to another request."
                    )
                return existing.model_copy(deep=True)
            if (
                await self._load_work_attempt_admission_for_attempt(
                    cur,
                    request.attempt_id,
                    for_update=True,
                )
                is not None
            ):
                raise WorkAttemptAdmissionConflict(
                    "Work-attempt identity is already bound to another admission."
                )
            if (
                await self._load_attempt_row(
                    cur,
                    request.attempt_id,
                    for_update=True,
                )
                is not None
            ):
                raise WorkAttemptAdmissionConflict(
                    "Work-attempt identity already exists without this admission."
                )
            await self._lock_verified_work_identity(cur, "claim", request.claim_id)
            await cur.execute(
                "SELECT admission_id FROM cayu_work_attempt_execution_claims "
                "WHERE claim_id = %s FOR UPDATE",
                (request.claim_id,),
            )
            if await cur.fetchone() is not None:
                raise WorkAttemptAdmissionConflict(
                    "Execution-claim identity is bound to another admission."
                )
            # Serialize every admission for one session before consulting the
            # unique session/interaction authority.  The broader session lock
            # avoids constructing a composite advisory-lock identity whose
            # textual encoding could itself be ambiguous.
            await self._lock_verified_work_identity(
                cur,
                "admission-session",
                request.session_id,
            )
            await cur.execute(
                "SELECT admission_id FROM cayu_work_attempt_admissions "
                "WHERE session_id = %s AND interaction_id = %s FOR UPDATE",
                (request.session_id, request.interaction_id),
            )
            if await cur.fetchone() is not None:
                raise WorkAttemptAdmissionConflict(
                    "Session interaction is already bound to another admission."
                )
            await cur.execute(
                "SELECT admission_id FROM cayu_work_attempt_admissions "
                "WHERE session_id = %s AND state != 'released' LIMIT 1 FOR UPDATE",
                (request.session_id,),
            )
            if await cur.fetchone() is not None:
                raise WorkAttemptAdmissionConflict(
                    "Session already has an unreleased work-attempt admission."
                )
            await self._lock_verified_work_task(cur, request.task_id)
            task = await self._load_task_locked(cur, request.task_id)
            await cur.execute(
                "SELECT admission_id FROM cayu_work_attempt_admissions "
                "WHERE task_id = %s AND state != 'released' LIMIT 1",
                (request.task_id,),
            )
            if await cur.fetchone() is not None:
                raise WorkAttemptAdmissionConflict(
                    "Task already has an unreleased work-attempt admission."
                )
            contract = await self._require_task_contract(cur, task, request.contract)
            if await read_cancellation_requested(cur, task.id):
                raise WorkAttemptAdmissionConflict(
                    "A decided group loser cannot admit another execution."
                )
            continuation = await self._work_attempt_continuation_context(
                cur,
                task,
                contract,
                request,
            )
            await self._ensure_session_authority(cur, request.session_id, "contracted")
            lease_now = await self._verified_lease_now(cur)
            availability_now = await self._verified_evidence_now(cur)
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
                    # Task availability follows the injectable scheduling clock,
                    # while an inherited queue-worker lease is wall-clock authority.
                    # Sample the latter from PostgreSQL after every lock and lookup
                    # that can delay the ownership decision.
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
            if not await self._claim_concurrency_key(cur, task):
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
            await self._update_task_snapshot(cur, updated_task)
            await self._record_task_transition(cur, task, updated_task)
            await cur.execute(
                "INSERT INTO cayu_work_attempt_admissions "
                "(admission_id, attempt_id, task_id, session_id, interaction_id, state, "
                "prepare_request_sha256, current_claim_id, current_generation, "
                "lease_expires_at, admission_json) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    admission.admission_id,
                    admission.attempt_id,
                    admission.task_id,
                    admission.session_id,
                    admission.interaction_id,
                    admission.state.value,
                    admission.prepare_request_sha256,
                    admission.claim.claim_id,
                    admission.claim.generation,
                    admission.claim.lease_expires_at,
                    json.dumps(admission.model_dump(mode="json", warnings=False)),
                ),
            )
            await self._insert_work_attempt_execution_claim_row(cur, claim)
            return admission.model_copy(deep=True)

        return await self._run_owned_mutation(operation)

    async def activate_work_attempt_admission(
        self,
        request: WorkAttemptAdmissionActivate,
    ) -> WorkAttemptAdmission:
        request = copy_work_attempt_admission_activate(request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> WorkAttemptAdmission:
            del conn
            await self._lock_verified_work_identity(
                cur,
                "admission",
                request.admission_id,
            )
            admission = await self._load_work_attempt_admission_row(
                cur,
                request.admission_id,
                for_update=True,
            )
            if admission is None:
                raise KeyError(f"Work-attempt admission not found: {request.admission_id}")
            if admission.prepare_request_sha256 != request.prepare_request_sha256:
                raise WorkAttemptAdmissionConflict(
                    "Admission activation conflicts with its prepared request."
                )
            if admission.claim.claim_id != request.claim_id:
                raise WorkAttemptExecutionClaimLost(
                    "Admission activation no longer owns the prepared execution claim."
                )
            await self._lock_verified_work_task(cur, admission.task_id)
            task = await self._load_task_locked(cur, admission.task_id)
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
                return admission.model_copy(deep=True)
            if admission.state is not WorkAttemptAdmissionState.PREPARING:
                raise WorkAttemptAdmissionConflict(
                    "Only a prepared admission can publish its work attempt."
                )
            lease_now = await self._verified_lease_now(cur)
            self._ensure_live_work_attempt_admission_claim(admission, now=lease_now)
            if (
                task.status is not TaskStatus.RUNNING
                or task.worker_id != admission.claim.worker_id
                or task.lease_expires_at != admission.claim.lease_expires_at
            ):
                raise WorkAttemptExecutionClaimLost(
                    "Prepared admission conflicts with current task ownership."
                )
            contract = await self._require_task_contract(cur, task, admission.contract)
            prior_id = await self._latest_attempt_id(cur, task.id)
            prior = (
                None
                if prior_id is None
                else await self._load_attempt_row(cur, prior_id, for_update=True)
            )
            ordinal = 1 if prior is None else prior.ordinal + 1
            if ordinal > contract.continuation_policy.max_attempts:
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
                ordinal=ordinal,
                request_sha256=work_attempt_request_sha256(attempt_request),
                started_at=(evidence_now := await self._verified_evidence_now(cur)),
            )
            activated = WorkAttemptAdmission.model_validate(
                admission.model_copy(
                    update={
                        "state": WorkAttemptAdmissionState.ACTIVE,
                        "attempt": attempt,
                        "session_evidence_sha256": request.session_evidence_sha256,
                        "activated_at": evidence_now,
                    }
                ).model_dump(mode="python", warnings=False)
            )
            await cur.execute(
                "INSERT INTO cayu_work_attempts "
                "(attempt_id, task_id, ordinal, request_sha256, started_at, attempt_json) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (
                    attempt.attempt_id,
                    attempt.task_id,
                    attempt.ordinal,
                    attempt.request_sha256,
                    attempt.started_at,
                    json.dumps(attempt.model_dump(mode="json", warnings=False)),
                ),
            )
            await self._update_work_attempt_admission_row(cur, activated)
            return activated.model_copy(deep=True)

        return await self._run_owned_mutation(operation)

    async def load_work_attempt_admission(
        self,
        admission_id: str,
    ) -> WorkAttemptAdmission | None:
        admission_id = require_clean_nonblank(admission_id, "admission_id")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            admission = await self._load_work_attempt_admission_row(cur, admission_id)
            return None if admission is None else admission.model_copy(deep=True)

    async def load_work_attempt_execution_claim(
        self,
        claim_id: str,
    ) -> WorkAttemptExecutionClaim | None:
        claim_id = require_clean_nonblank(claim_id, "claim_id")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            claim = await self._load_work_attempt_execution_claim_row(cur, claim_id)
            return None if claim is None else claim.model_copy(deep=True)

    async def load_latest_work_attempt_admission(
        self,
        task_id: str,
    ) -> WorkAttemptAdmission | None:
        task_id = require_clean_nonblank(task_id, "task_id")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            return await self._load_latest_work_attempt_admission(cur, task_id)

    async def _load_latest_work_attempt_admission(
        self, cur: Any, task_id: str
    ) -> WorkAttemptAdmission | None:
        await cur.execute(
            "SELECT current.admission_id FROM cayu_work_attempt_admissions AS current "
            "WHERE current.task_id = %s AND NOT EXISTS ("
            "SELECT 1 FROM cayu_work_attempt_admissions AS successor "
            "WHERE successor.task_id = current.task_id AND "
            "successor.admission_json->'continuation'->>'prior_admission_id' "
            "= current.admission_id) LIMIT 2",
            (task_id,),
        )
        rows = await cur.fetchall()
        if len(rows) > 1:
            raise WorkAttemptAdmissionConflict("Task admission history has no unique successor.")
        if not rows:
            return None
        admission = await self._load_work_attempt_admission_row(cur, rows[0][0])
        if admission is None or admission.task_id != task_id:
            raise WorkAttemptAdmissionConflict("Latest admission conflicts with its task.")
        return admission.model_copy(deep=True)

    async def _load_work_attempt_lifecycle_receipt(
        self, cur: Any, admission_id: str
    ) -> WorkAttemptLifecycleReceipt | None:
        await cur.execute(
            "SELECT settlement_id, task_id, request_sha256, retired_contract_binding, settled_at, receipt_json "
            "FROM cayu_work_attempt_lifecycle_receipts WHERE admission_id = %s",
            (admission_id,),
        )
        row = await cur.fetchone()
        if row is None:
            return None
        receipt = WorkAttemptLifecycleReceipt.model_validate_json(row[5])
        if (
            receipt.request.admission_id != admission_id
            or receipt.request.settlement_id != row[0]
            or receipt.task.id != row[1]
            or receipt.request_sha256 != row[2]
            or receipt.retired_contract_binding is not row[3]
            or receipt.settled_at != pg_support.to_utc(row[4])
        ):
            raise WorkAttemptAdmissionConflict(
                "Lifecycle receipt indexes conflict with canonical content."
            )
        return receipt

    async def load_work_attempt_lifecycle_receipt(
        self, admission_id: str
    ) -> WorkAttemptLifecycleReceipt | None:
        admission_id = require_clean_nonblank(admission_id, "admission_id")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            return await self._load_work_attempt_lifecycle_receipt(cur, admission_id)

    async def enter_work_attempt_execution(
        self, request: WorkAttemptExecutionEntryRequest
    ) -> WorkAttemptExecutionEntryResult:
        from cayu.storage._postgres_task_groups import read_cancellation_requested

        request = copy_work_attempt_execution_entry_request(request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> WorkAttemptExecutionEntryResult:
            del conn
            await self._lock_verified_work_identity(cur, "admission", request.admission_id)
            admission = await self._load_work_attempt_admission_row(
                cur, request.admission_id, for_update=True
            )
            if admission is None:
                raise WorkAttemptAdmissionConflict("Execution entry has no admission.")
            await self._lock_verified_work_task(cur, admission.task_id)
            task = await self._load_task_locked(cur, admission.task_id)
            result = plan_work_attempt_execution_entry(
                request,
                admission=admission,
                task=task,
                now=await self._database_now(cur),
                group_cancelled=await read_cancellation_requested(cur, admission.task_id),
            )
            if result.disposition is WorkAttemptExecutionEntryDisposition.ENTERED:
                await self._update_work_attempt_admission_row(cur, result.admission)
            return result

        return await self._run_owned_mutation(operation)

    async def record_work_attempt_execution_stop(
        self, request: WorkAttemptExecutionStopRequest
    ) -> WorkAttemptAdmission:
        request = copy_work_attempt_execution_stop_request(request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> WorkAttemptAdmission:
            del conn
            await self._lock_verified_work_identity(cur, "admission", request.admission_id)
            admission = await self._load_work_attempt_admission_row(
                cur, request.admission_id, for_update=True
            )
            if admission is None:
                raise WorkAttemptAdmissionConflict("Execution stop has no admission.")
            await self._lock_verified_work_task(cur, admission.task_id)
            result = plan_work_attempt_execution_stop(
                request,
                admission=admission,
                task=await self._load_task_locked(cur, admission.task_id),
                now=await self._database_now(cur),
            )
            if admission.execution_stop is None:
                await self._update_work_attempt_admission_row(cur, result)
            return result

        return await self._run_owned_mutation(operation)

    async def _load_work_attempt_preparation_hold(
        self, cur: Any, hold_id: str
    ) -> WorkAttemptPreparationHoldReceipt | None:
        await cur.execute(
            "SELECT task_id, request_sha256, receipt_json "
            "FROM cayu_work_attempt_preparation_holds WHERE hold_id = %s",
            (hold_id,),
        )
        row = await cur.fetchone()
        if row is None:
            return None
        receipt = WorkAttemptPreparationHoldReceipt.model_validate_json(row[2])
        if (
            receipt.request.hold_id != hold_id
            or receipt.task.id != row[0]
            or receipt.request_sha256 != row[1]
        ):
            raise WorkAttemptAdmissionConflict(
                "Preparation hold indexes conflict with canonical content."
            )
        return receipt

    async def load_work_attempt_preparation_hold_receipt(
        self, hold_id: str
    ) -> WorkAttemptPreparationHoldReceipt | None:
        hold_id = validate_work_completion_idempotency_key(hold_id)
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            return await self._load_work_attempt_preparation_hold(cur, hold_id)

    async def hold_work_attempt_preparation(
        self, request: WorkAttemptPreparationHold
    ) -> WorkAttemptPreparationHoldReceipt:
        from cayu.storage._postgres_task_groups import read_cancellation_requested

        request = copy_work_attempt_preparation_hold(request)
        digest = work_attempt_preparation_hold_sha256(request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> WorkAttemptPreparationHoldReceipt:
            del conn
            await self._lock_verified_work_identity(cur, "preparation-hold", request.hold_id)
            existing = await self._load_work_attempt_preparation_hold(cur, request.hold_id)
            if existing is not None:
                if existing.request_sha256 != digest:
                    raise WorkAttemptAdmissionConflict(
                        "Preparation hold conflicts with its receipt."
                    )
                return existing
            await self._lock_verified_work_task(cur, request.task_id)
            task = await self._load_task_locked(cur, request.task_id)
            await self._require_task_contract(cur, task, request.contract)
            has_attempt = await self._latest_attempt_id(cur, task.id) is not None
            now = await self._database_now(cur)
            updated, receipt = plan_work_attempt_preparation_hold(
                request,
                task=task,
                has_attempt=has_attempt,
                now=now,
                group_cancelled=await read_cancellation_requested(cur, task.id),
            )
            encoded = receipt.model_dump_json(warnings=False)
            await self._update_task_snapshot(cur, updated)
            await self._record_task_transition(
                cur,
                task,
                updated,
                settled_execution=work_attempt_claim_execution(task, request.worker_id),
            )
            await cur.execute(
                "INSERT INTO cayu_work_attempt_preparation_holds "
                "(hold_id, task_id, request_sha256, receipt_json) VALUES (%s, %s, %s, %s)",
                (request.hold_id, task.id, digest, encoded),
            )
            return receipt

        return await self._run_owned_mutation(operation)

    async def list_unsettled_work_attempt_admissions(
        self,
        *,
        task_filter: TaskAggregateFilter | None = None,
        limit: int = 100,
        after: str | None = None,
    ) -> list[WorkAttemptAdmission]:
        query, after = _work_attempt_discovery_query(task_filter, limit=limit, after=after)
        clauses, params = self._task_filter_clauses(query)
        cursor_clause = "" if after is None else 'AND admission.admission_id COLLATE "C" > %s '
        if after is not None:
            params.append(after)
        params.append(limit)
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT admission.admission_id FROM cayu_work_attempt_admissions AS admission "
                "JOIN (SELECT id FROM cayu_tasks WHERE "
                + " AND ".join(clauses)
                + ") AS task ON task.id = admission.task_id "
                "WHERE NOT EXISTS (SELECT 1 FROM cayu_work_attempt_lifecycle_receipts AS receipt "
                "WHERE receipt.admission_id = admission.admission_id) "
                "AND NOT EXISTS (SELECT 1 FROM cayu_work_attempt_admissions AS successor "
                "WHERE successor.task_id = admission.task_id AND "
                "successor.admission_json->'continuation'->>'prior_admission_id' = admission.admission_id) "
                + cursor_clause
                + 'ORDER BY admission.admission_id COLLATE "C" LIMIT %s',
                params,
            )
            rows = await cur.fetchall()
            admissions = []
            for row in rows:
                admission = await self._load_work_attempt_admission_row(cur, row[0])
                if admission is None:
                    raise WorkAttemptAdmissionConflict(
                        "Discovered admission lost its durable record."
                    )
                admissions.append(admission)
            return admissions

    async def settle_work_attempt_lifecycle(
        self, request: WorkAttemptLifecycleSettlement
    ) -> WorkAttemptLifecycleReceipt:
        request = copy_work_attempt_lifecycle_settlement(request)
        request_sha256 = work_attempt_lifecycle_settlement_sha256(request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> WorkAttemptLifecycleReceipt:
            del conn
            # Existing admission, decision and task owners acquire different
            # subsets of these locks. Contention must roll back to discovery,
            # not wait while fencing another owner that needs our row.
            await cur.execute("SET LOCAL lock_timeout = '100ms'")
            await self._lock_verified_work_identity(
                cur, "lifecycle-settlement", request.settlement_id
            )
            await self._lock_verified_work_identity(cur, "admission", request.admission_id)
            existing = await self._load_work_attempt_lifecycle_receipt(cur, request.admission_id)
            if existing is not None:
                if existing.request_sha256 != request_sha256:
                    raise WorkAttemptAdmissionConflict(
                        "Lifecycle settlement conflicts with its receipt."
                    )
                return existing
            await cur.execute(
                "SELECT 1 FROM cayu_work_attempt_lifecycle_receipts WHERE settlement_id = %s",
                (request.settlement_id,),
            )
            if await cur.fetchone() is not None:
                raise WorkAttemptAdmissionConflict(
                    "Lifecycle settlement identity is already bound."
                )
            admission = await self._load_work_attempt_admission_row(
                cur, request.admission_id, for_update=True
            )
            if admission is None:
                raise WorkAttemptAdmissionConflict("Lifecycle settlement has no admission.")
            await self._lock_verified_work_identity(cur, "admission-session", admission.session_id)
            await self._lock_verified_work_task(cur, request.task_id)
            task = await self._load_task_locked(cur, request.task_id)
            latest = await self._load_latest_work_attempt_admission(cur, task.id)
            await cur.execute(
                "SELECT proposal.proposal_id, decision.decision_id FROM cayu_completion_proposals AS proposal "
                "LEFT JOIN cayu_completion_decisions AS decision ON decision.proposal_id = proposal.proposal_id "
                "WHERE proposal.attempt_id = %s",
                (admission.attempt_id,),
            )
            row = await cur.fetchone()
            proposal = None if row is None else await self._load_proposal_row(cur, row[0])
            decision = (
                None
                if row is None or row[1] is None
                else await self._load_decision_row(cur, row[1])
            )
            application = await self._load_application_receipt(
                cur, task.id, request.application_idempotency_key or ""
            )
            from cayu.storage._postgres_task_groups import read_cancellation_requested

            updated, settled_admission, receipt = plan_work_attempt_lifecycle_settlement(
                request,
                task=task,
                admission=admission,
                latest_admission_id="" if latest is None else latest.admission_id,
                proposal=proposal,
                decision=decision,
                application=application,
                now=await self._verified_lease_now(cur),
                group_cancelled=await read_cancellation_requested(cur, task.id),
                verification_claim=None
                if proposal is None
                else await self._load_current_claim(cur, proposal.proposal_id),
            )
            encoded = receipt.model_dump_json(warnings=False)
            await self._update_task_snapshot(cur, updated)
            await self._update_work_attempt_admission_row(cur, settled_admission)
            await self._record_task_transition(
                cur,
                task,
                updated,
                settled_execution=work_attempt_claim_execution(task, admission.claim.worker_id),
            )
            await cur.execute(
                "INSERT INTO cayu_work_attempt_lifecycle_receipts "
                "(admission_id, settlement_id, task_id, request_sha256, retired_contract_binding, settled_at, receipt_json) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (
                    request.admission_id,
                    request.settlement_id,
                    task.id,
                    request_sha256,
                    receipt.retired_contract_binding,
                    receipt.settled_at,
                    encoded,
                ),
            )
            if receipt.retired_contract_binding:
                await cur.execute(
                    "DELETE FROM cayu_task_session_execution_authority WHERE session_id = %s "
                    "AND authority_kind = 'contracted' AND NOT EXISTS ("
                    "SELECT 1 FROM cayu_tasks AS task WHERE task.session_id = %s AND task.work_contract IS NOT NULL "
                    "AND NOT EXISTS (SELECT 1 FROM cayu_work_attempt_lifecycle_receipts AS receipt "
                    "WHERE receipt.task_id = task.id AND receipt.retired_contract_binding))",
                    (admission.session_id, admission.session_id),
                )
            return receipt

        try:
            return await self._run_owned_mutation(operation)
        except (LockNotAvailable, DeadlockDetected):
            raise WorkAttemptExecutionClaimLost(
                "Lifecycle settlement is contending with another owner."
            ) from None

    async def renew_work_attempt_execution_claim(
        self,
        request: WorkAttemptExecutionClaimRequest,
    ) -> WorkAttemptAdmission:
        request = copy_work_attempt_execution_claim_request(request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> WorkAttemptAdmission:
            del conn
            observed = await self._load_work_attempt_admission_row(
                cur, request.admission_id, for_update=False
            )
            if observed is None:
                raise KeyError(f"Work-attempt admission not found: {request.admission_id}")
            await self._lock_concurrency_key_for_renewal(cur, observed.task_id)
            await self._lock_verified_work_identity(
                cur,
                "admission",
                request.admission_id,
            )
            admission = await self._load_work_attempt_admission_row(
                cur,
                request.admission_id,
                for_update=True,
            )
            if admission is None:
                raise KeyError(f"Work-attempt admission not found: {request.admission_id}")
            claim = admission.claim
            if (
                admission.state not in WORK_ATTEMPT_RENEWABLE_STATES
                or claim.claim_id != request.claim_id
                or claim.worker_id != request.worker_id
                or claim.execution_owner_id != request.execution_owner_id
                or claim.generation != request.generation
            ):
                raise WorkAttemptExecutionClaimLost(
                    "Execution-claim renewal conflicts with current authority."
                )
            await self._lock_verified_work_identity(cur, "claim", claim.claim_id)
            await self._lock_verified_work_task(cur, admission.task_id)
            task = await self._load_task_locked(cur, admission.task_id)
            if task.concurrency_key is not None and not await self._concurrency_key_available(
                cur, task
            ):
                raise WorkAttemptExecutionClaimLost("Task concurrency key is already leased.")
            lease_now = await self._verified_lease_now(cur)
            self._ensure_live_work_attempt_admission_claim(admission, now=lease_now)
            await cur.execute(
                "SELECT 1 FROM cayu_completion_proposals WHERE attempt_id = %s",
                (admission.attempt_id,),
            )
            if await cur.fetchone() is not None:
                raise WorkAttemptExecutionClaimLost(
                    "Completion proposal has already closed execution authority."
                )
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
            renewed_claim = renewed_work_attempt_execution_claim(claim, request, now=lease_now)
            renewed = WorkAttemptAdmission.model_validate(
                admission.model_copy(update={"claim": renewed_claim}).model_dump(
                    mode="python", warnings=False
                )
            )
            await cur.execute(
                "UPDATE cayu_work_attempt_execution_claims "
                "SET lease_expires_at = %s, claim_json = %s "
                "WHERE claim_id = %s AND is_current",
                (
                    renewed_claim.lease_expires_at,
                    json.dumps(renewed_claim.model_dump(mode="json", warnings=False)),
                    renewed_claim.claim_id,
                ),
            )
            if cur.rowcount != 1:
                raise WorkAttemptExecutionClaimLost(
                    "Execution-claim renewal lost durable current authority."
                )
            await self._update_work_attempt_admission_row(cur, renewed)
            await self._update_task_snapshot(
                cur,
                task.model_copy(
                    update={
                        "lease_expires_at": renewed_claim.lease_expires_at,
                        "updated_at": lease_now,
                    }
                ),
            )
            return renewed.model_copy(deep=True)

        return await self._run_owned_mutation(operation)

    async def claim_work_attempt_recovery(
        self,
        request: WorkAttemptExecutionClaimRequest,
    ) -> WorkAttemptAdmission:
        request = copy_work_attempt_execution_claim_request(request)
        request_sha256 = work_attempt_execution_claim_request_sha256(request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> WorkAttemptAdmission:
            del conn
            await self._lock_verified_work_identity(
                cur,
                "admission",
                request.admission_id,
            )
            await self._lock_verified_work_identity(cur, "claim", request.claim_id)
            admission = await self._load_work_attempt_admission_row(
                cur,
                request.admission_id,
                for_update=True,
            )
            if admission is None:
                raise KeyError(f"Work-attempt admission not found: {request.admission_id}")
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
            await self._lock_verified_work_task(cur, admission.task_id)
            task = await self._load_task_locked(cur, admission.task_id)
            now = await self._verified_lease_now(cur)
            current = admission.claim
            exact_current_request = (
                current.claim_id == request.claim_id
                and current.worker_id == request.worker_id
                and current.execution_owner_id == request.execution_owner_id
                and current.generation == request.generation
                and current.request_sha256 == request_sha256
            )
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
                return admission.model_copy(deep=True)
            if admission.state is WorkAttemptAdmissionState.ACTIVE and exact_current_request:
                if current.lease_expires_at <= now:
                    raise WorkAttemptExecutionClaimLost(
                        "The active execution claim expired and must be replaced."
                    )
                return admission.model_copy(deep=True)
            if admission.state is WorkAttemptAdmissionState.RECOVERING:
                if exact_current_request:
                    if current.lease_expires_at <= now:
                        raise WorkAttemptExecutionClaimLost(
                            "The recovery claim expired and must be replaced."
                        )
                    return admission.model_copy(deep=True)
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
            from cayu.storage._postgres_task_groups import read_cancellation_requested

            # Exact live replay above does not acquire new authority. A losing
            # execution must retain its original owner until positive settlement.
            if await read_cancellation_requested(cur, admission.task_id):
                raise WorkAttemptAdmissionConflict(
                    "Task-group cancellation forbids replacement execution authority."
                )
            await cur.execute(
                "SELECT 1 FROM cayu_completion_proposals WHERE attempt_id = %s",
                (admission.attempt_id,),
            )
            if await cur.fetchone() is not None:
                raise WorkAttemptAdmissionConflict(
                    "A proposed attempt cannot acquire replacement execution authority."
                )
            await cur.execute(
                "SELECT 1 FROM cayu_work_attempt_execution_claims WHERE claim_id = %s FOR UPDATE",
                (request.claim_id,),
            )
            if await cur.fetchone() is not None:
                raise WorkAttemptAdmissionConflict("Execution-claim identity is already bound.")
            if not await self._claim_concurrency_key(cur, task):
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
            recovering = WorkAttemptAdmission.model_validate(
                admission.model_copy(
                    update={
                        "state": (
                            WorkAttemptAdmissionState.PREPARING
                            if preparing
                            else WorkAttemptAdmissionState.RECOVERING
                        ),
                        "claim": replacement,
                        "recovery_evidence_sha256": None,
                    }
                ).model_dump(mode="python", warnings=False)
            )
            await cur.execute(
                "UPDATE cayu_work_attempt_execution_claims SET is_current = FALSE "
                "WHERE admission_id = %s AND is_current",
                (admission.admission_id,),
            )
            if cur.rowcount != 1:
                raise WorkAttemptAdmissionConflict(
                    "Recovery could not retire the prior execution claim."
                )
            await self._insert_work_attempt_execution_claim_row(cur, replacement)
            await self._update_work_attempt_admission_row(cur, recovering)
            await self._update_task_snapshot(
                cur,
                task.model_copy(
                    update={
                        "worker_id": request.worker_id,
                        "lease_expires_at": replacement.lease_expires_at,
                        "updated_at": now,
                    }
                ),
            )
            return recovering.model_copy(deep=True)

        return await self._run_owned_mutation(operation)

    async def activate_work_attempt_recovery(
        self,
        request: WorkAttemptRecoveryActivate,
    ) -> WorkAttemptAdmission:
        request = copy_work_attempt_recovery_activate(request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> WorkAttemptAdmission:
            del conn
            await self._lock_verified_work_identity(
                cur,
                "admission",
                request.admission_id,
            )
            admission = await self._load_work_attempt_admission_row(
                cur,
                request.admission_id,
                for_update=True,
            )
            if admission is None:
                raise KeyError(f"Work-attempt admission not found: {request.admission_id}")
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
            await self._lock_verified_work_task(cur, admission.task_id)
            task = await self._load_task_locked(cur, admission.task_id)
            if (
                task.session_id != admission.session_id
                or task.session_instance_id != admission.session_invocation.session_instance_id
            ):
                raise WorkAttemptExecutionClaimLost(
                    "Recovery activation conflicts with exact task-session authority."
                )
            if admission.state is WorkAttemptAdmissionState.ACTIVE:
                return admission.model_copy(deep=True)
            now = await self._verified_lease_now(cur)
            self._ensure_live_work_attempt_admission_claim(
                admission,
                now=now,
            )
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
            contract = await self._load_work_contract_row(
                cur,
                admission.contract,
                for_update=True,
            )
            verified_work_support.require_attempt_state_current(
                task,
                admission.attempt,
                latest_attempt_id=await self._latest_attempt_id(cur, task.id),
                contract=contract,
            )
            active = WorkAttemptAdmission.model_validate(
                admission.model_copy(
                    update={
                        "state": WorkAttemptAdmissionState.ACTIVE,
                        "recovery_evidence_sha256": request.recovery_evidence_sha256,
                    }
                ).model_dump(mode="python", warnings=False)
            )
            await self._update_work_attempt_admission_row(cur, active)
            return active.model_copy(deep=True)

        return await self._run_owned_mutation(operation)

    async def begin_work_attempt(self, request: WorkAttemptCreate) -> WorkAttempt:
        request = copy_work_attempt_create(request)
        request_sha256 = work_attempt_request_sha256(request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> WorkAttempt:
            del conn
            await self._lock_verified_work_identity(cur, "attempt", request.attempt_id)
            if (
                await self._load_work_attempt_admission_for_attempt(
                    cur,
                    request.attempt_id,
                    for_update=True,
                )
                is not None
            ):
                raise WorkAttemptAdmissionConflict(
                    "Admitted work attempts are published only by admission activation."
                )
            existing = await self._load_attempt_row(cur, request.attempt_id, for_update=True)
            if existing is not None:
                if existing.request_sha256 != request_sha256:
                    raise WorkCompletionConflict(
                        "Work-attempt identity is already bound to another request."
                    )
                return existing.model_copy(deep=True)
            await self._lock_verified_work_task(cur, request.task_id)
            task = await self._load_task_locked(cur, request.task_id)
            await cur.execute(
                "SELECT admission_id FROM cayu_work_attempt_admissions WHERE task_id = %s LIMIT 1",
                (task.id,),
            )
            if await cur.fetchone() is not None:
                raise WorkAttemptAdmissionConflict(
                    "Task is permanently governed by runtime-owned work-attempt admission."
                )
            contract = await self._require_task_contract(cur, task, request.contract)
            if task.status is not TaskStatus.RUNNING:
                raise ValueError("Work attempts require a running contracted task.")
            if task.session_id != request.session_id:
                raise WorkCompletionConflict("Work attempt is bound to a different task session.")
            prior_id = await self._latest_attempt_id(cur, task.id)
            prior = (
                None
                if prior_id is None
                else await self._load_attempt_row(cur, prior_id, for_update=True)
            )
            ordinal = 1 if prior is None else prior.ordinal + 1
            if ordinal > contract.continuation_policy.max_attempts:
                raise WorkCompletionConflict(
                    "Work-contract attempt limit forbids another work attempt."
                )
            if prior is not None:
                await cur.execute(
                    "SELECT decision.decision_id, receipt.decision_id "
                    "FROM cayu_completion_proposals AS proposal "
                    "LEFT JOIN cayu_completion_decisions AS decision "
                    "ON decision.proposal_id = proposal.proposal_id "
                    "LEFT JOIN cayu_completion_decision_application_receipts AS receipt "
                    "ON receipt.decision_id = decision.decision_id "
                    "WHERE proposal.attempt_id = %s",
                    (prior.attempt_id,),
                )
                row = await cur.fetchone()
                if row is None or row[0] is None:
                    raise WorkCompletionConflict(
                        "A prior work attempt has not reached a durable decision."
                    )
                if row[1] is None:
                    raise WorkCompletionConflict(
                        "A prior verifier decision has not reached durable task application."
                    )
            started_at = await self._verified_evidence_now(cur)
            # Prior-attempt and decision rows are independent lock domains.
            # They must all settle before the task lease is sampled.
            lease_now = await self._database_now(cur)
            verified_work_support.require_attempt_worker(
                task,
                request.worker_id,
                now=lease_now,
            )
            attempt = WorkAttempt(
                attempt_id=request.attempt_id,
                task_id=request.task_id,
                session_id=request.session_id,
                contract=request.contract,
                execution_profile_fingerprint=request.execution_profile_fingerprint,
                worker_id=request.worker_id,
                ordinal=ordinal,
                request_sha256=request_sha256,
                started_at=started_at,
            )
            await cur.execute(
                "INSERT INTO cayu_work_attempts "
                "(attempt_id, task_id, ordinal, request_sha256, started_at, attempt_json) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (
                    attempt.attempt_id,
                    attempt.task_id,
                    attempt.ordinal,
                    attempt.request_sha256,
                    attempt.started_at,
                    json.dumps(attempt.model_dump(mode="json", warnings=False)),
                ),
            )
            return attempt.model_copy(deep=True)

        return await self._run_owned_mutation(operation)

    async def load_work_attempt(self, attempt_id: str) -> WorkAttempt | None:
        attempt_id = require_clean_nonblank(attempt_id, "attempt_id")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            attempt = await self._load_attempt_row(cur, attempt_id)
            return None if attempt is None else attempt.model_copy(deep=True)

    async def submit_completion_proposal(
        self,
        request: CompletionProposalCreate,
    ) -> CompletionProposal:
        request = copy_completion_proposal_create(request)
        request_sha256 = completion_proposal_request_sha256(request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> CompletionProposal:
            del conn
            await self._lock_verified_work_identity(cur, "proposal", request.proposal_id)
            if (
                await self._load_work_attempt_admission_for_attempt(
                    cur,
                    request.attempt_id,
                    for_update=True,
                )
                is not None
            ):
                raise WorkAttemptAdmissionConflict(
                    "Admitted work attempts require claim-fenced proposal publication."
                )
            existing = await self._load_proposal_row(cur, request.proposal_id, for_update=True)
            if existing is not None:
                if existing.request_sha256 != request_sha256:
                    raise WorkCompletionConflict(
                        "Completion-proposal identity is already bound to another request."
                    )
                return existing.model_copy(deep=True)
            attempt_snapshot = await self._load_attempt_row(cur, request.attempt_id)
            if attempt_snapshot is None:
                raise KeyError(f"Work attempt not found: {request.attempt_id}")
            await self._lock_verified_work_task(cur, attempt_snapshot.task_id)
            attempt = await self._load_attempt_row(cur, request.attempt_id, for_update=True)
            if attempt is None:
                raise KeyError(f"Work attempt not found: {request.attempt_id}")
            await cur.execute(
                "SELECT proposal_id FROM cayu_completion_proposals "
                "WHERE attempt_id = %s FOR UPDATE",
                (request.attempt_id,),
            )
            if await cur.fetchone() is not None:
                raise WorkCompletionConflict(
                    "Work attempt already has a different completion proposal."
                )
            task = await self._load_task_locked(cur, attempt.task_id)
            contract = await self._load_work_contract_row(
                cur,
                attempt.contract,
                for_update=True,
            )
            verified_work_support.require_attempt_current(
                task,
                attempt,
                latest_attempt_id=await self._latest_attempt_id(cur, task.id),
                contract=contract,
                now=await self._database_now(cur),
            )
            proposal = CompletionProposal(
                proposal_id=request.proposal_id,
                attempt_id=request.attempt_id,
                result=request.result,
                evidence_references=request.evidence_references,
                task_id=attempt.task_id,
                contract=attempt.contract,
                request_sha256=request_sha256,
                proposed_at=await self._verified_evidence_now(cur),
            )
            await cur.execute(
                "INSERT INTO cayu_completion_proposals "
                "(proposal_id, attempt_id, task_id, request_sha256, proposed_at, "
                "proposal_json) VALUES (%s, %s, %s, %s, %s, %s)",
                (
                    proposal.proposal_id,
                    proposal.attempt_id,
                    proposal.task_id,
                    proposal.request_sha256,
                    proposal.proposed_at,
                    json.dumps(proposal.model_dump(mode="json", warnings=False)),
                ),
            )
            return proposal.model_copy(deep=True)

        return await self._run_owned_mutation(operation)

    async def submit_admitted_completion_proposal(
        self,
        request: AdmittedCompletionProposalRequest,
    ) -> CompletionProposal:
        from cayu.storage._postgres_task_groups import read_cancellation_requested

        request = copy_admitted_completion_proposal_request(request)
        proposal_request = request.proposal
        proposal_sha256 = completion_proposal_request_sha256(proposal_request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> CompletionProposal:
            del conn
            await self._lock_verified_work_identity(
                cur,
                "admission",
                request.admission_id,
            )
            await self._lock_verified_work_identity(
                cur,
                "proposal",
                proposal_request.proposal_id,
            )
            admission = await self._load_work_attempt_admission_row(
                cur,
                request.admission_id,
                for_update=True,
            )
            if admission is None:
                raise KeyError(f"Work-attempt admission not found: {request.admission_id}")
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
            existing = await self._load_proposal_row(
                cur,
                proposal_request.proposal_id,
                for_update=True,
            )
            if admission.state is WorkAttemptAdmissionState.RELEASED:
                await cur.execute(
                    "SELECT proposal_id FROM cayu_completion_proposals "
                    "WHERE attempt_id = %s FOR UPDATE",
                    (admission.attempt_id,),
                )
                prior = await cur.fetchone()
                if (
                    existing is None
                    or existing.request_sha256 != proposal_sha256
                    or prior is None
                    or prior[0] != proposal_request.proposal_id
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
            await self._lock_verified_work_task(cur, admission.task_id)
            task = await self._load_task_locked(cur, admission.task_id)
            now = await self._verified_lease_now(cur)
            self._ensure_live_work_attempt_admission_claim(admission, now=now)
            if await read_cancellation_requested(cur, task.id):
                raise WorkAttemptAdmissionConflict(
                    "A decided group loser cannot submit a new proposal."
                )
            if existing is not None:
                if existing.request_sha256 != proposal_sha256:
                    raise WorkCompletionConflict(
                        "Completion-proposal identity is bound to another request."
                    )
                return existing.model_copy(deep=True)
            await cur.execute(
                "SELECT 1 FROM cayu_completion_proposals WHERE attempt_id = %s FOR UPDATE",
                (admission.attempt_id,),
            )
            if await cur.fetchone() is not None:
                raise WorkCompletionConflict(
                    "Work attempt already has a different completion proposal."
                )
            contract = await self._load_work_contract_row(
                cur,
                admission.contract,
                for_update=True,
            )
            verified_work_support.require_attempt_state_current(
                task,
                admission.attempt,
                latest_attempt_id=await self._latest_attempt_id(cur, task.id),
                contract=contract,
            )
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
                proposed_at=await self._verified_evidence_now(cur),
            )
            released = WorkAttemptAdmission.model_validate(
                admission.model_copy(
                    update={"state": WorkAttemptAdmissionState.RELEASED}
                ).model_dump(mode="python", warnings=False)
            )
            await cur.execute(
                "INSERT INTO cayu_completion_proposals "
                "(proposal_id, attempt_id, task_id, request_sha256, proposed_at, "
                "proposal_json) VALUES (%s, %s, %s, %s, %s, %s)",
                (
                    proposal.proposal_id,
                    proposal.attempt_id,
                    proposal.task_id,
                    proposal.request_sha256,
                    proposal.proposed_at,
                    json.dumps(proposal.model_dump(mode="json", warnings=False)),
                ),
            )
            await self._update_work_attempt_admission_row(cur, released)
            await self._update_task_snapshot(
                cur,
                task.model_copy(
                    update={
                        "worker_id": None,
                        "lease_expires_at": None,
                        "updated_at": now,
                    }
                ),
            )
            return proposal.model_copy(deep=True)

        return await self._run_owned_mutation(operation)

    async def load_completion_proposal(self, proposal_id: str) -> CompletionProposal | None:
        proposal_id = require_clean_nonblank(proposal_id, "proposal_id")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            proposal = await self._load_proposal_row(cur, proposal_id)
            return None if proposal is None else proposal.model_copy(deep=True)

    async def load_completion_proposal_for_attempt(
        self, attempt_id: str
    ) -> CompletionProposal | None:
        attempt_id = require_clean_nonblank(attempt_id, "attempt_id")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT proposal_id FROM cayu_completion_proposals WHERE attempt_id = %s",
                (attempt_id,),
            )
            row = await cur.fetchone()
            if row is None:
                return None
            proposal = await self._load_proposal_row(cur, row[0])
            if proposal is None or proposal.attempt_id != attempt_id:
                raise WorkCompletionConflict("Proposal index conflicts with its attempt.")
            return proposal.model_copy(deep=True)

    async def prepare_completion_verifier_profile(
        self,
        request: CompletionVerifierProfilePreparationRequest,
    ) -> CompletionVerifierProfileRecord:
        request = copy_completion_verifier_profile_preparation_request(request)
        request_sha256 = completion_verifier_profile_preparation_request_sha256(request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> CompletionVerifierProfileRecord:
            del conn
            await self._lock_verified_work_identity(cur, "verifier-profile", request.proposal_id)
            proposal_snapshot = await self._load_proposal_row(cur, request.proposal_id)
            if proposal_snapshot is None:
                raise KeyError(f"Completion proposal not found: {request.proposal_id}")
            await self._lock_verified_work_task(cur, proposal_snapshot.task_id)
            existing = await self._load_verifier_profile_row(
                cur,
                request.proposal_id,
                for_update=True,
            )
            if existing is not None:
                if existing.request_sha256 != request_sha256:
                    raise WorkCompletionConflict(
                        "Completion-verifier profile is already bound to another request."
                    )
                return copy_completion_verifier_profile_record(existing)
            proposal = await self._load_proposal_row(
                cur,
                request.proposal_id,
                for_update=True,
            )
            if proposal is None:
                raise KeyError(f"Completion proposal not found: {request.proposal_id}")
            attempt = await self._load_attempt_row(cur, proposal.attempt_id, for_update=True)
            if attempt is None:
                raise WorkCompletionConflict("Completion proposal has no durable work attempt.")
            contract = verified_work_support.require_contract_reference(
                await self._load_work_contract_row(cur, proposal.contract, for_update=True),
                proposal.contract,
            )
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
            prior = await self._load_prior_verifier_profile_row(
                cur,
                proposal,
                for_update=True,
            )
            require_completion_verifier_profile_transition(request, prior)
            adoption = request.adoption
            if (
                adoption is not None
                and await self._load_verifier_profile_adoption_row(
                    cur,
                    task_id=request.task_id,
                    idempotency_key=adoption.idempotency_key,
                )
                is not None
            ):
                raise WorkCompletionConflict(
                    "Completion-verifier profile adoption idempotency key is already "
                    "bound to another proposal."
                )
            record = completion_verifier_profile_record_from_preparation(
                request,
                request_sha256=request_sha256,
                prepared_at=await self._verified_evidence_now(cur),
            )
            await cur.execute(
                "INSERT INTO cayu_completion_verifier_profiles "
                "(proposal_id, task_id, attempt_id, profile_fingerprint, request_sha256, "
                "prepared_at, profile_json) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (
                    record.proposal_id,
                    record.task_id,
                    record.attempt_id,
                    record.profile.fingerprint,
                    record.request_sha256,
                    record.prepared_at,
                    json.dumps(record.model_dump(mode="json", warnings=False)),
                ),
            )
            return copy_completion_verifier_profile_record(record)

        return await self._run_owned_mutation(operation)

    async def load_completion_verifier_profile(
        self,
        proposal_id: str,
    ) -> CompletionVerifierProfileRecord | None:
        proposal_id = require_clean_nonblank(proposal_id, "proposal_id")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            profile = await self._load_verifier_profile_row(cur, proposal_id)
            return None if profile is None else copy_completion_verifier_profile_record(profile)

    async def load_prior_completion_verifier_profile(
        self,
        proposal_id: str,
    ) -> CompletionVerifierProfileRecord | None:
        proposal_id = require_clean_nonblank(proposal_id, "proposal_id")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            proposal = await self._load_proposal_row(cur, proposal_id)
            if proposal is None:
                raise KeyError(f"Completion proposal not found: {proposal_id}")
            profile = await self._load_prior_verifier_profile_row(cur, proposal)
            return None if profile is None else copy_completion_verifier_profile_record(profile)

    async def claim_completion_verification(
        self,
        request: CompletionVerificationClaimRequest,
    ) -> CompletionVerificationClaim:
        from cayu.storage._postgres_task_groups import read_cancellation_requested

        request = copy_completion_verification_claim_request(request)
        request_sha256 = completion_verification_claim_request_sha256(request)
        # A claim lost during its commit isn't undone: a worker's next pass asks with the
        # same claim id and gets it back. Once its process has ended, the lease has to end too.
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> CompletionVerificationClaim:
            del conn
            await self._lock_verified_work_identity(cur, "claim", request.claim_id)
            claim_by_id = await self._load_claim_by_id(
                cur,
                request.claim_id,
                for_update=True,
            )
            if claim_by_id is not None and (
                claim_by_id.proposal_id != request.proposal_id
                or claim_by_id.request_sha256 != request_sha256
            ):
                raise WorkCompletionConflict(
                    "Verification-claim identity is already bound to another request."
                )
            proposal_snapshot = await self._load_proposal_row(cur, request.proposal_id)
            if proposal_snapshot is None:
                raise KeyError(f"Completion proposal not found: {request.proposal_id}")
            await self._lock_verified_work_task(cur, proposal_snapshot.task_id)
            proposal = await self._load_proposal_row(
                cur,
                request.proposal_id,
                for_update=True,
            )
            if proposal is None:
                raise KeyError(f"Completion proposal not found: {request.proposal_id}")
            contract = await self._load_work_contract_row(
                cur,
                proposal.contract,
                for_update=True,
            )
            contract = verified_work_support.require_contract_reference(
                contract,
                proposal.contract,
            )
            if request.verifier != contract.verifier:
                raise WorkCompletionConflict(
                    "Verification claim uses a verifier other than the frozen contract verifier."
                )
            profile = await self._load_verifier_profile_row(
                cur,
                request.proposal_id,
                for_update=True,
            )
            if (
                profile is None
                or profile.profile.fingerprint != request.verifier_profile_fingerprint
            ):
                raise WorkCompletionConflict(
                    "Verification claim requires the exact prepared verifier profile."
                )
            current = await self._load_current_claim(
                cur,
                request.proposal_id,
                for_update=True,
            )
            decision = await self._load_decision_for_proposal(
                cur,
                request.proposal_id,
                for_update=True,
            )
            if decision is None and await read_cancellation_requested(cur, proposal.task_id):
                raise _GroupVerificationAdmissionRefused(
                    "A decided group loser cannot dispatch verification."
                )
            if (
                current is not None
                and current.claim_id == request.claim_id
                and current.request_sha256 == request_sha256
            ):
                replay_now = await self._verified_lease_now(cur)
                if current.lease_expires_at > replay_now or decision is not None:
                    return current.model_copy(deep=True)
                raise CompletionVerificationClaimLost(
                    "Verification claim expired and cannot regain authority by replay."
                )
            if decision is not None:
                raise WorkCompletionConflict("Completion proposal already has a durable decision.")
            if claim_by_id is not None:
                raise CompletionVerificationClaimLost(
                    "Verification claim expired and cannot regain authority by replay."
                )
            attempt = await self._load_attempt_row(cur, proposal.attempt_id, for_update=True)
            if attempt is None:
                raise WorkCompletionConflict("Completion proposal has no durable work attempt.")
            task = await self._load_task_locked(cur, proposal.task_id)
            verified_work_support.require_proposal_chain(
                proposal,
                attempt,
                task,
                latest_attempt_id=await self._latest_attempt_id(cur, task.id),
                contract=contract,
            )
            now = await self._verified_lease_now(cur)
            if current is not None and current.lease_expires_at > now:
                raise CompletionVerificationClaimLost(
                    "Completion proposal is owned by another live verifier claim."
                )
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
            await cur.execute(
                "UPDATE cayu_completion_verification_claims SET is_current = FALSE "
                "WHERE proposal_id = %s AND is_current",
                (request.proposal_id,),
            )
            await cur.execute(
                "INSERT INTO cayu_completion_verification_claims "
                "(claim_id, proposal_id, attempt_number, verifier_profile_fingerprint, "
                "request_sha256, lease_expires_at, is_current, claim_json) "
                "VALUES (%s, %s, %s, %s, %s, %s, TRUE, %s)",
                (
                    claim.claim_id,
                    claim.proposal_id,
                    claim.attempt_number,
                    claim.verifier_profile_fingerprint,
                    claim.request_sha256,
                    claim.lease_expires_at,
                    json.dumps(claim.model_dump(mode="json", warnings=False)),
                ),
            )
            return claim.model_copy(deep=True)

        return await self._run_owned_mutation(operation)

    async def load_completion_verification_claim(
        self,
        proposal_id: str,
    ) -> CompletionVerificationClaim | None:
        proposal_id = require_clean_nonblank(proposal_id, "proposal_id")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            claim = await self._load_current_claim(cur, proposal_id)
            return None if claim is None else claim.model_copy(deep=True)

    async def renew_completion_verification_claim(
        self,
        request: CompletionVerificationClaimRequest,
    ) -> CompletionVerificationClaim:
        request = copy_completion_verification_claim_request(request)
        request_sha256 = completion_verification_claim_request_sha256(request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> CompletionVerificationClaim:
            del conn
            await self._lock_verified_work_identity(cur, "claim", request.claim_id)
            proposal_snapshot = await self._load_proposal_row(cur, request.proposal_id)
            if proposal_snapshot is None:
                raise KeyError(f"Completion proposal not found: {request.proposal_id}")
            await self._lock_verified_work_task(cur, proposal_snapshot.task_id)
            proposal = await self._load_proposal_row(
                cur,
                request.proposal_id,
                for_update=True,
            )
            if proposal is None:
                raise KeyError(f"Completion proposal not found: {request.proposal_id}")
            current = await self._load_current_claim(
                cur,
                request.proposal_id,
                for_update=True,
            )
            if (
                current is None
                or current.claim_id != request.claim_id
                or current.worker_id != request.worker_id
                or current.execution_owner_id != request.execution_owner_id
                or current.execution_timeout_seconds != request.execution_timeout_seconds
                or current.verifier != request.verifier
                or current.verifier_profile_fingerprint != request.verifier_profile_fingerprint
                or current.request_sha256 != request_sha256
            ):
                raise CompletionVerificationClaimLost(
                    "Verification claim cannot be renewed without exact current live authority."
                )
            decision = await self._load_decision_for_proposal(
                cur,
                proposal.proposal_id,
                for_update=True,
            )
            if decision is not None:
                raise CompletionVerificationClaimLost(
                    "Verification claim cannot be renewed without exact current live authority."
                )
            attempt = await self._load_attempt_row(cur, proposal.attempt_id, for_update=True)
            if attempt is None:
                raise WorkCompletionConflict("Completion proposal has no durable work attempt.")
            task = await self._load_task_locked(cur, proposal.task_id)
            contract = await self._load_work_contract_row(
                cur,
                proposal.contract,
                for_update=True,
            )
            verified_work_support.require_proposal_chain(
                proposal,
                attempt,
                task,
                latest_attempt_id=await self._latest_attempt_id(cur, task.id),
                contract=contract,
            )
            now = await self._verified_lease_now(cur)
            if current.lease_expires_at <= now:
                raise CompletionVerificationClaimLost(
                    "Verification claim cannot be renewed without exact current live authority."
                )
            renewed = current.model_copy(
                update={
                    "lease_expires_at": max(
                        current.lease_expires_at,
                        now + timedelta(seconds=request.lease_seconds),
                    )
                }
            )
            await cur.execute(
                "UPDATE cayu_completion_verification_claims "
                "SET lease_expires_at = %s, claim_json = %s "
                "WHERE claim_id = %s AND is_current",
                (
                    renewed.lease_expires_at,
                    json.dumps(renewed.model_dump(mode="json", warnings=False)),
                    renewed.claim_id,
                ),
            )
            if cur.rowcount != 1:
                raise CompletionVerificationClaimLost(
                    "Verification claim cannot be renewed without exact current live authority."
                )
            return renewed.model_copy(deep=True)

        return await self._run_owned_mutation(operation)

    async def record_completion_decision(
        self,
        request: CompletionDecisionCreate,
    ) -> CompletionDecision:
        request = copy_completion_decision_create(request)
        request_sha256 = completion_decision_request_sha256(request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> CompletionDecision:
            del conn
            await self._lock_verified_work_identity(cur, "decision", request.decision_id)
            existing = await self._load_decision_row(cur, request.decision_id, for_update=True)
            if existing is not None:
                if existing.request_sha256 != request_sha256:
                    raise WorkCompletionConflict(
                        "Completion-decision identity is already bound to another request."
                    )
                return existing.model_copy(deep=True)
            proposal_snapshot = await self._load_proposal_row(cur, request.proposal_id)
            if proposal_snapshot is None:
                raise KeyError(f"Completion proposal not found: {request.proposal_id}")
            await self._lock_verified_work_task(cur, proposal_snapshot.task_id)
            proposal = await self._load_proposal_row(
                cur,
                request.proposal_id,
                for_update=True,
            )
            if proposal is None:
                raise KeyError(f"Completion proposal not found: {request.proposal_id}")
            prior = await self._load_decision_for_proposal(
                cur,
                request.proposal_id,
                for_update=True,
            )
            if prior is not None:
                raise WorkCompletionConflict(
                    "Completion proposal already has a different durable decision."
                )
            claim = await self._load_current_claim(
                cur,
                proposal.proposal_id,
                for_update=True,
            )
            profile = await self._load_verifier_profile_row(
                cur,
                request.proposal_id,
                for_update=True,
            )
            if (
                claim is None
                or claim.claim_id != request.claim_id
                or claim.worker_id != request.worker_id
                or claim.verifier != request.verifier
                or claim.verifier_profile_fingerprint != request.verifier_profile_fingerprint
                or profile is None
                or profile.profile.fingerprint != request.verifier_profile_fingerprint
            ):
                raise CompletionVerificationClaimLost(
                    "Completion decision requires the current live verifier claim."
                )
            attempt = await self._load_attempt_row(cur, proposal.attempt_id, for_update=True)
            if attempt is None:
                raise WorkCompletionConflict("Completion proposal has no durable work attempt.")
            task = await self._load_task_locked(cur, proposal.task_id)
            contract = await self._load_work_contract_row(
                cur,
                proposal.contract,
                for_update=True,
            )
            contract = verified_work_support.require_proposal_chain(
                proposal,
                attempt,
                task,
                latest_attempt_id=await self._latest_attempt_id(cur, task.id),
                contract=contract,
            )
            validate_completion_decision_contract(contract, request)
            lease_now = await self._verified_lease_now(cur)
            if claim.lease_expires_at <= lease_now:
                raise CompletionVerificationClaimLost(
                    "Completion decision requires the current live verifier claim."
                )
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
                decided_at=await self._verified_evidence_now(cur),
            )
            await cur.execute(
                "INSERT INTO cayu_completion_decisions "
                "(decision_id, proposal_id, task_id, attempt_id, claim_id, "
                "verifier_profile_fingerprint, verdict, "
                "gap_fingerprint, request_sha256, decided_at, decision_json) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    decision.decision_id,
                    decision.proposal_id,
                    decision.task_id,
                    decision.attempt_id,
                    decision.claim_id,
                    decision.verifier_profile_fingerprint,
                    decision.verdict.value,
                    decision.gap_fingerprint,
                    decision.request_sha256,
                    decision.decided_at,
                    json.dumps(decision.model_dump(mode="json", warnings=False)),
                ),
            )
            return decision.model_copy(deep=True)

        return await self._run_owned_mutation(operation)

    async def load_completion_decision(
        self,
        decision_id: str,
    ) -> CompletionDecision | None:
        decision_id = require_clean_nonblank(decision_id, "decision_id")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            decision = await self._load_decision_row(cur, decision_id)
            return None if decision is None else decision.model_copy(deep=True)

    async def load_completion_decision_for_proposal(
        self,
        proposal_id: str,
    ) -> CompletionDecision | None:
        proposal_id = require_clean_nonblank(proposal_id, "proposal_id")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            decision = await self._load_decision_for_proposal(cur, proposal_id)
            return None if decision is None else decision.model_copy(deep=True)

    @staticmethod
    def _verifier_dispatch_from_row(row: Any) -> CompletionVerifierDispatch:
        dispatch = completion_verifier_dispatch_from_document(_json_document(row[6]))
        if (
            dispatch.dispatch_id != row[0]
            or dispatch.proposal_id != row[1]
            or dispatch.task_id != row[2]
            or dispatch.ordinal != row[3]
            or dispatch.request_sha256 != row[4]
            or (dispatch.settlement is not None) != bool(row[5])
        ):
            raise WorkCompletionConflict(
                "Stored completion-verifier dispatch indexes conflict with canonical content."
            )
        return dispatch

    async def _load_verifier_dispatch_row(
        self,
        cur: Any,
        dispatch_id: str,
        *,
        for_update: bool = False,
    ) -> CompletionVerifierDispatch | None:
        await cur.execute(
            "SELECT dispatch_id, proposal_id, task_id, ordinal, request_sha256, settled, "
            "record_json FROM cayu_completion_verifier_dispatches WHERE dispatch_id = %s"
            + (" FOR UPDATE" if for_update else ""),
            (dispatch_id,),
        )
        row = await cur.fetchone()
        return None if row is None else self._verifier_dispatch_from_row(row)

    async def _list_verifier_dispatch_rows(
        self,
        cur: Any,
        proposal_id: str,
        *,
        for_update: bool = False,
    ) -> tuple[CompletionVerifierDispatch, ...]:
        await cur.execute(
            "SELECT dispatch_id, proposal_id, task_id, ordinal, request_sha256, settled, "
            "record_json FROM cayu_completion_verifier_dispatches WHERE proposal_id = %s "
            "ORDER BY ordinal" + (" FOR UPDATE" if for_update else ""),
            (proposal_id,),
        )
        dispatches = tuple(self._verifier_dispatch_from_row(row) for row in await cur.fetchall())
        if tuple(item.ordinal for item in dispatches) != tuple(range(1, len(dispatches) + 1)):
            raise WorkCompletionConflict("Stored completion-verifier dispatch order has gaps.")
        return dispatches

    async def record_completion_verifier_dispatch(
        self,
        request: CompletionVerifierDispatchRequest,
    ) -> CompletionVerifierDispatch:
        request = copy_completion_verifier_dispatch_request(request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> CompletionVerifierDispatch:
            del conn
            await self._lock_verified_work_identity(cur, "dispatch", request.dispatch_id)
            existing = await self._load_verifier_dispatch_row(
                cur, request.dispatch_id, for_update=True
            )
            if existing is not None:
                return replay_completion_verifier_dispatch(existing, request)
            proposal_snapshot = await self._load_proposal_row(cur, request.proposal_id)
            if proposal_snapshot is None:
                raise KeyError(f"Completion proposal not found: {request.proposal_id}")
            await self._lock_verified_work_task(cur, proposal_snapshot.task_id)
            proposal = await self._load_proposal_row(cur, request.proposal_id, for_update=True)
            if proposal is None:
                raise KeyError(f"Completion proposal not found: {request.proposal_id}")
            attempt = await self._load_attempt_row(cur, proposal.attempt_id, for_update=True)
            if attempt is None:
                raise WorkCompletionConflict("Completion proposal has no durable work attempt.")
            task = await self._load_task_locked(cur, proposal.task_id)
            contract = verified_work_support.require_proposal_chain(
                proposal,
                attempt,
                task,
                latest_attempt_id=await self._latest_attempt_id(cur, task.id),
                contract=await self._load_work_contract_row(
                    cur, proposal.contract, for_update=True
                ),
            )
            claim = await self._load_current_claim(cur, proposal.proposal_id, for_update=True)
            profile = await self._load_verifier_profile_row(
                cur, proposal.proposal_id, for_update=True
            )
            decided = (
                await self._load_decision_for_proposal(cur, proposal.proposal_id, for_update=True)
                is not None
            )
            prior = await self._list_verifier_dispatch_rows(
                cur, proposal.proposal_id, for_update=True
            )
            require_completion_verifier_dispatch_admission(
                request,
                proposal=proposal,
                contract_verifier=contract.verifier,
                claim=claim,
                profile_fingerprint=None if profile is None else profile.profile.fingerprint,
                decided=decided,
                existing=prior,
                lease_now=await self._verified_lease_now(cur),
            )
            record = completion_verifier_dispatch_from_request(
                request,
                proposal=proposal,
                ordinal=len(prior) + 1,
                dispatched_at=await self._verified_evidence_now(cur),
            )
            await cur.execute(
                "INSERT INTO cayu_completion_verifier_dispatches "
                "(dispatch_id, proposal_id, task_id, ordinal, request_sha256, settled, "
                "record_json) VALUES (%s, %s, %s, %s, %s, FALSE, %s)",
                (
                    record.dispatch_id,
                    record.proposal_id,
                    record.task_id,
                    record.ordinal,
                    record.request_sha256,
                    json.dumps(completion_verifier_dispatch_document(record)),
                ),
            )
            return copy_completion_verifier_dispatch(record)

        return await self._run_owned_mutation(operation)

    async def settle_completion_verifier_dispatch(
        self,
        request: CompletionVerifierDispatchSettlementRequest,
    ) -> CompletionVerifierDispatch:
        request = copy_completion_verifier_dispatch_settlement_request(request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> CompletionVerifierDispatch:
            del conn
            await self._lock_verified_work_identity(cur, "dispatch", request.dispatch_id)
            existing = await self._load_verifier_dispatch_row(
                cur, request.dispatch_id, for_update=True
            )
            if existing is None:
                raise KeyError(f"Completion verifier dispatch not found: {request.dispatch_id}")
            updated, changed = settle_completion_verifier_dispatch_record(
                existing,
                request,
                settled_at=await self._verified_evidence_now(cur),
            )
            if changed:
                await cur.execute(
                    "UPDATE cayu_completion_verifier_dispatches "
                    "SET settled = TRUE, record_json = %s "
                    "WHERE dispatch_id = %s AND NOT settled",
                    (
                        json.dumps(completion_verifier_dispatch_document(updated)),
                        updated.dispatch_id,
                    ),
                )
                if cur.rowcount != 1:
                    raise WorkCompletionConflict(
                        "Completion verifier dispatch settlement lost its record."
                    )
            return copy_completion_verifier_dispatch(updated)

        return await self._run_owned_mutation(operation)

    async def list_completion_verifier_dispatches(
        self,
        proposal_id: str,
    ) -> tuple[CompletionVerifierDispatch, ...]:
        proposal_id = require_clean_nonblank(proposal_id, "proposal_id")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            return await self._list_verifier_dispatch_rows(cur, proposal_id)

    @staticmethod
    def _evaluation_run_from_row(row: Any) -> CompletionEvaluationRun:
        run = completion_evaluation_run_from_document(_json_document(row[6]))
        if (
            run.effect_id != row[0]
            or run.proposal_id != row[1]
            or run.task_id != row[2]
            or run.run_ordinal != row[3]
            or run.request_sha256 != row[4]
            or (run.settlement is not None) != bool(row[5])
        ):
            raise WorkCompletionConflict(
                "Stored completion-evaluation indexes conflict with canonical content."
            )
        return run

    async def _load_evaluation_run_row(
        self,
        cur: Any,
        effect_id: str,
        *,
        for_update: bool = False,
    ) -> CompletionEvaluationRun | None:
        await cur.execute(
            "SELECT effect_id, proposal_id, task_id, run_ordinal, request_sha256, settled, "
            "record_json FROM cayu_completion_evaluation_runs WHERE effect_id = %s"
            + (" FOR UPDATE" if for_update else ""),
            (effect_id,),
        )
        row = await cur.fetchone()
        return None if row is None else self._evaluation_run_from_row(row)

    async def _list_evaluation_run_rows(
        self,
        cur: Any,
        proposal_id: str,
        *,
        for_update: bool = False,
    ) -> tuple[CompletionEvaluationRun, ...]:
        await cur.execute(
            "SELECT effect_id, proposal_id, task_id, run_ordinal, request_sha256, settled, "
            "record_json FROM cayu_completion_evaluation_runs WHERE proposal_id = %s "
            "ORDER BY run_ordinal" + (" FOR UPDATE" if for_update else ""),
            (proposal_id,),
        )
        runs = tuple(self._evaluation_run_from_row(row) for row in await cur.fetchall())
        if tuple(item.run_ordinal for item in runs) != tuple(range(1, len(runs) + 1)):
            raise WorkCompletionConflict("Stored completion-evaluation run order has gaps.")
        return runs

    async def record_completion_evaluation_run(
        self,
        request: CompletionEvaluationRunRequest,
    ) -> CompletionEvaluationRun:
        request = copy_completion_evaluation_run_request(request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> CompletionEvaluationRun:
            del conn
            await self._lock_verified_work_identity(cur, "evaluation", request.effect_id)
            existing = await self._load_evaluation_run_row(cur, request.effect_id, for_update=True)
            if existing is not None:
                return replay_completion_evaluation_run(existing, request)
            proposal_snapshot = await self._load_proposal_row(cur, request.proposal_id)
            if proposal_snapshot is None:
                raise KeyError(f"Completion proposal not found: {request.proposal_id}")
            await self._lock_verified_work_task(cur, proposal_snapshot.task_id)
            proposal = await self._load_proposal_row(cur, request.proposal_id, for_update=True)
            if proposal is None:
                raise KeyError(f"Completion proposal not found: {request.proposal_id}")
            attempt = await self._load_attempt_row(cur, proposal.attempt_id, for_update=True)
            if attempt is None:
                raise WorkCompletionConflict("Completion proposal has no durable work attempt.")
            task = await self._load_task_locked(cur, proposal.task_id)
            contract = verified_work_support.require_proposal_chain(
                proposal,
                attempt,
                task,
                latest_attempt_id=await self._latest_attempt_id(cur, task.id),
                contract=await self._load_work_contract_row(
                    cur, proposal.contract, for_update=True
                ),
            )
            claim = await self._load_current_claim(cur, proposal.proposal_id, for_update=True)
            decided = (
                await self._load_decision_for_proposal(cur, proposal.proposal_id, for_update=True)
                is not None
            )
            prior = await self._list_evaluation_run_rows(cur, proposal.proposal_id, for_update=True)
            require_completion_evaluation_admission(
                request,
                proposal=proposal,
                contract_evaluation=contract.evaluation,
                claim=claim,
                decided=decided,
                existing=prior,
                lease_now=await self._verified_lease_now(cur),
            )
            record = completion_evaluation_run_from_request(
                request, proposal=proposal, started_at=await self._verified_evidence_now(cur)
            )
            await cur.execute(
                "INSERT INTO cayu_completion_evaluation_runs "
                "(effect_id, proposal_id, task_id, run_ordinal, request_sha256, settled, "
                "record_json) VALUES (%s, %s, %s, %s, %s, FALSE, %s)",
                (
                    record.effect_id,
                    record.proposal_id,
                    record.task_id,
                    record.run_ordinal,
                    record.request_sha256,
                    json.dumps(completion_evaluation_run_document(record)),
                ),
            )
            return copy_completion_evaluation_run(record)

        return await self._run_owned_mutation(operation)

    async def settle_completion_evaluation_run(
        self,
        request: CompletionEvaluationSettlementRequest,
    ) -> CompletionEvaluationRun:
        request = copy_completion_evaluation_settlement_request(request)
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> CompletionEvaluationRun:
            del conn
            await self._lock_verified_work_identity(cur, "evaluation", request.effect_id)
            existing = await self._load_evaluation_run_row(cur, request.effect_id, for_update=True)
            if existing is None:
                raise KeyError(f"Completion evaluation run not found: {request.effect_id}")
            updated, changed = settle_completion_evaluation_run_record(
                existing, request, settled_at=await self._verified_evidence_now(cur)
            )
            if changed:
                await cur.execute(
                    "UPDATE cayu_completion_evaluation_runs "
                    "SET settled = TRUE, record_json = %s "
                    "WHERE effect_id = %s AND NOT settled",
                    (json.dumps(completion_evaluation_run_document(updated)), updated.effect_id),
                )
                if cur.rowcount != 1:
                    raise WorkCompletionConflict(
                        "Completion evaluation settlement lost its record."
                    )
            return copy_completion_evaluation_run(updated)

        return await self._run_owned_mutation(operation)

    async def list_completion_evaluation_runs(
        self,
        proposal_id: str,
    ) -> tuple[CompletionEvaluationRun, ...]:
        proposal_id = require_clean_nonblank(proposal_id, "proposal_id")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            return await self._list_evaluation_run_rows(cur, proposal_id)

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
        await self._ensure_ready()

        async def operation(conn: Any, cur: Any) -> Task:
            del conn
            await self._lock_verified_work_identity(cur, "decision", request.decision_id)
            await cur.execute(
                "SELECT task_id, idempotency_key FROM "
                "cayu_completion_decision_application_receipts "
                "WHERE decision_id = %s FOR UPDATE",
                (request.decision_id,),
            )
            prior_receipt_key = await cur.fetchone()
            if prior_receipt_key is not None:
                prior_task_id, prior_idempotency_key = prior_receipt_key
                if (
                    prior_task_id != request.task_id
                    or prior_idempotency_key != request.idempotency_key
                ):
                    raise WorkCompletionConflict(
                        "Completion decision was already applied under another identity."
                    )
                receipt = await self._load_application_receipt(
                    cur,
                    prior_task_id,
                    prior_idempotency_key,
                    for_update=True,
                )
                if receipt is None:
                    raise WorkCompletionConflict(
                        "Completion decision application has inconsistent durable authority."
                    )
                if receipt.request_sha256 != request_sha256:
                    raise WorkCompletionConflict(
                        "Decision-application identity is already bound to another request."
                    )
                return receipt.task.model_copy(deep=True)
            await self._lock_verified_work_task(cur, request.task_id)
            task = await self._load_task_locked(cur, request.task_id)
            receipt = await self._load_application_receipt(
                cur,
                request.task_id,
                request.idempotency_key,
                for_update=True,
            )
            if receipt is not None:
                if receipt.request_sha256 != request_sha256:
                    raise WorkCompletionConflict(
                        "Decision-application identity is already bound to another request."
                    )
                return receipt.task.model_copy(deep=True)
            decision = await self._load_decision_row(
                cur,
                request.decision_id,
                for_update=True,
            )
            if decision is None:
                raise KeyError(f"Completion decision not found: {request.decision_id}")
            if decision.task_id != task.id:
                raise WorkCompletionConflict("Completion decision belongs to another task.")
            contract = await self._require_task_contract(cur, task, decision.contract)
            attempt = await self._load_attempt_row(cur, decision.attempt_id, for_update=True)
            if attempt is None:
                raise WorkCompletionConflict("Completion decision has no work attempt.")
            verified_work_support.require_decision_attempt_current(
                task,
                attempt,
                latest_attempt_id=await self._latest_attempt_id(cur, task.id),
                contract=contract,
            )
            proposal = await self._load_proposal_row(
                cur,
                decision.proposal_id,
                for_update=True,
            )
            if proposal is None:
                raise WorkCompletionConflict("Completion decision has no completion proposal.")
            profile = await self._load_verifier_profile_row(
                cur,
                proposal.proposal_id,
                for_update=True,
            )
            if (
                profile is None
                or profile.profile.fingerprint != decision.verifier_profile_fingerprint
            ):
                raise WorkCompletionConflict(
                    "Completion decision has no exact verifier-profile authority."
                )
            await cur.execute(
                "SELECT COUNT(*) FROM cayu_completion_decisions "
                "WHERE task_id = %s AND verdict = %s AND gap_fingerprint = %s",
                (task.id, CompletionVerdict.REJECTED.value, decision.gap_fingerprint),
            )
            count_row = await cur.fetchone()
            matching_gap_count = 0 if count_row is None else int(count_row[0])
            updated, receipt = verified_work_support.plan_decision_application(
                request,
                request_sha256=request_sha256,
                task=task,
                decision=decision,
                proposal=proposal,
                attempt=attempt,
                contract=contract,
                matching_gap_count=matching_gap_count,
                now=await self._database_now(cur),
            )
            if updated != task:
                await self._update_task_snapshot(cur, updated)
                await self._record_task_transition(cur, task, updated)
            await cur.execute(
                "INSERT INTO cayu_completion_decision_application_receipts "
                "(task_id, idempotency_key, decision_id, request_sha256, applied_at, "
                "receipt_json) VALUES (%s, %s, %s, %s, %s, %s)",
                (
                    receipt.task_id,
                    receipt.idempotency_key,
                    receipt.decision_id,
                    receipt.request_sha256,
                    receipt.applied_at,
                    json.dumps(receipt.model_dump(mode="json", warnings=False)),
                ),
            )
            return updated.model_copy(deep=True)

        return await self._run_owned_mutation(operation)

    async def load_completion_decision_application_receipt(
        self,
        task_id: str,
        idempotency_key: str,
    ) -> CompletionDecisionApplicationReceipt | None:
        task_id = require_clean_nonblank(task_id, "task_id")
        idempotency_key = validate_work_completion_idempotency_key(idempotency_key)
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            receipt = await self._load_application_receipt(
                cur,
                task_id,
                idempotency_key,
            )
            return None if receipt is None else receipt.model_copy(deep=True)
