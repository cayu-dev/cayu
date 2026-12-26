"""Tasks fenced after their worker was lost: recognize them, report them and settle them.

Cayu never hands a started task to another worker. When the lease of a worker
that dispatched a task expires, expired-claim reclamation fences the task as a
cancellation request: it stays ``claimed`` with ``status_reason``
``"cancellation_requested"`` (``"retry_cancellation_requested"`` for a retry
series). Cancelling ``run_task_worker`` records the same fence, so a process
that exits before its handler returns leaves the same state once its lease
expires. Cayu can't prove the old handler stopped, so the task stays claimed
until the application settles it. A deploy that replaces a worker during a
non-restartable task is the common way to get here. From the moment the lease
expires until reclamation records that fence, the task is still a started
claim nobody holds, and it already counts as fenced after worker loss.

Each part works on its own:

- :func:`is_fenced_after_worker_loss` tells such a task from a live claim.
- ``TaskQuery(fenced_after_worker_loss=True)`` lists only them, and ``False``
  leaves them out, for example from an "is a run already queued?" check.
- :func:`reconcile_abandoned_tasks` settles the ones held by workers the caller
  knows are gone, through ``reconcile_abandoned_task_cancellation``, or with
  ``settlement="restart"`` requeues the restartable ones through
  ``restart_abandoned_task`` and cancels the rest.
- ``run_task_worker(reconcile_abandoned_after_s=...)`` and ``cayu worker
  --reconcile-abandoned-after-seconds`` use it for a declared single-worker
  deployment (``restart_abandoned=True`` and ``--restart-abandoned`` choose the
  restart), and every task worker logs a warning for each fenced task it finds.
  The worker reclaims expired claims and looks for fenced tasks on a timer,
  also while its handler is busy.
"""

from __future__ import annotations

import inspect
import logging
import os
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from hashlib import sha256
from math import isfinite
from time import monotonic

from pydantic import BaseModel, ConfigDict, field_validator

from cayu._clock import normalize_utc_datetime
from cayu._validation import require_clean_nonblank
from cayu.approvals.tools import ResolutionActor, ResolutionActorSource
from cayu.tasks._cancellation import _deferrable_root
from cayu.tasks._lease_clock import reports_lease_clock
from cayu.tasks.cancellation import (
    _POSITIVE_TASK_CANCELLATION_RECONCILIATION_OUTCOMES,
    _TASK_CANCELLATION_REQUESTED_REASON,
    _TASK_RETRY_CANCELLATION_REQUESTED_REASON,
    _TASK_RETRY_RECONCILIATION_EVIDENCE_ID_MAX_BYTES,
    _TASK_RETRY_RECONCILIATION_VERSION_MAX_BYTES,
    TaskCancellationReconciliationOutcome,
)
from cayu.tasks.queries import TaskOrder, TaskQuery, copy_task_query
from cayu.tasks.records import (
    TASK_MAX_RESTARTS_LIMIT,
    Task,
    TaskClaimLost,
    TaskStatus,
    _validate_task_retry_reconciliation_identity,
    copy_task,
)
from cayu.tasks.restart import (
    DEFAULT_MAX_ABANDONED_RESTARTS,
    RESTART_LIMIT_EVIDENCE_PREFIX,
    TaskRestartLimitReached,
    abandoned_restarts_used,
    counted_restart,
    fenced_by_worker_loss,
    left_by_restart,
    planned_stop_evidence,
    require_application_evidence_id,
    restart_observed_abandoned_task,
    task_restart_limit,
)
from cayu.tasks.store import TaskStore
from cayu.tasks.terminalization import TaskTerminalizationConflict, _LocalExecutionAttemptBlocked

#: The validator ``run_task_worker(reconcile_abandoned_after_s=...)`` records.
SINGLE_WORKER_VALIDATOR_ID = "cayu.task-worker.single-worker"
SINGLE_WORKER_VALIDATOR_VERSION = "1"
#: Set by ``cayu worker --reconcile-abandoned-after-seconds`` for the worker process.
RECONCILE_ABANDONED_AFTER_ENV = "CAYU_WORKER_RECONCILE_ABANDONED_AFTER_S"
#: Set by ``cayu worker --restart-abandoned`` for the worker process.
RESTART_ABANDONED_ENV = "CAYU_WORKER_RESTART_ABANDONED"
#: Set by ``cayu worker --max-abandoned-restarts`` for the worker process.
MAX_ABANDONED_RESTARTS_ENV = "CAYU_WORKER_MAX_ABANDONED_RESTARTS"
#: Set to ``0`` by ``cayu worker --no-cloud-exit-settlement``: task workers don't settle
#: from Cayu Cloud's worker exit record (``cayu.tasks.cloud_worker_exits``).
CLOUD_EXIT_SETTLEMENT_ENV = "CAYU_WORKER_CLOUD_EXIT_SETTLEMENT"

_FENCE_REASONS = frozenset(
    {_TASK_CANCELLATION_REQUESTED_REASON, _TASK_RETRY_CANCELLATION_REQUESTED_REASON}
)
_HELD_STATUSES = frozenset({TaskStatus.CLAIMED, TaskStatus.RUNNING})
# A worker reads fenced tasks this many at a time, and at most _SCAN_MAX per scan.
_SCAN_PAGE = 100
_SCAN_MAX = 1_000
# A run that scans once (``--until-idle``) reads every fenced task in one scan, up
# to this many; more than that is unusual enough for someone to look.
_WHOLE_PASS_SCAN_MAX = 100_000

logger = logging.getLogger(__name__)

#: Called with each task cancelled because it had used its restarts after worker loss.
RestartLimitHandler = Callable[[Task], Awaitable[None] | None]


def _lease_evidence(lease_expires_at: datetime) -> str:
    return f"lease-expired-at:{lease_expires_at.isoformat()}"


#: What a store accepts for an evidence id, less the longest text a settlement adds to one.
_EVIDENCE_ID_MAX_BYTES = _TASK_RETRY_RECONCILIATION_EVIDENCE_ID_MAX_BYTES - len(
    f"{RESTART_LIMIT_EVIDENCE_PREFIX}{TASK_MAX_RESTARTS_LIMIT}:"
    f":{_lease_evidence(datetime.max.replace(tzinfo=UTC))}"
)


class AbandonedTaskEvidence(BaseModel):
    """What shows that a lost worker's task may be settled.

    ``evidence_id`` identifies the fact, such as a receipt or another system's status of the
    request. It is recorded with the expired lease after it, so the same fact can settle the
    same task again after another worker loss. ``validator_id`` and ``validator_version`` name
    the check that read it; left out, they are the caller's own. ``outcome`` says what became
    of the task's effect. Only ``quiescent`` lets a restartable task run again. A task whose
    effect completed or failed is cancelled, with the outcome recorded.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    evidence_id: str
    outcome: TaskCancellationReconciliationOutcome = TaskCancellationReconciliationOutcome.QUIESCENT
    validator_id: str | None = None
    validator_version: str | None = None

    @field_validator("evidence_id", "validator_id", "validator_version")
    @classmethod
    def validate_identity(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        max_bytes = {
            "evidence_id": _EVIDENCE_ID_MAX_BYTES,
            "validator_id": _TASK_RETRY_RECONCILIATION_EVIDENCE_ID_MAX_BYTES,
            "validator_version": _TASK_RETRY_RECONCILIATION_VERSION_MAX_BYTES,
        }[info.field_name]
        if info.field_name == "evidence_id":
            require_application_evidence_id(value)
        return _validate_task_retry_reconciliation_identity(
            value, info.field_name, max_bytes=max_bytes
        )

    @field_validator("outcome")
    @classmethod
    def validate_outcome(
        cls, value: TaskCancellationReconciliationOutcome
    ) -> TaskCancellationReconciliationOutcome:
        if value not in _POSITIVE_TASK_CANCELLATION_RECONCILIATION_OUTCOMES:
            raise ValueError("outcome must be positive evidence; return None to leave the task.")
        return value


#: Returns the evidence for one task, or ``None`` to leave the task as it is.
AbandonedTaskEvidenceProvider = Callable[
    [Task], AbandonedTaskEvidence | None | Awaitable[AbandonedTaskEvidence | None]
]


async def _evidence_for(
    provider: AbandonedTaskEvidenceProvider, task: Task
) -> AbandonedTaskEvidence | None:
    # One task's failure must not stop the others. Without evidence the task stays fenced.
    try:
        evidence = provider(copy_task(task))
        if inspect.isawaitable(evidence):
            evidence = await evidence
        if evidence is not None and type(evidence) is not AbandonedTaskEvidence:
            raise TypeError("evidence_for must return an AbandonedTaskEvidence or None.")
        return evidence
    except Exception:
        logger.exception(
            "Reading the evidence for fenced task %s (type %s) failed; it is left as it is.",
            task.id,
            task.type,
        )
        return None


def cancelled_at_restart_limit(task: Task) -> bool:
    """Whether ``task`` was cancelled because it had used its restarts after worker loss.

    True for a restartable task that :func:`reconcile_abandoned_tasks` (or a task worker
    declared the only one) cancelled at its ``max_restarts``. It reads the settled
    cancellation stored on the task, so it answers the same at any later time, for
    example for tasks listed with ``TaskQuery(status="cancelled", type=...)``.
    """

    if task.status is not TaskStatus.CANCELLED or type(task.status_payload) is not dict:
        return False
    reconciliation = task.status_payload.get("cancellation_reconciliation")
    evidence = reconciliation.get("evidence") if type(reconciliation) is dict else None
    evidence_id = evidence.get("evidence_id") if type(evidence) is dict else None
    return type(evidence_id) is str and evidence_id.startswith(RESTART_LIMIT_EVIDENCE_PREFIX)


async def _notify_restart_limit(handler: RestartLimitHandler | None, task: Task) -> None:
    # The task is already settled; a failing handler must not undo or block that.
    if handler is None:
        return
    try:
        result = handler(task)
        if inspect.isawaitable(result):
            await result
    except Exception:
        logger.exception(
            "on_restart_limit_reached failed for task %s (type %s), which stays cancelled.",
            task.id,
            task.type,
        )


class AbandonedTaskSettlement(StrEnum):
    """How a task fenced after worker loss is settled once its worker is known gone.

    ``CANCEL`` settles every such task as cancelled. ``RESTART`` requeues a task
    created with ``restartable=True`` (see ``restart_abandoned_task``) while it
    has restarts left, unless someone asked to cancel it, and cancels every
    other task as ``CANCEL`` does.
    """

    CANCEL = "cancel"
    RESTART = "restart"


def is_fenced_after_worker_loss(task: Task, now: datetime | None = None) -> bool:
    """Whether ``task`` lost its worker after its handler started.

    That is a task held only by a cancellation fence whose worker's lease
    expired, or an ordinary claim whose handler started and whose worker's lease
    expired before expired-claim reclamation recorded that fence. Either way it
    still lists as ``claimed`` (or ``running``), but no worker will run or claim
    it again until it is reconciled. A live claim, a cancellation a live worker
    is still draining, and an expired claim whose handler never started (which
    reclamation returns to ``pending``) are not fenced. ``now`` defaults to the
    local time, while stores decide lease expiry by their own clock;
    ``TaskQuery(fenced_after_worker_loss=True)`` asks the store.
    """

    now = datetime.now(UTC) if now is None else normalize_utc_datetime(now, "now")
    return (
        held_after_worker_loss(task)
        and task.lease_expires_at is not None
        and task.lease_expires_at <= now
    )


def held_after_worker_loss(task: Task) -> bool:
    """Whether ``task`` counts as fenced after worker loss once its worker's lease expires.

    It has a cancellation fence, or it is an ordinary claim whose handler
    started, which expired-claim reclamation fences instead of returning to
    ``pending``. The lease itself isn't checked, so listings filtered with
    ``TaskQuery(fenced_after_worker_loss=True)`` keep the store's decision.
    """

    return has_cancellation_fence(task) or (
        task.status is TaskStatus.CLAIMED
        and task.session_id is None
        and task.started_at is not None
        and task.worker_id is not None
        and task.lease_expires_at is not None
    )


def has_cancellation_fence(task: Task) -> bool:
    """Whether ``task`` is held by a worker with a pending cancellation, whatever its lease."""

    if type(task) is not Task:
        raise TypeError("task must be a Task.")
    return (
        task.status in _HELD_STATUSES
        and task.status_reason in _FENCE_REASONS
        and task.worker_id is not None
        and task.lease_expires_at is not None
    )


async def _execution_checks_for_fenced_tasks(
    task_store: TaskStore, tasks: Iterable[Task]
) -> dict[str, str]:
    """Return the checks a person must make for this page before automatic recovery."""
    # Reclamation skips any blocked started claim. Once a cancellation is recorded,
    # only a deferrable root checks attempts on automatic restart or cancellation.
    candidates = [
        task
        for task in tasks
        if task.session_id is None
        and task.retry_series is None
        and (not has_cancellation_fence(task) or _deferrable_root(task))
    ]
    if not candidates:
        return {}
    # A quiescent attempt can still have an unknown external effect, so the
    # containment recovery list cannot answer this question.
    blocked = await task_store._local_execution_blocked_task_ids([t.id for t in candidates])
    if blocked is None:
        return {
            task.id: "check whether local execution or its effects prevent automatic recovery"
            for task in candidates
        }
    # The lookup reports a retry fence, not whether a receipt can still arrive.
    verify = "verify the old worker and command can no longer act and check external effects"
    reconcile = "call reconcile_abandoned_task_cancellation with evidence for the same claim"
    return {
        task.id: (
            f"{verify}, then {reconcile}"
            if has_cancellation_fence(task)
            else "retry reclamation only if a pending attempt gets a retry-admissible receipt. "
            f"A terminal unknown outcome cannot be replaced. To cancel, {verify}. "
            "Call request_claimed_task_cancellation with the observed worker_id, "
            "claim_generation and an explicit operator reason. Stop if the claim changes. "
            f"Otherwise {reconcile}"
        )
        for task in candidates
        if task.id in blocked
    }


def abandoned_task_settlement(task: Task) -> str:
    """How the application settles a fenced task, in one sentence for logs and CLI output.

    It also says why a task can't be restarted after worker loss, when it can't,
    and that a task worker's expired-claim reclamation fences it first when that
    fence isn't recorded yet.
    """

    settlement = _fenced_task_settlement(task)
    if has_cancellation_fence(task):
        return settlement
    return f"a task worker's expired-claim reclamation records its fence first; then {settlement}"


def _fenced_task_settlement(task: Task) -> str:
    if task.retry_series is not None:
        return (
            "it is a retry-series attempt, which can't be restarted after worker loss: "
            "settle it with TaskStore.reconcile_task_retry_cancellation and "
            "retry-specific evidence"
        )
    if task.session_id is not None:
        return (
            f"it is attached to session {task.session_id}, so it can't be restarted after "
            "worker loss: a task worker that recovers interrupted handoffs (the default) "
            "and whose query matches the task "
            "settles it as cancelled once its session can be interrupted, unless the "
            "session needs a person or waits on a subagent; then settle the session first "
            "and reconcile the task with TaskStore.reconcile_task_cancellation"
        )
    if task.restartable:
        return (
            "once its worker's process is gone, restart it with restart_abandoned_task or "
            "settle it with reconcile_abandoned_task_cancellation, or declare a "
            "single-worker deployment with run_task_worker(reconcile_abandoned_after_s=..., "
            "restart_abandoned=True) or cayu worker --reconcile-abandoned-after-seconds "
            "--restart-abandoned"
        )
    return (
        "it wasn't created with restartable=True, so it can't be restarted after worker "
        "loss: once its worker's process is gone, settle it with "
        "reconcile_abandoned_task_cancellation, or declare a single-worker deployment "
        "with run_task_worker(reconcile_abandoned_after_s=...) or "
        "cayu worker --reconcile-abandoned-after-seconds"
    )


def validate_reconcile_abandoned_after_s(value: float, name: str) -> float:
    """Return a finite, non-negative number of seconds, or raise ``ValueError``."""

    if type(value) not in {int, float} or not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite, non-negative number of seconds.")
    return float(value)


def reconcile_abandoned_after_from_environment(value: float | None) -> float | None:
    """The worker option, falling back to ``CAYU_WORKER_RECONCILE_ABANDONED_AFTER_S``."""

    if value is not None:
        return validate_reconcile_abandoned_after_s(value, "reconcile_abandoned_after_s")
    raw = os.environ.get(RECONCILE_ABANDONED_AFTER_ENV)
    if raw is None or not raw.strip():
        return None
    try:
        parsed = float(raw)
    except ValueError:
        raise ValueError(f"{RECONCILE_ABANDONED_AFTER_ENV} must be a number of seconds.") from None
    return validate_reconcile_abandoned_after_s(parsed, RECONCILE_ABANDONED_AFTER_ENV)


def abandoned_task_settlement_choice(
    value: AbandonedTaskSettlement | str,
) -> AbandonedTaskSettlement:
    """Return ``value`` as an :class:`AbandonedTaskSettlement`, or raise ``ValueError``."""

    if not isinstance(value, str):
        raise TypeError("settlement must be 'cancel' or 'restart'.")
    try:
        return AbandonedTaskSettlement(value)
    except ValueError:
        raise ValueError("settlement must be 'cancel' or 'restart'.") from None


def validate_max_restarts(value: int, name: str) -> int:
    """Return a restart cap between 0 and ``TASK_MAX_RESTARTS_LIMIT``, or raise ``ValueError``."""

    if type(value) is not int or not 0 <= value <= TASK_MAX_RESTARTS_LIMIT:
        raise ValueError(f"{name} must be an int from 0 to {TASK_MAX_RESTARTS_LIMIT}.")
    return value


def cloud_exit_settlement_enabled(
    enabled: bool | None, environ: Mapping[str, str] | None = None
) -> bool:
    """Whether a task worker settles from Cayu Cloud's worker exit record.

    ``None`` means yes where Cloud bound ``CAYU_WORKER_EXITS_URL``, unless
    ``CAYU_WORKER_CLOUD_EXIT_SETTLEMENT`` is ``0``.
    """

    if enabled is None:
        environ = os.environ if environ is None else environ
        return bool(environ.get("CAYU_WORKER_EXITS_URL", "").strip()) and (
            environ.get(CLOUD_EXIT_SETTLEMENT_ENV, "").strip() != "0"
        )
    if type(enabled) is not bool:
        raise TypeError("settle_cloud_worker_exits must be a bool or None.")
    return enabled


def restart_abandoned_from_environment(
    restart_abandoned: bool | None,
    max_restarts: int | None,
    *,
    reconcile_abandoned_after_s: float | None,
    cloud_exit_settlement: bool = False,
) -> tuple[AbandonedTaskSettlement, int]:
    """The worker's settlement and restart cap, falling back to the ``cayu worker`` variables.

    A cap applies with ``restart_abandoned=True``, or to Cloud exit settlement
    (``cloud_exit_settlement``), which restarts restartable tasks without declaring a
    single worker.
    """

    if restart_abandoned is None:
        raw = os.environ.get(RESTART_ABANDONED_ENV, "").strip().lower()
        if raw in {"", "0", "false", "no"}:
            restart_abandoned = False
        elif raw in {"1", "true", "yes"}:
            restart_abandoned = True
        else:
            raise ValueError(f"{RESTART_ABANDONED_ENV} must be 1 or 0.")
    elif type(restart_abandoned) is not bool:
        raise TypeError("restart_abandoned must be a bool or None.")
    if max_restarts is None:
        raw = os.environ.get(MAX_ABANDONED_RESTARTS_ENV, "").strip()
        if raw:
            try:
                parsed = int(raw)
            except ValueError:
                raise ValueError(f"{MAX_ABANDONED_RESTARTS_ENV} must be a whole number.") from None
            max_restarts = validate_max_restarts(parsed, MAX_ABANDONED_RESTARTS_ENV)
    else:
        max_restarts = validate_max_restarts(max_restarts, "max_abandoned_restarts")
    if max_restarts is not None and not (restart_abandoned or cloud_exit_settlement):
        raise ValueError(
            "max_abandoned_restarts only applies with restart_abandoned=True or Cayu Cloud "
            "worker-exit settlement."
        )
    if restart_abandoned and reconcile_abandoned_after_s is None:
        raise ValueError(
            "restart_abandoned=True needs reconcile_abandoned_after_s: only a declared "
            "single worker settles fenced tasks itself."
        )
    return (
        AbandonedTaskSettlement.RESTART if restart_abandoned else AbandonedTaskSettlement.CANCEL,
        DEFAULT_MAX_ABANDONED_RESTARTS if max_restarts is None else max_restarts,
    )


def fenced_task_scan_query(query: TaskQuery | None = None) -> TaskQuery:
    """List fenced tasks within a worker claim query's scope, oldest change first."""

    query = copy_task_query(query)
    return TaskQuery(
        type=query.type,
        types=query.types,
        parent_task_id=query.parent_task_id,
        assigned_agent_name=query.assigned_agent_name,
        has_work_contract=query.has_work_contract,
        fenced_after_worker_loss=True,
        limit=_SCAN_PAGE,
        order_by=TaskOrder.UPDATED_AT_ASC,
    )


async def _list_fenced(
    task_store: TaskStore,
    query: TaskQuery,
    *,
    max_tasks: int | None = None,
) -> tuple[list[Task], int | None]:
    """Read fenced tasks page by page from ``query.offset``.

    Returns the tasks and the offset to continue from, or ``None`` once the last
    page was read. Fenced tasks don't change until they are settled, so the
    order is stable while the pages are read. A started claim whose fence
    reclamation records meanwhile moves to the end, which can shift a later page
    by one task; the next scan reads it.
    """

    tasks: list[Task] = []
    offset = query.offset
    while True:
        page = await task_store.list_tasks(query.model_copy(update={"offset": offset}))
        tasks.extend(page)
        offset += len(page)
        if len(page) < query.limit:
            return tasks, None
        if max_tasks is not None and len(tasks) >= max_tasks:
            return tasks, offset


async def reconcile_abandoned_tasks(
    task_store: TaskStore,
    *,
    live_worker_ids: Collection[str],
    validator_id: str,
    validator_version: str,
    query: TaskQuery | None = None,
    reconciled_by: ResolutionActor | None = None,
    settlement: AbandonedTaskSettlement | str = AbandonedTaskSettlement.CANCEL,
    max_restarts: int = DEFAULT_MAX_ABANDONED_RESTARTS,
    on_restart_limit_reached: RestartLimitHandler | None = None,
    evidence_for: AbandonedTaskEvidenceProvider | None = None,
) -> list[Task]:
    """Settle fenced tasks held by workers the caller knows are gone; return the settled tasks.

    Every task the store reports as fenced after worker loss (by its own clock)
    whose worker is not in ``live_worker_ids`` is settled as cancelled through
    ``reconcile_abandoned_task_cancellation``, with ``validator_id`` and
    ``validator_version`` recorded as the check that made the judgement and the
    expired lease as the evidence. Call it only when ``live_worker_ids`` is
    proof that every other worker's handler stopped, for example from the
    platform's record of which worker processes are running. ``query`` narrows
    the tasks considered; every fenced task in its scope is read, ``limit`` at a
    time. Session-attached and retry-series tasks are left alone;
    :func:`abandoned_task_settlement` says how to settle them. A task another
    process settles or changes first is skipped, and so is a started claim
    whose fence expired-claim reclamation hasn't recorded yet: a later call
    settles it once a task worker (or ``TaskStore.reclaim_expired``) has.

    Built-in stores leave an unscheduled restartable root fenced while a local
    execution attempt blocks retry. Worker exit alone cannot resolve its effects.
    Once independently checked, use ``reconcile_abandoned_task_cancellation``.

    With ``settlement="restart"``, a task created with ``restartable=True`` is
    requeued through ``restart_abandoned_task`` instead, with the same validator
    and evidence: it returns ``pending`` with ``restart_count`` one higher and a
    record in ``restart_history``. ``max_restarts`` caps restarts after worker
    loss for tasks that set no ``max_restarts`` of their own. A task past its
    cap is settled as cancelled (a restart whose worker had recorded that it was asked to
    stop, by a deploy or a pause, uses none of the cap), with evidence id
    ``restart-limit-reached:<cap>:lease-expired-at:...`` recording why. Other
    tasks, and a restartable task whose cancellation someone asked for before
    its worker was lost, are cancelled as with ``"cancel"``.

    ``on_restart_limit_reached`` is called (and awaited, if it returns an awaitable)
    with each task cancelled at its cap, after the cancellation is stored, so the
    application can recover what the task was doing or report it. An error it raises
    is logged and the task stays cancelled. A process that stops between the two
    never calls it for that task; :func:`cancelled_at_restart_limit` finds such tasks
    among the cancelled ones later.

    ``evidence_for`` decides each task on its own. It is called (and awaited, if it
    returns an awaitable) with a copy of each task that would be settled, just before
    that task's settlement and at most once per call. It returns an
    :class:`AbandonedTaskEvidence`, or ``None`` to leave the task fenced for a later
    call. If it raises, the error is logged, that task is left and the others go on.
    It may take its time: the settlement names the claim that was listed, so a task
    that was settled, restarted or claimed again meanwhile is skipped.
    """

    if isinstance(live_worker_ids, str):
        raise TypeError("live_worker_ids must be a collection of worker ids.")
    live = frozenset(require_clean_nonblank(item, "live_worker_ids") for item in live_worker_ids)
    for name, value in (("validator_id", validator_id), ("validator_version", validator_version)):
        require_clean_nonblank(value, name)
    settlement = abandoned_task_settlement_choice(settlement)
    max_restarts = validate_max_restarts(max_restarts, "max_restarts")
    selected = copy_task_query(query)
    if selected.fenced_after_worker_loss is False:
        raise ValueError("reconcile_abandoned_tasks only considers fenced tasks.")
    selected = selected.model_copy(update={"fenced_after_worker_loss": True})
    tasks, _ = await _list_fenced(task_store, selected)
    return await _settle_abandoned(
        task_store,
        [task for task in tasks if _settleable(task, live_worker_ids=live)],
        validator_id=validator_id,
        validator_version=validator_version,
        reconciled_by=reconciled_by,
        settlement=settlement,
        max_restarts=max_restarts,
        on_restart_limit_reached=on_restart_limit_reached,
        evidence_for=evidence_for,
    )


def _settleable(task: Task, *, live_worker_ids: frozenset[str]) -> bool:
    # The store already decided the lease expired; this keeps only what the
    # helper may settle, also when a custom store doesn't apply the filter.
    return (
        has_cancellation_fence(task)
        and task.worker_id not in live_worker_ids
        and task.session_id is None
        and task.retry_series is None
    )


_FenceKey = tuple[str, int, datetime | None]


def _fence_key(task: Task) -> _FenceKey:
    # A replacement claim can reuse the same worker and expiry.
    return task.id, task.claim_generation, task.lease_expires_at


async def _settle_abandoned(
    task_store: TaskStore,
    tasks: Iterable[Task],
    *,
    validator_id: str,
    validator_version: str,
    reconciled_by: ResolutionActor | None,
    settlement: AbandonedTaskSettlement,
    max_restarts: int,
    on_restart_limit_reached: RestartLimitHandler | None = None,
    evidence_for: AbandonedTaskEvidenceProvider | None = None,
    planned: Callable[[Task], bool] | None = None,
    blocked: set[_FenceKey] | None = None,
) -> list[Task]:
    from cayu.tasks.worker import _reconcile_observed_abandoned_task_cancellation
    from cayu.tasks.worker_stops import forget_task_worker_stop, tasks_of_stopped_workers

    tasks = list(tasks)
    if evidence_for is not None:
        # Pages read one after another can show a task twice: ask once, about the later one.
        tasks = list({task.id: task for task in tasks}.values())
    stopped = await tasks_of_stopped_workers(task_store, tasks)
    settled: list[Task] = []
    for task in tasks:
        assert task.lease_expires_at is not None
        evidence_id = _lease_evidence(task.lease_expires_at)
        outcome = TaskCancellationReconciliationOutcome.QUIESCENT
        check_id, check_version = validator_id, validator_version
        if evidence_for is not None:
            evidence = await _evidence_for(evidence_for, task)
            if evidence is None:
                continue
            evidence_id = f"{evidence.evidence_id}:{evidence_id}"
            outcome = evidence.outcome
            check_id = evidence.validator_id or validator_id
            check_version = evidence.validator_version or validator_version
        # Its worker, or the platform, said it was asked to stop: the loss is no sign of a bad
        # handler, so a restart after it isn't counted.
        asked = task.id in stopped or (planned is not None and planned(task))
        at_limit = False
        try:
            if (
                settlement is AbandonedTaskSettlement.RESTART
                and outcome is TaskCancellationReconciliationOutcome.QUIESCENT
                and task.restartable
                and fenced_by_worker_loss(task)
            ):
                try:
                    restarted = await restart_observed_abandoned_task(
                        task_store,
                        task,
                        validator_id=check_id,
                        validator_version=check_version,
                        evidence_id=planned_stop_evidence(evidence_id) if asked else evidence_id,
                        max_restarts=max_restarts,
                    )
                    if not left_by_restart(task, restarted):
                        # Another pass restarted it on the same evidence, and it moved on. What
                        # it is now, and any stop recorded since, belongs to its new worker.
                        logger.info(
                            "Fenced task %s was already restarted and has moved on.", task.id
                        )
                        continue
                    settled.append(restarted)
                    if task.id in stopped:
                        await forget_task_worker_stop(task_store, task.id)
                    continue
                except TaskRestartLimitReached as exc:
                    logger.warning(
                        "Task %s (type %s) was already restarted %d time(s) after worker "
                        "loss, its limit, so it is settled as cancelled.",
                        task.id,
                        task.type,
                        exc.restarts,
                    )
                    evidence_id = f"{RESTART_LIMIT_EVIDENCE_PREFIX}{exc.max_restarts}:{evidence_id}"
                    at_limit = True
            # Bound to the claim that was listed, so a claim that changed since
            # (for example a replacement worker) is skipped, never cancelled.
            result = await _reconcile_observed_abandoned_task_cancellation(
                task_store,
                task,
                validator_id=check_id,
                validator_version=check_version,
                evidence_id=evidence_id,
                reconciled_by=reconciled_by,
                automatic=True,
                outcome=outcome,
            )
        except (TaskTerminalizationConflict, TaskClaimLost) as exc:
            if blocked is not None and isinstance(exc, _LocalExecutionAttemptBlocked):
                blocked.add(_fence_key(task))
            logger.info("Fenced task %s was not reconciled: %s", task.id, exc)
            continue
        settled.append(result)
        if task.id in stopped:
            await forget_task_worker_stop(task_store, task.id)
        if at_limit:
            await _notify_restart_limit(on_restart_limit_reached, result)
    return settled


class FencedTaskMonitor:
    """One task worker's view of fenced tasks: settle what it may, warn about the rest once.

    With ``reconcile_abandoned_after_s`` set, the worker declares it is the only
    one claiming tasks in ``query``'s scope, so a task fenced under another
    worker id has no live owner once it has stayed fenced that long. The wait
    counts from the task's stored ``lease_expires_at`` on the store's own lease
    clock (``TaskStore.lease_clock``), so a worker whose clock runs ahead of the
    store's can't shorten it, and a worker that starts again, such as one run
    with ``--until-idle``, keeps counting where the last one was. A store that
    doesn't report its lease clock (``supports_lease_clock``) counts the
    wait on this process's monotonic ``clock`` from the first scan that saw the
    task fenced, so it restarts with every process.
    One scan reads at most ``_SCAN_MAX`` fenced tasks; when there are more, the
    next scan continues where it stopped, so every fenced task is reached in
    turn. With ``whole_pass``, for a worker that scans once and exits
    (``--until-idle``), one scan reads every fenced task from the start, up to
    100,000; :attr:`pass_unfinished` says when that cap left more unread. What it
    remembers per task is dropped once a full pass over the scope no longer
    finds the task: :attr:`next_settle_at` and :attr:`attention_required` cover
    the tasks of the latest full pass.
    """

    def __init__(
        self,
        task_store: TaskStore,
        *,
        worker_id: str,
        query: TaskQuery | None,
        reconcile_abandoned_after_s: float | None,
        clock: Callable[[], float] = monotonic,
        settlement: AbandonedTaskSettlement = AbandonedTaskSettlement.CANCEL,
        max_restarts: int = DEFAULT_MAX_ABANDONED_RESTARTS,
        whole_pass: bool = False,
        on_restart_limit_reached: RestartLimitHandler | None = None,
    ) -> None:
        self._task_store = task_store
        self._on_restart_limit_reached = on_restart_limit_reached
        self._whole_pass = whole_pass
        self._worker_id = worker_id
        self._query = fenced_task_scan_query(query)
        self._after_s = reconcile_abandoned_after_s
        self._clock = clock
        self._lease_clock = reconcile_abandoned_after_s is not None and reports_lease_clock(
            task_store,
            fallback="reconcile_abandoned_after_s counts from this process's first sight",
        )
        # Without the store's lease clock: when this process first saw each task fenced.
        self._first_seen: dict[_FenceKey, float] = {}
        self._settlement = abandoned_task_settlement_choice(settlement)
        self._max_restarts = validate_max_restarts(max_restarts, "max_restarts")
        self._next_offset = 0
        self._reported: set[_FenceKey] = set()
        # When each fenced task this worker will settle becomes due, by the store's clock.
        self._settle_at: dict[_FenceKey, datetime] = {}
        # Fenced tasks this worker won't settle: someone must act.
        self._unsettleable: set[_FenceKey] = set()
        # The latest scan stopped at its limit with more fenced tasks to read.
        self._pass_unfinished = False
        # Tasks seen since the scan that started at offset zero.
        self._traversal_seen: set[_FenceKey] = set()

    async def scan(self) -> list[Task]:
        """Settle eligible fenced tasks and warn about the others; return the settled ones."""

        start = self._next_offset
        tasks, next_offset = await _list_fenced(
            self._task_store,
            self._query.model_copy(update={"offset": start}),
            max_tasks=_WHOLE_PASS_SCAN_MAX if self._whole_pass else _SCAN_MAX,
        )
        self._next_offset = next_offset or 0
        self._pass_unfinished = next_offset is not None
        if start == 0:
            self._traversal_seen = set()
        fenced = [task for task in tasks if has_cancellation_fence(task)]
        seen = {_fence_key(task) for task in fenced}
        settled: list[Task] = []
        waiting = (
            []
            if self._after_s is None
            else [
                task
                for task in fenced
                if _settleable(task, live_worker_ids=frozenset({self._worker_id}))
            ]
        )
        waiting_keys = {_fence_key(task) for task in waiting}
        blocked: set[_FenceKey] = set()
        self._unsettleable |= seen - waiting_keys
        if self._after_s is not None and waiting:
            due = (
                await self._due_by_lease_clock(waiting, self._after_s)
                if self._lease_clock
                else self._due_since_first_sight(waiting, self._after_s)
            )
            settled = await _settle_abandoned(
                self._task_store,
                due,
                validator_id=SINGLE_WORKER_VALIDATOR_ID,
                validator_version=SINGLE_WORKER_VALIDATOR_VERSION,
                reconciled_by=_declaring_worker_actor(self._worker_id),
                settlement=self._settlement,
                max_restarts=self._max_restarts,
                on_restart_limit_reached=self._on_restart_limit_reached,
                blocked=blocked,
            )
            # Replace a pre-due forecast once, when the store first refuses recovery.
            self._reported -= blocked - self._unsettleable
            self._unsettleable -= waiting_keys
            self._unsettleable |= blocked
            # Settled tasks left the list, so continue that many earlier.
            self._next_offset = max(self._next_offset - len(settled), 0)
            for task in settled:
                if task.status is TaskStatus.PENDING:
                    logger.warning(
                        "Restarted task %s (type %s): it was fenced after its worker stopped "
                        "renewing its lease, and worker %s is declared the only worker "
                        "(reconcile_abandoned_after_s=%g). %s; the handler sees "
                        "task.restart_count and task.status_payload['restart'].",
                        task.id,
                        task.type,
                        self._worker_id,
                        self._after_s,
                        "This is restart "
                        f"{abandoned_restarts_used(task)} of "
                        f"{task_restart_limit(task, self._max_restarts)} after worker loss"
                        if counted_restart(task.restart_history[-1])
                        else "Its worker was asked to stop, so this uses none of its restarts",
                    )
                    continue
                logger.warning(
                    "Settled task %s (type %s) as cancelled: it was fenced after its worker "
                    "stopped renewing its lease, and worker %s is declared the only worker "
                    "(reconcile_abandoned_after_s=%g). Create a new task if the work should "
                    "run again.",
                    task.id,
                    task.type,
                    self._worker_id,
                    self._after_s,
                )
        settled_ids = {task.id for task in settled}
        settled_keys = {_fence_key(task) for task in fenced if task.id in settled_ids}
        await self._warn([task for task in fenced if task.id not in settled_ids], blocked)
        self._traversal_seen |= seen - settled_keys
        if next_offset is None:
            # A full pass over the scope ended: forget tasks it no longer found
            # or settled, so memory follows the fenced tasks that exist.
            self._reported &= self._traversal_seen
            self._unsettleable &= self._traversal_seen
            self._settle_at = {
                key: value for key, value in self._settle_at.items() if key in self._traversal_seen
            }
            self._first_seen = {
                key: value for key, value in self._first_seen.items() if key in self._traversal_seen
            }
        return settled

    async def _due_by_lease_clock(self, waiting: list[Task], after_s: float) -> list[Task]:
        # Read after the listing: the store's clock only moves on.
        as_of = await self._task_store.lease_clock()
        due = []
        for task in waiting:
            assert task.lease_expires_at is not None
            key = _fence_key(task)
            remaining_s = after_s - (as_of - task.lease_expires_at).total_seconds()
            if remaining_s <= 0:
                # Due now: a settlement that loses a race leaves no stale time behind.
                self._settle_at.pop(key, None)
                due.append(task)
                continue
            try:
                settle_at = as_of + timedelta(seconds=remaining_s)
            except OverflowError:
                # Further away than any datetime: there is no time to report.
                continue
            self._settle_at[key] = settle_at
        return due

    def _due_since_first_sight(self, waiting: list[Task], after_s: float) -> list[Task]:
        observed_at = self._clock()
        due = []
        for task in waiting:
            first_seen = self._first_seen.setdefault(_fence_key(task), observed_at)
            if observed_at - first_seen >= after_s:
                due.append(task)
        return due

    @property
    def next_settle_at(self) -> datetime | None:
        """When the next fenced task this worker will settle becomes due, by the store's clock."""

        return min(self._settle_at.values(), default=None)

    @property
    def pass_unfinished(self) -> bool:
        """Whether the latest scan stopped at its limit with more fenced tasks to read.

        With ``whole_pass`` that takes an unusual number of fenced tasks, so
        someone should look; another run starts over and reads the same ones.
        """

        return self._pass_unfinished

    @property
    def attention_required(self) -> bool:
        """Whether a fenced task in scope waits for someone, because this worker won't settle it."""

        return bool(self._unsettleable)

    async def _warn(self, fenced: list[Task], blocked: set[_FenceKey]) -> None:
        from cayu.tasks.worker_stops import tasks_of_stopped_workers

        new = [task for task in fenced if _fence_key(task) not in self._reported]
        stopped = await tasks_of_stopped_workers(self._task_store, new)
        for task in new:
            self._reported.add(_fence_key(task))
            assert task.lease_expires_at is not None
            logger.warning(
                "Task %s (type %s) is fenced: worker %s stopped renewing its lease at %s "
                "while the task was running, so it stays %s with a pending cancellation "
                "and no worker will run it until it is reconciled. %s.",
                task.id,
                task.type,
                task.worker_id,
                task.lease_expires_at.isoformat(),
                task.status.value,
                (
                    "A local execution attempt blocks automatic recovery. Check its effects "
                    "before calling reconcile_abandoned_task_cancellation"
                    if _fence_key(task) in blocked
                    else self._next_step(task, stopped=task.id in stopped)
                ),
            )

    def _next_step(self, task: Task, *, stopped: bool = False) -> str:
        if self._after_s is None or task.session_id is not None or task.retry_series is not None:
            settlement = abandoned_task_settlement(task)
            return settlement[0].upper() + settlement[1:]
        if task.worker_id == self._worker_id:
            return (
                "It is held under this worker's own id, so this worker will not settle it; "
                "settle it with reconcile_abandoned_task_cancellation once its handler stopped"
            )
        wait = f"once {self._after_s:g} seconds have passed since its lease expired"
        if task.restartable:
            wait += " if no local execution attempt blocks recovery"
        if self._settlement is AbandonedTaskSettlement.RESTART:
            if not task.restartable:
                return (
                    f"This worker will settle it as cancelled {wait}; it wasn't created "
                    "with restartable=True, so it can't be restarted"
                )
            if not fenced_by_worker_loss(task):
                return (
                    f"This worker will settle it as cancelled {wait}; its cancellation was "
                    "requested, so it isn't restarted"
                )
            used = abandoned_restarts_used(task)
            limit = task_restart_limit(task, self._max_restarts)
            if stopped and limit > 0:
                return (
                    f"This worker will restart it {wait}; its worker was asked to stop, so this "
                    "uses none of its restarts"
                )
            if used < limit:
                return (
                    f"This worker will restart it {wait} (restart {used + 1} of {limit} "
                    "after worker loss)"
                )
            return (
                f"This worker will settle it as cancelled {wait}: it was already restarted "
                f"{used} time(s) after worker loss, its limit"
            )
        return f"This worker will settle it as cancelled {wait}"


def _declaring_worker_actor(worker_id: str) -> ResolutionActor:
    # Worker ids may be long; the actor subject stays a bounded, stable identity.
    subject = (
        worker_id
        if len(worker_id.encode("utf-8")) <= 200
        else f"worker-sha256:{sha256(worker_id.encode('utf-8')).hexdigest()}"
    )
    return ResolutionActor(subject=subject, source=ResolutionActorSource.SYSTEM)


__all__ = [
    "MAX_ABANDONED_RESTARTS_ENV",
    "RECONCILE_ABANDONED_AFTER_ENV",
    "RESTART_ABANDONED_ENV",
    "SINGLE_WORKER_VALIDATOR_ID",
    "SINGLE_WORKER_VALIDATOR_VERSION",
    "AbandonedTaskEvidence",
    "AbandonedTaskEvidenceProvider",
    "AbandonedTaskSettlement",
    "abandoned_task_settlement",
    "cancelled_at_restart_limit",
    "has_cancellation_fence",
    "held_after_worker_loss",
    "is_fenced_after_worker_loss",
    "reconcile_abandoned_tasks",
]
