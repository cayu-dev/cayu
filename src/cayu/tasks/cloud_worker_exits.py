"""Settle tasks fenced after worker loss once Cayu Cloud has recorded that worker's exit.

Cayu never settles a task on lease expiry alone: an expired lease doesn't prove the
old handler stopped. On Cayu Cloud the platform does know. Cloud records each worker
instance and how it stopped, and the Agent reads that record at
``CAYU_WORKER_EXITS_URL`` with its attention credential
(``CAYU_ATTENTION_HANDOFF_TOKEN``). Each part here works on its own:

- :func:`worker_run_reference` names the run this process belongs to, the way Cloud's
  record names it: the ECS task ARN from the task metadata endpoint, or on Kubernetes
  a random run marker in its container's termination-message file, shared by every
  process of that container run, which the kubelet hands to Cloud only after the
  container exited. Outside Cayu Cloud it reads and writes nothing.
  On Kubernetes it also tells Cloud that marker, with the pod's name, once per run: a pod
  Cloud deletes takes its termination message with it.
- :func:`cloud_worker_id` builds a task worker id that carries that reference (as a
  digest), so a task's ``worker_id`` says which run held it.
- :func:`read_cloud_worker_exits` reads Cloud's record.
- :func:`reconcile_tasks_of_exited_workers` settles fenced tasks whose worker id names a
  run the record shows stopped, through the same paths as
  :func:`~cayu.tasks.reconcile_abandoned_tasks`, recording the exit as the evidence.

A worker id without a run reference (built outside Cayu Cloud, or by hand) is never
matched, so those tasks are left for the other settlement paths.
"""

from __future__ import annotations

import importlib
import logging
import os
import secrets
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import httpx

from cayu._validation import require_clean_nonblank
from cayu.approvals.tools import ResolutionActor
from cayu.human_attention_handoff import TOKEN_ENVIRONMENT
from cayu.tasks.abandoned import (
    CLOUD_EXIT_SETTLEMENT_ENV,
    AbandonedTaskEvidence,
    AbandonedTaskSettlement,
    RestartLimitHandler,
    _execution_checks_for_fenced_tasks,
    _list_fenced,
    _settle_abandoned,
    _settleable,
    abandoned_task_settlement_choice,
    cloud_exit_settlement_enabled,
    has_cancellation_fence,
    validate_max_restarts,
)
from cayu.tasks.queries import TaskOrder, TaskQuery, copy_task_query
from cayu.tasks.records import Task, TaskStatus
from cayu.tasks.restart import (
    DEFAULT_MAX_ABANDONED_RESTARTS,
    abandoned_restart_allowed,
    fenced_by_worker_loss,
)
from cayu.tasks.single_worker import SingleWorkerDeclaration
from cayu.tasks.store import TaskStore
from cayu.tasks.worker_stops import tasks_of_stopped_workers

try:
    _FCNTL = importlib.import_module("fcntl")
except ImportError:  # pragma: no cover - Windows
    _FCNTL = None

#: Where Cayu Cloud binds the Agent's worker exit record.
WORKER_EXITS_URL_ENVIRONMENT = "CAYU_WORKER_EXITS_URL"
#: The Agent route beside the exit record where a run reports its marker.
_WORKER_RUN_ROUTE = "run"
#: ``ended_by`` of a ``gone`` instance whose whole pod Cloud found deleted after its requested
#: stop's grace: its containers ended.
_POD_DELETED = "pod_deleted"
#: The validator :func:`reconcile_tasks_of_exited_workers` records.
CLOUD_WORKER_EXIT_VALIDATOR_ID = "cayu.cloud.worker-exit"
CLOUD_WORKER_EXIT_VALIDATOR_VERSION = "1"
#: What a Kubernetes worker writes to its termination-message file.
RUN_MARKER_PREFIX = "cayu-worker-run:"
#: Kubernetes' default termination-message file.
TERMINATION_LOG = Path("/dev/termination-log")
_ECS_METADATA_ENVIRONMENT = "ECS_CONTAINER_METADATA_URI_V4"
_KUBERNETES_ENVIRONMENT = "KUBERNETES_SERVICE_HOST"
_WORKER_ID_MARK = "@cloud-run:"
_DIGEST_CHARS = 24
logger = logging.getLogger(__name__)
_REQUEST_TIMEOUT_SECONDS = 10.0
_MAX_EXITS = 1_000

# The run reference is read once per process: writing a second marker would make the
# first one unprovable.
_process_reference: str | None = None
_process_reference_read = False


class WorkerExitsUnsupported(Exception):
    """This process can't read a worker exit record: outside Cayu Cloud, or a Cloud
    that doesn't serve it."""


class WorkerExitsUnavailable(Exception):
    """The worker exit record could not be read now."""


@dataclass(frozen=True)
class WorkerExit:
    """One worker instance as Cloud last recorded it.

    ``state`` is ``stopping``, ``stopped`` or ``gone``. ``run_marker`` is the marker a
    Kubernetes run wrote, once Cloud saw that run exit; it needs a Cayu Cloud that
    records worker run markers, and is ``None`` on ECS and on older Clouds.
    ``stop_requested_at`` is when the platform asked it to stop (a deploy, a pause, a
    node going away), ``None`` when it ended by itself. ``ended_by`` is how Cloud
    established that a ``gone`` instance ended, ``None`` when nothing shows it did.
    """

    instance: str
    state: str
    stopped_at: datetime | None = None
    reason: str | None = None
    exit_code: int | None = None
    run_marker: str | None = None
    stop_requested_at: datetime | None = None
    ended_by: str | None = None

    @property
    def ended(self) -> bool:
        """Whether Cloud knows the instance ended: it saw it stop, or found its pod deleted."""

        return self.state == "stopped" or (self.state == "gone" and self.ended_by == _POD_DELETED)

    def run_references(self) -> frozenset[str]:
        """The run references this entry names."""

        references = {self.instance}
        if self.run_marker is not None:
            references.add(f"{RUN_MARKER_PREFIX}{self.run_marker}")
        return frozenset(references)


@dataclass(frozen=True)
class WorkerExitRecord:
    """Cloud's record: ``looked_at`` is when it last asked the platform (``None``: never)."""

    exits: tuple[WorkerExit, ...]
    looked_at: datetime | None = None


async def worker_run_reference(
    environ: Mapping[str, str] = os.environ,
    *,
    termination_log: Path = TERMINATION_LOG,
    transport: httpx.AsyncBaseTransport | None = None,
) -> str | None:
    """This process's run, as Cayu Cloud's worker exit record names it, or ``None``.

    It is ``None`` unless Cayu Cloud bound ``CAYU_WORKER_EXITS_URL``, so nothing is
    read or written outside Cayu Cloud. On ECS it is the task ARN from the task
    metadata endpoint. On Kubernetes it is ``cayu-worker-run:<marker>``, the marker in
    the container's ``termination_log``: the first process of a container run writes
    it, under a file lock, and every later process of the same run reuses it, since
    the kubelet creates the file afresh for each container start. Cloud learns the
    marker from that file once the container exited, and from the report this sends it
    (best effort: an older Cloud answers 404, and a failed one is logged), which is what
    it has of a run whose pod it deleted. When neither can be read it is ``None``. The reference is
    read once per process and then reused.
    """

    global _process_reference, _process_reference_read
    if _process_reference_read:
        return _process_reference
    reference = None
    metadata_uri = environ.get(_ECS_METADATA_ENVIRONMENT, "").strip()
    on_cloud = bool(environ.get(WORKER_EXITS_URL_ENVIRONMENT, "").strip())
    if on_cloud and metadata_uri:
        reference = await _ecs_task_arn(metadata_uri, transport)
    elif on_cloud and environ.get(_KUBERNETES_ENVIRONMENT, "").strip():
        reference, created = _write_run_marker(termination_log)
        if reference is not None and created:
            # One report per container run: its other processes read the same marker.
            await _report_run_marker(reference, environ, transport)
    _process_reference, _process_reference_read = reference, True
    return reference


def worker_id_for_run(name: str, run_reference: str | None) -> str:
    """``name`` plus a digest of ``run_reference``; ``name`` alone without one."""

    name = require_clean_nonblank(name, "name")
    if _WORKER_ID_MARK in name:
        raise ValueError(f"name must not contain {_WORKER_ID_MARK!r}.")
    if run_reference is None:
        return name
    return f"{name}{_WORKER_ID_MARK}{_run_digest(run_reference)}"


async def cloud_worker_id(
    name: str,
    environ: Mapping[str, str] = os.environ,
    *,
    termination_log: Path = TERMINATION_LOG,
    transport: httpx.AsyncBaseTransport | None = None,
) -> str:
    """A task worker id for this process that names its Cloud run.

    Pass it as ``run_task_worker(worker_id=...)``. ``name`` must be unique among the
    workers of one process. Outside Cayu Cloud it is ``name`` unchanged.
    """

    reference = await worker_run_reference(
        environ, termination_log=termination_log, transport=transport
    )
    return worker_id_for_run(name, reference)


async def read_cloud_worker_exits(
    environ: Mapping[str, str] = os.environ,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> WorkerExitRecord:
    """Read the Agent's worker exit record from Cayu Cloud.

    Raises :class:`WorkerExitsUnsupported` when ``CAYU_WORKER_EXITS_URL`` or the
    attention credential isn't bound or Cloud answers 404, and
    :class:`WorkerExitsUnavailable` for any other failure. The credential never
    appears in an error.
    """

    url = environ.get(WORKER_EXITS_URL_ENVIRONMENT, "").strip()
    token = environ.get(TOKEN_ENVIRONMENT, "").strip()
    if not url or not token:
        missing = WORKER_EXITS_URL_ENVIRONMENT if not url else TOKEN_ENVIRONMENT
        raise WorkerExitsUnsupported(
            f"{missing} is not set: reading worker exits needs a Cayu Cloud that records them."
        )
    async with httpx.AsyncClient(
        timeout=_REQUEST_TIMEOUT_SECONDS, transport=transport, follow_redirects=False
    ) as client:
        try:
            response = await client.get(url, headers={"Authorization": f"Bearer {token}"})
        except httpx.HTTPError as exc:
            raise WorkerExitsUnavailable(
                f"Cayu Cloud's worker exit record could not be reached ({type(exc).__name__})."
            ) from None
    if response.status_code == 404:
        raise WorkerExitsUnsupported("This Cayu Cloud doesn't serve worker exits (HTTP 404).")
    if response.status_code != 200:
        raise WorkerExitsUnavailable(
            f"Cayu Cloud's worker exit record answered HTTP {response.status_code}."
        )
    return _parse_record(response)


def exited_run_references(record: WorkerExitRecord, *, accept_gone: bool = False) -> frozenset[str]:
    """The run references the record shows exited.

    ``stopped`` entries count: the platform reported the exit. So does a ``gone`` one
    whose pod Cloud found deleted after the stop it asked for (``ended_by``
    ``pod_deleted``). Any other ``gone`` (the instance left the platform's view before
    Cloud saw it stop) proves nothing on its own; ``accept_gone=True`` counts it too, for
    a deployment whose platform removes an instance only after it stopped.
    """

    references: set[str] = set()
    for entry in _exited_entries(record, accept_gone=accept_gone):
        references |= entry.run_references()
    return frozenset(references)


def _exited_entries(record: WorkerExitRecord, *, accept_gone: bool) -> Iterator[WorkerExit]:
    return (
        entry for entry in record.exits if entry.ended or (accept_gone and entry.state == "gone")
    )


def worker_run_stopped(
    task: Task, record: WorkerExitRecord, *, accept_gone: bool = False
) -> bool | None:
    """Whether the record shows the run holding ``task`` exited; ``None`` when its
    ``worker_id`` names no Cloud run (it didn't come from :func:`cloud_worker_id`)."""

    digest = _worker_digest(task.worker_id)
    if digest is None:
        return None
    return digest in _exit_evidence(record, accept_gone=accept_gone)


async def reconcile_task_group_of_exited_workers(
    task_store: TaskStore, group_id: str, record: WorkerExitRecord
) -> tuple[str, ...]:
    """Acknowledge group callbacks whose specific worker run is known to have ended.

    Pass a trusted exit record for the workers that run this group. Call after
    recovering interrupted sessions and before continuing a member. A task may
    already be terminal or have lost its worker, so match the retained execution,
    never the current lease. An expired lease, a newer claim, and an unconfirmed
    disappearance do not prove the callback stopped. This does not settle a
    result resolver, release an invocation, or authorize retrying an effect.
    """
    exited = _exit_evidence(record, accept_gone=False)
    if not exited:
        return ()
    group = await task_store.load_task_group(group_id)
    if group is None:
        return ()
    acknowledged = []
    for execution in group.quiescence.executions:
        if execution.settled_at is not None or _worker_digest(execution.worker_id) not in exited:
            continue
        if execution.invocation is not None and execution.invocation.release_record_sha256 is None:
            continue
        if (
            execution.result_resolution is not None
            and execution.result_resolution.settled_at is None
        ):
            continue
        task = await task_store.load_task(execution.task_id)
        if task is None:
            continue
        # The store compares this exact identity under the group write lock.
        # A different execution racing this acknowledgement fails closed.
        from cayu.tasks._group_quiescence import exited_worker_claim

        claim = exited_worker_claim(task, execution)
        await task_store._settle_task_group_execution(claim)
        acknowledged.append(task.id)
    return tuple(acknowledged)


async def reconcile_tasks_of_exited_workers(
    task_store: TaskStore,
    record: WorkerExitRecord,
    *,
    accept_gone: bool = False,
    query: TaskQuery | None = None,
    settlement: AbandonedTaskSettlement | str = AbandonedTaskSettlement.CANCEL,
    max_restarts: int = DEFAULT_MAX_ABANDONED_RESTARTS,
    reconciled_by: ResolutionActor | None = None,
    on_restart_limit_reached: RestartLimitHandler | None = None,
) -> list[Task]:
    """Settle fenced tasks whose worker's run the record shows exited; return them.

    A task counts only when its ``worker_id`` came from :func:`cloud_worker_id` (or
    :func:`worker_id_for_run`) and names a run in :func:`exited_run_references`. It is
    settled like :func:`~cayu.tasks.reconcile_abandoned_tasks` settles it: cancelled,
    or with ``settlement="restart"`` a restartable task is requeued. The validator is
    ``cayu.cloud.worker-exit`` and the evidence id names the exit. Session-attached and
    retry-series tasks are left alone, as there. ``max_restarts`` and
    ``on_restart_limit_reached`` work as they do there.
    """

    settlement = abandoned_task_settlement_choice(settlement)
    max_restarts = validate_max_restarts(max_restarts, "max_restarts")
    exited = _exit_evidence(record, accept_gone=accept_gone)
    if not exited:
        return []
    asked = _asked_to_stop(record, accept_gone=accept_gone)
    selected = copy_task_query(query)
    if selected.fenced_after_worker_loss is False:
        raise ValueError("reconcile_tasks_of_exited_workers only considers fenced tasks.")
    selected = selected.model_copy(update={"fenced_after_worker_loss": True})
    tasks, _ = await _list_fenced(task_store, selected)
    due = [
        task
        for task in tasks
        if _settleable(task, live_worker_ids=frozenset())
        and _worker_digest(task.worker_id) in exited
    ]
    return await _settle_abandoned(
        task_store,
        due,
        validator_id=CLOUD_WORKER_EXIT_VALIDATOR_ID,
        validator_version=CLOUD_WORKER_EXIT_VALIDATOR_VERSION,
        reconciled_by=reconciled_by,
        settlement=settlement,
        max_restarts=max_restarts,
        on_restart_limit_reached=on_restart_limit_reached,
        evidence_for=lambda task: AbandonedTaskEvidence(
            evidence_id=exited[_worker_digest(task.worker_id) or ""]
        ),
        planned=lambda task: _worker_digest(task.worker_id) in asked,
    )


class CloudWorkerExitSettler:
    """What a task worker runs on its fenced-task cadence: read Cloud's record, settle.

    Built by :func:`cloud_worker_exit_settler`. A Cloud that doesn't serve the record
    (or a process outside Cayu Cloud) turns it off after one log line; a failed read is
    logged and retried at the next run.
    """

    def __init__(
        self,
        task_store: TaskStore,
        *,
        query: TaskQuery | None = None,
        settlement: AbandonedTaskSettlement | str = AbandonedTaskSettlement.CANCEL,
        max_restarts: int = DEFAULT_MAX_ABANDONED_RESTARTS,
        on_restart_limit_reached: RestartLimitHandler | None = None,
        environ: Mapping[str, str] = os.environ,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._task_store = task_store
        self._on_restart_limit_reached = on_restart_limit_reached
        #: Whether the latest run couldn't read the record; it is retried next run.
        self.last_run_failed = False
        self._query = query
        self._settlement = abandoned_task_settlement_choice(settlement)
        self._max_restarts = validate_max_restarts(max_restarts, "max_restarts")
        self._environ = environ
        self._transport = transport
        self._off = False

    @property
    def active(self) -> bool:
        return not self._off

    async def run(self) -> list[Task]:
        self.last_run_failed = False
        if self._off:
            return []
        try:
            record = await read_cloud_worker_exits(self._environ, transport=self._transport)
        except WorkerExitsUnsupported as exc:
            self._off = True
            logger.info("Not settling fenced tasks from Cloud's worker exits: %s", exc)
            return []
        except WorkerExitsUnavailable as exc:
            self.last_run_failed = True
            logger.warning("Reading Cloud's worker exits failed; retrying later: %s", exc)
            return []
        settled = await reconcile_tasks_of_exited_workers(
            self._task_store,
            record,
            query=self._query,
            settlement=self._settlement,
            max_restarts=self._max_restarts,
            on_restart_limit_reached=self._on_restart_limit_reached,
        )
        for task in settled:
            logger.warning(
                "%s task %s (type %s): Cayu Cloud recorded that the worker run holding it stopped.",
                "Restarted" if task.status is TaskStatus.PENDING else "Settled as cancelled",
                task.id,
                task.type,
            )
        return settled


def cloud_worker_exit_settler(
    task_store: TaskStore,
    *,
    enabled: bool | None = None,
    query: TaskQuery | None = None,
    max_restarts: int = DEFAULT_MAX_ABANDONED_RESTARTS,
    on_restart_limit_reached: RestartLimitHandler | None = None,
    environ: Mapping[str, str] = os.environ,
    transport: httpx.AsyncBaseTransport | None = None,
) -> CloudWorkerExitSettler | None:
    """The settler a task worker runs, or ``None``.

    ``enabled=None`` turns it on when Cayu Cloud bound ``CAYU_WORKER_EXITS_URL``, unless
    ``CAYU_WORKER_CLOUD_EXIT_SETTLEMENT`` is ``0``; ``False`` turns it off. It restarts
    tasks created with ``restartable=True`` when the store can, and cancels the rest.
    ``run_task_worker`` passes its own ``max_abandoned_restarts`` and
    ``on_restart_limit_reached``, so the cap and the callback are the same on either path.
    """

    if not cloud_exit_settlement_enabled(enabled, environ):
        return None
    restarts = type(task_store).restart_abandoned_task is not TaskStore.restart_abandoned_task
    return CloudWorkerExitSettler(
        task_store,
        query=query,
        settlement=AbandonedTaskSettlement.RESTART if restarts else AbandonedTaskSettlement.CANCEL,
        max_restarts=max_restarts,
        on_restart_limit_reached=on_restart_limit_reached,
        environ=environ,
        transport=transport,
    )


#: The most fenced tasks :func:`fenced_tasks_report` lists.
FENCED_TASKS_REPORT_MAX = 100


async def fenced_tasks_report(
    task_store: TaskStore,
    *,
    environ: Mapping[str, str] = os.environ,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, object]:
    """The fenced tasks, each with how it will be settled.

    The shape ``GET /api/fenced-tasks`` serves and ``cayu task fenced`` prints:
    ``tasks`` (at most 100, oldest first), ``truncated``, ``worker_exits`` (``read``,
    ``unsupported`` or ``unavailable``) with ``worker_exits_message``, and
    ``single_workers``: ``read``, or ``unknown`` for a store that doesn't keep what a
    declared single worker says of itself (``cayu.tasks.single_worker``).

    Each task's ``settles_by`` is one of:

    - ``cloud_exit_record``: Cloud recorded its worker's run stopped, so a task worker
      settles it on its cadence, or :func:`settle_fenced_tasks_report` now;
    - ``single_worker``: the worker declared the only one settles it at its first look
      after ``settles_at``;
    - ``session_recovery``: it is attached to a session, so the session recovery of
      a task worker whose query matches the task
      settles it as cancelled once the session can be interrupted, unless the session needs
      a person or waits on a subagent;
    - ``person``: automatic settlement isn't assured. Check any unresolved local
      execution and its effects even when Cloud knows the worker stopped.

    ``settleable`` is whether it is sure to settle without a person (the first two), and ``settles_as`` is
    then ``restart`` (requeued) or ``cancel``.
    """

    record, state, message = await _record_or_reason(environ, transport)
    return {
        **await _fenced_listing(task_store, record, key="tasks"),
        "worker_exits": state,
        "worker_exits_message": message,
    }


async def _fenced_listing(
    task_store: TaskStore, record: WorkerExitRecord | None, *, key: str
) -> dict[str, object]:
    """The tasks fenced now, under ``key``, each with how it will be settled."""

    tasks = await _fenced_page(task_store)
    declarations = await _single_workers(task_store)
    page = tasks[:FENCED_TASKS_REPORT_MAX]
    planned = await _planned_stops(task_store, page, record)
    checks = await _execution_checks_for_fenced_tasks(task_store, page)
    restarts = _restarts(task_store)
    return {
        key: [
            _report_item(
                task,
                None if record is None else worker_run_stopped(task, record),
                declarations or (),
                restarts=restarts,
                planned=task.id in planned,
                needs_check=task.id in checks,
            )
            for task in page
        ],
        "truncated": len(tasks) > FENCED_TASKS_REPORT_MAX,
        "single_workers": "unknown" if declarations is None else "read",
    }


async def settle_fenced_tasks_report(
    task_store: TaskStore,
    *,
    environ: Mapping[str, str] = os.environ,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, object]:
    """Settle the fenced tasks whose worker run Cloud recorded as stopped.

    Eligible restartable tasks are requeued when the store can, the rest of the
    eligible tasks cancelled. Local execution can block either outcome. It first runs
    expired-claim reclamation once, as a task worker would, so a started claim whose
    fence no worker recorded yet is settled too. The shape
    ``POST /api/fenced-tasks/settle`` serves: ``settled``, ``waiting`` and ``worker_exits``.

    ``waiting`` lists the tasks still fenced, as :func:`fenced_tasks_report` does. One that
    ``settles_by`` ``single_worker`` is left to that worker on purpose: only it can tell the
    worker it replaced from itself.
    """

    record, state, message = await _record_or_reason(environ, transport)
    settled: list[Task] = []
    restarts = _restarts(task_store)
    if record is not None:
        await task_store.reclaim_expired()
        settled = await reconcile_tasks_of_exited_workers(
            task_store,
            record,
            settlement=(
                AbandonedTaskSettlement.RESTART if restarts else AbandonedTaskSettlement.CANCEL
            ),
        )
    return {
        "settled": [_settled_item(task) for task in settled],
        **await _fenced_listing(task_store, record, key="waiting"),
        "worker_exits": state,
        "worker_exits_message": message,
    }


async def _fenced_page(task_store: TaskStore) -> list[Task]:
    # One more than is listed, to say whether there are more.
    return await task_store.list_tasks(
        TaskQuery(
            fenced_after_worker_loss=True,
            limit=FENCED_TASKS_REPORT_MAX + 1,
            order_by=TaskOrder.CREATED_AT_ASC,
        )
    )


def _restarts(task_store: TaskStore) -> bool:
    return type(task_store).restart_abandoned_task is not TaskStore.restart_abandoned_task


async def _planned_stops(
    task_store: TaskStore, tasks: list[Task], record: WorkerExitRecord | None
) -> frozenset[str]:
    """The ids of ``tasks`` whose worker was asked to stop, as it or Cloud recorded."""

    asked = frozenset() if record is None else _asked_to_stop(record, accept_gone=False)
    recorded = {task.id for task in tasks if _worker_digest(task.worker_id) in asked}
    return await tasks_of_stopped_workers(task_store, tasks) | recorded


async def _single_workers(task_store: TaskStore) -> list[SingleWorkerDeclaration] | None:
    """What the declared single workers say of themselves; ``None`` when the store keeps none."""

    if not task_store.supports_single_worker_declarations:
        return None
    return await task_store.list_single_worker_declarations()


async def _record_or_reason(
    environ: Mapping[str, str], transport: httpx.AsyncBaseTransport | None
) -> tuple[WorkerExitRecord | None, str, str | None]:
    try:
        return await read_cloud_worker_exits(environ, transport=transport), "read", None
    except WorkerExitsUnsupported as exc:
        return None, "unsupported", str(exc)
    except WorkerExitsUnavailable as exc:
        return None, "unavailable", str(exc)


def _task_fields(task: Task) -> dict[str, object]:
    return {
        "id": task.id,
        "type": task.type,
        "status": task.status.value,
        "worker_id": task.worker_id,
        "lease_expires_at": None
        if task.lease_expires_at is None
        else task.lease_expires_at.isoformat(),
    }


def _report_item(
    task: Task,
    stopped: bool | None,
    declarations: Iterable[SingleWorkerDeclaration],
    *,
    restarts: bool,
    planned: bool = False,
    needs_check: bool = False,
) -> dict[str, object]:
    settles_by, settles_at, settles_as = "person", None, None
    if task.session_id is not None and task.retry_series is None:
        # Never settled from the exit record or by a declared single worker, only with its
        # session (`_settle_expired_owner_cancellation` in the task worker).
        settles_by, settles_as = "session_recovery", "cancel"
    elif needs_check:
        settles_by = "person"
    elif stopped and task.retry_series is None:
        settles_by = "cloud_exit_record"
        settles_as = _settles_as(task, restarts, DEFAULT_MAX_ABANDONED_RESTARTS, planned)
    else:
        waits = [(at, item) for item in declarations if (at := item.settles_at(task)) is not None]
        if waits:
            settles_at, declared = min(waits, key=lambda wait: wait[0])
            settles_by = "single_worker"
            settles_as = _settles_as(
                task, restarts and declared.restart_abandoned, declared.max_restarts, planned
            )
    return {
        **_task_fields(task),
        "worker_run_stopped": stopped,
        "settleable": settles_by in ("cloud_exit_record", "single_worker"),
        "settles_by": settles_by,
        "settles_at": None if settles_at is None else settles_at.isoformat(),
        "settles_as": settles_as,
    }


def _settled_item(task: Task) -> dict[str, object]:
    return {
        **_task_fields(task),
        "worker_run_stopped": True,
        "settleable": True,
        "settles_by": "cloud_exit_record",
        "settles_at": None,
        "settles_as": "restart" if task.status is TaskStatus.PENDING else "cancel",
    }


def _settles_as(task: Task, restarts: bool, max_restarts: int, planned: bool = False) -> str:
    # What `_settle_abandoned` does with it. A claim whose fence isn't recorded yet gets the
    # fence of a lost worker, which is not a request to cancel.
    lost = not has_cancellation_fence(task) or fenced_by_worker_loss(task)
    left = abandoned_restart_allowed(task, default=max_restarts, planned=planned)
    return "restart" if restarts and task.restartable and lost and left else "cancel"


def _exit_evidence(record: WorkerExitRecord, *, accept_gone: bool) -> dict[str, str]:
    # The evidence id per run digest: which state Cloud recorded, and when it stopped.
    evidence: dict[str, str] = {}
    for entry in _exited_entries(record, accept_gone=accept_gone):
        if entry.state == "gone" and entry.ended:
            # Cloud never saw it stop, only that it was asked to and that the pod then went.
            said, at = "cloud-worker-pod-deleted:stop-requested-at", entry.stop_requested_at
        else:
            said, at = f"cloud-worker-{entry.state}-at", entry.stopped_at
        when = "unknown" if at is None else at.isoformat()
        for reference in entry.run_references():
            evidence.setdefault(_run_digest(reference), f"{said}:{when}")
    return evidence


def _asked_to_stop(record: WorkerExitRecord, *, accept_gone: bool) -> frozenset[str]:
    """The digests of the exited runs the platform had asked to stop: their loss says nothing
    about the handler they held."""

    return frozenset(
        _run_digest(reference)
        for entry in _exited_entries(record, accept_gone=accept_gone)
        if entry.stop_requested_at is not None
        for reference in entry.run_references()
    )


def _run_digest(reference: str) -> str:
    return sha256(reference.encode("utf-8")).hexdigest()[:_DIGEST_CHARS]


def _worker_digest(worker_id: str | None) -> str | None:
    if worker_id is None:
        return None
    _, mark, digest = worker_id.rpartition(_WORKER_ID_MARK)
    return digest if mark and len(digest) == _DIGEST_CHARS else None


async def _ecs_task_arn(
    metadata_uri: str, transport: httpx.AsyncBaseTransport | None
) -> str | None:
    # The metadata endpoint is link-local: never send it through a proxy.
    async with httpx.AsyncClient(
        timeout=_REQUEST_TIMEOUT_SECONDS, transport=transport, trust_env=False
    ) as client:
        try:
            response = await client.get(f"{metadata_uri.rstrip('/')}/task")
            body = response.json() if response.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            return None
    arn = body.get("TaskARN") if isinstance(body, dict) else None
    return arn if isinstance(arn, str) and arn.startswith("arn:") else None


async def _report_run_marker(
    reference: str, environ: Mapping[str, str], transport: httpx.AsyncBaseTransport | None
) -> None:
    """Tell Cloud this run's marker and its pod, once. Never raises: without the report the run
    is still recognised from its termination message when Cloud sees it stop."""

    url = environ.get(WORKER_EXITS_URL_ENVIRONMENT, "").strip()
    token = environ.get(TOKEN_ENVIRONMENT, "").strip()
    # The kubelet sets the container's hostname to its pod's name.
    pod = environ.get("HOSTNAME", "").strip()
    base, slash, _ = url.rpartition("/")
    if not (token and pod and slash):
        return
    try:
        async with httpx.AsyncClient(
            timeout=_REQUEST_TIMEOUT_SECONDS, transport=transport, follow_redirects=False
        ) as client:
            response = await client.post(
                f"{base}/{_WORKER_RUN_ROUTE}",
                headers={"Authorization": f"Bearer {token}"},
                json={"run_marker": reference.removeprefix(RUN_MARKER_PREFIX), "instance": pod},
            )
        # 404 and 405: a Cayu Cloud that predates the report.
        if response.status_code in (404, 405) or response.is_success:
            return
        failure = f"HTTP {response.status_code}"
    except Exception as exc:
        failure = type(exc).__name__
    logger.warning(
        "Cayu Cloud didn't take this worker run's marker (%s). If its pod is deleted, a task it "
        "held may wait for a declared single worker or a person.",
        failure,
    )


def _write_run_marker(termination_log: Path) -> tuple[str | None, bool]:
    """The container run's marker, and whether this call wrote it: the one already in the file,
    or a new one written now."""

    try:
        # Only an existing file: the kubelet mounts it, and nothing else may stand in for it.
        with termination_log.open("r+") as file:
            if _FCNTL is not None:
                # Processes of one container starting together agree on one marker.
                _FCNTL.flock(file.fileno(), _FCNTL.LOCK_EX)
            existing = file.read(len(RUN_MARKER_PREFIX) + 33).strip()
            if existing.startswith(RUN_MARKER_PREFIX) and _is_marker(
                existing[len(RUN_MARKER_PREFIX) :]
            ):
                return existing, False
            marker = f"{RUN_MARKER_PREFIX}{secrets.token_hex(16)}"
            file.seek(0)
            file.truncate()
            file.write(marker)
            file.flush()
            return marker, True
    except OSError:
        return None, False


def _parse_record(response: httpx.Response) -> WorkerExitRecord:
    def malformed() -> WorkerExitsUnavailable:
        return WorkerExitsUnavailable(
            "Cayu Cloud's worker exit record has a body this Runtime can't read."
        )

    try:
        body = response.json()
    except ValueError:
        raise malformed() from None
    items = body.get("exits") if isinstance(body, dict) else None
    if not isinstance(items, list) or len(items) > _MAX_EXITS:
        raise malformed()
    exits: list[WorkerExit] = []
    for item in items:
        if not isinstance(item, dict):
            raise malformed()
        instance, state = item.get("instance"), item.get("state")
        if not isinstance(instance, str) or not instance or not isinstance(state, str):
            raise malformed()
        marker = item.get("run_marker")
        exit_code = item.get("exit_code")
        reason = item.get("reason")
        ended_by = item.get("ended_by")
        exits.append(
            WorkerExit(
                instance=instance,
                state=state,
                stopped_at=_instant(item.get("stopped_at")),
                reason=reason if isinstance(reason, str) else None,
                exit_code=exit_code if type(exit_code) is int else None,
                run_marker=marker if isinstance(marker, str) and _is_marker(marker) else None,
                stop_requested_at=_instant(item.get("stop_requested_at")),
                ended_by=ended_by if isinstance(ended_by, str) else None,
            )
        )
    return WorkerExitRecord(exits=tuple(exits), looked_at=_instant(body.get("looked_at")))


def _is_marker(value: str) -> bool:
    return len(value) == 32 and all(char in "0123456789abcdef" for char in value)


def _instant(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


__all__ = [
    "CLOUD_EXIT_SETTLEMENT_ENV",
    "CLOUD_WORKER_EXIT_VALIDATOR_ID",
    "CLOUD_WORKER_EXIT_VALIDATOR_VERSION",
    "RUN_MARKER_PREFIX",
    "WORKER_EXITS_URL_ENVIRONMENT",
    "CloudWorkerExitSettler",
    "WorkerExit",
    "WorkerExitRecord",
    "WorkerExitsUnavailable",
    "WorkerExitsUnsupported",
    "cloud_worker_exit_settler",
    "cloud_worker_id",
    "exited_run_references",
    "fenced_tasks_report",
    "read_cloud_worker_exits",
    "reconcile_task_group_of_exited_workers",
    "reconcile_tasks_of_exited_workers",
    "settle_fenced_tasks_report",
    "worker_id_for_run",
    "worker_run_reference",
    "worker_run_stopped",
]
