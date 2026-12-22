"""What a declared single worker says of itself, kept where other processes can read it.

``run_task_worker(reconcile_abandoned_after_s=...)`` declares that the worker is the only one
claiming tasks in its query's scope, so it settles a task fenced after worker loss once the
lost lease expired that long ago. The declaration lives in that process; the worker also
records it in the task store when it starts, so ``cayu task fenced`` and the web API can say
that a fenced task waits for that worker, and until when, instead of for a person.

A declaration is a fact about the worker that wrote it, never an authority: only the worker
itself settles by it. The latest start wins: a worker that starts, declaring or not, removes
every earlier declaration whose scope overlaps its own, since that one is no longer the only
worker there (it was replaced, or claims other tasks now).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from hashlib import sha256

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, field_validator

from cayu._clock import normalize_utc_datetime
from cayu._validation import require_clean_nonblank
from cayu.tasks.abandoned import validate_reconcile_abandoned_after_s
from cayu.tasks.queries import TaskQuery, _task_matches_claim_filter, task_query_types
from cayu.tasks.records import TASK_MAX_RESTARTS_LIMIT, Task
from cayu.tasks.store import TaskStore

logger = logging.getLogger(__name__)


class SingleWorkerScope(BaseModel):
    """The tasks a worker claims: its claim query's filters."""

    model_config = ConfigDict(extra="ignore", frozen=True, hide_input_in_errors=True)

    #: Sorted, so two workers that claim the same types share one scope; ``None`` is every type.
    types: tuple[str, ...] | None = None
    parent_task_id: str | None = None
    assigned_agent_name: str | None = None
    has_work_contract: StrictBool | None = None

    @classmethod
    def of(cls, query: TaskQuery | None) -> SingleWorkerScope:
        query = TaskQuery() if query is None else query
        types = task_query_types(query)
        return cls(
            types=None if types is None else tuple(sorted(types)),
            parent_task_id=query.parent_task_id,
            assigned_agent_name=query.assigned_agent_name,
            has_work_contract=query.has_work_contract,
        )

    @property
    def key(self) -> str:
        """A stable key for the scope."""

        return sha256(self.model_dump_json().encode("utf-8")).hexdigest()

    def overlaps(self, other: SingleWorkerScope) -> bool:
        """Whether some task could be claimed in both scopes."""

        return (
            (
                self.types is None
                or other.types is None
                or not set(self.types).isdisjoint(other.types)
            )
            and _meet(self.parent_task_id, other.parent_task_id)
            and _meet(self.assigned_agent_name, other.assigned_agent_name)
            and _meet(self.has_work_contract, other.has_work_contract)
        )

    def covers(self, task: Task) -> bool:
        """Whether a worker with this scope claims tasks like ``task``."""

        return _task_matches_claim_filter(task, TaskQuery.model_validate(self.model_dump()))


def _meet(one: object, other: object) -> bool:
    return one is None or other is None or one == other


class SingleWorkerDeclaration(BaseModel):
    """One worker's declaration that it is the only one claiming tasks in ``scope``."""

    # Written by one release and read by another during a deploy: later fields are ignored.
    model_config = ConfigDict(extra="ignore", frozen=True, hide_input_in_errors=True)

    scope: SingleWorkerScope
    worker_id: str
    reconcile_abandoned_after_s: float
    restart_abandoned: StrictBool = False
    max_restarts: StrictInt = Field(ge=0, le=TASK_MAX_RESTARTS_LIMIT)
    declared_at: datetime

    @field_validator("worker_id")
    @classmethod
    def validate_worker_id(cls, value: str) -> str:
        return require_clean_nonblank(value, "worker_id")

    @field_validator("reconcile_abandoned_after_s")
    @classmethod
    def validate_wait(cls, value: float) -> float:
        return validate_reconcile_abandoned_after_s(value, "reconcile_abandoned_after_s")

    @field_validator("declared_at")
    @classmethod
    def normalize_declared_at(cls, value: datetime) -> datetime:
        return normalize_utc_datetime(value, "declared_at")

    def settles_at(self, task: Task) -> datetime | None:
        """When this worker's wait for the fenced ``task`` ends, or ``None`` when it won't
        settle it: the task is outside its scope, needs its own settlement (a session-attached
        or retry-series task), or is held under this running worker's own id."""

        if (
            task.lease_expires_at is None
            or task.session_id is not None
            or task.retry_series is not None
            or not self.scope.covers(task)
            # A run declares before it claims anything, so one that declared after this claim
            # started is a later run under the same id, and a worker never settles a task held
            # under its own id.
            or (
                task.worker_id == self.worker_id
                and self.declared_at > (task.started_at or task.lease_expires_at)
            )
        ):
            return None
        try:
            return task.lease_expires_at + timedelta(seconds=self.reconcile_abandoned_after_s)
        except OverflowError:
            return None


async def record_single_worker(
    task_store: TaskStore,
    *,
    query: TaskQuery | None,
    worker_id: str,
    reconcile_abandoned_after_s: float | None,
    restart_abandoned: bool,
    max_restarts: int,
    now: datetime,
) -> None:
    """Record a starting worker's declaration, and remove those its start makes untrue.

    Best effort: the record only informs people, so a store that can't keep it, or a failed
    write, never stops the worker.
    """

    if not task_store.supports_single_worker_declarations:
        return
    scope = SingleWorkerScope.of(query)
    try:
        for earlier in await task_store.list_single_worker_declarations():
            if earlier.scope.overlaps(scope) and (
                earlier.scope != scope or reconcile_abandoned_after_s is None
            ):
                await task_store.delete_single_worker_declaration(earlier.scope.key)
        if reconcile_abandoned_after_s is None:
            return
        await task_store.save_single_worker_declaration(
            SingleWorkerDeclaration(
                scope=scope,
                worker_id=worker_id,
                reconcile_abandoned_after_s=reconcile_abandoned_after_s,
                restart_abandoned=restart_abandoned,
                max_restarts=max_restarts,
                declared_at=now,
            )
        )
    except Exception:
        logger.warning(
            "Recording that worker %s is the only one in its scope failed; it still settles "
            "fenced tasks as declared, but `cayu task fenced` can't say so.",
            worker_id,
            exc_info=True,
        )


__all__ = ["SingleWorkerDeclaration", "SingleWorkerScope"]
