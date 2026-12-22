"""Which held tasks' workers were asked to stop, so their loss isn't counted as a crash.

A restartable task may be restarted after worker loss only so many times, to stop a handler
that kills its worker from running forever. A worker that was asked to stop (a deploy, a pause)
says nothing about the handler. So a worker that is stopping records it for each restartable
task it holds, beside cancelling the handler, and removes the record once the task is handed
back. What is left names a claim whose worker was stopped and couldn't hand it back in time.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import datetime

from pydantic import BaseModel, ConfigDict, StrictInt, field_validator

from cayu._clock import normalize_utc_datetime
from cayu._validation import require_clean_nonblank
from cayu.tasks.records import Task
from cayu.tasks.store import TaskStore

logger = logging.getLogger(__name__)


class TaskWorkerStop(BaseModel):
    """The worker holding one claim of a task was asked to stop at ``requested_at``."""

    # Written by one release and read by another during a deploy: later fields are ignored.
    model_config = ConfigDict(extra="ignore", frozen=True, hide_input_in_errors=True)

    task_id: str
    worker_id: str
    claim_generation: StrictInt
    requested_at: datetime

    @field_validator("task_id", "worker_id")
    @classmethod
    def validate_ids(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("requested_at")
    @classmethod
    def normalize_requested_at(cls, value: datetime) -> datetime:
        return normalize_utc_datetime(value, "requested_at")

    def names(self, task: Task) -> bool:
        """Whether ``task`` is still held by the claim this stop was recorded for."""

        # Fencing a lost claim may advance its generation by one; a new holder's is at least
        # two ahead (`_cancellation_drain_holds`).
        return (
            task.id == self.task_id
            and task.worker_id == self.worker_id
            and task.claim_generation - self.claim_generation in (0, 1)
        )


async def tasks_of_stopped_workers(task_store: TaskStore, tasks: Iterable[Task]) -> frozenset[str]:
    """The ids of ``tasks`` still held by a worker that recorded it was asked to stop.

    Best effort: a store that keeps no such records, or a failed read, names none, and a loss
    then counts as before.
    """

    by_id = {task.id: task for task in tasks}
    if not by_id or not task_store.supports_task_worker_stops:
        return frozenset()
    try:
        stops = await task_store.load_task_worker_stops(tuple(by_id))
    except Exception:
        logger.warning("Reading which workers were asked to stop failed.", exc_info=True)
        return frozenset()
    return frozenset(stop.task_id for stop in stops if stop.names(by_id[stop.task_id]))


async def forget_task_worker_stop(task_store: TaskStore, task_id: str) -> None:
    """Remove a task's record once its claim ended; a failure is logged."""

    if not task_store.supports_task_worker_stops:
        return
    try:
        await task_store.delete_task_worker_stop(task_id)
    except Exception:
        logger.warning("Forgetting the stop of task %s's worker failed.", task_id, exc_info=True)


async def record_task_worker_stop(task_store: TaskStore, stop: TaskWorkerStop) -> None:
    """Record a stop, best effort: a failure costs the task one counted restart."""

    if not task_store.supports_task_worker_stops:
        return
    try:
        await task_store.save_task_worker_stop(stop)
    except Exception:
        logger.warning(
            "Recording that task %s's worker was asked to stop failed.", stop.task_id, exc_info=True
        )


__all__ = ["TaskWorkerStop"]
