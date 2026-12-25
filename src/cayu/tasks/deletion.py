"""Delete a finished task and what is stored with it: ``CayuApp.delete_task``."""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from datetime import datetime
from hashlib import sha256
from typing import TYPE_CHECKING

from cayu._validation import canonical_durable_json_bytes
from cayu.tasks.progress import may_have_progress
from cayu.tasks.records import _TERMINAL_TASK_STATUSES, Task, TaskRetrySeriesDisposition
from cayu.tasks.retry_budgets import TaskRetryKeyState, TaskRetryKeyStatus
from cayu.tasks.series import TaskSeriesState, next_occurrence, task_occurrence
from cayu.tasks.steps import TASK_STEP_KEY_MAX_BYTES

if TYPE_CHECKING:
    from cayu.applications import CayuApp


class TaskNotDeletable(ValueError):
    """The task can't be deleted now; nothing was. The message says why and what to do."""


async def require_deletion_access() -> None:
    """Refuse a caller whose task access is scoped: the checks read tasks outside it."""

    from cayu._resource_access_errors import ResourceAccessDenied
    from cayu.resource_access import current_data_bounds

    if await current_data_bounds("tasks") is not None:
        raise ResourceAccessDenied()


def attempt_chain(task_id: str) -> Generator[str, Task | None, list[Task]]:
    """Yield each task id to load; return every attempt of the task's retry policy.

    An attempt links the one before and after it, and a finished one's links are final.
    """

    first = yield task_id
    if first is None:
        return []
    found = {first.id: first}
    waiting = [first]
    while waiting:
        series = waiting.pop().retry_series
        if series is None:
            continue
        for linked in (series.predecessor_task_id, series.successor_task_id):
            if linked is not None and linked not in found:
                task = yield linked
                if task is not None:
                    found[linked] = task
                    waiting.append(task)
    return [found[key] for key in sorted(found)]


def load_attempts(task_id: str, load: Callable[[str], Task | None]) -> list[Task]:
    """Run ``attempt_chain`` with a loader that doesn't await."""

    steps = attempt_chain(task_id)
    wanted = next(steps)
    try:
        while True:
            wanted = steps.send(load(wanted))
    except StopIteration as done:
        return done.value


def require_deletable(tasks: Sequence[Task]) -> None:
    """Refuse unless every attempt has ended and no session or part of Cayu needs the task."""

    from cayu.external_wait_hosting import EXTERNAL_WAIT_SERVICE_TASK_TYPE
    from cayu.external_wait_scheduler import EXTERNAL_WAIT_TASK_TYPE
    from cayu.tasks._own_tasks import is_probe
    from cayu.tasks.session_wakes import SESSION_WAKE_TASK_TYPE

    # Cayu finds the next of these by the first id that has no task, so one that is gone
    # would start the count over or, its id being kept, stop it for good.
    counted = {
        SESSION_WAKE_TASK_TYPE: "wakes a sleeping session",
        EXTERNAL_WAIT_SERVICE_TASK_TYPE: "continues a session that waits for an outside event",
        EXTERNAL_WAIT_TASK_TYPE: "ends a wait for an outside event",
    }
    for task in tasks:
        use = (
            "shows that a worker runs this application's tasks"
            if is_probe(task)
            else counted.get(task.type)
        )
        if use is not None:
            raise TaskNotDeletable(
                f"Task {task.id!r} {use}. Cayu counts its attempts by their tasks, so it is kept."
            )
        if (
            task.status not in _TERMINAL_TASK_STATUSES
            or task.worker_id is not None
            or task.lease_expires_at is not None
        ):
            raise TaskNotDeletable(
                f"Task {task.id!r} hasn't finished ({task.status.value}). Cancel it, wait for "
                "it to settle, then delete it."
            )
        if task.session_id is not None:
            raise TaskNotDeletable(
                f"Task {task.id!r} belongs to session {task.session_id!r}; deleting that "
                "session deletes it."
            )


def graph_refusal() -> TaskNotDeletable:
    return TaskNotDeletable("The task is part of a task graph, which keeps a record of its tasks.")


def child_refusal(child_id: str) -> TaskNotDeletable:
    return TaskNotDeletable(
        f"Its child task {child_id!r} still names it as its parent. Delete the child first."
    )


def unsettled_attempt_refusal() -> TaskNotDeletable:
    return TaskNotDeletable(
        "A local process the task started hasn't been settled; settle it before deleting the task."
    )


def occurrence_series_id(tasks: Sequence[Task]) -> str | None:
    """The series whose occurrence these attempts ran, or ``None``."""

    occurrence = task_occurrence(tasks[0])
    return None if occurrence is None else occurrence[0]


def require_occurrence_deletable(
    tasks: Sequence[Task],
    state: TaskSeriesState | None,
    *,
    now: datetime,
    allow_repeat: bool,
) -> None:
    """Refuse an occurrence whose task still tells its series that its time was used.

    A series finds out by task id whether an occurrence was queued already. Without the
    task of one still ahead, or of the last one due, it could queue that one again. A
    series the store doesn't keep may be published by the application itself, so only
    the caller can say that nothing repeats it.
    """

    occurrence = task_occurrence(tasks[0])
    if occurrence is None:
        return
    series_id, at = occurrence
    if state is None:
        if not allow_repeat:
            raise TaskNotDeletable(
                f"It ran an occurrence of series {series_id!r}, which this store doesn't keep, "
                "so whether that occurrence could be queued again isn't known here. Allow the "
                "repeat once nothing publishes that series any more."
            )
        return
    following = next_occurrence(state.series.recurrence, at)
    if at > now or following is None or following > now:
        raise TaskNotDeletable(
            f"It holds the latest occurrence of series {series_id!r}, and the task keeps it from "
            "being queued again. Delete the task once the next occurrence is due, or delete "
            "the series first."
        )


def require_key_releasable(others: Sequence[tuple[str, str]], *, allow_repeat: bool) -> None:
    """Refuse while the key's other tasks, as ``(id, status)``, still need its state.

    An unfinished one is still counted against the key. A finished one keeps its task id,
    which the key's next first attempt would want again once the key is dropped.
    """

    for other_id, status in others:
        if status not in _TERMINAL_TASK_STATUSES:
            raise TaskNotDeletable(
                f"Task {other_id!r} shares its retry key and hasn't finished. Cancel it or wait "
                "for it first."
            )
    if others and allow_repeat:
        raise TaskNotDeletable(
            f"Task {others[0][0]!r} shares its retry key. Delete that one first; the key can "
            "be dropped with its last task."
        )


def deleted_task_receipt(retry_key: str | None) -> str:
    """What a store keeps beside a deleted task's id, in its task creation receipts.

    The receipt refuses another task with that id (``TaskCreationResultDeleted``). It is
    the same for every task of one retry key, so dropping the key finds the receipts of
    the attempts deleted earlier.
    """

    return sha256(
        canonical_durable_json_bytes({"deleted_task_of": retry_key}, "deleted task receipt")
    ).hexdigest()


def closed_retry_key(state: TaskRetryKeyState | None, *, now: datetime) -> TaskRetryKeyState | None:
    """The key's state once one of its tasks is deleted, or ``None`` when it needs no change.

    A key that could still admit an attempt gives up: its budget ends at the attempts made,
    so a late repeat of the event queues nothing.
    """

    if state is None or state.status is not TaskRetryKeyStatus.ACTIVE:
        return None
    return state.model_copy(
        update={
            "status": TaskRetryKeyStatus.GIVEN_UP,
            "given_up_at": now,
            "given_up_reason": TaskRetrySeriesDisposition.ATTEMPTS_EXHAUSTED,
            "budget": state.budget.model_copy(update={"max_attempts": state.attempts}),
        }
    )


async def delete_task(app: CayuApp, task_id: str, *, allow_repeat: bool = False) -> tuple[str, ...]:
    """Implementation of ``CayuApp.delete_task``."""

    store = app.task_store
    if store is None:
        raise RuntimeError("This app has no task store.")
    # Check, then clear what other stores keep, then delete the task. A crash in between
    # leaves the task, so calling again finishes the rest.
    task_ids = await store.delete_task(task_id, allow_repeat=allow_repeat, check_only=True)
    for stored_id in task_ids:
        # A longer id than these stores take has no steps or progress.
        if (
            app.task_step_store is not None
            and len(stored_id.encode("utf-8")) <= TASK_STEP_KEY_MAX_BYTES
        ):
            await app.task_step_store.delete_steps(stored_id)
        if app.task_progress_store is not None and may_have_progress(stored_id):
            await app.task_progress_store.delete_progress(stored_id)
    if not task_ids:
        return ()
    return await store.delete_task(task_id, allow_repeat=allow_repeat)


__all__ = ["TaskNotDeletable"]
