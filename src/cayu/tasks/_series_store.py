"""What a task store does with a stored task series; each store applies it in its own transaction."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Generator
from datetime import datetime, timedelta
from typing import Any, NamedTuple

from cayu._clock import normalize_utc_datetime
from cayu.tasks._scheduling import schedule_creation_digest
from cayu.tasks.creation import _task_from_create, copy_task_create
from cayu.tasks.records import _TERMINAL_TASK_STATUSES, Task, TaskStatus
from cayu.tasks.scheduling import TaskScheduleCancelRequest
from cayu.tasks.series import (
    _CANCELLED_SKIP_MAX,
    SERIES_METADATA_KEY,
    TaskRecurrence,
    TaskSeries,
    TaskSeriesState,
    next_occurrence,
    occurrence_request,
    occurrence_task_id,
    planned_occurrence,
    task_occurrence,
)

#: ``error["code"]`` of a queued occurrence its series cancelled before it was claimed.
WITHDRAWN_CODE = "task_series_occurrence_withdrawn"
#: One series cancels one occurrence at most once, so its schedule operation is fixed.
_WITHDRAW_OPERATION = "task-series-withdraw"


def withdrawable(
    task: Task | None,
    *,
    now: datetime,
    withdraw_due: bool = False,
    series: TaskSeries | None = None,
) -> bool:
    """Whether a changed or retired series may still cancel this queued occurrence.

    By default, only one that nothing has started and that isn't due yet: a due
    occurrence can be claimed at any moment, so it counts as started, as does one a
    worker gave back. With ``withdraw_due=True``, a due occurrence no worker ever
    claimed counts too, unless ``series`` is given and its new timetable still has
    the occurrence's time. One a person put on hold stays held.
    """

    if (
        task is None
        or task.status is not TaskStatus.PENDING
        or task.worker_id is not None
        or task.schedule is None
        or task.schedule.admitted_at is not None
        or task.available_at is None
    ):
        return False
    if task.available_at > now:
        return True
    if not withdraw_due:
        return False
    if series is None:
        return True
    occurrence = task_occurrence(task)
    return occurrence is None or not _on_timetable(series.recurrence, occurrence[1], now=now)


def withdrawal(task: Task) -> tuple[TaskScheduleCancelRequest, dict[str, Any]]:
    """The schedule cancellation that withdraws ``task``, and the error it records."""

    assert task.schedule is not None
    return (
        TaskScheduleCancelRequest(
            task_id=task.id,
            operation_id=_WITHDRAW_OPERATION,
            expected_revision=task.schedule.revision,
        ),
        {
            "code": WITHDRAWN_CODE,
            "message": "The task series was changed or deleted before this occurrence was claimed.",
        },
    )


def _withdrawn(task: Task) -> bool:
    return (
        task.status is TaskStatus.CANCELLED
        and task.error is not None
        and task.error.get("code") == WITHDRAWN_CODE
    )


def as_withdrawn(task: Task) -> Task:
    """``task`` as it will read once withdrawn, to plan its replacement before that."""

    return task.model_copy(
        update={"status": TaskStatus.CANCELLED, "error": {"code": WITHDRAWN_CODE}}
    )


def occurrence_matches(series: TaskSeries, queued: Task) -> bool:
    """Whether ``series`` would queue ``queued``'s occurrence exactly as it was queued.

    Compares with the request recorded when it was queued, so an occurrence a person
    rescheduled since still matches.
    """

    occurrence = task_occurrence(queued)
    if occurrence is None or queued.schedule is None:
        return False
    request = occurrence_request(
        series,
        occurrence[1],
        missed=queued.metadata[SERIES_METADATA_KEY].get("missed"),
        task_id=queued.id,
    )
    return queued.schedule.creation_sha256 == schedule_creation_digest(copy_task_create(request))


def saved_series_state(
    existing: TaskSeriesState | None, series: TaskSeries, *, now: datetime
) -> TaskSeriesState:
    series = TaskSeries.model_validate(series.model_dump())
    now = normalize_utc_datetime(now, "now")
    if existing is None:
        return TaskSeriesState(series=series, revision=1, updated_at=now)
    return existing.model_copy(
        update={"series": series, "revision": existing.revision + 1, "updated_at": now}
    )


def paused_series_state(
    existing: TaskSeriesState, *, paused: bool, now: datetime
) -> TaskSeriesState:
    if existing.paused is paused:
        return existing
    # Resuming marks the end of the pause, so an occurrence still queued from before it
    # doesn't count the occurrences due during the pause as missed when it ends.
    return existing.model_copy(
        update={
            "paused": paused,
            "revision": existing.revision + 1,
            "updated_at": now,
            "resumed_at": None if paused else now,
        }
    )


def needs_occurrence(state: TaskSeriesState, next_task: Task | None) -> bool:
    """Whether an active series has nothing queued: no next task, or one that already ended."""

    return not state.paused and (next_task is None or next_task.status in _TERMINAL_TASK_STATUSES)


def _on_timetable(recurrence: TaskRecurrence, at: datetime, *, now: datetime) -> bool:
    if recurrence.cron is not None and at < recurrence.start_at <= now:
        # Once a cron rule has started, its start changes no later time, and an
        # application may take it from the time it starts. A start still ahead counts.
        recurrence = recurrence.model_copy(update={"start_at": at})
    return next_occurrence(recurrence, at - timedelta(microseconds=1)) == at


def keeps_queued(
    state: TaskSeriesState,
    planned: TaskSeriesState,
    created: Task | None,
    queued: Task,
    *,
    now: datetime,
) -> bool:
    """Whether ``queued`` is already what ``state`` would queue now.

    ``planned`` and ``created`` are what :func:`advance_series` answers from ``now``
    with ``queued`` still in place. Planning from now can't find an occurrence a person
    postponed past its own time. That one stays as long as its time is on the timetable
    and nothing is due before it.
    """

    if not occurrence_matches(state.series, queued):
        return False
    if planned.next_task_id == queued.id:
        return True
    occurrence = task_occurrence(queued)
    if (
        occurrence is None
        or occurrence[1] > now
        or not _on_timetable(state.series.recurrence, occurrence[1], now=now)
    ):
        return False
    if planned.next_task_id is None:
        return True
    following = None if created is None else task_occurrence(created)
    return following is not None and following[1] > occurrence[1]


def leftover_occurrence(
    state: TaskSeriesState, created: Task | None, found: Task | None, *, now: datetime
) -> bool:
    """Whether a new series would take over ``found``, queued by a deleted series of the
    same id under another definition, that can still be replaced."""

    return (
        created is None
        and found is not None
        and withdrawable(found, now=now)
        and not occurrence_matches(state.series, found)
    )


class FinishedOccurrence(NamedTuple):
    series_id: str
    at: datetime
    #: When a worker first picked it up; ``None`` if none did.
    ran_at: datetime | None


def finished_occurrence(prior: Task | None, current: Task) -> FinishedOccurrence | None:
    """The occurrence this transition ended, or ``None``."""

    if prior is None or prior.status in _TERMINAL_TASK_STATUSES:
        return None
    if current.status not in _TERMINAL_TASK_STATUSES:
        return None
    occurrence = task_occurrence(current)
    if occurrence is None:
        return None
    admitted = None if current.schedule is None else current.schedule.admitted_at
    return FinishedOccurrence(*occurrence, ran_at=admitted)


def advances_after(state: TaskSeriesState, finished: Task, next_task: Task | None) -> bool:
    """Whether the end of ``finished`` should queue the series' next occurrence.

    Only the occurrence the store queued last advances it (or any, once that one
    ended), so an older occurrence that ends late can't fork the series.
    """

    if state.paused:
        return False
    return state.next_task_id in (None, finished.id) or needs_occurrence(state, next_task)


def _taken(existing: Task | None) -> bool:
    # An occurrence that already ended can't advance the series, so it is stepped over.
    return existing is None or existing.status not in _TERMINAL_TASK_STATUSES


def _advanced(
    state: TaskSeriesState,
    at: datetime | None,
    task_id: str,
    existing: Task | None,
    now: datetime,
    missed: dict[str, Any] | None,
) -> tuple[TaskSeriesState, Task | None]:
    update: dict[str, Any] = {"updated_at": now, "resumed_at": None}
    # An occurrence already queued had its jump recorded when it was queued.
    if missed is not None and (at is None or existing is None):
        update["missed_occurrences"] = state.missed_occurrences + missed["count"]
        update["last_missed_at"] = datetime.fromisoformat(missed["last_at"])
    if at is None:
        return state.model_copy(update={**update, "next_task_id": None}), None
    created = (
        None
        if existing is not None
        else _task_from_create(
            copy_task_create(occurrence_request(state.series, at, missed=missed, task_id=task_id)),
            task_id=task_id,
            parent_task=None,
            retry_started_at=now,
            supports_verified_work_contracts=True,
            event_budget=True,
        )
    )
    return state.model_copy(update={**update, "next_task_id": task_id}), created


def _too_many_cancelled(state: TaskSeriesState) -> ValueError:
    return ValueError(
        f"Series {state.series.series_id!r} has more than {_CANCELLED_SKIP_MAX} ended "
        "occurrences ahead."
    )


def _advance(
    state: TaskSeriesState, after: datetime | None, now: datetime, ran_at: datetime | None
) -> Generator[str, Task | None, tuple[TaskSeriesState, Task | None]]:
    """Yield each task id to look up and receive its task; return what to store."""

    at, missed = planned_occurrence(
        state.series, after=after, now=now, missed_after=state.resumed_at, ran_at=ran_at
    )
    for _ in range(_CANCELLED_SKIP_MAX):
        if at is None:
            return _advanced(state, None, "", None, now, missed)
        usual_id = task_id = occurrence_task_id(state.series.series_id, at)
        existing = yield task_id
        # A withdrawn occurrence keeps its id and didn't use up its time: the next one
        # queued for that time is numbered after it.
        number = 1
        while existing is not None and _withdrawn(existing):
            number += 1
            task_id = f"{usual_id}-{number}"
            existing = yield task_id
        if _taken(existing):
            return _advanced(state, at, task_id, existing, now, missed)
        at, _ = planned_occurrence(state.series, after=at, now=now)
    raise _too_many_cancelled(state)


def advance_series(
    state: TaskSeriesState,
    *,
    after: datetime | None,
    now: datetime,
    load: Callable[[str], Task | None],
    ran_at: datetime | None = None,
) -> tuple[TaskSeriesState, Task | None]:
    """The state after queueing the next occurrence, and the task to insert (``None``: it exists)."""

    steps = _advance(state, after, now, ran_at)
    try:
        task_id = next(steps)
        while True:
            task_id = steps.send(load(task_id))
    except StopIteration as done:
        return done.value


async def advance_series_async(
    state: TaskSeriesState,
    *,
    after: datetime | None,
    now: datetime,
    load: Callable[[str], Awaitable[Task | None]],
    ran_at: datetime | None = None,
) -> tuple[TaskSeriesState, Task | None]:
    """:func:`advance_series` for a store that reads tasks asynchronously."""

    steps = _advance(state, after, now, ran_at)
    try:
        task_id = next(steps)
        while True:
            task_id = steps.send(await load(task_id))
    except StopIteration as done:
        return done.value


def series_page(limit: int, offset: int) -> tuple[int, int]:
    """A checked ``list_task_series`` page."""

    if type(limit) is not int or not 1 <= limit <= 1000:
        raise ValueError("limit must be a whole number from 1 to 1000.")
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a whole number of at least 0.")
    return limit, offset
