"""Recurring task series: a cron or interval schedule that queues one task per occurrence.

A series is a definition the application keeps (for example per user, beside its
own settings): an id, when it recurs and the task to queue each time. Each part
works on its own:

- :class:`TaskRecurrence` says when a series recurs: a five-field ``cron``
  expression in an IANA ``timezone``, or ``every_seconds``, from ``start_at``.
- :func:`next_occurrence` and :func:`last_occurrence` compute occurrence times.
- :func:`publish_next_occurrence` queues the series' next occurrence as a managed
  scheduled task whose id comes from the series and the occurrence time, so
  publishing the same occurrence twice, also from racing callers or after a crash,
  makes one task.
- :func:`series_task_handler` wraps a task handler: before it runs an occurrence it
  publishes the next one, so the series keeps going whether the handler completes,
  fails or its worker is lost.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Awaitable, Callable, Iterable, Iterator
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

from cayu._clock import normalize_utc_datetime
from cayu._validation import require_clean_nonblank
from cayu.tasks.creation import TaskCreate, copy_task_create
from cayu.tasks.records import Task, TaskRetryPolicy, TaskStatus
from cayu.tasks.scheduling import (
    TaskMisfirePolicy,
    TaskScheduleCancelRequest,
    TaskSchedulePolicy,
)

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.tasks.store import TaskStore
    from cayu.tasks.worker import TaskHandler

_LOG = logging.getLogger(__name__)
#: The task metadata key that records which series and occurrence a task is.
SERIES_METADATA_KEY = "cayu_series"
#: The top-level metadata key every occurrence carries, with its series id as the value,
#: so ``cayu task list --metadata cayu_series_id=ID`` (and ``GET /api/tasks?metadata=``)
#: finds a series' occurrences. Metadata, not a label: a task's labels are the labels it
#: runs as, which decide what it may read and who may see it.
SERIES_ID_METADATA_KEY = "cayu_series_id"
#: ``error["code"]`` on a cancelled occurrence skipped because a worker first picked it up late.
SERIES_SKIPPED_CODE = "series_skipped"
#: ``error["code"]`` on a cancelled occurrence whose series was paused or deleted.
SERIES_PAUSED_CODE = "series_paused"
# How far a cron search looks before deciding an expression never matches again.
_CRON_SEARCH_DAYS = 366 * 8
# How many cancelled future occurrences publication steps over before giving up.
_CANCELLED_SKIP_MAX = 100
_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
_DAYS = ("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT")


def _cron_field(text: str, low: int, high: int, names: tuple[str, ...] = ()) -> frozenset[int]:
    def number(value: str) -> int:
        upper = value.upper()
        if upper in names:
            return names.index(upper) + (1 if low == 1 else 0)
        if not value.isdigit():
            raise ValueError(f"{value!r} is not a number in a cron field.")
        return int(value)

    values: set[int] = set()
    for part in text.split(","):
        base, _, step_text = part.partition("/")
        step = int(step_text) if step_text.isdigit() else None
        if step_text and (step is None or step < 1):
            raise ValueError(f"{part!r} has an invalid step.")
        if base == "*":
            start, end = low, high
        elif "-" in base:
            first, _, last = base.partition("-")
            start, end = number(first), number(last)
        else:
            start = number(base)
            end = high if step is not None else start
        if not low <= start <= end <= high:
            raise ValueError(f"{part!r} is outside {low}-{high}.")
        values.update(range(start, end + 1, step or 1))
    return frozenset(values)


class _Cron:
    def __init__(self, expression: str) -> None:
        fields = expression.split()
        if len(fields) != 5:
            raise ValueError(
                "cron needs five fields: minute hour day-of-month month day-of-week, "
                "such as '0 9 * * MON'."
            )
        self.minutes = sorted(_cron_field(fields[0], 0, 59))
        self.hours = sorted(_cron_field(fields[1], 0, 23))
        self.days = _cron_field(fields[2], 1, 31)
        self.months = _cron_field(fields[3], 1, 12, _MONTHS)
        # 0 and 7 are both Sunday.
        self.weekdays = frozenset(day % 7 for day in _cron_field(fields[4], 0, 7, _DAYS))
        self.any_day = fields[2] == "*"
        self.any_weekday = fields[4] == "*"

    def matches_date(self, day: date) -> bool:
        if day.month not in self.months:
            return False
        in_month = day.day in self.days
        in_week = (day.isoweekday() % 7) in self.weekdays
        # As in cron: when both day fields are restricted, either may match.
        if not self.any_day and not self.any_weekday:
            return in_month or in_week
        return in_month and in_week

    def times(
        self,
        day: date,
        zone: ZoneInfo,
        *,
        reverse: bool,
        skipped_times: Literal["drop", "shift"] = "drop",
    ) -> Iterator[datetime]:
        if skipped_times == "shift":
            moments: set[datetime] = set()
            for hour in self.hours:
                for minute in self.minutes:
                    local = datetime(day.year, day.month, day.day, hour, minute, tzinfo=zone)
                    moment = local.astimezone(UTC)
                    # A shifted time that would land on the next local date stays omitted.
                    if moment.astimezone(zone).date() == day:
                        moments.add(moment)
            yield from sorted(moments, reverse=reverse)
            return
        hours = reversed(self.hours) if reverse else self.hours
        for hour in hours:
            for minute in reversed(self.minutes) if reverse else self.minutes:
                local = datetime(day.year, day.month, day.day, hour, minute, tzinfo=zone)
                moment = local.astimezone(UTC)
                # A local time a daylight-saving change skips doesn't occur.
                if moment.astimezone(zone).replace(tzinfo=None) == local.replace(tzinfo=None):
                    yield moment


class TaskRecurrence(BaseModel):
    """When a series recurs: ``cron`` in ``timezone``, or every ``every_seconds``.

    ``cron`` takes the five standard fields (minute, hour, day of month, month, day of
    week) with ``*``, lists, ranges, steps and three-letter names, such as
    ``"0 9 * * MON"`` (Mondays at 9:00) or ``"0 6 1 * *"`` (the 1st of each month at
    6:00). Times are read in ``timezone``. ``skipped_times`` says what happens to a
    local time that a spring clock change skips: ``"drop"`` (the default) omits it that
    day, and ``"shift"`` moves it forward by the size of the gap (so 02:30 runs at
    03:30 on a one-hour jump, deduplicated against times the rule already matches, and
    omitted if moving it would land on the next local date). A local time that an
    autumn clock change repeats occurs once, at its first passing. ``every_seconds``
    recurs at ``start_at`` and every interval after it, and refuses
    ``skipped_times="shift"``. No occurrence is before ``start_at``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    cron: str | None = None
    every_seconds: StrictInt | None = Field(default=None, ge=60)
    timezone: str = "UTC"
    start_at: datetime
    # Left out of stored JSON when at its default, so existing series keep their shape.
    skipped_times: Literal["drop", "shift"] = Field(
        default="drop", exclude_if=lambda value: value == "drop"
    )

    @field_validator("start_at")
    @classmethod
    def normalize_start(cls, value: datetime) -> datetime:
        return normalize_utc_datetime(value, "start_at")

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"{value!r} is not an IANA time zone name.") from exc
        return value

    @model_validator(mode="after")
    def validate_one_rule(self) -> TaskRecurrence:
        if (self.cron is None) == (self.every_seconds is None):
            raise ValueError("Set exactly one of cron and every_seconds.")
        if self.every_seconds is not None and self.skipped_times != "drop":
            raise ValueError("skipped_times applies only to cron recurrences.")
        if self.cron is not None:
            _Cron(self.cron)
        return self


def next_occurrence(recurrence: TaskRecurrence, after: datetime) -> datetime | None:
    """The first occurrence strictly after ``after``, or ``None`` if there is none."""

    after = normalize_utc_datetime(after, "after")
    start = recurrence.start_at
    if after < start:
        return start if recurrence.cron is None else _cron_search(recurrence, start, False, True)
    if recurrence.every_seconds is not None:
        steps = int((after - start).total_seconds() // recurrence.every_seconds) + 1
        return start + timedelta(seconds=steps * recurrence.every_seconds)
    return _cron_search(recurrence, after, False, False)


def last_occurrence(recurrence: TaskRecurrence, at_or_before: datetime) -> datetime | None:
    """The latest occurrence at or before ``at_or_before``, or ``None`` before the first."""

    at_or_before = normalize_utc_datetime(at_or_before, "at_or_before")
    start = recurrence.start_at
    if at_or_before < start:
        return None
    if recurrence.every_seconds is not None:
        steps = int((at_or_before - start).total_seconds() // recurrence.every_seconds)
        return start + timedelta(seconds=steps * recurrence.every_seconds)
    found = _cron_search(recurrence, at_or_before, True, True)
    return found if found is not None and found >= start else None


def _cron_search(
    recurrence: TaskRecurrence, edge: datetime, reverse: bool, inclusive: bool
) -> datetime | None:
    assert recurrence.cron is not None
    cron = _Cron(recurrence.cron)
    zone = ZoneInfo(recurrence.timezone)
    day = edge.astimezone(zone).date()
    step = timedelta(days=-1 if reverse else 1)
    for _ in range(_CRON_SEARCH_DAYS):
        if cron.matches_date(day):
            for moment in cron.times(
                day, zone, reverse=reverse, skipped_times=recurrence.skipped_times
            ):
                if (inclusive and moment == edge) or (moment < edge if reverse else moment > edge):
                    return moment
        day += step
    return None


class TaskSeries(BaseModel):
    """A recurring series: its id, when it recurs and the task each occurrence queues.

    ``task`` is the template, without ``task_id``, ``available_at``,
    ``schedule_policy``, ``retry_policy`` or a retry key; each occurrence copies it with its own id,
    time and policy, and records the series in ``metadata["cayu_series"]``. Labels,
    input and ``restartable`` carry over. ``misfire_policy`` says what to do with
    occurrences missed while nothing published or ran them: ``SKIP`` (the default)
    goes on with the next future occurrence, ``FIRE_ONCE`` runs one occurrence for the
    whole gap and then goes on. ``misfire_grace_seconds`` is how late an occurrence may
    start and still count as on time. ``retry_policy`` gives every occurrence that
    retry policy, so a failed occurrence is retried as its own retry series; it can't
    set ``max_elapsed_seconds``, since an occurrence is queued before it is due.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    series_id: str = Field(max_length=200)
    recurrence: TaskRecurrence
    task: TaskCreate
    misfire_policy: TaskMisfirePolicy = TaskMisfirePolicy.SKIP
    misfire_grace_seconds: StrictInt = Field(default=60, ge=0, le=86_400)
    # Left out of stored JSON when unset, so a series without one keeps its old shape.
    retry_policy: TaskRetryPolicy | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @field_validator("series_id")
    @classmethod
    def validate_series_id(cls, value: str) -> str:
        value = require_clean_nonblank(value, "series_id")
        if "@" in value:
            raise ValueError("series_id can't contain '@'.")
        return value

    @field_validator("task", mode="before")
    @classmethod
    def validate_template(cls, value: object) -> TaskCreate:
        if isinstance(value, dict):
            value = TaskCreate.model_validate(value)
        if type(value) is not TaskCreate:
            raise TypeError("task must be a TaskCreate.")
        template = copy_task_create(value)
        # Retries come from the series' own retry_policy, which every occurrence copies.
        for name in (
            "task_id",
            "available_at",
            "schedule_policy",
            "retry_key",
            "event_id",
            "retry_policy",
        ):
            if getattr(template, name) is not None:
                raise ValueError(f"A series task template can't set {name}.")
        if SERIES_METADATA_KEY in template.metadata:
            raise ValueError(f"metadata[{SERIES_METADATA_KEY!r}] is set by the series.")
        return template

    @field_validator("retry_policy")
    @classmethod
    def validate_retry_policy(cls, value: TaskRetryPolicy | None) -> TaskRetryPolicy | None:
        # The retry clock starts when a task is queued, an interval before it is due.
        if value is not None and value.max_elapsed_seconds is not None:
            raise ValueError("A series retry_policy can't set max_elapsed_seconds.")
        return value

    @model_validator(mode="after")
    def validate_occurrences(self) -> TaskSeries:
        # Every occurrence is the template plus a schedule; refuse a template that
        # can't take one (for example one a managed schedule doesn't allow) up front.
        copy_task_create(occurrence_request(self, self.recurrence.start_at))
        return self


class TaskSeriesState(BaseModel):
    """A series as a task store keeps it (``TaskStore.save_task_series``): its definition, whether it is paused, its next task.

    ``next_task_id`` is the occurrence the store queued last, or ``None`` when the
    series has no further occurrence. ``missed_occurrences`` counts the occurrences the
    series jumped over because they were past their grace and never queued, and
    ``last_missed_at`` is the latest of them. ``resumed_at`` is when the series was
    last resumed while an occurrence stayed queued, until the next one is queued:
    occurrences due by then fell in the pause and don't count as missed. ``revision``
    goes up with every change. Fields at their defaults are left out of the stored
    JSON.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    series: TaskSeries
    paused: StrictBool = False
    revision: StrictInt = Field(ge=1)
    next_task_id: str | None = None
    missed_occurrences: StrictInt = Field(default=0, ge=0, exclude_if=lambda value: value == 0)
    last_missed_at: datetime | None = Field(default=None, exclude_if=lambda value: value is None)
    resumed_at: datetime | None = Field(default=None, exclude_if=lambda value: value is None)
    updated_at: datetime


def occurrence_task_id(series_id: str, occurrence_at: datetime) -> str:
    """The task id of ``series_id``'s occurrence at ``occurrence_at``."""

    moment = normalize_utc_datetime(occurrence_at, "occurrence_at")
    return f"{series_id}@{moment:%Y%m%dT%H%M%SZ}"


def task_occurrence(task: Task) -> tuple[str, datetime] | None:
    """The series id and occurrence time ``task`` was queued for, or ``None``."""

    recorded = task.metadata.get(SERIES_METADATA_KEY)
    if type(recorded) is not dict:
        return None
    series_id, at = recorded.get("series_id"), recorded.get("occurrence_at")
    if type(series_id) is not str or type(at) is not str:
        return None
    return series_id, datetime.fromisoformat(at)


def _first_attempt_id(task: Task, occurrence: tuple[str, datetime]) -> str:
    """The id of the task first queued for ``task``'s occurrence; a retry has its own."""

    recorded = task.metadata[SERIES_METADATA_KEY].get("task_id")
    return recorded if type(recorded) is str else occurrence_task_id(*occurrence)


def _covered_occurrence(
    series: TaskSeries, occurrence_at: datetime, admitted_at: datetime
) -> datetime:
    """The occurrence time a run of ``occurrence_at`` first admitted at ``admitted_at`` stands for."""

    own = normalize_utc_datetime(occurrence_at, "occurrence_at")
    if series.misfire_policy is TaskMisfirePolicy.FIRE_ONCE:
        latest = last_occurrence(series.recurrence, admitted_at)
        if latest is not None and latest > own:
            return latest
    return own


async def _first_admitted_at(
    task_store: TaskStore, task: Task, occurrence: tuple[str, datetime]
) -> datetime | None:
    """When the store first admitted ``task``'s occurrence, or ``None`` if unadmitted."""

    first_id = _first_attempt_id(task, occurrence)
    if task.id == first_id and task.schedule is not None and task.schedule.admitted_at is not None:
        return task.schedule.admitted_at
    first = await task_store.load_task(first_id)
    return None if first is None or first.schedule is None else first.schedule.admitted_at


async def occurrence_stands_for(
    task_store: TaskStore, series: TaskSeries, task: Task
) -> datetime | None:
    """The scheduled occurrence time ``task`` stands for, or ``None`` for a non-series task.

    Under ``FIRE_ONCE`` a late occurrence stands for every occurrence due by the time a
    worker first picked it up, so this returns the latest occurrence of ``series`` at or
    before the first admission of ``task``'s occurrence, or the occurrence's own time when
    none is later. Under ``SKIP`` it returns the occurrence's own time.

    Reads the stored first admission and never the clock, so a restart or a retry gets the
    same value for the same series definition. If the timetable changed in between, the
    answer follows the definition given. Raises ``ValueError`` when ``task`` belongs to
    another series or its occurrence was never admitted.
    """

    occurrence = task_occurrence(task)
    if occurrence is None:
        return None
    series_id, occurrence_at = occurrence
    if series_id != series.series_id:
        raise ValueError(
            f"Task {task.id!r} belongs to series {series_id!r}, not {series.series_id!r}."
        )
    admitted = await _first_admitted_at(task_store, task, occurrence)
    if admitted is None:
        raise ValueError(f"Occurrence {task.id!r} was never admitted.")
    return _covered_occurrence(series, occurrence_at, admitted)


def planned_occurrence(
    series: TaskSeries,
    *,
    after: datetime | None,
    now: datetime,
    missed_after: datetime | None = None,
    ran_at: datetime | None = None,
) -> tuple[datetime | None, dict[str, Any] | None]:
    """The occurrence to queue after ``after`` (``None``: from ``start_at``), by the misfire rule.

    Also returns the occurrences that rule jumps over, as ``{"count", "first_at",
    "last_at"}``, or ``None`` when it jumps over none. Before a series' first
    occurrence (``after`` is ``None``) nothing counts as missed, and neither does an
    occurrence due at or before ``missed_after``.

    ``ran_at`` is when a worker first picked up the occurrence at ``after``. With
    ``FIRE_ONCE`` that run stood for every occurrence due by then, so the next one is
    planned after them and they count as jumped over.
    """

    recurrence = series.recurrence
    covered = None
    if after is not None and ran_at is not None:
        stands_for = _covered_occurrence(series, after, ran_at)
        if stands_for > after:
            covered = stands_for
    due = next_occurrence(
        recurrence,
        recurrence.start_at - timedelta(microseconds=1) if after is None else covered or after,
    )
    # After a run that covered others, the latest one due since stands for the rest, even
    # when the grace is long enough to reach an earlier one.
    on_time = (
        due is None
        or due >= now
        or (covered is None and (now - due).total_seconds() <= series.misfire_grace_seconds)
    )
    if on_time and covered is None:
        return due, None
    at = (
        due
        if on_time
        else (
            next_occurrence(recurrence, now)
            if series.misfire_policy is TaskMisfirePolicy.SKIP
            else last_occurrence(recurrence, now)
        )
    )
    if after is None:
        return at, None
    first = due if covered is None else next_occurrence(recurrence, after)
    if missed_after is not None and first is not None and first <= missed_after:
        first = next_occurrence(recurrence, missed_after)
    return at, None if first is None else _missed(recurrence, first, at, now)


def _missed(
    recurrence: TaskRecurrence, first: datetime, at: datetime | None, now: datetime
) -> dict[str, Any] | None:
    # The occurrences from ``first`` (one of them) up to ``at``, or through ``now``
    # when none follows.
    end = at if at is not None else now + timedelta(microseconds=1)
    if first >= end:
        return None
    if recurrence.every_seconds is not None:
        step = timedelta(seconds=recurrence.every_seconds)
        count = -((first - end) // step)
        last = first + (count - 1) * step
    else:
        count = _cron_count(recurrence, first, end)
        last = last_occurrence(recurrence, end - timedelta(microseconds=1)) or first
    return {"count": count, "first_at": first.isoformat(), "last_at": last.isoformat()}


def _cron_count(recurrence: TaskRecurrence, first: datetime, end: datetime) -> int:
    # Day by day with one parsed rule: a whole day inside the range with no UTC offset
    # change has every time of the rule, so only the edge days and daylight-saving days
    # are walked time by time. The work grows with the days, not the occurrences.
    assert recurrence.cron is not None
    cron = _Cron(recurrence.cron)
    zone = ZoneInfo(recurrence.timezone)
    per_day = len(cron.hours) * len(cron.minutes)
    day, last_day = first.astimezone(zone).date(), end.astimezone(zone).date()
    count = 0
    while day <= last_day:
        if cron.matches_date(day):
            midnight = datetime(day.year, day.month, day.day, tzinfo=zone)
            following = datetime.combine(day + timedelta(days=1), midnight.time(), tzinfo=zone)
            if (
                first <= midnight
                and following <= end
                and (midnight.utcoffset() == following.utcoffset())
            ):
                count += per_day
            else:
                count += sum(
                    1
                    for moment in cron.times(
                        day, zone, reverse=False, skipped_times=recurrence.skipped_times
                    )
                    if first <= moment < end
                )
        day += timedelta(days=1)
    return count


def occurrence_request(
    series: TaskSeries,
    at: datetime,
    *,
    missed: dict[str, Any] | None = None,
    task_id: str | None = None,
) -> TaskCreate:
    """The task creation request of ``series``' occurrence at ``at``.

    ``missed`` (from :func:`planned_occurrence`) records the occurrences the series
    jumped over to reach this one, in ``metadata["cayu_series"]["missed"]``.
    ``task_id`` is the occurrence's id when an earlier task for the same time was
    withdrawn and holds the usual one; it is recorded beside the series id.
    """

    usual_id = occurrence_task_id(series.series_id, at)
    recorded: dict[str, Any] = {"series_id": series.series_id, "occurrence_at": at.isoformat()}
    if missed is not None:
        recorded["missed"] = dict(missed)
    if task_id is not None and task_id != usual_id:
        recorded["task_id"] = task_id
    return series.task.model_copy(
        update={
            "task_id": usual_id if task_id is None else task_id,
            "available_at": at,
            "retry_policy": series.retry_policy,
            # The store always admits it, however late: series_task_handler applies
            # the series' misfire policy, so a skipped occurrence still publishes
            # the next one.
            "schedule_policy": TaskSchedulePolicy(
                misfire_policy=TaskMisfirePolicy.FIRE_ONCE,
                misfire_grace_seconds=series.misfire_grace_seconds,
            ),
            "metadata": {
                **series.task.metadata,
                SERIES_METADATA_KEY: recorded,
                SERIES_ID_METADATA_KEY: series.series_id,
            },
        }
    )


async def publish_next_occurrence(
    task_store: TaskStore,
    series: TaskSeries,
    *,
    after: datetime | None = None,
    now: datetime | None = None,
    ran_at: datetime | None = None,
) -> Task | None:
    """Queue the series' first occurrence after ``after``; return its task.

    ``after`` is usually the occurrence that is running; ``None`` starts from the
    series' ``start_at`` (that occurrence included). An occurrence already past its
    grace at ``now`` (the current time by default) is missed: with ``SKIP`` the next
    occurrence after ``now`` is queued instead, with ``FIRE_ONCE`` the latest missed
    one. ``ran_at`` is when a worker first picked up the occurrence at ``after``: with
    ``FIRE_ONCE`` that run also stood for the occurrences due by then, and none of them
    is queued. Without ``ran_at``, a ``FIRE_ONCE`` occurrence before ``after`` that still waits
    for a worker is returned as it is: it runs first, and queues the next one. The task's id comes from the series and the occurrence time, so a repeated or
    racing call for the same occurrence returns the task already queued, whatever
    state it is in now. Returns ``None`` when the series has no further occurrence.
    """

    series = TaskSeries.model_validate(series.model_dump())
    current = datetime.now(UTC) if now is None else normalize_utc_datetime(now, "now")
    recurrence = series.recurrence
    at, missed = planned_occurrence(series, after=after, now=current, ran_at=ran_at)
    if (
        after is not None
        and ran_at is None
        and series.misfire_policy is TaskMisfirePolicy.FIRE_ONCE
    ):
        waiting = await _waiting_occurrence(task_store, series, before=after)
        if waiting is not None:
            # It queues the next one, with what it stood for, when a worker picks it up.
            return waiting
    for _ in range(_CANCELLED_SKIP_MAX):
        if at is None:
            return None
        task = await _publish_occurrence(task_store, series, at, missed)
        # A future occurrence someone cancelled (for example to pause) doesn't stop the
        # series: publishing moves on to the one after it.
        if task.status is not TaskStatus.CANCELLED or at <= current:
            return task
        at, missed = next_occurrence(recurrence, at), None
    raise ValueError(
        f"Series {series.series_id!r} has more than {_CANCELLED_SKIP_MAX} cancelled "
        "occurrences ahead; publish after the last of them."
    )


async def _waiting_occurrence(
    task_store: TaskStore, series: TaskSeries, *, before: datetime
) -> Task | None:
    """The series' earliest occurrence before ``before`` that no worker ever picked up."""

    from cayu.tasks.queries import TaskOrder, TaskQuery

    found: tuple[datetime, Task] | None = None
    page = 100
    offset = 0
    while True:
        # A series has one or two of these, so it is a page unless many share the type.
        tasks = await task_store.list_tasks(
            TaskQuery(
                type=series.task.type,
                status=TaskStatus.PENDING,
                order_by=TaskOrder.CREATED_AT_ASC,
                limit=page,
                offset=offset,
            )
        )
        for task in tasks:
            occurrence = task_occurrence(task)
            if occurrence is None or occurrence[0] != series.series_id or occurrence[1] >= before:
                continue
            # A retry, or a task that restarted, ran before: the one after it was already
            # queued then, and may have come and gone.
            if task.id != _first_attempt_id(task, occurrence):
                continue
            if task.schedule is not None and task.schedule.admitted_at is not None:
                continue
            if found is None or occurrence[1] < found[0]:
                found = (occurrence[1], task)
        if len(tasks) < page:
            return None if found is None else found[1]
        offset += page


async def _publish_occurrence(
    task_store: TaskStore, series: TaskSeries, at: datetime, missed: dict[str, Any] | None
) -> Task:
    task_id = occurrence_task_id(series.series_id, at)
    request = occurrence_request(series, at, missed=missed)
    existing = await task_store.load_task(task_id)
    if existing is not None:
        return existing
    try:
        return await task_store.create_task(request)
    except ValueError:
        # Another caller queued it first, or the template changed since: the
        # occurrence already has its task either way.
        existing = await task_store.load_task(task_id)
        if existing is None or task_occurrence(existing) != (series.series_id, at):
            raise
        return existing


class TaskSeriesReconciliation(BaseModel):
    """What :func:`reconcile_task_series` left stored, retired, and withdrew."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    series: tuple[TaskSeriesState, ...]
    retired: tuple[str, ...]
    withdrawn: tuple[str, ...] = ()


async def reconcile_task_series(
    task_store: TaskStore,
    wanted: Iterable[TaskSeries],
    *,
    prefix: str,
    withdraw_due: bool = False,
) -> TaskSeriesReconciliation:
    """Make the stored series whose ids start with ``prefix`` exactly ``wanted``.

    For an application whose schedule comes from its configuration: call it when a
    process starts. A missing series is created. A changed one is saved, and a queued
    occurrence that isn't due yet is replaced by the first occurrence of the new
    definition after now (``TaskStore.save_task_series(requeue=True)``); one that
    changed nothing writes nothing. A stored series that isn't wanted any more is
    retired: deleted, with its queued occurrence cancelled. By default, an occurrence
    that is due, claimed or running finishes as it is. With ``withdraw_due=True``, a
    due occurrence no worker ever claimed is also cancelled when its time isn't on the
    new timetable or its series is retired; a due one whose time the new timetable
    still has stays even when only the task template changed, and one that was
    claimed, given back by a worker or put on hold stays as it is. ``withdrawn`` lists
    every occurrence task id this call cancelled, due or not. A series someone paused
    stays paused: leave a series out of ``wanted`` to turn it off from configuration.

    It is one transaction (``TaskStore.reconcile_task_series``), so a process lost
    halfway changes nothing. Several processes may call it at once: calls for one
    prefix take turns, and with different ``wanted``, such as two releases during a
    rollout, the last one decides. Give ``every_seconds`` series a fixed ``start_at``:
    one taken from the current time moves the timetable at every call.
    """

    prefix = require_clean_nonblank(prefix, "prefix")
    series = tuple(TaskSeries.model_validate(item.model_dump()) for item in wanted)
    ids = {item.series_id for item in series}
    if len(ids) != len(series):
        raise ValueError("wanted has two series with one series_id.")
    if not all(series_id.startswith(prefix) for series_id in ids):
        raise ValueError(f"Every wanted series_id must start with the prefix {prefix!r}.")
    if not withdraw_due:
        return await task_store.reconcile_task_series(series, prefix=prefix)
    return await task_store.reconcile_task_series(series, prefix=prefix, withdraw_due=True)


SeriesLookup = Callable[[Task], TaskSeries | None | Awaitable[TaskSeries | None]]
#: One run cancels the occurrence it published at most once, so its operation is fixed.
_REPLACE_OPERATION = "task-series-replace"


async def _kept_by_store(task_store: TaskStore, series_id: str) -> bool:
    """Whether the task store keeps this series (``save_task_series``), and so queues each
    next occurrence itself when one ends."""

    if not getattr(task_store, "supports_task_series", False):
        return False
    return await task_store.load_task_series(series_id) is not None


async def _follow_change(
    task_store: TaskStore,
    task: Task,
    series: TaskSeries,
    series_for: SeriesLookup,
    published: Task,
    after: datetime,
    admitted: datetime,
) -> None:
    """When the run ends, follow a change the application made to its series meanwhile.

    If ``series_for`` now gives another definition and nothing has started the occurrence
    this run published under the old one, publish the new definition's next after this
    run when that is another time, and cancel the published one only if the new
    timetable doesn't run its time. One that is already due runs, and so does one at a
    time both timetables have. A failure here is logged, never raised over the run's outcome.
    """

    from cayu.tasks._series_store import _on_timetable, withdrawable

    try:
        current = series_for(task)
        if inspect.isawaitable(current):
            current = await current
        if not isinstance(current, TaskSeries) or current == series:
            return
        fresh = await task_store.load_task(published.id)
        own = None if fresh is None else task_occurrence(fresh)
        if fresh is None or fresh.schedule is None or own is None:
            return
        now = datetime.now(UTC)
        if not withdrawable(fresh, now=now):
            return
        planned, _ = planned_occurrence(current, after=after, now=admitted, ran_at=admitted)
        if own[1] == planned:
            return
        if not _on_timetable(current.recurrence, own[1], now=now):
            # A time the new timetable doesn't run: it goes.
            await task_store.cancel_scheduled_task(
                TaskScheduleCancelRequest(
                    task_id=fresh.id,
                    operation_id=_REPLACE_OPERATION,
                    expected_revision=fresh.schedule.revision,
                )
            )
        # The new timetable's next after this run. When the published time is still on
        # the new timetable it stays: this is an earlier time the new one added, and the
        # run of it publishes onward and converges on the one kept.
        await publish_next_occurrence(
            task_store, current, after=after, now=admitted, ran_at=admitted
        )
    except Exception:
        _LOG.warning(
            "Couldn't follow the changed series %s after %s.",
            series.series_id,
            task.id,
            exc_info=True,
        )


def series_task_handler(
    task_store: TaskStore, handler: TaskHandler, *, series_for: SeriesLookup | None = None
) -> TaskHandler:
    """Wrap ``handler`` so it runs only the occurrences of active series, on time.

    Without ``series_for``, the series are the ones stored with
    ``TaskStore.save_task_series``, and the store queues each next occurrence when the
    current one ends. With ``series_for(task)``, which returns the task's series as the
    application keeps it now (sync or async), the wrapper publishes the next
    occurrence before it runs the current one, so a failure, a lost worker or a restart
    never stops the series. Every attempt and restart of an occurrence publishes, and
    plans from when the store first admitted the occurrence (its
    ``schedule.admitted_at``), so they all converge on the same next occurrence and
    the same missed record, and one that follows an attempt lost before it published
    still publishes. When the task store also keeps the series (``series_for`` reads it,
    say, to add a setting of its own), the store queues the next occurrence as without
    ``series_for`` and the wrapper publishes none, so a definition saved during a run
    takes effect when it ends. When a run ends and ``series_for`` gives another
    definition, the new one's next occurrence after the run is published too, and the
    one it published under the old definition is cancelled only if nothing has started
    it and the new timetable doesn't run its time; one already due runs.
    Either way, an occurrence of a paused or deleted series
    (``series_for`` returns ``None``) is cancelled with
    ``error={"code": SERIES_PAUSED_CODE, "message": ...}`` and no result
    without running ``handler``, and one first admitted more than
    ``misfire_grace_seconds`` late in a ``SKIP`` series is cancelled with
    ``error={"code": SERIES_SKIPPED_CODE, "message": ...}``, on every attempt;
    one admitted on time runs, however late a restart or retry of it starts. An
    occurrence of a series with a ``retry_policy`` is settled with a cancelled
    ``TaskRetryAttemptReport`` carrying that error, and ``handler`` returns its
    own report as for any retry-series task. Tasks that aren't series
    occurrences go to ``handler`` unchanged.
    """

    from cayu.tasks._cancellation import _task_cancellation_terminalization_request
    from cayu.tasks._terminalization import _terminalize_claimed_task
    from cayu.tasks.retry import TaskRetryAttemptDisposition, TaskRetryAttemptReport

    async def settle(task: Task, worker_id: str, code: str, message: str) -> Any:
        error = {"code": code, "message": message}
        if task.retry_series is not None:
            return TaskRetryAttemptReport(
                idempotency_key=f"{code}:{task.id}",
                disposition=TaskRetryAttemptDisposition.CANCELLED,
                error=error,
            )
        requested = await task_store.request_claimed_task_cancellation(
            task.id,
            worker_id,
            claim_generation=task.claim_generation,
            error=error,
        )
        cancellation = _task_cancellation_terminalization_request(
            requested,
            worker_id=worker_id,
            claim_generation=task.claim_generation,
        )
        if cancellation is not None:
            await _terminalize_claimed_task(task_store, cancellation)
        return None

    async def run(app: CayuApp, task: Task, worker_id: str) -> Any:
        occurrence = task_occurrence(task)
        if occurrence is None:
            return await handler(app, task, worker_id)
        if series_for is None:
            state = await task_store.load_task_series(occurrence[0])
            found = None if state is None or state.paused else state.series
        else:
            found = series_for(task)
            if inspect.isawaitable(found):
                found = await found
        if found is None:
            return await settle(
                task,
                worker_id,
                SERIES_PAUSED_CODE,
                "The task series was paused or deleted before this occurrence ran.",
            )
        if not isinstance(found, TaskSeries):
            raise TypeError("series_for must return a TaskSeries or None.")
        series = found
        # When the store first admitted this occurrence: a durable fact every attempt
        # and restart of it reads the same, unlike the time each one happens to run.
        admitted = await _first_admitted_at(task_store, task, occurrence)
        if admitted is None:
            admitted = datetime.now(UTC)
        # A series the task store keeps gets its next occurrence from the transaction that
        # ends this one, from the definition saved by then, so nothing is published ahead
        # that a change during this run would leave at an old time.
        published = None
        if series_for is not None and not await _kept_by_store(task_store, occurrence[0]):
            published = await publish_next_occurrence(
                task_store, series, after=occurrence[1], now=admitted, ran_at=admitted
            )
        late = (admitted - occurrence[1]).total_seconds() > series.misfire_grace_seconds
        if late and series.misfire_policy is TaskMisfirePolicy.SKIP:
            return await settle(
                task,
                worker_id,
                SERIES_SKIPPED_CODE,
                "This occurrence was first picked up after the series misfire grace period.",
            )
        try:
            return await handler(app, task, worker_id)
        finally:
            if published is not None and series_for is not None:
                await _follow_change(
                    task_store, task, series, series_for, published, occurrence[1], admitted
                )

    return run


__all__ = [
    "SERIES_ID_METADATA_KEY",
    "SERIES_METADATA_KEY",
    "SERIES_PAUSED_CODE",
    "SERIES_SKIPPED_CODE",
    "TaskRecurrence",
    "TaskSeries",
    "TaskSeriesReconciliation",
    "TaskSeriesState",
    "last_occurrence",
    "next_occurrence",
    "occurrence_stands_for",
    "occurrence_task_id",
    "publish_next_occurrence",
    "reconcile_task_series",
    "series_task_handler",
    "task_occurrence",
]
