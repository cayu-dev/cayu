"""Recurring task series: occurrence times, idempotent publication and the handler wrapper."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from cayu.applications import CayuApp
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    TaskCreate,
    TaskRecurrence,
    TaskSeries,
    last_occurrence,
    next_occurrence,
    occurrence_stands_for,
    occurrence_task_id,
    publish_next_occurrence,
    series_task_handler,
    task_occurrence,
)
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import Task, TaskRetryPolicy, TaskStatus
from cayu.tasks.retry import TaskRetryAttemptDisposition, TaskRetryAttemptReport
from cayu.tasks.scheduling import TaskMisfirePolicy
from cayu.tasks.series import SERIES_PAUSED_CODE, SERIES_SKIPPED_CODE
from cayu.tasks.store import TaskStore
from cayu.tasks.worker import complete_managed_task, run_task_worker

START = datetime(2026, 1, 1, tzinfo=UTC)


def _utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def test_cron_occurrences_follow_the_time_zone_and_day_rules() -> None:
    # Mondays at 9:00 in Los Angeles: 17:00 UTC in winter, 16:00 in summer.
    weekly = TaskRecurrence(cron="0 9 * * MON", timezone="America/Los_Angeles", start_at=START)
    assert next_occurrence(weekly, START) == _utc(2026, 1, 5, 17)
    assert next_occurrence(weekly, _utc(2026, 1, 5, 17)) == _utc(2026, 1, 12, 17)
    assert next_occurrence(weekly, _utc(2026, 3, 9)) == _utc(2026, 3, 9, 16)
    assert last_occurrence(weekly, _utc(2026, 1, 12, 17)) == _utc(2026, 1, 12, 17)
    assert last_occurrence(weekly, _utc(2026, 1, 12, 16)) == _utc(2026, 1, 5, 17)
    assert last_occurrence(weekly, _utc(2026, 1, 5, 16)) is None

    monthly = TaskRecurrence(cron="0 6 1 * *", start_at=START)
    assert next_occurrence(monthly, _utc(2026, 1, 31)) == _utc(2026, 2, 1, 6)
    # Both day fields restricted: either matches, as in cron.
    either = TaskRecurrence(cron="0 0 13 * FRI", start_at=START)
    assert next_occurrence(either, START) == _utc(2026, 1, 2)
    steps = TaskRecurrence(cron="*/15 8-9 * JAN,FEB 1-5", start_at=START)
    assert next_occurrence(steps, _utc(2026, 1, 2, 9, 45)) == _utc(2026, 1, 5, 8)

    # 2:30 doesn't exist on the spring-forward day, so that day has no occurrence.
    nightly = TaskRecurrence(cron="30 2 * * *", timezone="America/Los_Angeles", start_at=START)
    assert next_occurrence(nightly, _utc(2026, 3, 8, 0)) == _utc(2026, 3, 9, 9, 30)
    never = TaskRecurrence(cron="0 0 30 FEB *", start_at=START)
    assert next_occurrence(never, START) is None


def test_interval_occurrences_count_from_start() -> None:
    hourly = TaskRecurrence(every_seconds=3600, start_at=START)
    assert next_occurrence(hourly, START - timedelta(days=1)) == START
    assert next_occurrence(hourly, START) == START + timedelta(hours=1)
    assert next_occurrence(hourly, START + timedelta(minutes=90)) == START + timedelta(hours=2)
    assert last_occurrence(hourly, START + timedelta(minutes=90)) == START + timedelta(hours=1)


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"cron": "0 9 * * MON", "every_seconds": 3600},
        {"cron": "0 9 * *"},
        {"cron": "61 * * * *"},
        {"cron": "0 9 * * MON", "timezone": "Mars/Base"},
        {"every_seconds": 1},
        {"every_seconds": 3600, "skipped_times": "shift"},
        {"cron": "30 2 * * *", "skipped_times": "nearest"},
    ],
)
def test_invalid_recurrences_are_refused(fields: dict) -> None:
    with pytest.raises(ValidationError):
        TaskRecurrence(start_at=START, **fields)


def test_a_template_leaves_the_occurrence_fields_to_the_series() -> None:
    recurrence = TaskRecurrence(every_seconds=3600, start_at=START)
    for fields in (
        {"task_id": "x"},
        {"available_at": START},
        {"retry_key": "k"},
        {"retry_policy": {"max_attempts": 2}},
    ):
        with pytest.raises(ValidationError):
            TaskSeries(
                series_id="s",
                recurrence=recurrence,
                task=TaskCreate(type="review", **fields),
            )
    with pytest.raises(ValidationError, match="'@'"):
        TaskSeries(series_id="a@b", recurrence=recurrence, task=TaskCreate(type="review"))
    # Retries come from the series, which can't time them from when it queues a task.
    with pytest.raises(ValidationError, match="max_elapsed_seconds"):
        TaskSeries(
            series_id="s",
            recurrence=recurrence,
            task=TaskCreate(type="review"),
            retry_policy=TaskRetryPolicy(max_attempts=2, max_elapsed_seconds=600.0),
        )
    with pytest.raises(ValidationError):
        TaskSeries(
            series_id="s",
            recurrence=recurrence,
            task=TaskCreate(type="review", restartable=True),
            retry_policy=TaskRetryPolicy(max_attempts=2),
        )


def _series(**fields) -> TaskSeries:
    return TaskSeries(
        series_id="review-owner-1",
        recurrence=TaskRecurrence(cron="0 9 * * MON", start_at=START),
        task=TaskCreate(type="review", input={"owner": "1"}, labels={"owner": "1"}),
        **fields,
    )


def _store(backend: str, tmp_path: Path) -> TaskStore:
    if backend == "memory":
        return InMemoryTaskStore()
    return SQLiteTaskStore(tmp_path / "tasks.db")


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_publication_is_idempotent_and_skips_or_catches_up_missed_occurrences(
    backend: str, tmp_path: Path
) -> None:
    async def scenario() -> None:
        store = _store(backend, tmp_path)
        series = _series()
        now = _utc(2025, 12, 30)
        racing = await asyncio.gather(
            *(publish_next_occurrence(store, series, now=now) for _ in range(3))
        )
        assert {task.id for task in racing if task is not None} == {
            "review-owner-1@20260105T090000Z"
        }
        [first] = await store.list_tasks(TaskQuery(type="review"))
        assert first.available_at == _utc(2026, 1, 5, 9)
        assert first.input == {"owner": "1"}
        assert first.invocation.access_labels == {"owner": "1"}
        assert task_occurrence(first) == ("review-owner-1", _utc(2026, 1, 5, 9))

        # Published long after: SKIP goes on with the next future occurrence ...
        late = _utc(2026, 2, 4)
        skipped = await publish_next_occurrence(store, series, after=_utc(2026, 1, 5, 9), now=late)
        assert skipped is not None and skipped.available_at == _utc(2026, 2, 9, 9)
        # The occurrence after the jump records the four Mondays it jumped over.
        assert skipped.metadata["cayu_series"]["missed"] == {
            "count": 4,
            "first_at": _utc(2026, 1, 12, 9).isoformat(),
            "last_at": _utc(2026, 2, 2, 9).isoformat(),
        }
        # ... and FIRE_ONCE queues the latest missed one, once.
        catch_up = _series(misfire_policy=TaskMisfirePolicy.FIRE_ONCE)
        caught = await publish_next_occurrence(store, catch_up, after=_utc(2026, 1, 5, 9), now=late)
        assert caught is not None and caught.id == occurrence_task_id(
            "review-owner-1", _utc(2026, 2, 2, 9)
        )
        assert caught.metadata["cayu_series"]["missed"]["count"] == 3
        assert "missed" not in first.metadata["cayu_series"]
        close = getattr(store, "close", None)
        if close is not None:
            await close()

    asyncio.run(scenario())


def test_the_handler_wrapper_publishes_the_next_occurrence_first_and_honours_pause() -> None:
    async def scenario() -> None:
        now = datetime.now(UTC).replace(second=0, microsecond=0)
        clock = {"now": now}
        store = InMemoryTaskStore(clock=lambda: clock["now"], ownership_clock=lambda: clock["now"])
        app = CayuApp(task_store=store, enable_logging=False)
        series = TaskSeries(
            series_id="digest",
            recurrence=TaskRecurrence(every_seconds=3600, start_at=now),
            task=TaskCreate(type="digest"),
        )
        paused: set[str] = set()
        ran: list[str] = []

        async def handler(_app: CayuApp, task: Task, worker_id: str) -> None:
            ran.append(task.id)
            await complete_managed_task(store, task, worker_id, {"ok": True})

        wrapped = series_task_handler(
            store, handler, series_for=lambda task: None if paused else series
        )
        first = await publish_next_occurrence(store, series, now=now)
        assert first is not None and first.id == occurrence_task_id("digest", now)
        claimed = await store.claim_task("worker", TaskQuery(type="digest"))
        assert claimed is not None and claimed.id == first.id
        await wrapped(app, claimed, "worker")
        assert ran == [first.id]
        second_id = occurrence_task_id("digest", now + timedelta(hours=1))
        upcoming = await store.load_task(second_id)
        assert upcoming is not None and upcoming.status is TaskStatus.PENDING

        # A paused series cancels its queued occurrence without running it,
        # and publishes nothing more.
        paused.add("digest")
        clock["now"] = now + timedelta(hours=1)
        second = await store.claim_task("worker", TaskQuery(type="digest"))
        assert second is not None and second.id == second_id
        await wrapped(app, second, "worker")
        done = await store.load_task(second_id)
        assert done is not None and done.status is TaskStatus.CANCELLED
        assert done.result is None
        assert done.error is not None and done.error["code"] == SERIES_PAUSED_CODE
        assert ran == [first.id]
        assert len(await store.list_tasks(TaskQuery(type="digest"))) == 2

        # Ordinary tasks pass straight through.
        await store.create_task(TaskCreate(task_id="plain", type="other"))
        plain = await store.claim_task("worker", TaskQuery(type="other"))
        assert plain is not None
        await wrapped(app, plain, "worker")
        assert ran[-1] == "plain"
        await app.aclose()

    asyncio.run(scenario())


def test_a_late_occurrence_of_a_skip_series_is_skipped_but_the_series_goes_on() -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        app = CayuApp(task_store=store, enable_logging=False)
        start = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=2, minutes=30)
        series = TaskSeries(
            series_id="late",
            recurrence=TaskRecurrence(every_seconds=3600, start_at=start),
            task=TaskCreate(type="late"),
        )
        ran: list[str] = []

        async def handler(_app: CayuApp, task: Task, worker_id: str) -> None:
            ran.append(task.id)

        # Published on time, but no worker ran it until two and a half hours later.
        await publish_next_occurrence(store, series, now=start)
        claimed = await store.claim_task("worker", TaskQuery(type="late"))
        assert claimed is not None
        await series_task_handler(store, handler, series_for=lambda task: series)(
            app, claimed, "worker"
        )
        assert ran == []
        skipped = await store.load_task(claimed.id)
        assert skipped is not None and skipped.status is TaskStatus.CANCELLED
        assert skipped.result is None
        assert skipped.error is not None and skipped.error["code"] == SERIES_SKIPPED_CODE
        pending = await store.list_tasks(TaskQuery(type="late", status=TaskStatus.PENDING))
        assert [task.available_at for task in pending] == [start + timedelta(hours=3)]
        await app.aclose()

    asyncio.run(scenario())


def test_resuming_steps_over_a_cancelled_future_occurrence() -> None:
    async def scenario() -> None:
        from cayu.tasks.scheduling import TaskScheduleCancelRequest

        store = InMemoryTaskStore()
        series = _series()
        now = _utc(2025, 12, 30)
        queued = await publish_next_occurrence(store, series, now=now)
        assert queued is not None and queued.schedule is not None
        await store.cancel_scheduled_task(
            TaskScheduleCancelRequest(
                task_id=queued.id, operation_id="pause", expected_revision=queued.schedule.revision
            )
        )
        resumed = await publish_next_occurrence(store, series, after=now, now=now)
        assert resumed is not None and resumed.available_at == _utc(2026, 1, 12, 9)
        assert resumed.status is TaskStatus.PENDING

    asyncio.run(scenario())


def test_a_series_retry_policy_retries_a_failed_occurrence() -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        app = CayuApp(task_store=store, enable_logging=False)
        start = datetime.now(UTC).replace(microsecond=0) - timedelta(seconds=5)
        series = TaskSeries(
            series_id="report",
            recurrence=TaskRecurrence(every_seconds=3600, start_at=start),
            task=TaskCreate(type="report"),
            retry_policy=TaskRetryPolicy(max_attempts=2, initial_backoff_seconds=0.0),
        )
        attempts: list[int] = []

        async def handler(_app: CayuApp, task: Task, _worker_id: str) -> TaskRetryAttemptReport:
            assert task.retry_series is not None
            attempts.append(task.retry_series.attempt)
            if task.retry_series.attempt == 1:
                return TaskRetryAttemptReport(
                    idempotency_key=f"failed:{task.id}",
                    disposition=TaskRetryAttemptDisposition.RETRYABLE_FAILURE,
                    error={"code": "flaky"},
                )
            return TaskRetryAttemptReport(
                idempotency_key=f"done:{task.id}",
                disposition=TaskRetryAttemptDisposition.SUCCEEDED,
                result={"ok": True},
            )

        first = await publish_next_occurrence(store, series)
        assert first is not None and first.retry_series is not None
        ran = await run_task_worker(
            app,
            store,
            series_task_handler(store, handler, series_for=lambda task: series),
            worker_id="worker",
            max_tasks=2,
            reclaim=False,
            recover_interrupted_handoffs=False,
        )
        assert ran == 2 and attempts == [1, 2]
        tasks = await store.list_tasks(TaskQuery(type="report"))
        by_status = {task.status: task for task in tasks}
        assert sorted(task.status.value for task in tasks) == ["completed", "failed", "pending"]
        retried = by_status[TaskStatus.COMPLETED]
        assert retried.result == {"ok": True}
        assert task_occurrence(retried) == ("report", start)
        assert by_status[TaskStatus.PENDING].id == occurrence_task_id(
            "report", start + timedelta(hours=1)
        )

        # A paused series settles its retrying occurrence as a cancelled attempt.
        paused = series.model_copy(update={"series_id": "paused-report"})
        await publish_next_occurrence(store, paused)
        await run_task_worker(
            app,
            store,
            series_task_handler(store, handler, series_for=lambda task: None),
            worker_id="worker",
            max_tasks=1,
            reclaim=False,
            recover_interrupted_handoffs=False,
        )
        done = await store.load_task(occurrence_task_id("paused-report", start))
        assert done is not None and done.status is TaskStatus.CANCELLED
        assert done.result is None
        assert done.error is not None and done.error["code"] == SERIES_PAUSED_CODE
        await app.aclose()

    asyncio.run(scenario())


def test_a_late_retry_converges_on_the_queued_occurrence_and_records_no_miss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cayu.tasks.series as series_module

    async def scenario() -> None:
        store = InMemoryTaskStore()
        app = CayuApp(task_store=store, enable_logging=False)
        start = datetime.now(UTC).replace(microsecond=0) - timedelta(seconds=5)
        series = TaskSeries(
            series_id="retried",
            recurrence=TaskRecurrence(every_seconds=3600, start_at=start),
            task=TaskCreate(type="retried"),
            retry_policy=TaskRetryPolicy(max_attempts=2, initial_backoff_seconds=0.0),
        )

        ran = 0

        async def handler(_app: CayuApp, task: Task, _worker_id: str) -> TaskRetryAttemptReport:
            nonlocal ran
            ran += 1
            return TaskRetryAttemptReport(
                idempotency_key=f"failed:{task.id}",
                disposition=TaskRetryAttemptDisposition.RETRYABLE_FAILURE,
                error={"code": "flaky"},
            )

        wrapped = series_task_handler(store, handler, series_for=lambda task: series)
        options = {"worker_id": "worker", "reclaim": False, "recover_interrupted_handoffs": False}
        await publish_next_occurrence(store, series)
        # The first attempt runs on time and queues the next occurrence.
        assert await run_task_worker(app, store, wrapped, max_tasks=1, **options) == 1
        queued = occurrence_task_id("retried", start + timedelta(hours=1))
        assert await store.load_task(queued) is not None

        # The retry runs three and a half hours later, past the grace of the
        # occurrence already queued. It publishes again, as of when the occurrence
        # was admitted, so it finds that one queued and counts nothing as missed.
        later = start + timedelta(hours=3, minutes=30)

        class _Later(datetime):
            @classmethod
            def now(cls, tz=None):
                return later

        monkeypatch.setattr(series_module, "datetime", _Later)
        assert await run_task_worker(app, store, wrapped, max_tasks=1, **options) == 1
        assert ran == 2, "an occurrence admitted on time runs on every attempt"
        tasks = await store.list_tasks(TaskQuery(type="retried"))
        assert queued in {task.id for task in tasks} and len(tasks) == 3
        assert all("missed" not in task.metadata["cayu_series"] for task in tasks)
        await app.aclose()

    asyncio.run(scenario())


def test_missed_cron_occurrences_are_counted_by_day() -> None:
    import time

    every_minute = TaskSeries(
        series_id="minutely",
        recurrence=TaskRecurrence(cron="* * * * *", start_at=START),
        task=TaskCreate(type="tick"),
    )
    # A week down: every minute from the one after START through the week's last
    # is missed, and counting them takes no search per occurrence.
    began = time.monotonic()
    at, missed = series_planned(
        every_minute, after=START, now=START + timedelta(days=7, seconds=30)
    )
    assert time.monotonic() - began < 2
    assert at == START + timedelta(days=7, minutes=1)
    assert missed == {
        "count": 7 * 24 * 60,
        "first_at": (START + timedelta(minutes=1)).isoformat(),
        "last_at": (START + timedelta(days=7)).isoformat(),
    }

    # Across a spring-forward day the count matches walking the occurrences one by one.
    nightly = TaskSeries(
        series_id="nightly",
        recurrence=TaskRecurrence(
            cron="30 1-3 * * *", timezone="America/Los_Angeles", start_at=START
        ),
        task=TaskCreate(type="tick"),
    )
    after, now = _utc(2026, 3, 5, 12, 7), _utc(2026, 3, 11, 10, 40)
    at, missed = series_planned(nightly, after=after, now=now)
    walked, moment = 0, next_occurrence(nightly.recurrence, after)
    while moment is not None and moment < at:
        walked, moment = walked + 1, next_occurrence(nightly.recurrence, moment)
    assert missed is not None and missed["count"] == walked == 17


def series_planned(
    series: TaskSeries, *, after: datetime, now: datetime, ran_at: datetime | None = None
):
    from cayu.tasks.series import planned_occurrence

    return planned_occurrence(series, after=after, now=now, ran_at=ran_at)


async def _close_store(store: TaskStore) -> None:
    close = getattr(store, "close", None)
    if close is not None:
        await close()


class _Clock:
    def __init__(self, value: datetime) -> None:
        self.value = value

    def __call__(self) -> datetime:
        return self.value


@pytest.mark.parametrize("kept_by", ["application", "store"])
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_an_attempt_lost_before_it_published_does_not_stop_the_series(
    kept_by: str, backend: str, tmp_path: Path
) -> None:
    from cayu.tasks import retry_lost_task_attempt

    async def scenario() -> None:
        start = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=5)
        clock = _Clock(start)
        store: TaskStore = (
            InMemoryTaskStore(clock=clock, ownership_clock=clock)
            if backend == "memory"
            else SQLiteTaskStore(tmp_path / "tasks.db", clock=clock, ownership_clock=clock)
        )
        app = CayuApp(task_store=store, enable_logging=False)
        series = TaskSeries(
            series_id="lost",
            recurrence=TaskRecurrence(every_seconds=3600, start_at=start),
            task=TaskCreate(type="lost"),
            retry_policy=TaskRetryPolicy(max_attempts=2, initial_backoff_seconds=0.0),
        )
        if kept_by == "store":
            await store.save_task_series(series)
        else:
            await publish_next_occurrence(store, series, now=start)

        async def handler(_app: CayuApp, task: Task, _worker_id: str) -> TaskRetryAttemptReport:
            return TaskRetryAttemptReport(
                idempotency_key=f"done:{task.id}",
                disposition=TaskRetryAttemptDisposition.SUCCEEDED,
                result={"ok": True},
            )

        wrapped = series_task_handler(
            store, handler, series_for=None if kept_by == "store" else lambda task: series
        )
        # The first attempt's worker dies after the store admitted it and before the
        # wrapper published anything; recovery queues the second attempt.
        claimed = await store.claim_task("worker-a", TaskQuery(type="lost"), lease_seconds=30)
        assert claimed is not None and claimed.lease_expires_at is not None
        await store.mark_claimed_task_execution_started(
            claimed.id, "worker-a", claimed.lease_expires_at
        )
        clock.value = claimed.lease_expires_at + timedelta(seconds=1)
        await store.reclaim_expired(query=TaskQuery(type="lost"))
        fenced = await store.load_task(claimed.id)
        assert fenced is not None
        recovered = await retry_lost_task_attempt(
            store, fenced, validator_id="test", validator_version="1", evidence_id="gone"
        )
        assert recovered.successor is not None
        following_id = occurrence_task_id("lost", start + timedelta(hours=1))
        if kept_by == "store":
            # The store queued the next occurrence in the transaction that ended the
            # lost attempt.
            state = await store.load_task_series("lost")
            assert state is not None and state.next_task_id == following_id
            assert state.missed_occurrences == 0
            await app.aclose()
            await _close_store(store)
            return

        # The second attempt runs three and a half hours later and queues the next
        # occurrence, as of when the first was admitted: nothing was missed then.
        clock.value = start + timedelta(hours=3, minutes=30)
        second = await store.claim_task("worker-b", TaskQuery(type="lost"))
        assert second is not None and second.id == recovered.successor.id
        report = await wrapped(app, second, "worker-b")
        assert isinstance(report, TaskRetryAttemptReport) and report.result == {"ok": True}
        following = await store.load_task(following_id)
        assert following is not None and following.status is TaskStatus.PENDING
        assert "missed" not in following.metadata["cayu_series"]

        # That occurrence is admitted late, so it is skipped, and the one it
        # publishes records the two hours missed since.
        late = await store.claim_task("worker-b", TaskQuery(type="lost"))
        assert late is not None and late.id == following.id
        skipped = await wrapped(app, late, "worker-b")
        assert isinstance(skipped, TaskRetryAttemptReport)
        assert skipped.disposition is TaskRetryAttemptDisposition.CANCELLED
        assert skipped.result is None
        assert skipped.error is not None and skipped.error["code"] == SERIES_SKIPPED_CODE
        after = await store.load_task(occurrence_task_id("lost", start + timedelta(hours=4)))
        assert after is not None
        assert after.metadata["cayu_series"]["missed"]["count"] == 2
        await app.aclose()
        await _close_store(store)

    asyncio.run(scenario())


def test_an_application_kept_series_catches_up_with_one_run() -> None:
    async def scenario() -> None:
        start = datetime(2030, 1, 7, tzinfo=UTC)
        clock = {"now": start}
        store = InMemoryTaskStore(clock=lambda: clock["now"], ownership_clock=lambda: clock["now"])
        app = CayuApp(task_store=store, enable_logging=False)
        series = _series(misfire_policy=TaskMisfirePolicy.FIRE_ONCE)
        series = series.model_copy(
            update={"recurrence": TaskRecurrence(every_seconds=3600, start_at=start)}
        )
        ran: list[str] = []

        async def handler(_app: CayuApp, task: Task, worker_id: str) -> None:
            ran.append(task.id)
            await complete_managed_task(store, task, worker_id, {})

        wrapped = series_task_handler(store, handler, series_for=lambda task: series)
        await publish_next_occurrence(store, series, now=start)
        clock["now"] = start + timedelta(hours=5, minutes=30)
        # The repair an application makes when it starts finds the one still waiting, so the
        # next one is queued by its run, with what that run stood for.
        repaired = await publish_next_occurrence(
            store, series, after=clock["now"], now=clock["now"]
        )
        assert repaired is not None and repaired.available_at == start
        while (claimed := await store.claim_task("worker")) is not None:
            await wrapped(app, claimed, "worker")
        assert ran == [occurrence_task_id(series.series_id, start)]
        pending = await store.list_tasks(TaskQuery(status=TaskStatus.PENDING))
        assert [task.available_at for task in pending] == [start + timedelta(hours=6)]
        assert pending[0].metadata["cayu_series"]["missed"]["count"] == 5
        await app.aclose()

    asyncio.run(scenario())


def test_a_long_grace_still_leaves_only_the_latest_after_a_catch_up_run() -> None:
    start = datetime(2030, 1, 7, tzinfo=UTC)
    series = _series(misfire_policy=TaskMisfirePolicy.FIRE_ONCE, misfire_grace_seconds=7200)
    series = series.model_copy(
        update={"recurrence": TaskRecurrence(every_seconds=3600, start_at=start)}
    )
    at, missed = series_planned(
        series,
        after=start + timedelta(hours=1),
        ran_at=start + timedelta(hours=5, minutes=30),
        now=start + timedelta(hours=7, minutes=30),
    )
    assert at == start + timedelta(hours=7)
    assert missed is not None and missed["count"] == 5


def test_a_waiting_retry_does_not_stand_for_a_resumed_series() -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        app = CayuApp(task_store=store, enable_logging=False)
        start = datetime.now(UTC).replace(microsecond=0) - timedelta(seconds=5)
        series = TaskSeries(
            series_id="report",
            recurrence=TaskRecurrence(every_seconds=3600, start_at=start),
            task=TaskCreate(type="report"),
            misfire_policy=TaskMisfirePolicy.FIRE_ONCE,
            retry_policy=TaskRetryPolicy(max_attempts=2, initial_backoff_seconds=600.0),
        )

        async def handler(_app: CayuApp, task: Task, _worker_id: str) -> TaskRetryAttemptReport:
            return TaskRetryAttemptReport(
                idempotency_key=f"failed:{task.id}",
                disposition=TaskRetryAttemptDisposition.RETRYABLE_FAILURE,
                error={"code": "flaky"},
            )

        await publish_next_occurrence(store, series)
        await run_task_worker(
            app,
            store,
            series_task_handler(store, handler, series_for=lambda task: series),
            worker_id="worker",
            max_tasks=1,
            reclaim=False,
            recover_interrupted_handoffs=False,
        )
        pending = await store.list_tasks(TaskQuery(status=TaskStatus.PENDING))
        assert {task_occurrence(task)[1] for task in pending} == {
            start,
            start + timedelta(hours=1),
        }
        # The retry ran before, so it doesn't queue the one a resumed series needs.
        later = start + timedelta(minutes=30)
        resumed = await publish_next_occurrence(store, series, after=later, now=later)
        assert resumed is not None
        assert resumed.id == occurrence_task_id("report", start + timedelta(hours=1))
        await app.aclose()

    asyncio.run(scenario())


def test_skipped_times_shift_runs_spring_skipped_times_in_order() -> None:
    from zoneinfo import ZoneInfo

    ny = ZoneInfo("America/New_York")
    # Default ("drop") omits 2026-03-08 for both daily and Sunday 02:30 in New York.
    daily_drop = TaskRecurrence(
        cron="30 2 * * *", timezone="America/New_York", start_at=_utc(2026, 3, 7, 5)
    )
    assert daily_drop.skipped_times == "drop"
    assert next_occurrence(daily_drop, _utc(2026, 3, 7, 7, 30)) == _utc(2026, 3, 9, 6, 30)
    sunday_drop = TaskRecurrence(
        cron="30 2 * * SUN", timezone="America/New_York", start_at=_utc(2026, 3, 1, 5)
    )
    assert next_occurrence(sunday_drop, _utc(2026, 3, 1, 7, 30)) == _utc(2026, 3, 15, 6, 30)

    # With "shift", both have exactly one occurrence on 8 March 2026 at 03:30 EDT (07:30Z).
    daily_shift = TaskRecurrence(
        cron="30 2 * * *",
        timezone="America/New_York",
        start_at=_utc(2026, 3, 7, 5),
        skipped_times="shift",
    )
    daily_seq = [
        _utc(2026, 3, 7, 7, 30),  # Sat 02:30 EST
        _utc(2026, 3, 8, 7, 30),  # Sun 03:30 EDT (shifted +1h)
        _utc(2026, 3, 9, 6, 30),  # Mon 02:30 EDT
    ]
    assert daily_seq[1].astimezone(ny).strftime("%Y-%m-%d %H:%M %Z") == "2026-03-08 03:30 EDT"
    at = _utc(2026, 3, 7, 5) - timedelta(seconds=1)
    found: list[datetime] = []
    for _ in range(3):
        nxt = next_occurrence(daily_shift, at)
        assert nxt is not None
        found.append(nxt)
        at = nxt
    assert found == daily_seq
    # Going forward and backward agrees at every step.
    for index, moment in enumerate(daily_seq):
        assert last_occurrence(daily_shift, moment) == moment
        expected_prev = None if index == 0 else daily_seq[index - 1]
        assert last_occurrence(daily_shift, moment - timedelta(seconds=1)) == expected_prev

    sunday_shift = TaskRecurrence(
        cron="30 2 * * SUN",
        timezone="America/New_York",
        start_at=_utc(2026, 3, 1, 5),
        skipped_times="shift",
    )
    sunday_seq = [
        _utc(2026, 3, 1, 7, 30),
        _utc(2026, 3, 8, 7, 30),
        _utc(2026, 3, 15, 6, 30),
    ]
    at = _utc(2026, 3, 1, 5) - timedelta(seconds=1)
    sunday_found = []
    for _ in range(3):
        nxt = next_occurrence(sunday_shift, at)
        assert nxt is not None
        sunday_found.append(nxt)
        at = nxt
    assert sunday_found == sunday_seq
    assert last_occurrence(sunday_shift, _utc(2026, 3, 15, 6, 29)) == _utc(2026, 3, 8, 7, 30)

    # Deduplication: 30 2,3 * * * has one occurrence at 03:30 EDT on 8 March 2026, not two.
    dedup = TaskRecurrence(
        cron="30 2,3 * * *",
        timezone="America/New_York",
        start_at=_utc(2026, 3, 8, 5),
        skipped_times="shift",
    )
    first_on_dst = next_occurrence(dedup, _utc(2026, 3, 8, 5))
    assert first_on_dst == _utc(2026, 3, 8, 7, 30)
    assert next_occurrence(dedup, first_on_dst) == _utc(2026, 3, 9, 6, 30)
    assert last_occurrence(dedup, _utc(2026, 3, 9, 6, 29)) == _utc(2026, 3, 8, 7, 30)
    assert last_occurrence(dedup, _utc(2026, 3, 8, 7, 29)) is None

    # Ordering and deduplication: 0,30 2,3 * * * yields 03:00 EDT then 03:30 EDT.
    ordered = TaskRecurrence(
        cron="0,30 2,3 * * *",
        timezone="America/New_York",
        start_at=_utc(2026, 3, 8, 5),
        skipped_times="shift",
    )
    first_t = next_occurrence(ordered, _utc(2026, 3, 8, 5))
    assert first_t == _utc(2026, 3, 8, 7, 0)
    second_t = next_occurrence(ordered, first_t)
    assert second_t == _utc(2026, 3, 8, 7, 30)
    assert next_occurrence(ordered, second_t) == _utc(2026, 3, 9, 6, 0)
    assert last_occurrence(ordered, _utc(2026, 3, 9, 5, 59)) == second_t
    assert last_occurrence(ordered, second_t - timedelta(seconds=1)) == first_t

    # 30-minute DST jump where a shifted minute (02:20 -> 02:50) lands after an unshifted one (02:30).
    half_hour = TaskRecurrence(
        cron="20,30 2 * * *",
        timezone="Australia/Lord_Howe",
        start_at=_utc(2026, 10, 3, 14),
        skipped_times="shift",
    )
    lh_first = next_occurrence(half_hour, _utc(2026, 10, 3, 14))
    assert lh_first == _utc(2026, 10, 3, 15, 30)  # 2026-10-04 02:30 +11
    lh_second = next_occurrence(half_hour, lh_first)
    assert lh_second == _utc(2026, 10, 3, 15, 50)  # 2026-10-04 02:50 +11 (shifted from 02:20)
    assert last_occurrence(half_hour, lh_second - timedelta(seconds=1)) == lh_first

    # Missed occurrence count agrees with walking next_occurrence over spring-forward night.
    for rule, expected_count in (
        (daily_shift, 2),
        (daily_drop, 1),
        (
            TaskRecurrence(
                cron="30 2,3 * * *",
                timezone="America/New_York",
                start_at=_utc(2026, 3, 5, 5),
                skipped_times="shift",
            ),
            None,
        ),
    ):
        series = TaskSeries(series_id="dst-miss", recurrence=rule, task=TaskCreate(type="tick"))
        after = _utc(2026, 3, 7, 7, 30)
        now = _utc(2026, 3, 9, 12, 0)
        planned_at, missed = series_planned(series, after=after, now=now)
        walked, cursor = 0, next_occurrence(rule, after)
        while cursor is not None and planned_at is not None and cursor < planned_at:
            walked += 1
            cursor = next_occurrence(rule, cursor)
        assert missed is not None and missed["count"] == walked
        if expected_count is not None:
            assert walked == expected_count
        assert planned_at is not None
        assert (
            missed["last_at"]
            == last_occurrence(rule, planned_at - timedelta(microseconds=1)).isoformat()
        )

    # A moved time that would land on the next local calendar date stays omitted
    # (Pacific/Apia skipped the entire calendar date 2011-12-30).
    apia = TaskRecurrence(
        cron="30 2 * * *",
        timezone="Pacific/Apia",
        start_at=_utc(2011, 12, 29, 0),
        skipped_times="shift",
    )
    dec29 = next_occurrence(apia, _utc(2011, 12, 29, 0))
    assert (
        dec29 is not None
        and dec29.astimezone(ZoneInfo("Pacific/Apia")).date().isoformat() == "2011-12-29"
    )
    dec31 = next_occurrence(apia, dec29)
    assert (
        dec31 is not None
        and dec31.astimezone(ZoneInfo("Pacific/Apia")).date().isoformat() == "2011-12-31"
    )
    assert last_occurrence(apia, dec31 - timedelta(seconds=1)) == dec29

    # Autumn repeated hour stays once at its first passing under both modes.
    for cron_expr in ("30 1 * * *", "*/30 * * * *"):
        drop_rule = TaskRecurrence(
            cron=cron_expr,
            timezone="America/New_York",
            start_at=_utc(2026, 11, 1, 4, 30),
            skipped_times="drop",
        )
        shift_rule = TaskRecurrence(
            cron=cron_expr,
            timezone="America/New_York",
            start_at=_utc(2026, 11, 1, 4, 30),
            skipped_times="shift",
        )
        drop_at = shift_at = _utc(2026, 11, 1, 4, 30)
        for _ in range(4):
            drop_at = next_occurrence(drop_rule, drop_at)
            shift_at = next_occurrence(shift_rule, shift_at)
            assert drop_at is not None and drop_at == shift_at


def test_changing_skipped_times_counts_as_a_timetable_change_for_reconcile() -> None:
    from cayu.tasks import reconcile_task_series

    async def scenario() -> None:
        sat_after = _utc(2026, 3, 7, 8, 0)  # Saturday 03:00 EST, after Sat 02:30 run.
        clock = _Clock(sat_after)
        store = InMemoryTaskStore(clock=clock, ownership_clock=clock)
        drop_series = TaskSeries(
            series_id="app.nightly",
            recurrence=TaskRecurrence(
                cron="30 2 * * *",
                timezone="America/New_York",
                start_at=_utc(2026, 3, 1, 5),
            ),
            task=TaskCreate(type="nightly"),
        )
        shift_series = TaskSeries(
            series_id="app.nightly",
            recurrence=TaskRecurrence(
                cron="30 2 * * *",
                timezone="America/New_York",
                start_at=_utc(2026, 3, 1, 5),
                skipped_times="shift",
            ),
            task=TaskCreate(type="nightly"),
        )
        initial = await reconcile_task_series(store, [drop_series], prefix="app.")
        monday_id = occurrence_task_id("app.nightly", _utc(2026, 3, 9, 6, 30))
        assert initial.series[0].next_task_id == monday_id

        # Switching to "shift" moves the queued occurrence to Sunday 03:30 EDT (07:30Z).
        switched = await reconcile_task_series(store, [shift_series], prefix="app.")
        sunday_id = occurrence_task_id("app.nightly", _utc(2026, 3, 8, 7, 30))
        assert switched.series[0].next_task_id == sunday_id
        assert switched.series[0].revision == 2
        assert switched.withdrawn == (monday_id,)

        # Switching back to "drop" withdraws Sunday's occurrence and returns to Monday.
        reverted = await reconcile_task_series(store, [drop_series], prefix="app.")
        assert reverted.series[0].next_task_id == f"{monday_id}-2"
        assert reverted.series[0].revision == 3
        assert reverted.withdrawn == (sunday_id,)

    asyncio.run(scenario())


def test_occurrence_stands_for_policies_errors_and_edge_cases() -> None:
    async def scenario() -> None:
        t08_30 = _utc(2026, 1, 2, 8, 30)
        t09 = _utc(2026, 1, 2, 9, 0)
        t11 = _utc(2026, 1, 2, 11, 0)
        t11_20 = _utc(2026, 1, 2, 11, 20)
        clock = _Clock(t08_30)
        store = InMemoryTaskStore(clock=clock, ownership_clock=clock)

        fire_once = TaskSeries(
            series_id="s-fire",
            recurrence=TaskRecurrence(every_seconds=3600, start_at=t09),
            task=TaskCreate(type="fire"),
            misfire_policy=TaskMisfirePolicy.FIRE_ONCE,
        )
        skip = TaskSeries(
            series_id="s-skip",
            recurrence=TaskRecurrence(every_seconds=3600, start_at=t09),
            task=TaskCreate(type="skip"),
            misfire_policy=TaskMisfirePolicy.SKIP,
        )

        # Non-series task returns None.
        plain = await store.create_task(TaskCreate(task_id="plain", type="other"))
        assert await occurrence_stands_for(store, fire_once, plain) is None
        assert await occurrence_stands_for(store, skip, plain) is None

        # Unadmitted occurrences raise ValueError under both policies.
        await store.save_task_series(fire_once)
        await store.save_task_series(skip)
        pending_fire = await store.load_task(occurrence_task_id("s-fire", t09))
        pending_skip = await store.load_task(occurrence_task_id("s-skip", t09))
        assert pending_fire is not None and pending_skip is not None
        with pytest.raises(ValueError, match="admitted"):
            await occurrence_stands_for(store, fire_once, pending_fire)
        with pytest.raises(ValueError, match="admitted"):
            await occurrence_stands_for(store, skip, pending_skip)

        # Mismatched series raises ValueError.
        clock.value = t11_20
        claimed_fire = await store.claim_task("w", TaskQuery(type="fire"))
        claimed_skip = await store.claim_task("w", TaskQuery(type="skip"))
        assert claimed_fire is not None and claimed_skip is not None
        with pytest.raises(ValueError, match="belongs to series"):
            await occurrence_stands_for(store, skip, claimed_fire)

        # SKIP always returns the occurrence's own time, even when admitted late.
        assert await occurrence_stands_for(store, skip, claimed_skip) == t09
        # FIRE_ONCE returns the latest occurrence at or before admission.
        assert await occurrence_stands_for(store, fire_once, claimed_fire) == t11
        # A stale pre-claim snapshot reloads the stored first admission.
        assert await occurrence_stands_for(store, fire_once, pending_fire) == t11

        published_series = TaskSeries(
            series_id="s-pub",
            recurrence=TaskRecurrence(every_seconds=3600, start_at=t09),
            task=TaskCreate(type="pub"),
            misfire_policy=TaskMisfirePolicy.FIRE_ONCE,
        )
        stale_published = await publish_next_occurrence(store, published_series, now=t08_30)
        assert stale_published is not None
        assert stale_published.schedule is not None and stale_published.schedule.admitted_at is None
        claimed_pub = await store.claim_task("w", TaskQuery(type="pub"))
        assert claimed_pub is not None
        assert await occurrence_stands_for(store, published_series, stale_published) == t11

        # Timetable changed in between: answer follows the definition given,
        # and falls back to the occurrence's own time when none is later.
        half_hourly = fire_once.model_copy(
            update={"recurrence": TaskRecurrence(every_seconds=1800, start_at=t09)}
        )
        assert await occurrence_stands_for(store, half_hourly, claimed_fire) == _utc(
            2026, 1, 2, 11, 0
        )
        ten_minute = fire_once.model_copy(
            update={"recurrence": TaskRecurrence(every_seconds=600, start_at=t09)}
        )
        assert await occurrence_stands_for(store, ten_minute, claimed_fire) == t11_20
        later_start = fire_once.model_copy(
            update={"recurrence": TaskRecurrence(every_seconds=3600, start_at=_utc(2026, 1, 3, 9))}
        )
        assert await occurrence_stands_for(store, later_start, claimed_fire) == t09

        # Retry whose first attempt is missing from the store raises ValueError.
        missing_first = claimed_fire.model_copy(update={"id": "retry-orphan", "schedule": None})
        await store.complete_task(
            claimed_fire.id, {}, worker_id="w", claim_generation=claimed_fire.claim_generation
        )
        await store.delete_task(claimed_fire.id)
        with pytest.raises(ValueError, match="admitted"):
            await occurrence_stands_for(store, fire_once, missing_first)

        # Numbered occurrence after withdrawal (<id>-2) with retry finds its first attempt.
        clock.value = t08_30
        numbered = TaskSeries(
            series_id="s-num",
            recurrence=TaskRecurrence(every_seconds=3600, start_at=t09),
            task=TaskCreate(type="num"),
            misfire_policy=TaskMisfirePolicy.FIRE_ONCE,
            retry_policy=TaskRetryPolicy(max_attempts=2, initial_backoff_seconds=0.0),
        )
        await store.save_task_series(numbered)
        # Requeue with a changed input withdraws the first 09:00 task and queues 09:00-2.
        updated = numbered.model_copy(update={"task": TaskCreate(type="num", input={"v": 2})})
        saved_num = await store.save_task_series(updated, requeue=True)
        assert saved_num.next_task_id == f"{occurrence_task_id('s-num', t09)}-2"
        clock.value = t11_20
        first_num = await store.claim_task("w", TaskQuery(type="num"))
        assert first_num is not None and first_num.id == saved_num.next_task_id
        assert await occurrence_stands_for(store, updated, first_num) == t11
        app = CayuApp(task_store=store, enable_logging=False)
        try:
            retry_num = first_num.model_copy(update={"id": "s-num-attempt-2", "schedule": None})
            assert await occurrence_stands_for(store, updated, retry_num) == t11
        finally:
            await app.aclose()

    asyncio.run(scenario())
