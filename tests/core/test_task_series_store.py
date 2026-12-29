"""Task series kept by the task store: each ended occurrence queues the next in its transaction."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from cayu.applications import CayuApp
from cayu.storage.migrations import SchemaMode
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    TaskCreate,
    TaskRecurrence,
    TaskSeries,
    TaskSeriesState,
    occurrence_task_id,
    series_task_handler,
)
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import Task, TaskRetryPolicy, TaskStatus
from cayu.tasks.retry import TaskRetryAttemptDisposition, TaskRetryAttemptReport
from cayu.tasks.scheduling import TaskScheduleCancelRequest
from cayu.tasks.series import SERIES_PAUSED_CODE, SERIES_SKIPPED_CODE
from cayu.tasks.store import TaskStore
from cayu.tasks.worker import run_task_worker

BACKENDS = ["memory", "sqlite", "postgres"]


def _store(backend: str, tmp_path: Path, request: pytest.FixtureRequest) -> TaskStore:
    if backend == "memory":
        return InMemoryTaskStore()
    if backend == "sqlite":
        return SQLiteTaskStore(tmp_path / "tasks.db")
    from cayu.storage import PostgresTaskStore

    dsn = request.getfixturevalue("postgres_dsn")
    return PostgresTaskStore(dsn, schema_mode=SchemaMode.MIGRATE)


async def _close(store: TaskStore) -> None:
    close = getattr(store, "close", None)
    if close is not None:
        await close()


def _series(series_id: str, start: datetime, **fields) -> TaskSeries:
    return TaskSeries(
        series_id=series_id,
        recurrence=TaskRecurrence(every_seconds=3600, start_at=start),
        task=TaskCreate(type=f"digest-{series_id}", labels={"owner": "1"}),
        **fields,
    )


async def _finish(store: TaskStore, task_type: str, *, fail: bool = False) -> Task:
    claimed = await store.claim_task("worker", TaskQuery(type=task_type))
    assert claimed is not None
    if fail:
        return await store.fail_task(
            claimed.id,
            {"message": "failed"},
            worker_id="worker",
            claim_generation=claimed.claim_generation,
        )
    return await store.complete_task(
        claimed.id, {"ok": True}, worker_id="worker", claim_generation=claimed.claim_generation
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_each_ended_occurrence_queues_the_next_until_paused_or_deleted(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    async def scenario() -> None:
        store = _store(backend, tmp_path, request)
        start = datetime.now(UTC).replace(microsecond=0) - timedelta(seconds=5)
        series = _series("s1", start)
        kind = "digest-s1"
        assert await store.load_task_series("s1") is None

        saved = await store.save_task_series(series)
        first_id = occurrence_task_id("s1", start)
        assert (saved.revision, saved.paused, saved.next_task_id) == (1, False, first_id)
        assert await store.load_task_series("s1") == saved
        # Saving again keeps the occurrence already queued.
        again = await store.save_task_series(series)
        assert again.revision == 2 and again.next_task_id == first_id

        done = await _finish(store, kind)
        assert done.id == first_id
        second_id = occurrence_task_id("s1", start + timedelta(hours=1))
        state = await store.load_task_series("s1")
        assert state is not None and state.next_task_id == second_id
        queued = await store.load_task(second_id)
        assert queued is not None and queued.status is TaskStatus.PENDING
        assert queued.available_at == start + timedelta(hours=1)
        assert queued.invocation.access_labels == {"owner": "1"}

        # A paused series queues nothing more; resuming queues the next after now.
        paused = await store.set_task_series_paused("s1", True)
        assert paused.paused and paused.next_task_id == second_id
        resumed = await store.set_task_series_paused("s1", False)
        assert not resumed.paused and resumed.next_task_id == second_id
        with pytest.raises(KeyError):
            await store.set_task_series_paused("missing", True)

        assert await store.delete_task_series("s1") is True
        assert await store.delete_task_series("s1") is False
        assert await store.load_task_series("s1") is None
        assert len(await store.list_tasks(TaskQuery(type=kind))) == 2
        await _close(store)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
def test_failure_queues_the_next_and_pause_stops_it(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    async def scenario() -> None:
        store = _store(backend, tmp_path, request)
        start = datetime.now(UTC).replace(microsecond=0) - timedelta(seconds=5)
        await store.save_task_series(_series("s2", start))
        await _finish(store, "digest-s2", fail=True)
        state = await store.load_task_series("s2")
        assert state is not None
        assert state.next_task_id == occurrence_task_id("s2", start + timedelta(hours=1))

        # Paused: ending the queued occurrence (here cancelled) queues nothing.
        await store.set_task_series_paused("s2", True)
        queued = await store.load_task(state.next_task_id)
        assert queued is not None and queued.schedule is not None
        await store.cancel_scheduled_task(
            TaskScheduleCancelRequest(
                task_id=queued.id, operation_id="pause", expected_revision=queued.schedule.revision
            )
        )
        paused = await store.load_task_series("s2")
        assert paused is not None and paused.next_task_id == state.next_task_id

        # Resuming steps over the cancelled future occurrence.
        resumed = await store.set_task_series_paused("s2", False)
        assert resumed.next_task_id == occurrence_task_id("s2", start + timedelta(hours=2))
        tasks = await store.list_tasks(TaskQuery(type="digest-s2"))
        assert sorted(task.status.value for task in tasks) == ["cancelled", "failed", "pending"]
        await _close(store)

    asyncio.run(scenario())


def test_an_older_occurrence_ending_late_does_not_fork_the_series() -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        start = datetime.now(UTC).replace(microsecond=0) - timedelta(seconds=5)
        # An occurrence queued by hand for an earlier time, before the series was stored.
        earlier = (start - timedelta(hours=1)).isoformat()
        await store.create_task(
            TaskCreate(
                task_id="by-hand",
                type="stale",
                metadata={"cayu_series": {"series_id": "s3", "occurrence_at": earlier}},
            )
        )
        saved = await store.save_task_series(_series("s3", start))
        await _finish(store, "stale")
        after = await store.load_task_series("s3")
        assert after is not None and after.next_task_id == saved.next_task_id
        assert len(await store.list_tasks(TaskQuery(type="digest-s3"))) == 1

    asyncio.run(scenario())


def test_the_wrapper_reads_the_stored_series() -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        app = CayuApp(task_store=store, enable_logging=False)
        start = datetime.now(UTC).replace(microsecond=0) - timedelta(seconds=5)
        await store.save_task_series(_series("s4", start))
        ran: list[str] = []

        async def handler(_app: CayuApp, task: Task, worker_id: str) -> None:
            ran.append(task.id)
            await store.complete_task(
                task.id, {}, worker_id=worker_id, claim_generation=task.claim_generation
            )

        wrapped = series_task_handler(store, handler)
        await store.set_task_series_paused("s4", True)
        claimed = await store.claim_task("worker", TaskQuery(type="digest-s4"))
        assert claimed is not None
        await wrapped(app, claimed, "worker")
        assert ran == []
        done = await store.load_task(claimed.id)
        assert done is not None and done.status is TaskStatus.CANCELLED
        assert done.result is None
        assert done.error is not None and done.error["code"] == SERIES_PAUSED_CODE
        # Paused, so the store queued nothing after it.
        assert len(await store.list_tasks(TaskQuery(type="digest-s4"))) == 1
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
def test_saving_again_steps_over_an_occurrence_that_already_ended(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    async def scenario() -> None:
        store = _store(backend, tmp_path, request)
        start = datetime.now(UTC).replace(microsecond=0) - timedelta(seconds=5)
        series = _series("s5", start, misfire_policy="fire_once", misfire_grace_seconds=86_400)
        await store.save_task_series(series)
        # Deleted while its occurrence ran: that occurrence ends without a successor.
        assert await store.delete_task_series("s5") is True
        await _finish(store, "digest-s5")
        assert len(await store.list_tasks(TaskQuery(type="digest-s5"))) == 1
        # Stored again, the series steps over the ended occurrence instead of adopting it.
        saved = await store.save_task_series(series)
        assert saved.next_task_id == occurrence_task_id("s5", start + timedelta(hours=1))
        queued = await store.load_task(saved.next_task_id)
        assert queued is not None and queued.status is TaskStatus.PENDING
        await _close(store)

    asyncio.run(scenario())


def test_a_template_an_occurrence_could_not_use_is_refused() -> None:
    try:
        TaskCreate(
            task_id="probe",
            type="probe",
            available_at=datetime.now(UTC),
            schedule_policy={},
            restartable=True,
        )
    except ValueError:
        restartable_schedules = False
    else:
        restartable_schedules = True
    if restartable_schedules:
        pytest.skip("This build accepts restartable scheduled tasks.")
    with pytest.raises(ValueError, match="Restartable"):
        TaskSeries(
            series_id="s6",
            recurrence=TaskRecurrence(every_seconds=3600, start_at=datetime.now(UTC)),
            task=TaskCreate(type="digest", restartable=True),
        )


def test_occurrences_the_series_jumped_over_are_recorded() -> None:
    async def scenario() -> None:
        start = datetime.now(UTC).replace(microsecond=0) - timedelta(seconds=5)
        clock = {"now": start + timedelta(seconds=5)}
        store = InMemoryTaskStore(clock=lambda: clock["now"], ownership_clock=lambda: clock["now"])
        saved = await store.save_task_series(_series("s5", start))
        assert (saved.missed_occurrences, saved.last_missed_at) == (0, None)

        # The first occurrence ends five hours late: the four hourly occurrences
        # due meanwhile, and the one due now, were never queued.
        clock["now"] = start + timedelta(hours=5, minutes=30)
        await _finish(store, "digest-s5")
        state = await store.load_task_series("s5")
        assert state is not None
        assert state.missed_occurrences == 5
        assert state.last_missed_at == start + timedelta(hours=5)
        assert state.next_task_id == occurrence_task_id("s5", start + timedelta(hours=6))
        queued = await store.load_task(state.next_task_id)
        assert queued is not None
        assert queued.metadata["cayu_series"]["missed"] == {
            "count": 5,
            "first_at": (start + timedelta(hours=1)).isoformat(),
            "last_at": (start + timedelta(hours=5)).isoformat(),
        }

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_failed_occurrence_is_retried_and_the_series_goes_on(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    async def scenario() -> None:
        store = _store(backend, tmp_path, request)
        app = CayuApp(task_store=store, enable_logging=False)
        start = datetime.now(UTC).replace(microsecond=0) - timedelta(seconds=5)
        retry = TaskRetryPolicy(max_attempts=2, initial_backoff_seconds=0.0)
        await store.save_task_series(_series("s6", start, retry_policy=retry))

        async def handler(_app: CayuApp, task: Task, _worker_id: str) -> TaskRetryAttemptReport:
            assert task.retry_series is not None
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

        ran = await run_task_worker(
            app,
            store,
            series_task_handler(store, handler),
            worker_id="worker",
            max_tasks=2,
            reclaim=False,
            recover_interrupted_handoffs=False,
        )
        assert ran == 2
        tasks = await store.list_tasks(TaskQuery(type="digest-s6"))
        assert sorted(task.status.value for task in tasks) == ["completed", "failed", "pending"]
        state = await store.load_task_series("s6")
        assert state is not None
        assert state.next_task_id == occurrence_task_id("s6", start + timedelta(hours=1))
        await app.aclose()
        await _close(store)

    asyncio.run(scenario())


def test_occurrences_due_while_paused_are_not_missed() -> None:
    async def scenario() -> None:
        start = datetime.now(UTC).replace(microsecond=0) - timedelta(seconds=5)
        clock = {"now": start + timedelta(seconds=5)}
        store = InMemoryTaskStore(clock=lambda: clock["now"], ownership_clock=lambda: clock["now"])
        await store.save_task_series(_series("s7", start))
        await _finish(store, "digest-s7")
        # Paused before the next occurrence was due and resumed hours later: the
        # occurrence queued before the pause is still queued.
        clock["now"] = start + timedelta(minutes=30)
        await store.set_task_series_paused("s7", True)
        clock["now"] = start + timedelta(hours=5, minutes=30)
        resumed = await store.set_task_series_paused("s7", False)
        assert resumed.next_task_id == occurrence_task_id("s7", start + timedelta(hours=1))
        assert resumed.resumed_at == clock["now"]

        await _finish(store, "digest-s7")
        state = await store.load_task_series("s7")
        assert state is not None and state.next_task_id is not None
        assert (state.missed_occurrences, state.last_missed_at, state.resumed_at) == (0, None, None)
        queued = await store.load_task(state.next_task_id)
        assert queued is not None and "missed" not in queued.metadata["cayu_series"]

    asyncio.run(scenario())


def test_a_series_without_retries_or_misses_keeps_its_stored_shape() -> None:
    import json

    start = datetime(2026, 1, 1, tzinfo=UTC)
    state = TaskSeriesState(series=_series("s8", start), revision=1, updated_at=start)
    stored = json.loads(state.model_dump_json())
    assert set(stored) == {"series", "paused", "revision", "next_task_id", "updated_at"}
    assert "retry_policy" not in stored["series"]
    assert TaskSeriesState.model_validate_json(state.model_dump_json()) == state


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_catch_up_run_stands_for_everything_missed(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """An outage costs one late run, not one for the queued occurrence and one more."""

    async def scenario() -> None:
        # Postgres compares due times with its own clock, so the outage ends now.
        start = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=5, minutes=30)
        clock = {"now": start}
        store = _store(backend, tmp_path, request)
        if backend == "postgres":

            async def database_now(_cur: object) -> datetime:
                return clock["now"]

            store._database_now = database_now  # type: ignore[attr-defined]
        else:
            store._clock = store._ownership_clock = lambda: clock["now"]  # type: ignore[attr-defined]

        def at(hours: float) -> datetime:
            return start + timedelta(hours=hours)

        await store.save_task_series(_series("s9", start, misfire_policy="fire_once"))
        assert (await _finish(store, "digest-s9")).id == occurrence_task_id("s9", start)

        # Nothing runs from here until half past five.
        clock["now"] = at(5.5)
        assert (await _finish(store, "digest-s9")).id == occurrence_task_id("s9", at(1))
        assert await store.claim_task("worker", TaskQuery(type="digest-s9")) is None
        state = await store.load_task_series("s9")
        assert state is not None and state.next_task_id == occurrence_task_id("s9", at(6))
        assert (state.missed_occurrences, state.last_missed_at) == (4, at(5))
        queued = await store.load_task(occurrence_task_id("s9", at(6)))
        assert queued is not None and queued.metadata["cayu_series"]["missed"] == {
            "count": 4,
            "first_at": at(2).isoformat(),
            "last_at": at(5).isoformat(),
        }

        if backend == "postgres":
            await _close(store)
            return

        # What comes due while a run goes on isn't covered by it: the latest runs after it.
        clock["now"] = at(6)
        running = await store.claim_task(
            "worker", TaskQuery(type="digest-s9"), lease_seconds=86_400
        )
        assert running is not None
        clock["now"] = at(8.5)
        await store.complete_task(
            running.id, {}, worker_id="worker", claim_generation=running.claim_generation
        )
        state = await store.load_task_series("s9")
        assert state is not None and state.next_task_id == occurrence_task_id("s9", at(8))
        assert (state.missed_occurrences, state.last_missed_at) == (5, at(7))
        await _close(store)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("with_retry", [False, True], ids=["ordinary", "retry"])
def test_skipped_and_paused_occurrences_cancel_through_the_worker(
    backend: str, with_retry: bool, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    async def scenario() -> None:
        store = _store(backend, tmp_path, request)
        app = CayuApp(task_store=store, enable_logging=False)
        retry = TaskRetryPolicy(max_attempts=2, initial_backoff_seconds=0.0) if with_retry else None
        ran: list[str] = []

        async def handler(
            _app: CayuApp, task: Task, worker_id: str
        ) -> TaskRetryAttemptReport | None:
            ran.append(task.id)
            if task.retry_series is not None:
                return TaskRetryAttemptReport(
                    idempotency_key=f"done:{task.id}",
                    disposition=TaskRetryAttemptDisposition.SUCCEEDED,
                    result={"ok": True},
                )
            await store.complete_task(
                task.id, {"ok": True}, worker_id=worker_id, claim_generation=task.claim_generation
            )
            return None

        # 1. Late occurrence of a SKIP series: saved on time, picked up 2.5 hours late.
        late_start = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=2, minutes=30)
        skip_id = f"skip-{'r' if with_retry else 'o'}"
        skip_series = _series(skip_id, late_start, retry_policy=retry)
        if backend == "postgres":
            orig_db_now = store._database_now  # type: ignore[attr-defined]

            async def frozen_db_now(_cur: object) -> datetime:
                return late_start

            store._database_now = frozen_db_now  # type: ignore[attr-defined]
            try:
                await store.save_task_series(skip_series)
            finally:
                store._database_now = orig_db_now  # type: ignore[attr-defined]
        else:
            orig_clock = store._clock  # type: ignore[attr-defined]
            orig_owner_clock = store._ownership_clock  # type: ignore[attr-defined]
            store._clock = store._ownership_clock = lambda: late_start  # type: ignore[attr-defined]
            try:
                await store.save_task_series(skip_series)
            finally:
                store._clock = orig_clock  # type: ignore[attr-defined]
                store._ownership_clock = orig_owner_clock  # type: ignore[attr-defined]

        skip_type = f"digest-{skip_id}"
        count = await run_task_worker(
            app,
            store,
            series_task_handler(store, handler),
            worker_id="worker",
            query=TaskQuery(type=skip_type),
            max_tasks=1,
            reclaim=False,
            recover_interrupted_handoffs=False,
        )
        assert count == 1 and ran == []
        skipped = await store.load_task(occurrence_task_id(skip_id, late_start))
        assert skipped is not None
        assert skipped.status is TaskStatus.CANCELLED
        assert skipped.result is None
        assert skipped.error is not None and skipped.error["code"] == SERIES_SKIPPED_CODE
        assert (
            await store.latest_tasks(TaskQuery(type=skip_type, status=TaskStatus.COMPLETED)) == []
        )
        assert (
            await store.latest_task(TaskQuery(type=skip_type, status=TaskStatus.COMPLETED)) is None
        )
        skip_state = await store.load_task_series(skip_id)
        assert skip_state is not None
        assert skip_state.next_task_id == occurrence_task_id(
            skip_id, late_start + timedelta(hours=3)
        )
        next_skip = await store.load_task(skip_state.next_task_id)
        assert next_skip is not None and next_skip.status is TaskStatus.PENDING

        # 2. Occurrence of a paused series: cancelled without running, resumes cleanly.
        pause_start = datetime.now(UTC).replace(microsecond=0) - timedelta(seconds=5)
        pause_id = f"pause-{'r' if with_retry else 'o'}"
        pause_type = f"digest-{pause_id}"
        await store.save_task_series(_series(pause_id, pause_start, retry_policy=retry))
        await store.set_task_series_paused(pause_id, True)
        count = await run_task_worker(
            app,
            store,
            series_task_handler(store, handler),
            worker_id="worker",
            query=TaskQuery(type=pause_type),
            max_tasks=1,
            reclaim=False,
            recover_interrupted_handoffs=False,
        )
        assert count == 1 and ran == []
        paused_task = await store.load_task(occurrence_task_id(pause_id, pause_start))
        assert paused_task is not None
        assert paused_task.status is TaskStatus.CANCELLED
        assert paused_task.result is None
        assert paused_task.error is not None and paused_task.error["code"] == SERIES_PAUSED_CODE
        assert (
            await store.latest_tasks(TaskQuery(type=pause_type, status=TaskStatus.COMPLETED)) == []
        )
        assert (
            await store.latest_task(TaskQuery(type=pause_type, status=TaskStatus.COMPLETED)) is None
        )
        assert len(await store.list_tasks(TaskQuery(type=pause_type))) == 1

        resumed = await store.set_task_series_paused(pause_id, False)
        assert resumed.next_task_id == occurrence_task_id(
            pause_id, pause_start + timedelta(hours=1)
        )
        next_after_resume = await store.load_task(resumed.next_task_id)
        assert next_after_resume is not None and next_after_resume.status is TaskStatus.PENDING

        await app.aclose()
        await _close(store)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
def test_cancelled_task_preserves_started_at(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    async def scenario() -> None:
        store = _store(backend, tmp_path, request)
        app = CayuApp(task_store=store, enable_logging=False)

        # Cancelled before any claim: started_at stays None and completed_at is recorded.
        await store.create_task(TaskCreate(task_id="never-claimed", type="cancel-pending"))
        cancelled_pending = await store.cancel_task("never-claimed", {"code": "operator_stop"})
        assert cancelled_pending.status is TaskStatus.CANCELLED
        assert cancelled_pending.started_at is None
        assert cancelled_pending.completed_at is not None
        reloaded_pending = await store.load_task("never-claimed")
        assert reloaded_pending is not None
        assert reloaded_pending.started_at is None
        assert reloaded_pending.completed_at == cancelled_pending.completed_at

        # Cancelled retry-policy task before any claim also leaves started_at None.
        await store.create_task(
            TaskCreate(
                task_id="never-claimed-retry",
                type="cancel-pending-retry",
                retry_policy=TaskRetryPolicy(max_attempts=2, initial_backoff_seconds=0.0),
            )
        )
        cancelled_retry = await store.cancel_task("never-claimed-retry", {"code": "operator_stop"})
        assert cancelled_retry.status is TaskStatus.CANCELLED
        assert cancelled_retry.started_at is None
        assert cancelled_retry.completed_at is not None
        reloaded_retry = await store.load_task("never-claimed-retry")
        assert reloaded_retry is not None and reloaded_retry.started_at is None

        # Cancelled while running through a worker keeps its started_at.
        await store.create_task(TaskCreate(task_id="running-cancel", type="cancel-running"))
        observed_started: list[datetime] = []

        async def running_handler(_app: CayuApp, task: Task, _worker_id: str) -> None:
            live = await store.load_task(task.id)
            assert live is not None and live.started_at is not None
            observed_started.append(live.started_at)
            await store.cancel_task(task.id, {"code": "operator_stop"})

        ran = await run_task_worker(
            app,
            store,
            running_handler,
            worker_id="worker",
            query=TaskQuery(type="cancel-running"),
            max_tasks=1,
            reclaim=False,
            recover_interrupted_handoffs=False,
        )
        assert ran == 1 and len(observed_started) == 1
        cancelled_running = await store.load_task("running-cancel")
        assert cancelled_running is not None
        assert cancelled_running.status is TaskStatus.CANCELLED
        assert cancelled_running.started_at == observed_started[0]
        assert cancelled_running.completed_at is not None

        await app.aclose()
        await _close(store)

    asyncio.run(scenario())
