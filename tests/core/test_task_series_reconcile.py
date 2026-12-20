"""Keeping stored series in step with configuration, and moving the occurrence already queued."""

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
    reconcile_task_series,
    series_task_handler,
    task_occurrence,
)
from cayu.tasks._series_store import WITHDRAWN_CODE
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import Task, TaskRetryPolicy, TaskStatus
from cayu.tasks.retry import TaskRetryAttemptDisposition, TaskRetryAttemptReport
from cayu.tasks.scheduling import (
    TaskRescheduleRequest,
    TaskScheduleCancelRequest,
    TaskSchedulePolicy,
)
from cayu.tasks.store import TaskStore

BACKENDS = ["memory", "sqlite", "postgres"]
BASE = datetime(2030, 1, 7, tzinfo=UTC)  # A Monday; every test sets the clock itself.
KIND = "audit"


def _at(hour: float, *, day: int = 0) -> datetime:
    return BASE + timedelta(days=day, hours=hour)


class _Clock:
    def __init__(self) -> None:
        self.now = _at(8)

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture(params=BACKENDS)
def open_store(request: pytest.FixtureRequest, tmp_path: Path):
    """Open stores on one database, all reading one clock."""

    clock = _Clock()
    memory: list[InMemoryTaskStore] = []
    dsn = request.getfixturevalue("postgres_test_dsn") if request.param == "postgres" else ""

    def open_one() -> TaskStore:
        if request.param == "memory":
            if not memory:
                memory.append(InMemoryTaskStore(clock=clock, ownership_clock=clock))
            return memory[0]
        if request.param == "sqlite":
            return SQLiteTaskStore(tmp_path / "tasks.db", clock=clock, ownership_clock=clock)
        from cayu.storage import PostgresTaskStore

        store = PostgresTaskStore(dsn, schema_mode=SchemaMode.MIGRATE, clock=clock)

        async def database_now(_cur: object) -> datetime:
            return clock.now

        # Claims read the database's time even with an injected clock.
        store._database_now = database_now  # type: ignore[method-assign]
        return store

    open_one.clock = clock  # type: ignore[attr-defined]
    return open_one


def _run(open_store, scenario) -> None:
    async def main() -> None:
        store = open_store()
        try:
            await scenario(store, open_store.clock)
        finally:
            close = getattr(store, "close", None)
            if close is not None:
                await close()

    asyncio.run(main())


def _daily(series_id: str, hour: int, *, title: str | None = None, **fields) -> TaskSeries:
    return TaskSeries(
        series_id=series_id,
        recurrence=TaskRecurrence(cron=f"0 {hour} * * *", start_at=BASE - timedelta(days=30)),
        task=TaskCreate(type=KIND, title=title, input={"series": series_id}),
        **fields,
    )


async def _tasks(store: TaskStore) -> dict[str, Task]:
    return {task.id: task for task in await store.list_tasks(TaskQuery(type=KIND))}


async def _pending(store: TaskStore) -> list[str]:
    return sorted(
        task.id for task in (await _tasks(store)).values() if task.status is TaskStatus.PENDING
    )


async def _finish(store: TaskStore, task: Task) -> None:
    await store.complete_task(
        task.id, {}, worker_id="worker", claim_generation=task.claim_generation
    )


def test_a_changed_timetable_moves_the_queued_occurrence(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        first = await store.save_task_series(_daily("s", 17))
        assert first.next_task_id == occurrence_task_id("s", _at(17))
        # A plain save keeps it, as before.
        kept = await store.save_task_series(_daily("s", 12))
        assert kept.next_task_id == first.next_task_id

        moved = await store.save_task_series(_daily("s", 9), requeue=True)
        assert moved.next_task_id == occurrence_task_id("s", _at(9))
        assert moved == await store.load_task_series("s")
        tasks = await _tasks(store)
        old = tasks[occurrence_task_id("s", _at(17))]
        assert old.status is TaskStatus.CANCELLED
        assert old.error is not None and old.error["code"] == WITHDRAWN_CODE
        assert await _pending(store) == [moved.next_task_id]

        # The new one runs at its time and the series goes on from it.
        clock.now = _at(9)
        claimed = await store.claim_task("worker", TaskQuery(type=KIND))
        assert claimed is not None and claimed.id == moved.next_task_id
        await _finish(store, claimed)
        after = await store.load_task_series("s")
        assert after is not None
        assert after.next_task_id == occurrence_task_id("s", _at(9, day=1))
        assert after.missed_occurrences == 0

    _run(open_store, scenario)


def test_an_unchanged_series_writes_nothing(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        first = await store.save_task_series(_daily("s", 17), requeue=True)
        clock.now = _at(8.5)
        assert await store.save_task_series(_daily("s", 17), requeue=True) == first
        # The same timetable counted from another past start keeps the occurrence.
        later = _daily("s", 17).model_copy(
            update={"recurrence": TaskRecurrence(cron="0 17 * * *", start_at=_at(8))}
        )
        saved = await store.save_task_series(later, requeue=True)
        assert (saved.revision, saved.next_task_id) == (2, first.next_task_id)
        assert len(await _tasks(store)) == 1

        # So does an occurrence a person rescheduled.
        queued = await store.load_task(first.next_task_id or "")
        assert queued is not None and queued.schedule is not None
        await store.reschedule_task(
            TaskRescheduleRequest(
                task_id=queued.id,
                operation_id="later",
                expected_revision=queued.schedule.revision,
                available_at=_at(20),
                policy=TaskSchedulePolicy(),
            )
        )
        assert await store.save_task_series(later, requeue=True) == saved
        assert await _pending(store) == [queued.id]

        # Also once its own time has passed, however often the process restarts.
        clock.now = _at(18)
        assert await store.save_task_series(later, requeue=True) == saved
        restarted = later.model_copy(
            update={"recurrence": TaskRecurrence(cron="0 17 * * *", start_at=_at(18))}
        )
        done = await reconcile_task_series(store, [restarted], prefix="s")
        assert done.series[0].next_task_id == queued.id
        assert await _pending(store) == [queued.id]
        # A changed task, or a timetable without its time, does replace it.
        moved = await store.save_task_series(_daily("s", 19), requeue=True)
        assert await _pending(store) == [moved.next_task_id] == [occurrence_task_id("s", _at(19))]

    _run(open_store, scenario)


def test_a_postponed_occurrence_yields_to_an_earlier_time(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        await store.save_task_series(_daily("s", 17))
        both = _daily("s", 17).model_copy(
            update={"recurrence": TaskRecurrence(cron="0 9,17 * * *", start_at=BASE)}
        )
        state = await store.save_task_series(both, requeue=True)
        assert await _pending(store) == [state.next_task_id] == [occurrence_task_id("s", _at(9))]

    _run(open_store, scenario)


@pytest.mark.parametrize("moment", ["queued", "postponed", "claimed"])
def test_a_start_still_ahead_holds_the_queued_occurrence_back(open_store, moment: str) -> None:
    """Same cron rule and task, with ``start_at`` moved to the day after tomorrow."""

    async def scenario(store: TaskStore, clock: _Clock) -> None:
        state = await store.save_task_series(_daily("s", 17))
        today = state.next_task_id or ""
        claimed = None
        if moment == "postponed":
            queued = await store.load_task(today)
            assert queued is not None and queued.schedule is not None
            await store.reschedule_task(
                TaskRescheduleRequest(
                    task_id=today,
                    operation_id="later",
                    expected_revision=queued.schedule.revision,
                    available_at=_at(20),
                    policy=TaskSchedulePolicy(),
                )
            )
            clock.now = _at(18)  # Past its own time, before the time it was moved to.
        elif moment == "claimed":
            clock.now = _at(17)
            claimed = await store.claim_task("worker", TaskQuery(type=KIND))
            assert claimed is not None and claimed.id == today
        held_back = _daily("s", 17).model_copy(
            update={"recurrence": TaskRecurrence(cron="0 17 * * *", start_at=_at(0, day=2))}
        )
        done = await reconcile_task_series(store, [held_back], prefix="s")
        first = occurrence_task_id("s", _at(17, day=2))
        if claimed is not None:
            # A started one finishes, and the series then waits for its new start.
            assert done.series[0].next_task_id == today
            await _finish(store, claimed)
        else:
            assert done.series[0].next_task_id == first
        assert await _pending(store) == [first]
        again = await reconcile_task_series(store, [held_back], prefix="s")
        assert again.series[0].next_task_id == first

    _run(open_store, scenario)


def test_a_postponed_occurrence_of_an_interval_series_is_kept(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        every_day = _daily("s", 17).model_copy(
            update={"recurrence": TaskRecurrence(every_seconds=86_400, start_at=_at(17, day=-3))}
        )
        state = await store.save_task_series(every_day)
        queued = await store.load_task(state.next_task_id or "")
        assert queued is not None and queued.schedule is not None
        await store.reschedule_task(
            TaskRescheduleRequest(
                task_id=queued.id,
                operation_id="later",
                expected_revision=queued.schedule.revision,
                available_at=_at(20),
                policy=TaskSchedulePolicy(),
            )
        )
        clock.now = _at(18)
        assert await store.save_task_series(every_day, requeue=True) == state
        assert await _pending(store) == [queued.id]

    _run(open_store, scenario)


def test_ids_stay_unique_when_a_time_is_queued_again(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        usual = occurrence_task_id("s", _at(17))
        await store.save_task_series(_daily("s", 17))
        # Same time with another template, away and back, then back once more.
        changed = await store.save_task_series(_daily("s", 17, title="New"), requeue=True)
        assert changed.next_task_id == f"{usual}-2"
        await store.save_task_series(_daily("s", 18), requeue=True)
        back = await store.save_task_series(_daily("s", 17), requeue=True)
        assert back.next_task_id == f"{usual}-3"
        queued = await store.load_task(f"{usual}-3")
        assert queued is not None and queued.title is None
        assert task_occurrence(queued) == ("s", _at(17))
        assert await store.save_task_series(_daily("s", 17), requeue=True) == back
        assert await _pending(store) == [f"{usual}-3"]

        # It ends like any other: its time is used up and the next day keeps the usual id.
        clock.now = _at(17)
        claimed = await store.claim_task("worker", TaskQuery(type=KIND))
        assert claimed is not None and claimed.id == f"{usual}-3"
        await _finish(store, claimed)
        state = await store.load_task_series("s")
        assert state is not None and state.next_task_id == occurrence_task_id("s", _at(17, day=1))

    _run(open_store, scenario)


def test_an_occurrence_a_person_cancelled_is_not_queued_again(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        state = await store.save_task_series(_daily("s", 17))
        queued = await store.load_task(state.next_task_id or "")
        assert queued is not None and queued.schedule is not None
        await store.cancel_scheduled_task(
            TaskScheduleCancelRequest(
                task_id=queued.id, operation_id="skip", expected_revision=queued.schedule.revision
            )
        )
        tomorrow = occurrence_task_id("s", _at(17, day=1))
        assert await _pending(store) == [tomorrow]
        # Unchanged, and then with a new template: today's stays cancelled.
        await store.save_task_series(_daily("s", 17), requeue=True)
        assert await _pending(store) == [tomorrow]
        changed = await store.save_task_series(_daily("s", 17, title="New"), requeue=True)
        assert changed.next_task_id == f"{tomorrow}-2"

    _run(open_store, scenario)


@pytest.mark.parametrize("moment", ["due", "claimed", "given back", "held"])
def test_a_started_due_or_held_occurrence_is_kept(open_store, moment: str) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        state = await store.save_task_series(_daily("s", 9))
        queued_id = state.next_task_id or ""
        claimed = None
        if moment == "held":
            await store.pause_task(queued_id, reason="wait")
        else:
            clock.now = _at(9)
        if moment in ("claimed", "given back"):
            claimed = await store.claim_task("worker", TaskQuery(type=KIND))
            assert claimed is not None and claimed.id == queued_id
        if moment == "given back":
            await store.release_task(queued_id, "worker", claim_generation=claimed.claim_generation)
        before = await store.load_task(queued_id)
        changed = await store.save_task_series(_daily("s", 15), requeue=True)
        assert (changed.revision, changed.next_task_id) == (2, queued_id)
        assert await store.load_task(queued_id) == before
        # Deleting with it withdrawn leaves it as well.
        if moment == "claimed":
            assert claimed is not None
            # When it ends, the series goes on with the new timetable.
            await _finish(store, claimed)
            after = await store.load_task_series("s")
            assert after is not None and after.next_task_id == occurrence_task_id("s", _at(15))
        else:
            assert await store.delete_task_series("s", withdraw_queued=True) is True
            assert await store.load_task(queued_id) == before

    _run(open_store, scenario)


def test_a_paused_series_stays_paused_and_resumes_on_the_new_timetable(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        await store.save_task_series(_daily("s", 17))
        await store.set_task_series_paused("s", True)
        done = await reconcile_task_series(store, [_daily("s", 12)], prefix="s")
        assert done.series[0].paused
        # The old occurrence is gone and nothing takes its place while it is paused.
        assert await _pending(store) == []
        again = await reconcile_task_series(store, [_daily("s", 12)], prefix="s")
        assert again == done
        resumed = await store.set_task_series_paused("s", False)
        assert resumed.next_task_id == occurrence_task_id("s", _at(12))
        assert await _pending(store) == [resumed.next_task_id]

    _run(open_store, scenario)


def test_reconcile_creates_changes_and_retires_under_its_prefix(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        other = await store.save_task_series(_daily("other", 10))
        done = await reconcile_task_series(
            store, [_daily("app.a", 9), _daily("app.b", 10)], prefix="app."
        )
        assert [state.series.series_id for state in done.series] == ["app.a", "app.b"]
        assert done.retired == ()
        done = await reconcile_task_series(
            store, [_daily("app.b", 11), _daily("app.c", 12)], prefix="app."
        )
        assert done.retired == ("app.a",)
        assert [state.series.series_id for state in await store.list_task_series()] == [
            "app.b",
            "app.c",
            "other",
        ]
        assert await store.load_task_series("other") == other
        assert await _pending(store) == [
            occurrence_task_id("app.b", _at(11)),
            occurrence_task_id("app.c", _at(12)),
            occurrence_task_id("other", _at(10)),
        ]
        # Turned on again the same day, the retired series keeps its next time.
        done = await reconcile_task_series(store, [_daily("app.a", 9)], prefix="app.")
        assert done.series[0].next_task_id == occurrence_task_id("app.a", _at(9)) + "-2"
        assert done.retired == ("app.b", "app.c")

    _run(open_store, scenario)


def test_a_series_deleted_by_hand_comes_back_with_its_new_definition(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        await reconcile_task_series(store, [_daily("s", 17)], prefix="s")
        # Deleted without its queued occurrence, as ``cayu task series delete`` does.
        assert await store.delete_task_series("s") is True
        done = await reconcile_task_series(store, [_daily("s", 17, title="New")], prefix="s")
        usual = occurrence_task_id("s", _at(17))
        assert done.series[0].next_task_id == f"{usual}-2"
        assert await _pending(store) == [f"{usual}-2"]

    _run(open_store, scenario)


def test_wanted_series_must_be_unique_and_under_the_prefix() -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        for wanted, prefix, message in (
            ([_daily("a", 9), _daily("a", 10)], "a", "one series_id"),
            ([_daily("b", 9)], "a", "prefix"),
            ([], " ", "prefix"),
        ):
            with pytest.raises(ValueError, match=message):
                await reconcile_task_series(store, wanted, prefix=prefix)
        assert await store.list_task_series() == []

    asyncio.run(scenario())


def test_processes_starting_at_once_settle_on_one_occurrence(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        await reconcile_task_series(store, [_daily("s.old", 9), _daily("s.a", 17)], prefix="s.")
        peers = [open_store() for _ in range(3)]
        wanted = [_daily("s.a", 12), _daily("s.b", 13)]
        try:
            results = await asyncio.gather(
                *(reconcile_task_series(peer, wanted, prefix="s.") for peer in peers)
            )
        finally:
            for peer in peers:
                if peer is not store and hasattr(peer, "close"):
                    await peer.close()
        assert all(result.series == results[0].series for result in results)
        assert sum(len(result.retired) for result in results) == 1
        assert await _pending(store) == [
            occurrence_task_id("s.a", _at(12)),
            occurrence_task_id("s.b", _at(13)),
        ]
        assert results[0].series[0].revision == 2

    _run(open_store, scenario)


def test_processes_with_different_configuration_leave_the_last_ones(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        peer = open_store()
        configurations = [[_daily("s.a", 12), _daily("s.c", 14)], [_daily("s.b", 13)]]
        try:
            for _ in range(5):
                await asyncio.gather(
                    reconcile_task_series(store, configurations[0], prefix="s."),
                    reconcile_task_series(peer, configurations[1], prefix="s."),
                )
                stored = [state.series for state in await store.list_task_series()]
                assert stored in configurations  # One of them whole, never a mix or nothing.
                states = await store.list_task_series()
                assert await _pending(store) == sorted(state.next_task_id for state in states)
        finally:
            if peer is not store and hasattr(peer, "close"):
                await peer.close()

    _run(open_store, scenario)


def test_requeueing_races_with_the_occurrence_ending(open_store) -> None:
    """However a worker's claim and end interleave with a change, one occurrence follows."""

    async def scenario(store: TaskStore, clock: _Clock) -> None:
        peer = open_store()
        try:
            for number in range(6):
                series_id = f"r{number}"
                clock.now = _at(8)
                await store.save_task_series(_daily(series_id, 9))
                clock.now = _at(9)
                claimed = await store.claim_task("worker", TaskQuery(type=KIND))
                assert claimed is not None
                await asyncio.gather(
                    _finish(store, claimed),
                    peer.save_task_series(_daily(series_id, 15), requeue=True),
                )
                state = await store.load_task_series(series_id)
                assert state is not None
                assert state.next_task_id == occurrence_task_id(series_id, _at(15))
                queued = [
                    task.id
                    for task in (await _tasks(store)).values()
                    if task.status is TaskStatus.PENDING and task.id.startswith(f"{series_id}@")
                ]
                assert queued == [state.next_task_id]
        finally:
            if peer is not store and hasattr(peer, "close"):
                await peer.close()

    _run(open_store, scenario)


def test_a_failure_while_replacing_changes_nothing(tmp_path: Path, monkeypatch) -> None:
    async def scenario() -> None:
        clock = _Clock()
        store = SQLiteTaskStore(tmp_path / "tasks.db", clock=clock, ownership_clock=clock)
        before = await store.save_task_series(_daily("s", 17))

        def lost(*_args, **_kwargs):
            raise RuntimeError("the process was lost")

        with monkeypatch.context() as patch:
            # After the new occurrence is queued and before the old one is cancelled.
            patch.setattr(store, "_cancel_scheduled_task_unlocked", lost)
            with pytest.raises(RuntimeError, match="lost"):
                await store.save_task_series(_daily("s", 9), requeue=True)
        assert await store.load_task_series("s") == before
        assert await _pending(store) == [before.next_task_id]
        moved = await store.save_task_series(_daily("s", 9), requeue=True)
        assert await _pending(store) == [moved.next_task_id]
        await store.close()

    asyncio.run(scenario())


def test_a_failure_while_reconciling_changes_no_series(open_store, monkeypatch) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        if isinstance(store, InMemoryTaskStore):
            return  # Its state goes with the process.
        await reconcile_task_series(store, [_daily("s.a", 12), _daily("s.b", 13)], prefix="s.")
        before = (await store.list_task_series(), await _tasks(store))
        name = (
            "_delete_task_series_unlocked"
            if isinstance(store, SQLiteTaskStore)
            else "_delete_task_series"
        )

        def lost(*_args, **_kwargs):
            raise RuntimeError("the process was lost")

        wanted = [_daily("s.a", 15), _daily("s.c", 16)]
        with monkeypatch.context() as patch:
            # After s.a moved and s.c was created, before s.b is retired.
            patch.setattr(store, name, lost)
            with pytest.raises(RuntimeError, match="lost"):
                await reconcile_task_series(store, wanted, prefix="s.")
        assert (await store.list_task_series(), await _tasks(store)) == before
        done = await reconcile_task_series(store, wanted, prefix="s.")
        assert done.retired == ("s.b",)
        assert await _pending(store) == [state.next_task_id for state in done.series]

    _run(open_store, scenario)


def test_a_replaced_occurrence_of_a_retried_series_is_withdrawn_and_retried(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        retry = TaskRetryPolicy(max_attempts=2, initial_backoff_seconds=0.0)
        usual = occurrence_task_id("s", _at(17))
        await store.save_task_series(_daily("s", 17, retry_policy=retry))
        state = await store.save_task_series(
            _daily("s", 17, title="New", retry_policy=retry), requeue=True
        )
        assert state.next_task_id == f"{usual}-2"
        old = await store.load_task(usual)
        assert old is not None and old.status is TaskStatus.CANCELLED
        assert old.error is not None and old.error["code"] == WITHDRAWN_CODE

        # A late retry finds when its own first attempt was admitted, not the withdrawn
        # task's, so the misfire rule doesn't skip it.
        app = CayuApp(task_store=store, enable_logging=False)
        ran: list[str] = []

        async def handler(_app: CayuApp, task: Task, _worker: str) -> TaskRetryAttemptReport:
            ran.append(task.id)
            return TaskRetryAttemptReport(
                idempotency_key=f"done:{task.id}",
                disposition=TaskRetryAttemptDisposition.SUCCEEDED,
                result={"ok": True},
            )

        clock.now = _at(17)
        first = await store.claim_task("worker", TaskQuery(type=KIND))
        assert first is not None and first.id == f"{usual}-2"
        retried = first.model_copy(update={"id": "retry-attempt"})
        clock.now = _at(18)
        report = await series_task_handler(store, handler)(app, retried, "worker")
        assert ran == ["retry-attempt"]
        assert isinstance(report, TaskRetryAttemptReport) and report.result == {"ok": True}

    _run(open_store, scenario)


def test_the_stored_shape_is_unchanged(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        await store.save_task_series(_daily("s", 17))
        state = await store.save_task_series(_daily("s", 9), requeue=True)
        assert set(state.model_dump(mode="json")) == {
            "series",
            "paused",
            "revision",
            "next_task_id",
            "updated_at",
        }
        assert TaskSeriesState.model_validate_json(state.model_dump_json()) == state
        queued = await store.load_task(state.next_task_id or "")
        assert queued is not None
        assert set(queued.metadata["cayu_series"]) == {"series_id", "occurrence_at"}

    _run(open_store, scenario)
