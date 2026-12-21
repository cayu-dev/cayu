"""A series' timetable changing while one of its occurrences runs."""

from __future__ import annotations

import asyncio
from datetime import datetime

import pytest
from tests.core.test_task_series_reconcile import (
    KIND,
    _at,
    _Clock,
    _daily,
    _finish,
    _pending,
    _run,
    _tasks,
    open_store,
)

from cayu.applications import CayuApp
from cayu.tasks import (
    TaskSeries,
    occurrence_task_id,
    publish_next_occurrence,
    reconcile_task_series,
    series_task_handler,
)
from cayu.tasks._series_store import WITHDRAWN_CODE
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import Task, TaskStatus
from cayu.tasks.store import TaskStore

__all__ = ["open_store"]

OLD = occurrence_task_id("s", _at(9, day=1))  # the next 09:00 after the run at 09:00


async def _stored(store: TaskStore, task: Task) -> TaskSeries | None:
    state = await store.load_task_series("s")
    return None if state is None or state.paused else state.series


async def _claim(store: TaskStore, clock: _Clock, at) -> Task:
    clock.now = at
    claimed = await store.claim_task("worker", TaskQuery(type=KIND))
    assert claimed is not None
    return claimed


async def _withdrawn(store: TaskStore, task_id: str) -> bool:
    task = await store.load_task(task_id)
    assert task is not None
    return (
        task.status is TaskStatus.CANCELLED
        and task.error is not None
        and task.error["code"] == WITHDRAWN_CODE
    )


async def _change(store: TaskStore, how: str, hour: int, **fields) -> None:
    if how == "save":
        await store.save_task_series(_daily("s", hour, **fields), requeue=True)
    else:
        await reconcile_task_series(store, [_daily("s", hour, **fields)], prefix="s")


def _cron(cron: str) -> TaskSeries:
    series = _daily("s", 9)
    return series.model_copy(
        update={"recurrence": series.recurrence.model_copy(update={"cron": cron})}
    )


def _app(store: TaskStore) -> CayuApp:
    return CayuApp(task_store=store, enable_logging=False)


# --- A series the task store keeps, read through series_for ----------------------------


@pytest.mark.parametrize("how", ["save", "reconcile"])
@pytest.mark.parametrize(("hour", "following"), [(15, _at(15)), (8, _at(8, day=1))])
def test_a_change_during_a_run_leaves_nothing_at_the_old_time(
    open_store, how: str, hour: int, following
) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        await store.save_task_series(_daily("s", 9))
        seen: list[str] = []

        async def handler(_app: CayuApp, task: Task, _worker: str) -> None:
            seen.extend(await _pending(store))
            clock.now = _at(9.01)
            await _change(store, how, hour)
            await _finish(store, task)

        running = await _claim(store, clock, _at(9))
        wrapped = series_task_handler(store, handler, series_for=lambda task: _stored(store, task))
        await wrapped(_app(store), running, "worker")
        # The store keeps the series, so the run published nothing ahead; its end queued the
        # new timetable's first occurrence after it.
        assert seen == []
        assert await store.load_task(OLD) is None
        state = await store.load_task_series("s")
        assert state is not None
        assert state.next_task_id == occurrence_task_id("s", following)
        assert await _pending(store) == [state.next_task_id]

    _run(open_store, scenario)


def test_a_changed_task_during_a_run_queues_the_next_with_the_new_task(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        await store.save_task_series(_daily("s", 9))

        async def handler(_app: CayuApp, task: Task, _worker: str) -> None:
            clock.now = _at(9.01)
            await store.save_task_series(_daily("s", 9, title="New"), requeue=True)
            await _finish(store, task)

        running = await _claim(store, clock, _at(9))
        wrapped = series_task_handler(store, handler, series_for=lambda task: _stored(store, task))
        await wrapped(_app(store), running, "worker")
        assert await _pending(store) == [OLD]
        assert (await _tasks(store))[OLD].title == "New"

    _run(open_store, scenario)


def test_a_change_after_the_run_moves_the_queued_occurrence(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        await store.save_task_series(_daily("s", 9))

        async def handler(_app: CayuApp, task: Task, _worker: str) -> None:
            await _finish(store, task)

        running = await _claim(store, clock, _at(9))
        wrapped = series_task_handler(store, handler, series_for=lambda task: _stored(store, task))
        await wrapped(_app(store), running, "worker")
        assert (await store.load_task_series("s")).next_task_id == OLD  # type: ignore[union-attr]
        clock.now = _at(10)
        await store.save_task_series(_daily("s", 15), requeue=True)
        assert await _withdrawn(store, OLD)
        assert await _pending(store) == [occurrence_task_id("s", _at(15))]

    _run(open_store, scenario)


def test_a_time_already_due_when_the_change_came_still_runs(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        await store.save_task_series(_daily("s", 9))
        ran: list[str] = []

        async def handler(_app: CayuApp, task: Task, _worker: str) -> None:
            ran.append(task.id)
            await _finish(store, task)

        wrapped = series_task_handler(store, handler, series_for=lambda task: _stored(store, task))
        await wrapped(_app(store), await _claim(store, clock, _at(9)), "worker")
        # The next 09:00 is due, not yet claimed, when the time moves to 08:00.
        clock.now = _at(9.005, day=1)
        await store.save_task_series(_daily("s", 8), requeue=True)
        due = await _claim(store, clock, _at(9.01, day=1))
        assert due.id == OLD
        await wrapped(_app(store), due, "worker")
        assert ran == [occurrence_task_id("s", _at(9)), OLD]
        # Then the series follows the new time.
        assert await _pending(store) == [occurrence_task_id("s", _at(8, day=2))]

    _run(open_store, scenario)


def test_a_change_while_the_runs_worker_is_lost_follows_the_new_timetable(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        await store.save_task_series(_daily("s", 9))
        running = await _claim(store, clock, _at(9))
        clock.now = _at(9.01)
        await store.save_task_series(_daily("s", 15), requeue=True)
        assert await _pending(store) == []
        await store.release_task(running.id, "worker", claim_generation=running.claim_generation)

        async def handler(_app: CayuApp, task: Task, _worker: str) -> None:
            await _finish(store, task)

        again = await _claim(store, clock, _at(9.01))
        assert again.id == running.id
        wrapped = series_task_handler(store, handler, series_for=lambda task: _stored(store, task))
        await wrapped(_app(store), again, "worker")
        assert await _pending(store) == [occurrence_task_id("s", _at(15))]

    _run(open_store, scenario)


def test_two_processes_changing_it_during_a_run_leave_one_occurrence(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        peer = open_store()
        try:
            await store.save_task_series(_daily("s", 9))
            running = await _claim(store, clock, _at(9))
            clock.now = _at(9.01)
            await asyncio.gather(
                store.save_task_series(_daily("s", 15), requeue=True),
                peer.save_task_series(_daily("s", 8), requeue=True),
            )
            await _finish(store, running)
            state = await store.load_task_series("s")
            assert state is not None
            assert await _pending(store) == [state.next_task_id]
            expected = _at(15) if state.series.recurrence.cron == "0 15 * * *" else _at(8, day=1)
            assert state.next_task_id == occurrence_task_id("s", expected)
        finally:
            if peer is not store and hasattr(peer, "close"):
                await peer.close()

    _run(open_store, scenario)


# --- A series the application keeps, read through series_for ---------------------------


class _Kept:
    """The application's own record of the series."""

    def __init__(self, series: TaskSeries | None) -> None:
        self.series = series

    def __call__(self, _task: Task) -> TaskSeries | None:
        return self.series


async def _start_kept(store: TaskStore, clock: _Clock, kept: _Kept) -> Task:
    assert kept.series is not None
    clock.now = _at(8)
    await publish_next_occurrence(store, kept.series, now=_at(8))
    return await _claim(store, clock, _at(9))


@pytest.mark.parametrize(
    ("change", "left"),
    [
        # The old slot removed: the old one goes and the new one's next is published.
        (lambda: _daily("s", 15), [occurrence_task_id("s", _at(15))]),
        # An earlier slot added: the old one stays, since the new timetable runs it too,
        # and the new one's first time is published before it.
        (lambda: _cron("0 9,15 * * *"), sorted([occurrence_task_id("s", _at(15)), OLD])),
        # The same time with another task: kept; the new task applies from the next one.
        (lambda: _daily("s", 9, title="New"), [OLD]),
        # Paused: kept, and completes as paused when it comes.
        (lambda: None, [OLD]),
    ],
)
def test_a_change_the_application_makes_during_a_run_is_followed_when_it_ends(
    open_store, change, left
) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        kept = _Kept(_daily("s", 9))
        running = await _start_kept(store, clock, kept)

        async def handler(_app: CayuApp, task: Task, _worker: str) -> None:
            assert await _pending(store) == [OLD]
            kept.series = change()
            await _finish(store, task)

        await series_task_handler(store, handler, series_for=kept)(_app(store), running, "w")
        assert await _pending(store) == left
        old = await store.load_task(OLD)
        assert old is not None
        assert (old.status is TaskStatus.CANCELLED) is (OLD not in left)

    _run(open_store, scenario)


def test_an_earlier_slot_added_during_a_run_keeps_the_later_one_running(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        kept = _Kept(_daily("s", 9))
        running = await _start_kept(store, clock, kept)
        ran: list[str] = []

        async def handler(_app: CayuApp, task: Task, _worker: str) -> None:
            ran.append(task.id)
            if task.id == running.id:
                kept.series = _cron("0 9,15 * * *")
            await _finish(store, task)

        wrapped = series_task_handler(store, handler, series_for=kept)
        await wrapped(_app(store), running, "w")
        await wrapped(_app(store), await _claim(store, clock, _at(15)), "w")
        # The 15:00 run publishes onward and finds tomorrow's 09:00 already queued.
        assert await _pending(store) == [OLD]
        await wrapped(_app(store), await _claim(store, clock, _at(9, day=1)), "w")
        assert ran == [running.id, occurrence_task_id("s", _at(15)), OLD]
        assert await _pending(store) == [occurrence_task_id("s", _at(15, day=1))]

    _run(open_store, scenario)


def test_a_failed_run_follows_the_change_too(open_store) -> None:
    async def scenario(store: TaskStore, clock: _Clock) -> None:
        kept = _Kept(_daily("s", 9))
        running = await _start_kept(store, clock, kept)

        async def handler(_app: CayuApp, _task: Task, _worker: str) -> None:
            kept.series = _daily("s", 15)
            raise RuntimeError("the run failed")

        with pytest.raises(RuntimeError, match="the run failed"):
            await series_task_handler(store, handler, series_for=kept)(_app(store), running, "w")
        assert await _pending(store) == [occurrence_task_id("s", _at(15))]

    _run(open_store, scenario)


def test_one_already_due_when_the_run_ends_still_runs(
    open_store, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cayu.tasks.series as series_module

    async def scenario(store: TaskStore, clock: _Clock) -> None:
        class _Now(datetime):
            @classmethod
            def now(cls, tz=None):  # type: ignore[override]
                return clock.now

        # The wrapper reads the current time to tell whether an occurrence is due.
        monkeypatch.setattr(series_module, "datetime", _Now)
        kept = _Kept(_daily("s", 9))
        running = await _start_kept(store, clock, kept)

        async def handler(_app: CayuApp, _task: Task, _worker: str) -> None:
            kept.series = _daily("s", 15)
            # A run that lasts past the next occurrence's time.
            clock.now = _at(9.01, day=1)

        await series_task_handler(store, handler, series_for=kept)(_app(store), running, "w")
        old = await store.load_task(OLD)
        assert old is not None and old.status is TaskStatus.PENDING

    _run(open_store, scenario)
