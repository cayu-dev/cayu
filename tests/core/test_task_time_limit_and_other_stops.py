"""A handler's time limit together with a cancel, a worker's shutdown or a lost lease."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest
from tests.core.test_no_model_call_after_task_cancellation import (
    CallingProvider,
    Job,
    Work,
    _agent,
)
from tests.core.test_task_deferral import _HANDLER_TIMEOUT, _hold_handler_clock, _wait_for_entry

from cayu.applications import CayuApp
from cayu.deadlines import ExecutionDeadline, current_handler_time_limit
from cayu.events import EventType
from cayu.messages import Message
from cayu.sessions import RunRequest, SessionStatus
from cayu.sessions.outcomes import run_to_completion
from cayu.storage import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCancellationSignal,
    TaskClaimLost,
    TaskCreate,
    TaskRetryPolicy,
    TaskStatus,
    TaskStopRequest,
    current_task_cancellation,
    run_task_worker,
)

GIVE_UP_S = 30.0
KINDS = ["plain", "restartable", 1, 2]


class LosingStore(InMemoryTaskStore):
    """Refuses every renewal once ``lost`` is set."""

    verified_work_mutations_are_cancellation_quiescent = True

    def __init__(self):
        super().__init__()
        self.lost, self.refused = False, asyncio.Event()

    async def heartbeat(self, *args, **kwargs):
        if self.lost:
            self.refused.set()
            raise TaskClaimLost("The task went to another worker.")
        return await super().heartbeat(*args, **kwargs)


async def _create(store, kind):
    attempts = kind if isinstance(kind, int) else None
    return await store.create_task(
        TaskCreate(
            type="job",
            restartable=kind == "restartable",
            retry_policy=attempts
            and TaskRetryPolicy(max_attempts=attempts, initial_backoff_seconds=60.0),
        )
    )


def _worker(app, store, handler, timeout_s, **options):
    return asyncio.create_task(
        run_task_worker(
            app,
            store,
            handler,
            worker_id="w",
            max_tasks=1,
            poll_interval_s=0.02,
            execution_timeout_s=timeout_s,
            **{"lease_seconds": 3, "execution_grace_s": 0, **options},
        )
    )


def _end(task):
    """What the task ended as, why, and what became of its retry series."""

    error = task.error or {}
    series = task.retry_series
    return (
        task.status.value,
        error.get("code") or error.get("error"),
        series and series.disposition.value,
    )


def _timed_out(kind):
    disposition = {1: "attempts_exhausted", 2: "retry_scheduled"}.get(kind)
    return ("failed", "ExecutionDeadlineExceeded", disposition)


async def _stopped_after_its_limit(event, exit_, kind, all_entered, limit_passes):
    store = LosingStore()
    app = CayuApp(task_store=store, enable_logging=False)
    task = await _create(store, kind)
    entered, cancelled, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    signals, interrupts = [], []

    async def handler(app, task, worker_id):
        signals.append(current_task_cancellation())
        entered.set()
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                interrupts.append(True)
                cancelled.set()
        if exit_ == "ends":
            raise asyncio.CancelledError
        if exit_ == "raises":
            raise RuntimeError("The cleanup failed.")

    # The lease mustn't run out by itself; a worker renews it every second all the same.
    worker = _worker(app, store, handler, _HANDLER_TIMEOUT, lease_seconds=60)
    try:
        async with asyncio.timeout(GIVE_UP_S):
            await _wait_for_entry(worker, asyncio.create_task(entered.wait()))
            if event == "cancel before":
                await store.cancel_task(task.id, {"code": "operator"})
            # A limit that passes before the handler starts keeps it from being called.
            if await all_entered.wait() == 0:
                limit_passes()
            await cancelled.wait()
            await signals[0].wait()
            reason = signals[0].reason
            if event == "cancel after":
                await store.cancel_task(task.id, {"code": "operator"})
            elif event == "shutdown":
                worker.cancel()
                await asyncio.sleep(0)
            elif event == "lost lease":
                store.lost = True
                await store.refused.wait()
            if exit_ == "late":
                await asyncio.sleep(1.5)
            assert (await store.load_task(task.id)).status is TaskStatus.CLAIMED
            release.set()
            await asyncio.gather(worker, return_exceptions=True)
    except (Exception, pytest.fail.Exception) as failure:
        failure.add_note(f"in the case {event}, {exit_}, {kind}")
        raise
    finally:
        # Also when this case failed, or was cancelled because another one did: until
        # then the handler swallows every cancellation, and the loop could never close.
        release.set()
    # Whatever else happens, the handler is interrupted once and told why.
    assert interrupts == [True], (event, exit_, kind)
    if event != "cancel before":
        assert reason is TaskStopRequest.TIME_LIMIT, (event, exit_, kind)
    return _end(await store.load_task(task.id))


@pytest.mark.parametrize("event", [None, "cancel before", "cancel after", "shutdown", "lost lease"])
def test_a_task_whose_handler_passed_its_limit_ends_the_same_however_it_returns(monkeypatch, event):
    cases = [(exit_, kind) for exit_ in ("ends", "raises", "swallows", "late") for kind in KINDS]

    async def scenario():
        limit_passes = _hold_handler_clock(monkeypatch)
        all_entered = asyncio.Barrier(len(cases))
        return await asyncio.gather(
            *(
                _stopped_after_its_limit(event, exit_, kind, all_entered, limit_passes)
                for exit_, kind in cases
            )
        )

    def expected(kind):
        cancelled = "cancelled" if isinstance(kind, int) else None
        if event in {"cancel before", "cancel after"}:
            return ("cancelled", "operator", cancelled)
        if event == "lost lease":
            return ("cancelled", "task_worker_lease_authority_lost", cancelled)
        return _timed_out(kind)

    ends = asyncio.run(scenario())
    assert dict(zip(cases, ends, strict=True)) == {
        (exit_, kind): expected(kind) for exit_, kind in cases
    }


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("order", ["before", "same turn, first", "same turn, last", "after"])
def test_a_worker_that_stops_as_the_limit_fires_settles_the_task(monkeypatch, order, kind):
    async def scenario():
        loop = asyncio.get_running_loop()
        advance = _hold_handler_clock(monkeypatch)
        store = InMemoryTaskStore()
        app = CayuApp(task_store=store, enable_logging=False)
        task = await _create(store, kind)
        entered, interrupted = asyncio.Event(), asyncio.Event()

        async def handler(app, task, worker_id):
            hard_limit = current_handler_time_limit()._timer.when()
            if order.startswith("same turn"):
                loop.call_at(hard_limit + (1e-7 if order.endswith("last") else -1e-7), stop)
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                interrupted.set()
                if order == "after":
                    stop()

        worker = _worker(app, store, handler, _HANDLER_TIMEOUT, lease_seconds=60)
        stop = worker.cancel
        await entered.wait()
        if order == "before":
            stop()
            # Until the shutdown is under way: it stores a request for the plain task and
            # interrupts the restartable one's handler. A retried one it only waits for.
            if kind == "restartable":
                await interrupted.wait()
            while kind == "plain" and (await store.load_task(task.id)).status_reason is None:
                await asyncio.sleep(0)
        advance()
        with pytest.raises(asyncio.CancelledError):
            await worker
        return _end(await store.load_task(task.id))

    end = asyncio.run(asyncio.wait_for(scenario(), GIVE_UP_S))
    if order == "before" and kind == "plain":
        assert end == ("cancelled", "task_worker_owner_cancelled", None)
    elif order == "before" and kind == "restartable":
        # Interrupted by the shutdown, not by its limit: another worker runs it.
        assert end == ("pending", None, None)
    else:
        assert end == _timed_out(kind)


def test_after_the_limit_no_run_and_no_model_call_starts(monkeypatch):
    async def scenario():
        loop = asyncio.get_running_loop()
        now, monotonic, ahead = loop.time, time.monotonic, [0.0]
        job = Job(InMemoryTaskStore())
        refused, limit_s = [], GIVE_UP_S / 3

        async def until_the_limit(ctx):
            # The limit passes here, however long the run took to reach its model.
            monkeypatch.setattr(loop, "time", lambda: now() + ahead[0])
            monkeypatch.setattr(
                "cayu.deadlines.time", SimpleNamespace(monotonic=lambda: monotonic() + ahead[0])
            )
            ahead[0] = limit_s
            await current_task_cancellation().wait()

        provider = CallingProvider()
        _agent(job, provider, Work(until_the_limit))

        def request(session_id):
            return RunRequest(
                agent_name="agent",
                session_id=session_id,
                messages=[Message.text("user", "go")],
                execution_deadline=ExecutionDeadline.after(GIVE_UP_S),
            )

        async def handler(app, task, worker_id):
            # The handler shields its run, so only the signal can stop it.
            run = asyncio.create_task(run_to_completion(app, request("run")))
            try:
                await asyncio.shield(run)
            finally:
                job.outcomes.append(await run)
                refused.append(await run_to_completion(app, request("second")))

        task = await job.run(
            handler, worker={"execution_timeout_s": limit_s, "execution_grace_s": 0}
        )
        assert _end(task) == _timed_out("plain")
        assert refused[0].error.startswith("ExecutionDeadlineExceeded")
        assert await job.app.session_store.load("second") is None
        assert len(provider.calls) == 1
        assert [outcome.status for outcome in job.outcomes] == [SessionStatus.INTERRUPTED]
        # Nobody cancelled the task, and its session doesn't say so either.
        (ended,) = await job.events(EventType.SESSION_INTERRUPTED)
        assert ended.payload.get("reason") != "task_cancellation_requested"

    asyncio.run(scenario())


def test_a_cancel_after_another_reason_to_stop_is_the_reason():
    signal = TaskCancellationSignal()
    assert signal.reason is None and not signal.requested
    signal._request_without_cancellation(TaskStopRequest.TIME_LIMIT)
    assert signal.reason is TaskStopRequest.TIME_LIMIT and signal.requested
    signal.request()
    signal._request_without_cancellation(TaskStopRequest.WORKER_LOST)
    assert signal.reason is TaskStopRequest.CANCELLED


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("grace_s", [0, 0.3])
@pytest.mark.parametrize("asked", [False, True], ids=["limit only", "asked just before"])
def test_a_handler_reads_why_it_stops_as_it_is_cancelled(tmp_path, backend, grace_s, asked):
    async def scenario():
        store = (
            InMemoryTaskStore() if backend == "memory" else SQLiteTaskStore(tmp_path / "tasks.db")
        )
        app = CayuApp(task_store=store, enable_logging=False)
        task = await _create(store, "plain")
        seen = []

        async def handler(app, task, worker_id):
            signal, limit = current_task_cancellation(), current_handler_time_limit()
            if grace_s:
                while not limit.expired:
                    await asyncio.sleep(0.01)
                # New runs are refused from here, but nothing is stopped yet.
                seen.append(signal.reason)
            if asked:
                signal.request()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                seen.append(signal.reason)
                raise

        await asyncio.wait_for(
            _worker(app, store, handler, 0.6, execution_grace_s=grace_s), GIVE_UP_S
        )
        reason = TaskStopRequest.CANCELLED if asked else TaskStopRequest.TIME_LIMIT
        assert seen == [None, reason][0 if grace_s else 1 :]
        assert _end(await store.load_task(task.id)) == _timed_out("plain")
        if backend == "sqlite":
            await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("marked_first", [True, False])
def test_a_time_limit_interrupts_a_handler_that_waits_for_its_signal(monkeypatch, marked_first):
    """A waiter that the signal wakes too early finishes ``wait_for`` on Python 3.11.

    The cancellation is then lost, and nobody interrupts what the handler does next.
    """

    async def scenario():
        loop, seen = asyncio.get_running_loop(), []
        call_at = loop.call_at

        def ordered(when, callback, *args, **kwargs):
            # The mark and the timer are due together; the loop may run either first.
            if getattr(callback, "__name__", "") == "_mark_cancelled":
                when += -1e-6 if marked_first else 1e-6
            return call_at(when, callback, *args, **kwargs)

        monkeypatch.setattr(loop, "call_at", ordered)
        store = InMemoryTaskStore()
        app = CayuApp(task_store=store, enable_logging=False)
        task = await _create(store, "plain")

        async def handler(app, task, worker_id):
            signal = current_task_cancellation()
            try:
                await asyncio.wait_for(signal.wait(), GIVE_UP_S)
                seen.append("asked to stop")
                await asyncio.sleep(0.2)
                seen.append("never interrupted")
            except asyncio.CancelledError:
                seen.append(signal.reason)
                raise

        await asyncio.wait_for(_worker(app, store, handler, 0.4, execution_grace_s=0), GIVE_UP_S)
        assert seen == [TaskStopRequest.TIME_LIMIT]
        assert _end(await store.load_task(task.id)) == _timed_out("plain")

    asyncio.run(scenario())
