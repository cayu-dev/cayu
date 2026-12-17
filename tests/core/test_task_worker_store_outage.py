"""A task worker waits out a task store that stops answering instead of exiting."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from psycopg import errors as psycopg_errors

from cayu.applications import CayuApp
from cayu.runtime._durable_worker_loop import DurableWorkerMetrics
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskStatus,
    complete_managed_task,
    run_task_worker,
)
from cayu.tasks._terminalization import _task_terminalization_error_is_acknowledgement_ambiguous

_AWAY = "The task store is unavailable"
_BACK = "The task store answers again"


def _sqlite_io_error() -> sqlite3.OperationalError:
    error = sqlite3.OperationalError("disk I/O error")
    error.sqlite_errorname = "SQLITE_IOERR"
    return error


# Each is what a store raises when it loses its database, by driver.
_LOSSES = {
    "connection": lambda: ConnectionError("store connection lost"),
    "postgres-closed": lambda: psycopg.OperationalError("server closed the connection"),
    "postgres-shutdown": lambda: psycopg_errors.AdminShutdown("terminating connection"),
    "sqlite-io": _sqlite_io_error,
}


def _outage_store(base: type) -> type:
    class OutageStore(base):
        verified_work_mutations_are_cancellation_quiescent = True

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            # Queued per method: an exception to raise, or None to answer that call.
            self.failures: dict[str, list[BaseException | None]] = {}
            self.claims_answered = 0
            # While set, every call in outage_methods raises what it makes.
            self.outage = None
            self.outage_methods: set[str] = set()
            self.failed_calls = 0

        def _fail(self, method: str) -> None:
            pending = self.failures.get(method)
            if pending:
                failure = pending.pop(0)
                if failure is not None:
                    raise failure
            if self.outage is not None and method in self.outage_methods:
                self.failed_calls += 1
                raise self.outage()

        async def claim_task(self, *args, **kwargs):
            self._fail("claim_task")
            claimed = await super().claim_task(*args, **kwargs)
            self.claims_answered += 1
            return claimed

        async def expired_task_event_ids(self, *args, **kwargs):
            self._fail("expired_task_event_ids")
            return await super().expired_task_event_ids(*args, **kwargs)

        async def reclaim_expired(self, *args, **kwargs):
            self._fail("reclaim_expired")
            return await super().reclaim_expired(*args, **kwargs)

    return OutageStore


async def _until(condition, *, timeout: float = 10.0) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.01)


def _store_lines(caplog: pytest.LogCaptureFixture, text: str) -> int:
    return sum(text in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(
    ("concurrency", "methods"),
    [
        # One slot: each store call on the claim path, on its own.
        pytest.param(1, ("claim_task",), id="claim"),
        pytest.param(1, ("expired_task_event_ids",), id="event-deadlines"),
        pytest.param(1, ("reclaim_expired",), id="reclaim"),
        # Several slots in one outage: every call fails until it ends.
        pytest.param(3, ("claim_task", "expired_task_event_ids", "reclaim_expired"), id="slots"),
    ],
)
@pytest.mark.parametrize("loss", sorted(_LOSSES))
def test_worker_waits_out_a_store_outage_and_claims_again(
    backend, concurrency, methods, loss, sqlite_resources, caplog
):
    async def scenario():
        async with sqlite_resources as resources:
            if backend == "sqlite":
                store = resources.own(_outage_store(SQLiteTaskStore)(resources.path()))
            else:
                store = _outage_store(InMemoryTaskStore)()
            app = CayuApp(task_store=store, enable_logging=False)
            metrics = DurableWorkerMetrics(configured_handler_capacity=concurrency)
            handled: list[str] = []

            async def handler(_app, task, worker_id):
                handled.append(task.id)
                await complete_managed_task(store, task, worker_id, {"done": True})

            stop = asyncio.Event()
            caplog.set_level(logging.WARNING, logger="cayu.tasks.worker")
            worker = asyncio.create_task(
                run_task_worker(
                    app,
                    store,
                    handler,
                    worker_id="outage-worker",
                    concurrency=concurrency,
                    poll_interval_s=0.02,
                    reclaim_every_s=0.02,
                    recover_interrupted_handoffs=False,
                    metrics=metrics,
                    stop=stop,
                )
            )
            try:
                await _until(lambda: store.claims_answered >= 1)
                store.outage = _LOSSES[loss]
                store.outage_methods = set(methods)
                await _until(lambda: store.failed_calls >= 5)
                assert not worker.done()
                store.outage = None
                task = await store.create_task(TaskCreate(type="job"))
                await _until(lambda: task.id in handled)
                current = await store.load_task(task.id)
                assert current is not None and current.status is TaskStatus.COMPLETED
                assert handled == [task.id]
                await _until(lambda: _store_lines(caplog, _BACK) == 1)
                assert _store_lines(caplog, _AWAY) == 1
                stop.set()
                assert await asyncio.wait_for(worker, 10) == 1
            finally:
                stop.set()
                if not worker.done():
                    worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
                await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "fault",
    [
        lambda: RuntimeError("store bug"),
        lambda: psycopg_errors.InsufficientPrivilege("permission denied for table"),
        lambda: psycopg_errors.UndefinedTable("relation does not exist"),
        lambda: sqlite3.OperationalError("no such table: cayu_tasks"),
    ],
    ids=["programming", "permission", "schema", "sqlite-schema"],
)
def test_a_fault_that_is_not_an_outage_still_stops_the_worker(fault):
    async def scenario():
        store = _outage_store(InMemoryTaskStore)()
        app = CayuApp(task_store=store, enable_logging=False)

        async def handler(*args):
            raise AssertionError("There is no queued work.")

        worker = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handler,
                worker_id="fault-worker",
                poll_interval_s=0.02,
                recover_interrupted_handoffs=False,
            )
        )
        try:
            await _until(lambda: store.claims_answered >= 1)
            raised = fault()
            store.failures["expired_task_event_ids"] = [raised]
            with pytest.raises(type(raised)):
                await asyncio.wait_for(worker, 10)
        finally:
            if not worker.done():
                worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            await app.aclose()

    asyncio.run(scenario())


def test_a_store_that_never_answered_still_stops_the_worker():
    async def scenario():
        store = _outage_store(InMemoryTaskStore)()
        store.failures["claim_task"] = [ConnectionError("store unreachable")]
        app = CayuApp(task_store=store, enable_logging=False)

        async def handler(*args):
            raise AssertionError("There is no queued work.")

        with pytest.raises(ConnectionError):
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    store,
                    handler,
                    worker_id="unreachable-worker",
                    poll_interval_s=0.02,
                    recover_interrupted_handoffs=False,
                ),
                10,
            )
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("concurrency", [1, 3])
def test_stop_during_a_store_outage_returns_promptly(concurrency, caplog):
    async def scenario():
        store = _outage_store(InMemoryTaskStore)()
        app = CayuApp(task_store=store, enable_logging=False)

        async def handler(*args):
            raise AssertionError("There is no queued work.")

        stop = asyncio.Event()
        caplog.set_level(logging.WARNING, logger="cayu.tasks.worker")
        # A minute between polls: only the stop can end the wait in time.
        worker = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handler,
                worker_id="stopping-worker",
                concurrency=concurrency,
                poll_interval_s=60,
                minimum_idle_delay_s=0.01,
                recover_interrupted_handoffs=False,
                stop=stop,
            )
        )
        try:
            await _until(lambda: store.claims_answered >= 1)
            store.outage = _LOSSES["connection"]
            store.outage_methods = {"expired_task_event_ids"}
            # Admission wakes the idle poller at once, so the next poll fails.
            await store.create_task(TaskCreate(type="job"))
            await _until(lambda: _store_lines(caplog, _AWAY) == 1)
            stop.set()
            assert await asyncio.wait_for(worker, 5) == 0
        finally:
            stop.set()
            if not worker.done():
                worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            await app.aclose()

    asyncio.run(scenario())


def test_a_session_store_that_never_answers_still_stops_the_worker():
    """A healthy task store's answer says nothing about the session store."""

    async def scenario():
        class UnreachableSessionStore(InMemorySessionStore):
            async def load(self, session_id):
                raise TimeoutError("session store unreachable")

        class ExpiredHandoffStore(_outage_store(InMemoryTaskStore)):
            verified_work_mutations_are_cancellation_quiescent = True
            # Capabilities are read from the store's own class.
            supports_interrupted_task_handoffs = True

            def __init__(self) -> None:
                super().__init__()
                self.expired_handoff = None

            async def list_expired_interrupted_task_handoff_candidates(self, **kwargs):
                return [] if self.expired_handoff is None else [self.expired_handoff]

        store = ExpiredHandoffStore()
        app = CayuApp(
            task_store=store, session_store=UnreachableSessionStore(), enable_logging=False
        )

        async def handler(*args):
            raise AssertionError("There is no queued work.")

        worker = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handler,
                worker_id="recovering-worker",
                poll_interval_s=0.02,
                interrupted_handoff_recovery_every_s=0.02,
            )
        )
        try:
            await _until(lambda: store.claims_answered >= 1)
            # An attached task of a lost worker, whose session the recovery page reads.
            await store.create_task(TaskCreate(task_id="attached", type="job"))
            attached = await InMemoryTaskStore.claim_task(store, "lost-worker")
            assert attached is not None
            store.expired_handoff = attached.model_copy(update={"session_id": "lost-session"})
            with pytest.raises(TimeoutError, match="session store unreachable"):
                await asyncio.wait_for(worker, 10)
        finally:
            if not worker.done():
                worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            await app.aclose()

    asyncio.run(scenario())


def test_a_loss_on_one_slot_while_another_runs_a_handler_is_waited_out(caplog):
    """The first claim's answer counts as it returns, not when its handler ends."""

    async def scenario():
        store = _outage_store(InMemoryTaskStore)()
        app = CayuApp(task_store=store, enable_logging=False)
        release = asyncio.Event()
        handled: list[str] = []

        async def handler(_app, task, worker_id):
            if task.id == "long":
                await release.wait()
            handled.append(task.id)
            await complete_managed_task(store, task, worker_id, {"done": True})

        # Queued before the worker starts, so its first claim takes it and the
        # next claim, on the other slot, is the first to meet the outage.
        await store.create_task(TaskCreate(task_id="long", type="job"))
        store.failures["claim_task"] = [None] + [
            ConnectionError("store connection lost") for _ in range(3)
        ]
        stop = asyncio.Event()
        caplog.set_level(logging.WARNING, logger="cayu.tasks.worker")
        worker = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handler,
                worker_id="pool",
                concurrency=2,
                poll_interval_s=0.02,
                recover_interrupted_handoffs=False,
                stop=stop,
            )
        )
        try:
            await _until(lambda: not store.failures["claim_task"])
            await _until(lambda: _store_lines(caplog, _AWAY) == 1)
            assert not worker.done() and not handled
            await store.create_task(TaskCreate(task_id="short", type="job"))
            await _until(lambda: handled == ["short"])
            await _until(lambda: _store_lines(caplog, _BACK) == 1)
            release.set()
            await _until(lambda: sorted(handled) == ["long", "short"])
            stop.set()
            assert await asyncio.wait_for(worker, 10) == 2
        finally:
            release.set()
            stop.set()
            if not worker.done():
                worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            await app.aclose()

    asyncio.run(scenario())


def test_a_claim_loss_after_an_empty_continuation_scan_is_waited_out(caplog):
    """A scan that could run a handler, but found nothing, leaves the claim path covered."""

    async def scenario():
        class ContinuingStore(_outage_store(InMemoryTaskStore)):
            verified_work_mutations_are_cancellation_quiescent = True
            supports_interrupted_task_handoffs = True

        store = ContinuingStore()
        app = CayuApp(task_store=store, enable_logging=False)
        handled: list[str] = []

        async def handler(_app, task, worker_id):
            handled.append(task.id)
            await complete_managed_task(store, task, worker_id, {"done": True})

        async def continue_task(*args):
            raise AssertionError("There is no interrupted task to continue.")

        stop = asyncio.Event()
        caplog.set_level(logging.WARNING, logger="cayu.tasks.worker")
        worker = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handler,
                worker_id="continuing-worker",
                poll_interval_s=0.02,
                recovered_interrupted_task_handler=continue_task,
                stop=stop,
            )
        )
        try:
            await _until(lambda: store.claims_answered >= 1)
            store.failures["claim_task"] = [ConnectionError("store lost") for _ in range(3)]
            await _until(lambda: not store.failures["claim_task"])
            assert not worker.done()
            task = await store.create_task(TaskCreate(type="job"))
            await _until(lambda: handled == [task.id])
            assert _store_lines(caplog, _AWAY) == 1
            stop.set()
            assert await asyncio.wait_for(worker, 10) == 1
        finally:
            stop.set()
            if not worker.done():
                worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            await app.aclose()

    asyncio.run(scenario())


def test_a_claim_whose_acknowledgement_was_lost_runs_once_after_its_lease():
    async def scenario():
        store_time = [datetime(2026, 9, 1, tzinfo=UTC)]

        class LostAcknowledgementStore(_outage_store(InMemoryTaskStore)):
            verified_work_mutations_are_cancellation_quiescent = True

            def __init__(self) -> None:
                super().__init__(ownership_clock=lambda: store_time[0])
                self.lose_next_acknowledgement = False

            async def claim_task(self, worker_id, query=None, *, lease_seconds=300):
                claimed = await super().claim_task(worker_id, query, lease_seconds=lease_seconds)
                if claimed is not None and self.lose_next_acknowledgement:
                    self.lose_next_acknowledgement = False
                    raise ConnectionError("claim response lost")
                return claimed

        store = LostAcknowledgementStore()
        app = CayuApp(task_store=store, enable_logging=False)
        dispatched: list[str] = []

        async def handler(_app, task, worker_id):
            dispatched.append(task.id)
            await complete_managed_task(store, task, worker_id, {"done": True})

        stop = asyncio.Event()
        worker = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handler,
                worker_id="shared-worker",
                lease_seconds=60,
                poll_interval_s=0.02,
                reclaim_every_s=0.02,
                recover_interrupted_handoffs=False,
                stop=stop,
            )
        )
        try:
            await _until(lambda: store.claims_answered >= 1)
            store.lose_next_acknowledgement = True
            await store.create_task(TaskCreate(task_id="lost-claim", type="job"))
            await _until(lambda: not store.lose_next_acknowledgement)
            # The claim committed; this worker never saw it, so nothing runs it
            # while its lease holds, and the worker keeps polling.
            await asyncio.sleep(0.2)
            current = await store.load_task("lost-claim")
            assert current is not None and current.status is TaskStatus.CLAIMED
            assert not dispatched and not worker.done()
            # Once the lease expires, reclamation returns it and it runs once.
            store_time[0] += timedelta(seconds=61)
            await _until(lambda: dispatched == ["lost-claim"])
            current = await store.load_task("lost-claim")
            assert current is not None and current.status is TaskStatus.COMPLETED
            await asyncio.sleep(0.2)
            assert dispatched == ["lost-claim"]
            stop.set()
            assert await asyncio.wait_for(worker, 10) == 1
        finally:
            stop.set()
            if not worker.done():
                worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("error", "ambiguous"),
    [
        (psycopg_errors.AdminShutdown("x"), True),
        (psycopg_errors.CrashShutdown("x"), True),
        (psycopg_errors.CannotConnectNow("x"), True),
        (psycopg_errors.DatabaseDropped("x"), False),
        (psycopg_errors.ConnectionFailure("x"), True),
        (psycopg.OperationalError("x"), True),
        (psycopg_errors.QueryCanceled("x"), False),
    ],
)
def test_a_postgres_server_shutting_down_reads_as_a_lost_connection(error, ambiguous):
    assert _task_terminalization_error_is_acknowledgement_ambiguous(error) is ambiguous
