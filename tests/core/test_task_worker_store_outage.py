"""A task worker waits out a task store that stops answering instead of exiting."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from contextlib import closing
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
    TaskScheduleWakeup,
    TaskStatus,
    complete_managed_task,
    fail_managed_task,
    run_task_worker,
    run_task_worker_until_idle,
)
from cayu.tasks._execution_settlement import TaskExecutionSettlement, TaskExecutionSettlementPending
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


@pytest.mark.parametrize("method", ["claim_task", "reclaim_expired"])
@pytest.mark.parametrize("mode", ["first", "answered", "until_idle", "stop"])
def test_sqlite_poll_entry_busy(method, mode, sqlite_resources, monkeypatch, caplog):
    async def scenario():
        async with sqlite_resources as resources:
            store = resources.own(SQLiteTaskStore(resources.path()))
            store._connection.execute("PRAGMA busy_timeout = 1")
            app = CayuApp(task_store=store, enable_logging=False)
            stop = asyncio.Event()
            handled = []
            answered = 0
            failures = []
            interval = 0.02

            async def handle(_app, task, worker_id):
                handled.append(task.id)
                await complete_managed_task(store, task, worker_id, {"done": True})

            def wrap(name):
                native = getattr(store, name)

                async def observe(self, *args, **kwargs):
                    nonlocal answered
                    if name == method and not failures and (mode == "first" or answered):
                        with closing(sqlite3.connect(store.path)) as writer:
                            writer.execute("BEGIN IMMEDIATE")
                            try:
                                return await native(*args, **kwargs)
                            except sqlite3.OperationalError as error:
                                failures.append((answered, error.sqlite_errorcode))
                                assert not store._connection.in_transaction
                                raise
                    result = await native(*args, **kwargs)
                    if name == "claim_task":
                        answered += 1
                        if answered == 1:
                            assert result is None
                            # Make reclamation due on the next step, including until idle.
                            await asyncio.sleep(interval)
                    return result

                monkeypatch.setattr(type(store), name, observe)

            wrap("claim_task")
            wrap("reclaim_expired")
            run = run_task_worker
            if mode == "until_idle":
                # Require one more observation after the first empty claim.
                async def observe(query=None):
                    return TaskScheduleWakeup(as_of=datetime.now(UTC), maintenance_required=True)

                monkeypatch.setattr(store, "next_task_schedule_wakeup", observe)
                run = run_task_worker_until_idle
            worker = run(
                app,
                store,
                handle,
                worker_id="poller",
                stop=stop,
                poll_interval_s=interval,
                reclaim_every_s=interval,
                recover_interrupted_handoffs=False,
                max_tasks=1,
            )
            try:
                if mode in {"first", "until_idle"}:
                    with pytest.raises(RuntimeError):
                        await worker
                    assert _store_lines(caplog, _AWAY) == 0
                    assert not handled
                else:
                    async with asyncio.TaskGroup() as group:
                        running = group.create_task(worker)
                        await _until(lambda: _store_lines(caplog, _AWAY) == 1)
                        if mode == "stop":
                            stop.set()
                        else:
                            created = await store.create_task(TaskCreate(type="job"))
                    if mode == "stop":
                        assert running.result() == 0 and not handled
                    else:
                        assert running.result() == 1 and handled == [created.id]
                        assert (await store.load_task(created.id)).status is TaskStatus.COMPLETED
                        assert _store_lines(caplog, _BACK) == 1
                assert failures == [(0 if mode == "first" else 1, sqlite3.SQLITE_BUSY)]
                assert not store._connection.in_transaction
            finally:
                await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 30))


def test_sqlite_override_busy_after_committed_reclaim_batch_is_fatal(sqlite_resources, caplog):
    async def scenario():
        async with sqlite_resources as resources:
            now = datetime.now(UTC)
            answered = False
            batches = []
            failures = []

            class BatchedStore(SQLiteTaskStore):
                verified_work_mutations_are_cancellation_quiescent = True

                async def claim_task(self, *args, **kwargs):
                    nonlocal answered, now
                    result = await super().claim_task(*args, **kwargs)
                    if not answered:
                        assert result is None
                        answered = True
                        now += timedelta(minutes=2)
                    return result

                async def reclaim_expired(self, *, query=None, max_reclaims=100):
                    if not answered or max_reclaims < 2:
                        return await super().reclaim_expired(query=query, max_reclaims=max_reclaims)
                    first = await super().reclaim_expired(query=query, max_reclaims=1)
                    batches.append(len(first))
                    with closing(sqlite3.connect(self.path)) as writer:
                        writer.execute("BEGIN IMMEDIATE")
                        try:
                            return await super().reclaim_expired(
                                query=query, max_reclaims=max_reclaims - 1
                            )
                        except sqlite3.OperationalError as error:
                            failures.append(error.sqlite_errorcode)
                            raise

            store = resources.own(BatchedStore(resources.path(), ownership_clock=lambda: now))
            store._connection.execute("PRAGMA busy_timeout = 1")
            app = CayuApp(task_store=store, enable_logging=False)
            tasks = []
            for _ in range(2):
                tasks.append(await store.create_task(TaskCreate(type="job")))
                await SQLiteTaskStore.claim_task(store, "old", lease_seconds=60)

            async def handle(*args):
                pytest.fail("a partial reclamation must stop before dispatch")

            try:
                with pytest.raises(RuntimeError):
                    await run_task_worker(
                        app,
                        store,
                        handle,
                        worker_id="poller",
                        poll_interval_s=0.02,
                        reclaim_every_s=0.01,
                        recover_interrupted_handoffs=False,
                    )
                assert answered and batches == [1] and failures == [sqlite3.SQLITE_BUSY]
                assert _store_lines(caplog, _AWAY) == 0
                assert {(await store.load_task(task.id)).status for task in tasks} == {
                    TaskStatus.PENDING,
                    TaskStatus.CLAIMED,
                }
            finally:
                await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 30))


@pytest.mark.parametrize(
    "fault",
    [
        "stale",
        "commit",
        "dirty",
        "entered",
        "rollback",
        "extended",
        "locked",
        "text",
        "float",
        "subclass",
        "replaced",
        "pending",
        "cancel",
        "other_store",
        "other_method",
    ],
)
def test_sqlite_poll_rejects_unproven_or_cancelled_busy(
    fault, sqlite_resources, monkeypatch, caplog
):
    async def scenario():
        async with sqlite_resources as resources:
            store = resources.own(SQLiteTaskStore(resources.path()))
            connection = store._connection
            connection.execute("PRAGMA busy_timeout = 1")
            app = CayuApp(task_store=store, enable_logging=False)
            claim = store.claim_task
            calls = 0

            # Reuse the exact object from a genuine earlier failure in a later
            # transaction. Its code and the store's identity are insufficient.
            with closing(sqlite3.connect(store.path)) as writer:
                writer.execute("BEGIN IMMEDIATE")
                with pytest.raises(sqlite3.OperationalError) as caught:
                    await claim("direct")
            stale = caught.value
            assert stale.sqlite_errorcode == sqlite3.SQLITE_BUSY

            class DriverError(sqlite3.OperationalError):
                pass

            class Connection:
                def __getattr__(self, name):
                    return getattr(connection, name)

                def execute(self, sql, *args):
                    if sql == "BEGIN IMMEDIATE" and fault != "commit":
                        error = (
                            DriverError()
                            if fault == "subclass"
                            else sqlite3.OperationalError("database is locked")
                        )
                        if fault == "entered":
                            connection.execute(sql, *args)
                        if fault == "float":
                            monkeypatch.setattr(error, "sqlite_errorcode", 5.0, raising=False)
                        elif fault != "text":
                            error.sqlite_errorcode = {
                                "extended": sqlite3.SQLITE_BUSY_SNAPSHOT,
                                "locked": sqlite3.SQLITE_LOCKED,
                            }.get(fault, sqlite3.SQLITE_BUSY)
                        raise error
                    return connection.execute(sql, *args)

                def commit(self):
                    connection.commit()
                    raise stale

                def rollback(self):
                    connection.rollback()
                    if fault == "rollback":
                        raise stale

            def clock():
                assert connection.in_transaction
                raise stale

            async def poll(self, *args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return await claim(*args, **kwargs)
                assert calls == 2, "unexpected retry"
                with monkeypatch.context() as patch:
                    if fault == "stale":
                        patch.setattr(store, "_clock", clock)
                    elif fault in {"pending", "cancel", "replaced", "other_store", "other_method"}:
                        target = store
                        if fault == "other_store":
                            target = resources.own(SQLiteTaskStore(resources.path("other.sqlite")))
                            target._connection.execute("PRAGMA busy_timeout = 1")
                        with closing(sqlite3.connect(target.path)) as writer:
                            writer.execute("BEGIN IMMEDIATE")
                            try:
                                if fault == "other_store":
                                    return await native(target, *args, **kwargs)
                                if fault == "other_method":
                                    return await target.reclaim_expired()
                                return await claim(*args, **kwargs)
                            except sqlite3.OperationalError as error:
                                if fault == "pending":
                                    raise error from TaskExecutionSettlementPending(
                                        TaskExecutionSettlement(store)
                                    )
                                if fault == "cancel":
                                    owner.cancel()
                                if fault == "replaced":
                                    raise stale from None
                                raise
                    else:
                        if fault == "dirty":
                            connection.execute("BEGIN IMMEDIATE")
                        patch.setattr(store, "_connection", Connection())
                    return await claim(*args, **kwargs)

            async def handle(*args):
                pytest.fail("unexpected dispatch")

            native = type(store).claim_task
            monkeypatch.setattr(type(store), "claim_task", poll)
            owner = asyncio.create_task(
                run_task_worker(
                    app,
                    store,
                    handle,
                    worker_id="poller",
                    poll_interval_s=0.02,
                    reclaim=False,
                    recover_interrupted_handoffs=False,
                )
            )
            try:
                if fault == "cancel":
                    with pytest.raises(BaseExceptionGroup) as grouped:
                        await owner
                    assert grouped.value.subgroup(asyncio.CancelledError)
                    assert grouped.value.subgroup(RuntimeError)
                else:
                    with pytest.raises(RuntimeError):
                        await owner
                assert calls == 2
                assert _store_lines(caplog, _AWAY) == 0
                assert not connection.in_transaction
            finally:
                await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 30))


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


@pytest.mark.parametrize("answered", [False, True])
def test_recovery_requires_an_independent_session_store_answer(answered):
    """A healthy task store's answer says nothing about the session store."""

    async def scenario():
        class UnreachableSessionStore(InMemorySessionStore):
            async def load(self, session_id):
                self.calls = getattr(self, "calls", 0) + 1
                if answered and self.calls != 2:
                    return None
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
            if answered:
                await _until(lambda: getattr(app.session_store, "calls", 0) >= 3 or worker.done())
                if worker.done():
                    await worker
                assert not worker.done()
                return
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


@pytest.mark.parametrize("method", ["claim_task", "claim_interrupted_task_continuation"])
def test_a_claim_loss_after_an_empty_continuation_scan_is_waited_out(caplog, method):
    """A scan that could run a handler, but found nothing, leaves the claim path covered."""

    async def scenario():
        class ContinuingStore(_outage_store(InMemoryTaskStore)):
            verified_work_mutations_are_cancellation_quiescent = True
            supports_interrupted_task_handoffs = True

            async def claim_interrupted_task_continuation(self, *args, **kwargs):
                self._fail("claim_interrupted_task_continuation")
                return await super().claim_interrupted_task_continuation(*args, **kwargs)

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
            store.failures[method] = [_LOSSES["postgres-shutdown"]() for _ in range(3)]
            await _until(lambda: not store.failures[method])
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


@pytest.mark.parametrize("failure", ["heartbeat", "park", "verified", "complete", "fail", "before"])
def test_worker_continues_after_store_loss_during_claimed_work(failure, monkeypatch, caplog):
    from tests.core.test_task_worker_verified_contracts import _app, _contract, _StaticHandler

    async def scenario():
        app, store, _ = await _app()
        contract = _contract()
        await store.publish_work_contract(contract)
        if failure == "verified":
            app.register_verified_task_handler("other-contract", _StaticHandler())
        stop = asyncio.Event()
        called = []
        method = {
            "heartbeat": "heartbeat",
            "complete": "complete_task",
            "before": "complete_task",
            "fail": "fail_task",
            "park": "hold_claimed_work_contract_task",
            "verified": "list_unsettled_work_attempt_admissions",
        }[failure]
        real = getattr(store, method)
        lost = asyncio.Event()
        ready = asyncio.Event()
        claim = store.claim_task

        async def claim_once(self, *args, **kwargs):
            result = await claim(*args, **kwargs)
            ready.set()
            return result

        async def fault(self, *args, **kwargs):
            if ready.is_set() and not lost.is_set():
                lost.set()
                if failure in ("park", "complete", "fail"):
                    await real(*args, **kwargs)
                raise _sqlite_io_error()
            return await real(*args, **kwargs)

        monkeypatch.setattr(type(store), "claim_task", claim_once)
        monkeypatch.setattr(type(store), method, fault)

        reads = []
        if failure == "before":
            load = store.load_task

            async def unavailable(task_id):
                if lost.is_set() and task_id == "first" and len(reads) < 3:
                    reads.append(task_id)
                    raise ConnectionError("readback unavailable")
                return await load(task_id)

            monkeypatch.setattr(store, "load_task", unavailable)

        async def handler(app, task, worker_id):
            called.append(task.id)
            if failure == "fail" and task.id == "first":
                await fail_managed_task(store, task, worker_id, {"code": "rejected"})
            else:
                result = await complete_managed_task(store, task, worker_id, {"ok": True})
                assert result.result == {"ok": True}

        worker = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handler,
                worker_id="worker",
                stop=stop,
                poll_interval_s=0.02,
                lease_seconds=2,
                reclaim_every_s=0.05,
            )
        )
        try:
            await _until(lambda: ready.is_set() or worker.done())
            if worker.done():
                await worker
            if failure != "verified":
                await store.create_task(
                    TaskCreate(
                        task_id="first",
                        type="job",
                        work_contract=contract.reference() if failure == "park" else None,
                    )
                )
            await _until(lambda: lost.is_set() or worker.done())
            if worker.done():
                await worker
            await store.create_task(TaskCreate(task_id="second", type="job"))
            await _until(
                lambda: (
                    worker.done()
                    or ("second" in called and (failure != "heartbeat" or "first" in called))
                )
            )
            stop.set()
            await asyncio.wait_for(worker, 10)
            assert called.count("second") == 1
            if failure != "verified":
                first = await store.load_task("first")
                assert first.status == {
                    "park": TaskStatus.NEEDS_ATTENTION,
                    "fail": TaskStatus.FAILED,
                }.get(failure, TaskStatus.COMPLETED)
                assert called.count("first") == int(failure != "park")
            if failure == "before":
                assert len(reads) == 3
            assert _store_lines(caplog, _AWAY) == int(failure in ("park", "heartbeat", "verified"))
        finally:
            stop.set()
            await asyncio.gather(worker, return_exceptions=True)
            await app.aclose()

    asyncio.run(scenario())
