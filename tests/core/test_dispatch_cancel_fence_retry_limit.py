"""Persistent fence lookup failures must not prevent joining a cancelled dispatch."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks.cancellation import _task_cancellation_requested
from cayu.tasks.creation import TaskCreate
from cayu.tasks.dispatch import (
    TaskStoreDispatcher,
    _dispatch_exception_graph_contains_identity,
    _DispatchLeaseAuthority,
)
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import TaskClaimLost, TaskStatus


@pytest.mark.parametrize(
    ("failure_type", "expected_attempts"),
    [
        (ConnectionError, 3),
        (PermissionError, 3),
        (ValueError, 3),
        (sqlite3.ProgrammingError, 3),
        (TaskClaimLost, 1),
        (asyncio.CancelledError, 1),
        (lambda: BaseExceptionGroup("control", [SystemExit()]), 1),
    ],
)
def test_fence_lookup_failure_still_joins_operation(monkeypatch, failure_type, expected_attempts):
    async def scenario():
        store = InMemoryTaskStore()
        await store.create_task(TaskCreate(task_id="draining", type="cayu.dispatch"))
        claimed = await store.claim_task("owner", lease_seconds=60)
        assert claimed is not None
        dispatcher = TaskStoreDispatcher(store)
        started = asyncio.Event()
        release = asyncio.Event()
        operation_failure = RuntimeError("operation failed after natural drain")
        failures = []

        async def operation():
            started.set()
            await release.wait()
            raise operation_failure

        async def fail_lookup(_identity):
            failure = failure_type()
            failures.append(failure)
            raise failure

        monkeypatch.setattr(store, "load_task", fail_lookup)
        operation_task = asyncio.create_task(operation())
        drain = asyncio.create_task(
            dispatcher._drain_dispatch_operation_under_cancellation_fence(
                operation_task,
                task=claimed,
                worker_id="owner",
                lease_authority=_DispatchLeaseAuthority(
                    claimed.lease_expires_at, claimed.claim_generation
                ),
                error={"code": "shutdown"},
            )
        )
        try:
            await asyncio.wait_for(started.wait(), 5)
            done, _ = await asyncio.wait({drain}, timeout=0.4)
            assert not done  # Exhausting publication retries is not proof of quiescence.
            assert len(failures) == expected_attempts
            assert not operation_task.done()
            release.set()
            done, _ = await asyncio.wait({drain}, timeout=5)
            assert drain in done
            outcome = drain.result()
            assert operation_task.done()
            assert outcome.operation_failure is operation_failure
            assert outcome.settlement_failure is None
            assert outcome.fence_failure is not None
            for failure in failures:
                assert _dispatch_exception_graph_contains_identity(outcome.fence_failure, failure)
        finally:
            release.set()
            drain.cancel()
            await asyncio.gather(drain, operation_task, return_exceptions=True)

    asyncio.run(scenario())


def test_cancellation_during_fence_retry_delay_still_joins_operation(monkeypatch):
    async def scenario():
        store = InMemoryTaskStore()
        await store.create_task(TaskCreate(task_id="draining", type="cayu.dispatch"))
        claimed = await store.claim_task("owner", lease_seconds=60)
        assert claimed is not None
        dispatcher = TaskStoreDispatcher(store)
        release = asyncio.Event()
        delaying = asyncio.Event()
        lookup_failure = ConnectionError("unavailable")
        attempts = 0
        original_sleep = asyncio.sleep

        async def operation():
            await release.wait()
            raise ValueError("natural operation failure")

        async def fail_lookup(_identity):
            nonlocal attempts
            attempts += 1
            raise lookup_failure

        async def delay(seconds):
            if seconds == 0:
                return await original_sleep(0)
            delaying.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(store, "load_task", fail_lookup)
        monkeypatch.setattr("cayu.tasks.dispatch.asyncio.sleep", delay)
        operation_task = asyncio.create_task(operation())
        drain = asyncio.create_task(
            dispatcher._drain_dispatch_operation_under_cancellation_fence(
                operation_task,
                task=claimed,
                worker_id="owner",
                lease_authority=_DispatchLeaseAuthority(
                    claimed.lease_expires_at, claimed.claim_generation
                ),
                error={"code": "shutdown"},
            )
        )
        try:
            await asyncio.wait_for(delaying.wait(), 5)
            drain.cancel("cancelled during retry delay")
            release.set()
            done, _ = await asyncio.wait({drain}, timeout=5)
            assert drain in done
            outcome = drain.result()
            assert attempts == 1
            assert operation_task.done()
            assert isinstance(outcome.operation_failure, ValueError)
            assert isinstance(outcome.fence_failure, RuntimeError)
            assert _dispatch_exception_graph_contains_identity(
                outcome.fence_failure, lookup_failure
            )
        finally:
            release.set()
            drain.cancel()
            await asyncio.gather(drain, operation_task, return_exceptions=True)

    asyncio.run(scenario())


_LEASE_SECONDS = 60
# Postgres decides lease expiry by its own clock, so a lapsing lease is waited out.
_POSTGRES_LAPSING_LEASE_SECONDS = 1


@asynccontextmanager
async def _task_store(backend, request, sqlite_resources, now):
    async with sqlite_resources as resources:
        if backend == "memory":
            yield InMemoryTaskStore(ownership_clock=lambda: now[0])
        elif backend == "sqlite":
            yield resources.own(
                SQLiteTaskStore(resources.path("tasks.sqlite"), ownership_clock=lambda: now[0])
            )
        else:
            from cayu.storage.migrations import SchemaMode
            from cayu.storage.tasks_postgres import PostgresTaskStore

            store = PostgresTaskStore(
                request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.CREATE
            )
            try:
                yield store
            finally:
                await store.close()


class _FenceDrain:
    """One claimed dispatch whose drain meets a store with scripted fence writes."""

    def __init__(self, store, backend, now, lease_seconds):
        self.store = store
        self.backend = backend
        self.now = now
        self.lease_seconds = lease_seconds
        self.query = TaskQuery(type=f"cayu.dispatch.{uuid4().hex}")
        self.load_task = store.load_task
        self.writes = 0
        self.reconciliation_reads = 0
        self.held = asyncio.Event()
        # Set once the three fence calls before the join have each failed three writes.
        self.gave_up_before_join = asyncio.Event()
        self.release_operation = asyncio.Event()

    async def current(self):
        current = await self.load_task(self.claimed.id)
        assert current is not None
        return current

    async def assert_claim_held_unfenced(self):
        current = await self.current()
        assert current.status is TaskStatus.CLAIMED
        assert current.worker_id == "owner"
        assert current.claim_generation == self.claimed.claim_generation
        assert not _task_cancellation_requested(current)

    async def lapse_lease(self):
        if self.backend == "postgres":
            await asyncio.sleep(self.lease_seconds + 0.2)
        else:
            self.now[0] += timedelta(seconds=self.lease_seconds + 1)

    async def finished(self):
        done, _ = await asyncio.wait({self.drain}, timeout=5)
        assert self.drain in done, "the fence kept retrying a store that never accepts it"
        assert self.operation.done()
        outcome = self.drain.result()
        assert outcome.operation_failure is None
        assert outcome.settlement_failure is None
        return outcome


async def _refuse(_write):
    raise ConnectionError("task store refused the fence")


@asynccontextmanager
async def _draining(
    monkeypatch,
    request,
    sqlite_resources,
    backend,
    *,
    fence_write=_refuse,
    hold=None,
    started=False,
    lapsing=False,
):
    """Drain a claimed dispatch; ``fence_write(write)`` answers each fence write.

    ``hold`` names the await held once, on an event: the first fence write or the
    read that reconciles it. ``started`` marks the claim's execution start, as the
    dispatcher does before it runs a handler.
    """

    now = [datetime(2026, 1, 1, tzinfo=UTC)]
    async with _task_store(backend, request, sqlite_resources, now) as store:
        h = _FenceDrain(
            store,
            backend,
            now,
            _POSTGRES_LAPSING_LEASE_SECONDS
            if lapsing and backend == "postgres"
            else _LEASE_SECONDS,
        )
        await store.create_task(TaskCreate(task_id=f"draining-{uuid4().hex}", type=h.query.type))
        claimed = await store.claim_task("owner", h.query, lease_seconds=h.lease_seconds)
        assert claimed is not None
        if started:
            claimed = await store.mark_claimed_task_execution_started(
                claimed.id, "owner", claim_generation=claimed.claim_generation
            )
        h.claimed = claimed
        request_fence = store.request_claimed_task_cancellation

        async def write_fence(*args, **kwargs):
            h.writes += 1
            if hold == "fence_write" and h.writes == 1:
                h.held.set()
                await asyncio.Event().wait()
            return await fence_write(lambda: request_fence(*args, **kwargs))

        async def read_task(task_id):
            reconciling = h.writes > h.reconciliation_reads  # the read after a failed write
            if reconciling:
                h.reconciliation_reads += 1
                if hold == "reconciliation_read" and h.reconciliation_reads == 1:
                    h.held.set()
                    await asyncio.Event().wait()
            current = await h.load_task(task_id)
            if reconciling and h.reconciliation_reads == 9:
                h.gave_up_before_join.set()
            return current

        async def operation():
            await h.release_operation.wait()

        monkeypatch.setattr(store, "request_claimed_task_cancellation", write_fence)
        monkeypatch.setattr(store, "load_task", read_task)
        h.operation = asyncio.create_task(operation())
        h.drain = asyncio.create_task(
            TaskStoreDispatcher(store)._drain_dispatch_operation_under_cancellation_fence(
                h.operation,
                task=claimed,
                worker_id="owner",
                lease_authority=_DispatchLeaseAuthority(
                    claimed.lease_expires_at, claimed.claim_generation
                ),
                error={"code": "shutdown"},
            )
        )
        try:
            yield h
        finally:
            h.release_operation.set()
            for _ in range(100):  # a swallowed cancellation needs another
                if h.drain.done():
                    break
                h.drain.cancel()
                await asyncio.wait({h.drain}, timeout=0.1)
            await asyncio.gather(h.drain, h.operation, return_exceptions=True)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("hold", ["reconciliation_read", "fence_write"])
def test_cancellation_ends_fence_retries_against_refusing_store(
    monkeypatch, request, sqlite_resources, backend, hold
):
    async def scenario():
        async with _draining(monkeypatch, request, sqlite_resources, backend, hold=hold) as h:
            await asyncio.wait_for(h.held.wait(), 5)
            h.drain.cancel("worker shutdown")
            h.release_operation.set()
            outcome = await h.finished()
            assert h.writes == 1  # no fence write after the cancellation, nor after the join
            assert isinstance(outcome.fence_failure, RuntimeError)
            assert isinstance(outcome.fence_failure.__cause__, asyncio.CancelledError)
            await h.assert_claim_held_unfenced()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_fence_writes_are_bounded_when_store_never_accepts(
    monkeypatch, request, sqlite_resources, backend
):
    async def scenario():
        async with _draining(monkeypatch, request, sqlite_resources, backend) as h:
            h.release_operation.set()
            outcome = await h.finished()
            # Three fence calls before the join and one after it, three writes each.
            assert h.writes == 12
            assert isinstance(outcome.fence_failure, ConnectionError)
            await h.assert_claim_held_unfenced()
            # Its execution never started, so reclaim returns it to pending.
            await h.lapse_lease()
            reclaimed = await h.store.reclaim_expired(query=h.query)
            assert [task.id for task in reclaimed] == [h.claimed.id]
            assert (await h.current()).status is TaskStatus.PENDING

    asyncio.run(scenario())


async def _reclaim_after_drain_gave_up(h):
    """Lapse the lease of a started claim whose handler runs on; return reclaim's fence."""

    await asyncio.wait_for(h.gave_up_before_join.wait(), 5)
    assert h.writes == 9
    assert not h.operation.done()
    await h.assert_claim_held_unfenced()
    await h.lapse_lease()
    assert await h.store.reclaim_expired(query=h.query) == []
    fenced = await h.current()
    assert fenced.status is TaskStatus.CLAIMED
    assert fenced.worker_id == "owner"
    assert fenced.claim_generation == h.claimed.claim_generation + 1
    assert _task_cancellation_requested(fenced)
    return fenced


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_reclaim_fences_started_claim_left_unfenced_while_handler_runs(
    monkeypatch, request, sqlite_resources, backend
):
    async def scenario():
        async with _draining(
            monkeypatch, request, sqlite_resources, backend, started=True, lapsing=True
        ) as h:
            fenced = await _reclaim_after_drain_gave_up(h)
            # Reclaim released nothing, so no other worker can run the task.
            assert await h.store.claim_task("other", h.query, lease_seconds=60) is None
            assert await h.current() == fenced
            assert not h.operation.done()

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_drain_settles_claim_reclaim_fenced_while_handler_ran(
    monkeypatch, request, sqlite_resources, backend
):
    async def scenario():
        async with _draining(
            monkeypatch, request, sqlite_resources, backend, started=True, lapsing=True
        ) as h:
            await _reclaim_after_drain_gave_up(h)
            h.release_operation.set()
            await h.finished()
            assert h.writes == 9  # the call after the join found reclaim's fence
            assert (await h.current()).status is TaskStatus.CANCELLED

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("started", [True, False])
def test_drain_settles_after_store_recovers_while_handler_runs(
    monkeypatch, request, sqlite_resources, backend, started
):
    async def scenario():
        recovered = asyncio.Event()

        async def refuse_until_recovered(write):
            if not recovered.is_set():
                raise ConnectionError("task store refused the fence")
            return await write()

        async with _draining(
            monkeypatch,
            request,
            sqlite_resources,
            backend,
            fence_write=refuse_until_recovered,
            started=started,
        ) as h:
            await asyncio.wait_for(h.gave_up_before_join.wait(), 5)
            assert h.writes == 9
            recovered.set()
            assert not h.operation.done()
            await h.assert_claim_held_unfenced()
            h.release_operation.set()
            outcome = await h.finished()
            assert (await h.current()).status is TaskStatus.CANCELLED
            assert h.writes == 10  # the call after the join wrote the fence
            assert isinstance(outcome.fence_failure, ConnectionError)  # the earlier refusals

    asyncio.run(scenario())


def test_fence_raises_when_store_keeps_returning_unfenced_claim(monkeypatch):
    async def scenario():
        store = InMemoryTaskStore()
        await store.create_task(TaskCreate(task_id="unfenced", type="cayu.dispatch"))
        claimed = await store.claim_task("owner", lease_seconds=60)
        assert claimed is not None
        writes = 0

        async def acknowledge_without_fencing(task_id, *_args, **_kwargs):
            nonlocal writes
            writes += 1
            return await store.load_task(task_id)

        monkeypatch.setattr(store, "request_claimed_task_cancellation", acknowledge_without_fencing)
        with pytest.raises(RuntimeError, match="fence was not persisted"):
            await asyncio.wait_for(
                TaskStoreDispatcher(store)._request_dispatch_cancellation_fence(
                    claimed,
                    "owner",
                    {"code": "shutdown"},
                    lease_authority=_DispatchLeaseAuthority(
                        claimed.lease_expires_at, claimed.claim_generation
                    ),
                ),
                5,
            )
        assert writes == 3
        assert await store.load_task(claimed.id) == claimed

    asyncio.run(scenario())
