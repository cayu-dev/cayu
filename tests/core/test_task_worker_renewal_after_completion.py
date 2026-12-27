"""A renewal refused because the handler settled its task is not a lost claim."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from uuid import uuid4

import pytest

from cayu import CayuApp
from cayu.storage.migrations import SchemaMode
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.storage.tasks_postgres import PostgresTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskClaimLost,
    TaskCreate,
    TaskQuery,
    TaskStatus,
    complete_managed_task,
    fail_managed_task,
    run_task_worker,
)

#: The worker gives a renewal two thirds of this before it counts the lease as over.
_LEASE_SECONDS = 1


@asynccontextmanager
async def _store(backend, tmp_path, dsn):
    if backend == "memory":
        store = InMemoryTaskStore()
    elif backend == "sqlite":
        store = SQLiteTaskStore(tmp_path / "tasks.sqlite")
    else:
        store = PostgresTaskStore(dsn, schema_mode=SchemaMode.CREATE)
    app = CayuApp(task_store=store, enable_logging=False)
    try:
        yield app, store
    finally:
        await app.aclose()
        if backend != "memory":
            await store.close()


def _delay_reads_once_settled(store, monkeypatch, settled):
    """Keep the read that follows a refused renewal past the worker's lease.

    A renewal and the handler's own write take turns, so the renewal that waits for
    the write is refused. The worker then reads the task to learn why.
    """

    load_task = store.load_task

    async def slow_load_task(task_id):
        if settled.is_set():
            await asyncio.sleep(_LEASE_SECONDS)
        return await load_task(task_id)

    monkeypatch.setattr(store, "load_task", slow_load_task)


def _run(app, store, handler, job):
    return run_task_worker(
        app,
        store,
        handler,
        worker_id="worker-1",
        query=TaskQuery(type=job),
        max_tasks=1,
        poll_interval_s=0.01,
        lease_seconds=_LEASE_SECONDS,
        reclaim=False,
        recover_interrupted_handoffs=False,
    )


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("settle", ["complete", "fail"])
def test_a_renewal_refused_after_the_handler_settled_the_task_loses_nothing(
    backend, settle, tmp_path, request, monkeypatch
):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _store(backend, tmp_path, dsn) as (app, store):
            job = f"job-{uuid4().hex[:8]}"
            await store.create_task(TaskCreate(task_id=job, type=job))
            settled = asyncio.Event()
            _delay_reads_once_settled(store, monkeypatch, settled)
            cleanup_ended = []

            async def handle(_app, task, worker_id):
                if settle == "complete":
                    await complete_managed_task(store, task, worker_id, {"done": True})
                else:
                    await fail_managed_task(store, task, worker_id, {"error": "NotPossible"})
                settled.set()
                # Still busy when the next renewal is refused.
                try:
                    await asyncio.sleep(10 * _LEASE_SECONDS)
                finally:
                    cleanup_ended.append(job)

            assert await asyncio.wait_for(_run(app, store, handle, job), 60) == 1
            assert cleanup_ended == [job]
            expected = TaskStatus.COMPLETED if settle == "complete" else TaskStatus.FAILED
            assert (await store.load_task(job)).status is expected

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("slow_read", [False, True], ids=["fast-read", "slow-read"])
def test_a_task_another_claim_completed_still_counts_as_lost(
    backend, slow_read, tmp_path, request, monkeypatch
):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _store(backend, tmp_path, dsn) as (app, store):
            job = f"job-{uuid4().hex[:8]}"
            await store.create_task(TaskCreate(task_id=job, type=job, restartable=True))
            settled = asyncio.Event()
            if slow_read:
                _delay_reads_once_settled(store, monkeypatch, settled)

            async def handle(_app, task, worker_id):
                await store.restart_task(job, worker_id, claim_generation=task.claim_generation)
                other = await store.claim_task("worker-2", TaskQuery(type=job))
                assert other.claim_generation > task.claim_generation
                await complete_managed_task(store, other, "worker-2", {"by": "worker-2"})
                settled.set()
                await asyncio.sleep(10 * _LEASE_SECONDS)

            with pytest.raises(TaskClaimLost):
                await asyncio.wait_for(_run(app, store, handle, job), 60)
            assert (await store.load_task(job)).result == {"by": "worker-2"}

    asyncio.run(scenario())
