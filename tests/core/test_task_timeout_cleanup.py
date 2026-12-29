"""The longer event deadline must not interrupt cleanup that is already in progress."""

import asyncio
import threading

import pytest

from cayu import CayuApp
from cayu.deadlines import current_handler_time_limit
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskRetryBudget, TaskStatus, run_task_worker


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("event_seconds", [None, 1.3])
def test_expiring_event_does_not_abort_worker_timeout_cleanup(backend, event_seconds, tmp_path):
    async def scenario():
        store = (
            InMemoryTaskStore() if backend == "memory" else SQLiteTaskStore(tmp_path / "tasks.db")
        )
        app = CayuApp(task_store=store, enable_logging=False)
        created = await store.create_task(
            TaskCreate(
                type="job",
                concurrency_key="account",
                retry_budget=TaskRetryBudget(max_elapsed_seconds=event_seconds),
            )
        )
        joining = asyncio.Event()
        interrupted = asyncio.Event()
        release = threading.Event()
        finished = threading.Event()
        first_interrupt = []

        def delegated_work():
            release.wait(10)
            finished.set()

        async def handler(_app, task, worker_id):
            delegated = asyncio.create_task(asyncio.to_thread(delegated_work))
            try:
                await asyncio.shield(delegated)
            finally:
                first_interrupt.append(current_handler_time_limit().cancelled)
                joining.set()
                try:
                    await asyncio.shield(delegated)
                except asyncio.CancelledError:
                    interrupted.set()
                    raise

        worker = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handler,
                worker_id="owner",
                max_tasks=1,
                execution_timeout_s=0.4,
                execution_grace_s=0,
                reclaim=False,
                recover_interrupted_handoffs=False,
            )
        )
        try:
            await asyncio.wait_for(joining.wait(), 5)
            assert first_interrupt == [True], "The worker timeout should have fired first"
            other = await store.create_task(TaskCreate(type="peer", concurrency_key="account"))
            # Wait past both the event deadline and the timeout fence's one-second floor.
            done, _ = await asyncio.wait({worker}, timeout=1.6)
            assert not finished.is_set()
            current = await store.load_task(created.id)
            peer = await store.claim_task("another-worker")
            assert peer is None and not done and not interrupted.is_set(), (
                current.status,
                interrupted.is_set(),
                peer is not None and peer.id == other.id,
            )
            release.set()
            assert await asyncio.wait_for(worker, 5) == 1
            assert finished.is_set()
            assert (await store.load_task(created.id)).status in {
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
            }
        finally:
            release.set()
            await asyncio.gather(worker, return_exceptions=True)
            await app.aclose()
            if backend == "sqlite":
                await store.close()

    asyncio.run(scenario())
