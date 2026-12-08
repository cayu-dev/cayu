"""An operator interrupt stays local to its task even when cleanup also fails."""

from __future__ import annotations

import asyncio

import pytest

from cayu.applications import CayuApp
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskStatus,
    complete_managed_task,
    run_task_worker,
)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_operator_interrupt_with_grouped_cleanup_failure_keeps_worker_running(
    backend, cleanup_fails, tmp_path
):
    async def scenario():
        store = (
            InMemoryTaskStore()
            if backend == "memory"
            else SQLiteTaskStore(tmp_path / "tasks.sqlite")
        )
        app = CayuApp(task_store=store, enable_logging=False)
        interrupted = await store.create_task(TaskCreate(task_id="interrupted", type="job"))
        following = await store.create_task(TaskCreate(task_id="following", type="job"))
        entered = asyncio.Event()
        rescue = asyncio.Event()
        cleanup_stopped = asyncio.Event()
        operator_error = {"code": "operator_stop"}

        async def handler(_app, task, worker_id):
            if task.id == following.id:
                await complete_managed_task(store, task, worker_id, {"done": True})
                return None
            entered.set()
            try:
                await rescue.wait()
            except asyncio.CancelledError as cancellation:
                if cleanup_fails:
                    raise BaseExceptionGroup(
                        "task interrupt and cleanup failure",
                        [cancellation, RuntimeError("cleanup failed")],
                    ) from None
                raise
            finally:
                cleanup_stopped.set()

        worker = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handler,
                worker_id="owner",
                max_tasks=2,
                lease_seconds=3,
                poll_interval_s=0.01,
                reclaim=False,
                recover_interrupted_handoffs=False,
                execution_grace_s=0.01,
            )
        )
        try:
            await asyncio.wait_for(entered.wait(), 5)
            await store.cancel_task(interrupted.id, operator_error)
            done, _ = await asyncio.wait({worker}, timeout=5)
            assert done, "The worker did not finish the task-local cancellation"
            outcome = (await asyncio.gather(worker, return_exceptions=True))[0]
            assert cleanup_stopped.is_set()
            cancelled = await store.load_task(interrupted.id)
            assert cancelled.status is TaskStatus.CANCELLED
            assert cancelled.error == operator_error
            assert worker.cancelling() == 0, "No owner-shutdown request was delivered"
            assert outcome == 2, (
                "A cancellation delivered by the worker for one operator-cancelled task "
                "escaped its drain and stopped unrelated work",
                outcome,
            )
            completed = await store.load_task(following.id)
            assert completed.status is TaskStatus.COMPLETED
        finally:
            rescue.set()
            if not worker.done():
                worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            await app.aclose()
            if backend == "sqlite":
                await store.close()

    asyncio.run(scenario())
