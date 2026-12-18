"""A worker shutdown must not orphan the cancellation of a stopped callback."""

import asyncio

import pytest

from cayu import CayuApp
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskStatus,
    current_task_cancellation,
    run_task_worker,
)
from cayu.tasks.terminalization import TaskTerminalKind


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_shutdown_during_ordinary_operator_cancellation_write(backend, tmp_path):
    async def scenario():
        base = InMemoryTaskStore if backend == "memory" else SQLiteTaskStore
        writing, commit = asyncio.Event(), asyncio.Event()

        class DelayedStore(base):
            verified_work_mutations_are_cancellation_quiescent = True

            async def terminalize_task(self, request):
                if request.kind is TaskTerminalKind.CANCELLED:
                    writing.set()
                    await commit.wait()
                return await super().terminalize_task(request)

        store = DelayedStore(*(() if backend == "memory" else (tmp_path / "tasks.db",)))
        app = CayuApp(task_store=store, enable_logging=False)
        job = await store.create_task(TaskCreate(type="job"))
        started, stopped = asyncio.Event(), asyncio.Event()

        async def handler(_app, _task, _worker_id):
            started.set()
            await current_task_cancellation().wait()
            stopped.set()

        worker = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handler,
                worker_id="owner",
                max_tasks=1,
                reclaim=False,
                recover_interrupted_handoffs=False,
            )
        )
        try:
            await asyncio.wait_for(started.wait(), 5)
            await store.cancel_task(job.id, {"code": "operator"})
            await asyncio.wait_for(writing.wait(), 5)
            assert stopped.is_set()
            worker.cancel("shutdown")
            await asyncio.sleep(0)
            commit.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(worker, 5)
            current = await store.load_task(job.id)
            assert current.status is TaskStatus.CANCELLED, (
                current.status,
                current.status_reason,
                current.worker_id,
            )
            assert current.error == {"code": "operator"}
            assert current.worker_id is None
        finally:
            commit.set()
            if not worker.done():
                worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            await app.aclose()
            if backend == "sqlite":
                await store.close()

    asyncio.run(scenario())
