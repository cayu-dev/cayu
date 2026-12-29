"""Cancellation observed during asynchronous access admission precedes user dispatch."""

import asyncio

import pytest
from tests.core.test_resource_execution_access import Policy

from cayu import CayuApp
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskStatus,
    current_task_cancellation,
    run_task_worker,
)
from cayu.tasks.handler_cancellation import TaskCancellationSignal


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("restartable", [False, True])
def test_fresh_handler_not_started_after_cancellation_during_access_check(
    backend, restartable, tmp_path, monkeypatch
):
    async def scenario():
        checking, proceed = asyncio.Event(), asyncio.Event()

        class SlowPolicy(Policy):
            delay = False

            async def resolve(self, subject):
                if self.delay:
                    checking.set()
                    await proceed.wait()
                return await super().resolve(subject)

        stopped = asyncio.Event()
        request = TaskCancellationSignal.request

        def observe_stop(signal):
            request(signal)
            stopped.set()

        monkeypatch.setattr(TaskCancellationSignal, "request", observe_stop)
        policy = SlowPolicy()
        store = (
            InMemoryTaskStore() if backend == "memory" else SQLiteTaskStore(tmp_path / "tasks.db")
        )
        app = CayuApp(task_store=store, resource_access_policy=policy, enable_logging=False)
        access = await app.access("alice")
        job = await access.tasks.create(
            TaskCreate(type="job", restartable=restartable), labels={"organization": "acme"}
        )
        policy.delay = True
        calls = []

        async def handler(_app, task, _worker_id):
            calls.append((task.id, current_task_cancellation().requested))

        worker = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handler,
                worker_id="owner",
                lease_seconds=9,
                interrupt_on_cancel=False,
                max_tasks=1,
                reclaim=False,
                recover_interrupted_handoffs=False,
            )
        )
        try:
            await asyncio.wait_for(checking.wait(), 30)
            requested = await store.cancel_task(job.id, {"code": "operator_stop"})
            assert requested.started_at is not None and not calls
            # Unblock admission only after the worker has delivered the stop.
            await asyncio.wait_for(stopped.wait(), 30)
            proceed.set()
            assert await asyncio.wait_for(worker, 30) == 1
            final = await store.load_task(job.id)
            assert final.status is TaskStatus.CANCELLED
            assert final.error == {"code": "operator_stop"}
            assert not calls, ("Started application code after the stop signal", calls)
        finally:
            proceed.set()
            await asyncio.gather(worker, return_exceptions=True)
            await app.aclose()
            if backend == "sqlite":
                await store.close()

    asyncio.run(scenario())
