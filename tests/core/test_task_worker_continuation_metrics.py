"""Recovered handlers must contribute to the worker's active-capacity metrics."""

from __future__ import annotations

import asyncio

import pytest
from tests.core.test_task_worker import _seed_receipt_backed_continuation

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.evals.testing import ScriptedModelProvider
from cayu.runtime import DurableWorkerMetrics
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskQuery,
    TaskStatus,
    complete_managed_task,
    run_task_worker,
)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("continuation", [False, True], ids=["fresh", "continuation"])
def test_active_handler_metrics_include_recovered_continuations(backend, continuation, tmp_path):
    async def scenario():
        store = (
            InMemoryTaskStore()
            if backend == "memory"
            else SQLiteTaskStore(tmp_path / "tasks.sqlite")
        )
        app = CayuApp(task_store=store, enable_logging=False)
        app.register_provider(ScriptedModelProvider([]), default=True)
        app.register_agent(AgentSpec(name="worker-agent", model="scripted-model"))
        metrics = DurableWorkerMetrics(configured_handler_capacity=1)
        entered = asyncio.Event()
        release = asyncio.Event()

        async def handler(_app, task, worker_id):
            entered.set()
            await release.wait()
            await complete_managed_task(store, task, worker_id, {"ok": True})

        worker = None
        try:
            if continuation:
                await _seed_receipt_backed_continuation(
                    app, store, task_id="job", session_id="paused-session"
                )
            else:
                await store.create_task(TaskCreate(task_id="job", type="job"))
            worker = asyncio.create_task(
                run_task_worker(
                    app,
                    store,
                    handler,
                    worker_id="metrics-worker",
                    query=TaskQuery(type="job"),
                    recovered_interrupted_task_handler=handler if continuation else None,
                    reclaim=False,
                    recover_interrupted_handoffs=False,
                    metrics=metrics,
                    max_tasks=1,
                )
            )
            await asyncio.wait_for(entered.wait(), 5)
            # Read outside the callback: a failed assertion in a handler would be
            # isolated and could otherwise hide the reporting defect.
            active = metrics.snapshot()
            release.set()
            assert await asyncio.wait_for(worker, 5) == 1
            assert (await store.load_task("job")).status is TaskStatus.COMPLETED
            finished = metrics.snapshot()
            assert (active.active_handlers, active.maximum_active_handlers) == (1, 1), (
                "A live recovered handler was reported as idle",
                active.active_handlers,
                active.maximum_active_handlers,
            )
            assert (finished.active_handlers, finished.maximum_active_handlers) == (0, 1)
        finally:
            release.set()
            if worker is not None:
                if not worker.done():
                    worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
            await app.aclose()
            if backend == "sqlite":
                await store.close()

    asyncio.run(scenario())
