"""An operator stop observed during worker backoff must prevent callback dispatch."""

import asyncio

import pytest
from tests.core.test_task_worker import _seed_receipt_backed_continuation

from cayu import AgentSpec, CayuApp
from cayu.evals.testing import ScriptedModelProvider
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskHandlerOutcome,
    TaskStatus,
    complete_managed_task,
    current_task_cancellation,
    run_task_worker,
)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("operator_stop", [False, True])
def test_no_new_continuation_after_cancellation_during_worker_backoff(
    backend, operator_stop, sqlite_resources
):
    async def scenario():
        async with sqlite_resources as resources:
            store = (
                InMemoryTaskStore()
                if backend == "memory"
                else resources.own(SQLiteTaskStore(resources.path()))
            )
            app = CayuApp(task_store=store, enable_logging=False)
            app.register_provider(ScriptedModelProvider([]), default=True)
            app.register_agent(AgentSpec(name="worker-agent", model="scripted-model"))
            await _seed_receipt_backed_continuation(app, store, task_id="job", session_id="s")
            calls = []

            async def handle(_app, task, worker_id):
                if worker_id == "first":
                    return TaskHandlerOutcome.SESSION_INTERRUPTED
                calls.append((task.id, current_task_cancellation().requested))
                await complete_managed_task(store, task, worker_id, {"done": True})

            async def run(name, count):
                return await run_task_worker(
                    app,
                    store,
                    handle,
                    worker_id=name,
                    max_tasks=count,
                    recovered_interrupted_task_handler=handle,
                    poll_interval_s=0.01,
                    lease_seconds=1,
                    reclaim=False,
                    recover_interrupted_handoffs=False,
                )

            try:
                # Two handoff events cause the next continuation to back off for 1s.
                assert await asyncio.wait_for(run("first", 2), 5) == 2
                worker = resources.task(run("next", 1))
                async with asyncio.timeout(5):
                    while (await store.load_task("job")).worker_id != "next":
                        await asyncio.sleep(0.01)
                # The next heartbeat is due in ~0.33s, well before dispatch.
                await asyncio.sleep(0.1)
                assert not calls
                if operator_stop:
                    requested = await store.cancel_task("job", {"code": "operator_stop"})
                    assert requested.status_reason == "cancellation_requested"
                assert await asyncio.wait_for(worker, 5) == 1
                current = await store.load_task("job")
                if operator_stop:
                    assert current.status is TaskStatus.CANCELLED
                    assert current.error == {"code": "operator_stop"}
                    assert calls == [], ("Dispatched with a requested signal", calls)
                else:
                    assert current.status is TaskStatus.COMPLETED
                    assert calls == [("job", False)]
            finally:
                await app.aclose()

    asyncio.run(scenario())
