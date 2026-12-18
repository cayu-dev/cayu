"""Claim-path retries must not erase a continuation that already ran in that step."""

import asyncio

import pytest
from tests.core.test_task_worker import _seed_receipt_backed_continuation

from cayu import CayuApp
from cayu.agents import AgentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskStatus,
    complete_managed_task,
    run_task_worker,
)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("lose_connection", [False, True])
def test_completed_continuation_counts_when_following_claim_fails(
    backend, lose_connection, tmp_path, monkeypatch
):
    async def scenario():
        store = (
            InMemoryTaskStore() if backend == "memory" else SQLiteTaskStore(tmp_path / "tasks.db")
        )
        app = CayuApp(task_store=store, enable_logging=False)
        app.register_provider(ScriptedModelProvider([]), default=True)
        app.register_agent(AgentSpec(name="worker-agent", model="scripted-model"))
        await store.create_task(TaskCreate(type="first", task_id="first"))
        first_started, ready = asyncio.Event(), asyncio.Event()
        handled = []
        failed = False
        claim = type(store).claim_task

        async def claim_with_outage(self, worker_id, *args, **kwargs):
            nonlocal failed
            if worker_id == "owner" and lose_connection and not failed and "resumed" in handled:
                failed = True
                raise ConnectionError("one lost connection on the next queue claim")
            return await claim(self, worker_id, *args, **kwargs)

        monkeypatch.setattr(type(store), "claim_task", claim_with_outage)

        async def handle(_app, task, worker_id):
            if task.id == "first":
                first_started.set()
                await ready.wait()
            await complete_managed_task(store, task, worker_id, {"ok": True})
            handled.append(task.id)

        worker = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handle,
                worker_id="owner",
                max_tasks=3,
                poll_interval_s=0.01,
                reclaim=False,
                recover_interrupted_handoffs=False,
                recovered_interrupted_task_handler=handle,
            )
        )
        try:
            # The first claim succeeded, so a later outage is retried, not fatal.
            await asyncio.wait_for(first_started.wait(), 5)
            await _seed_receipt_backed_continuation(
                app, store, task_id="resumed", session_id="paused"
            )
            for name in ("fresh-1", "fresh-2"):
                await store.create_task(TaskCreate(type="job", task_id=name))
            ready.set()
            reported = await asyncio.wait_for(worker, 10)
            assert failed is lose_connection
            assert handled[:2] == ["first", "resumed"]
            assert (await store.load_task("resumed")).status is TaskStatus.COMPLETED
            assert len(handled) == reported == 3, (handled, reported)
            assert (await store.load_task("fresh-2")).status is TaskStatus.PENDING
        finally:
            ready.set()
            if not worker.done():
                worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            await app.aclose()
            if backend == "sqlite":
                await store.close()

    asyncio.run(scenario())
