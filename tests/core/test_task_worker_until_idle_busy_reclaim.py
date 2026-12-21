"""A busy continuation's failed startup reclaim cannot count as a completed pass."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.test_task_worker import _seed_receipt_backed_continuation

from cayu import AgentSpec, CayuApp
from cayu.evals.testing import ScriptedModelProvider
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskStatus,
    complete_managed_task,
    run_task_worker_until_idle,
)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("transient_outage", [False, True])
def test_until_idle_reclaims_after_first_busy_maintenance_fails(
    backend, transient_outage, sqlite_resources, monkeypatch
):
    async def scenario():
        async with sqlite_resources as resources:
            now = [datetime.now(UTC)]
            store = (
                InMemoryTaskStore(ownership_clock=lambda: now[0])
                if backend == "memory"
                else resources.own(
                    SQLiteTaskStore(resources.path(), ownership_clock=lambda: now[0])
                )
            )
            app = CayuApp(task_store=store, enable_logging=False)
            app.register_provider(ScriptedModelProvider([]), default=True)
            app.register_agent(AgentSpec(name="worker-agent", model="scripted-model"))
            await _seed_receipt_backed_continuation(app, store, task_id="resume", session_id="s")
            await store.create_task(TaskCreate(task_id="abandoned", type="job"))
            claim = await store.claim_task("dead", lease_seconds=30)
            assert claim.id == "abandoned" and claim.started_at is None
            now[0] = claim.lease_expires_at + timedelta(seconds=1)
            attempted = asyncio.Event()
            reclaim = store.reclaim_expired
            calls = []

            async def reclaim_after_outage(self, *args, **kwargs):
                calls.append(1)
                attempted.set()
                if transient_outage and len(calls) == 1:
                    raise ConnectionError("temporary reclaim outage")
                return await reclaim(*args, **kwargs)

            monkeypatch.setattr(type(store), "reclaim_expired", reclaim_after_outage)

            async def handle(app, task, worker_id):
                await attempted.wait()
                await complete_managed_task(store, task, worker_id, {"ok": True})

            try:
                result = await asyncio.wait_for(
                    run_task_worker_until_idle(
                        app,
                        store,
                        handle,
                        worker_id="next",
                        recovered_interrupted_task_handler=handle,
                        poll_interval_s=0.01,
                    ),
                    10,
                )
                assert (await store.load_task("resume")).status is TaskStatus.COMPLETED
                abandoned = await store.load_task("abandoned")
                assert (
                    not result.idle
                    or result.maintenance_required
                    or (abandoned.status is TaskStatus.COMPLETED)
                ), (result.model_dump(), abandoned.status, abandoned.worker_id, len(calls))
            finally:
                await app.aclose()

    asyncio.run(scenario())
