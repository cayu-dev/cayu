"""A series deadline can expire during the worker's final pre-dispatch renewal."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from cayu import CayuApp
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskRetryAttemptDisposition,
    TaskRetryAttemptReport,
    TaskRetryBudget,
    TaskRetryPolicy,
    TaskRetrySeriesDisposition,
    run_task_worker,
)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("delay", [0, 5, 6])
def test_worker_does_not_start_attempt_when_final_renewal_is_past_series_deadline(
    backend, delay, tmp_path, monkeypatch
):
    async def scenario():
        now = [datetime.now(UTC)]
        store = (
            InMemoryTaskStore(clock=lambda: now[0])
            if backend == "memory"
            else SQLiteTaskStore(tmp_path / "tasks.db", clock=lambda: now[0])
        )
        app = CayuApp(task_store=store, enable_logging=False)
        created = await store.create_task(
            TaskCreate(
                type="job",
                retry_policy=TaskRetryPolicy(max_attempts=2, max_elapsed_seconds=5),
                # No event timeout: the series' own elapsed limit governs this attempt.
                retry_budget=TaskRetryBudget.unlimited(),
            )
        )
        renew = store.heartbeat
        renewals = 0
        dispatched = []

        async def heartbeat(*args, **kwargs):
            nonlocal renewals
            renewals += 1
            if renewals == 2:
                # Storage latency after the deadline probe but before the final
                # heartbeat transaction. The 300-second claim stays live.
                now[0] += timedelta(seconds=delay)
            return await renew(*args, **kwargs)

        monkeypatch.setattr(store, "heartbeat", heartbeat)

        async def handle(_app, task, worker_id):
            dispatched.append(
                await store.task_retry_deadline_elapsed(
                    task.id, worker_id, claim_generation=task.claim_generation
                )
            )
            return TaskRetryAttemptReport(
                idempotency_key="effect",
                disposition=TaskRetryAttemptDisposition.SUCCEEDED,
                result={"done": True},
                token_count=7,
            )

        try:
            assert await run_task_worker(app, store, handle, worker_id="owner", max_tasks=1) == 1
            final = await store.load_task(created.id)
            assert final.retry_series.disposition is (
                TaskRetrySeriesDisposition.ELAPSED_EXHAUSTED
                if delay
                else TaskRetrySeriesDisposition.SUCCEEDED
            )
            assert final.retry_series.cumulative_tokens == (0 if delay else 7)
            assert dispatched == ([] if delay else [False]), (
                "store reported expiry at callback entry",
                dispatched,
                final.retry_series.cumulative_tokens,
            )
        finally:
            await app.aclose()
            if backend == "sqlite":
                await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_cancellation_during_final_inspection_settles_without_dispatch(
    backend, tmp_path, monkeypatch
):
    async def scenario():
        store = (
            InMemoryTaskStore() if backend == "memory" else SQLiteTaskStore(tmp_path / "tasks.db")
        )
        app = CayuApp(task_store=store, enable_logging=False)
        task = await store.create_task(
            TaskCreate(
                type="job",
                retry_policy=TaskRetryPolicy(max_attempts=2, max_elapsed_seconds=300),
                retry_budget=TaskRetryBudget.unlimited(),
            )
        )
        inspect = store.inspect_task_retry_dispatch

        async def cancel_then_inspect(*args, **kwargs):
            await store.cancel_task(task.id, {"code": "operator"})
            return await inspect(*args, **kwargs)

        monkeypatch.setattr(store, "inspect_task_retry_dispatch", cancel_then_inspect)

        async def handler(*args):
            pytest.fail("A cancelled retry was dispatched")

        try:
            assert await run_task_worker(app, store, handler, worker_id="owner", max_tasks=1) == 1
            final = await store.load_task(task.id)
            assert final.status == "cancelled"
            assert final.worker_id is None
        finally:
            await app.aclose()
            if backend == "sqlite":
                await store.close()

    asyncio.run(scenario())
