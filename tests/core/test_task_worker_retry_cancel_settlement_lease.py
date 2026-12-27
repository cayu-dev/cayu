"""A cancelled retry attempt keeps its lease through slow final settlement."""

import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace

import pytest
from tests.lost_worker_lease import outlive_its_lease

from cayu.applications import CayuApp
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskRetryAttemptDisposition,
    TaskRetryAttemptReport,
    TaskRetryPolicy,
    TaskStatus,
    current_task_cancellation,
    run_task_worker,
)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("slow_settlement", [False, True])
def test_retry_operator_cancellation_renews_until_settlement(backend, slow_settlement, tmp_path):
    async def scenario():
        # The store's own time, so that a slow machine can't use the lease up.
        now = SimpleNamespace(value=datetime.now(UTC))
        clocks = {"clock": lambda: now.value, "ownership_clock": lambda: now.value}
        base = InMemoryTaskStore if backend == "memory" else SQLiteTaskStore

        class SlowSettlementStore(base):
            verified_work_mutations_are_cancellation_quiescent = True

            async def settle_task_retry_attempt(self, request):
                # Storage admission is slow, not unavailable. Other operations,
                # including lease renewals, are still able to commit.
                if slow_settlement:
                    await outlive_its_lease(self, now, request.task_id)
                return await super().settle_task_retry_attempt(request)

        store = (
            SlowSettlementStore(**clocks)
            if backend == "memory"
            else SlowSettlementStore(tmp_path / "tasks.db", **clocks)
        )
        app = CayuApp(task_store=store, enable_logging=False)
        created = await store.create_task(
            TaskCreate(type="job", retry_policy=TaskRetryPolicy(max_attempts=2))
        )
        ready = asyncio.Event()

        async def handler(_app, _task, _worker_id):
            signal = current_task_cancellation()
            ready.set()
            await signal.wait()
            return TaskRetryAttemptReport(
                idempotency_key="cancelled-report",
                disposition=TaskRetryAttemptDisposition.CANCELLED,
                error={"code": "handler_stopped"},
                token_count=17,
                estimated_cost=Decimal("0.25"),
            )

        worker = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handler,
                worker_id="owner",
                lease_seconds=60,
                max_tasks=1,
                poll_interval_s=0.01,
                execution_grace_s=60,
                reclaim=False,
                recover_interrupted_handoffs=False,
            )
        )
        try:
            await asyncio.wait_for(ready.wait(), 30)
            await store.cancel_task(created.id, {"code": "operator"})
            outcome = (await asyncio.gather(worker, return_exceptions=True))[0]
            current = await store.load_task(created.id)
            assert current.status is TaskStatus.CANCELLED, (
                "Quiescent retry cancellation lost its lease during final settlement",
                current.status,
                current.status_reason,
                repr(outcome),
            )
            assert current.error == {"code": "operator"}
            assert current.retry_series.cumulative_tokens == 17
            assert current.retry_series.cumulative_estimated_cost == Decimal("0.25")
            assert outcome == 1
        finally:
            if not worker.done():
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
            await app.aclose()
            if backend == "sqlite":
                await store.close()

    asyncio.run(scenario())
