"""A lost execution-start acknowledgement still settles after reclaim fences that claim."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from tests.core._settlement_retry import retry_until_settled
from tests.core.test_task_execution_settlement_owner import assert_settled, create_group

from cayu.applications import CayuApp
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    TaskCreate,
    TaskExecutionSettlementPending,
    TaskGroupFinalizerStatus,
    TaskQuery,
    TaskScheduleCancelRequest,
    TaskSchedulePolicy,
)
from cayu.tasks._execution_settlement import (
    TaskExecutionSettlement,
    pending_task_execution_settlements,
)
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.worker import run_task_worker


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_entry_readback_accepts_reclaims_fence_of_its_own_claim(backend, tmp_path, monkeypatch):
    async def scenario():
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        store = (
            InMemoryTaskStore(ownership_clock=lambda: now[0])
            if backend == "memory"
            else SQLiteTaskStore(tmp_path / "tasks.db", ownership_clock=lambda: now[0])
        )
        app = CayuApp(task_store=store, enable_logging=False)
        try:
            await create_group(app, TaskCreate(task_id="member", type="member"))
            claimed = await store.claim_task("owner", TaskQuery(type="member"), lease_seconds=30)
            assert claimed is not None

            original = type(store).mark_claimed_task_execution_started

            async def lose_acknowledgement(self, *args, **kwargs):
                await original(self, *args, **kwargs)
                raise OSError("Start acknowledgement lost.")

            monkeypatch.setattr(
                type(store), "mark_claimed_task_execution_started", lose_acknowledgement
            )
            settlement = TaskExecutionSettlement(store)
            # The store boundary detaches the lost acknowledgement into a redacted failure.
            with pytest.raises(RuntimeError):
                await settlement.enter(claimed)

            # The lease lapses; reclaim fences the started claim by requesting its
            # cancellation and advancing its generation by one.
            now[0] += timedelta(seconds=31)
            await store.reclaim_expired()
            fenced = await store.load_task(claimed.id)
            assert fenced.claim_generation == claimed.claim_generation + 1
            assert fenced.worker_id == "owner"

            await retry_until_settled(settlement)
            await assert_settled(app, claimed.id)
        finally:
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("cancellation", ["schedule", "election"])
def test_failed_entry_cannot_settle_cancelled_scheduled_successor(
    backend, cancellation, tmp_path, monkeypatch
):
    async def scenario():
        # Reuse the worker name and lease expiry across both claims.
        now = datetime.now(UTC)
        store = (
            InMemoryTaskStore(ownership_clock=lambda: now)
            if backend == "memory"
            else SQLiteTaskStore(tmp_path / "tasks.db", ownership_clock=lambda: now)
        )
        app = CayuApp(task_store=store, enable_logging=False)
        entered, release = asyncio.Event(), asyncio.Event()

        async def fail_before_start(*args, **kwargs):
            raise ConnectionError("Start did not commit.")

        async def handler(*args):
            entered.set()
            await release.wait()

        async def run():
            return await run_task_worker(
                app,
                store,
                handler,
                worker_id="owner",
                query=TaskQuery(type="member"),
                lease_seconds=30,
                max_tasks=1,
            )

        try:
            await create_group(
                app,
                TaskCreate(
                    task_id="member",
                    type="member",
                    available_at=now - timedelta(seconds=1),
                    schedule_policy=TaskSchedulePolicy(),
                ),
            )
            with monkeypatch.context() as patch:
                patch.setattr(type(store), "mark_claimed_task_execution_started", fail_before_start)
                with pytest.raises(ConnectionError) as failed:
                    await run()
            [pending] = pending_task_execution_settlements(failed.value)
            first = await store.load_task("member")
            assert first.started_at is None
            await store.pause_task(first.id)
            await store.resume_task(first.id)

            worker = asyncio.create_task(run())
            try:
                await asyncio.wait_for(entered.wait(), 5)
                if cancellation == "schedule":
                    await store.cancel_scheduled_task(
                        TaskScheduleCancelRequest(
                            task_id=first.id,
                            operation_id="stop",
                            expected_revision=first.schedule.revision,
                        )
                    )
                else:
                    await store.complete_task("winner", {})
                successor = await store.load_task(first.id)
                assert successor.worker_id == first.worker_id
                assert successor.lease_expires_at == first.lease_expires_at
                assert successor.claim_generation == first.claim_generation + 1
                assert successor.status_reason == "cancellation_requested"
                if cancellation == "schedule":
                    assert successor.schedule.revision == first.schedule.revision + 1
                else:
                    assert successor.schedule == first.schedule
                with pytest.raises(TaskExecutionSettlementPending):
                    await pending.retry()

                if cancellation == "schedule":
                    await store.complete_task("winner", {})
                now = successor.lease_expires_at + timedelta(seconds=1)
                group = await app.reconcile_task_group("owned")
                [execution] = group.quiescence.executions
                assert execution.claim_generation == successor.claim_generation
                assert execution.settled_at is None
                assert group.quiescence.finalizer_status is TaskGroupFinalizerStatus.WAITING
                assert not worker.done()
            finally:
                release.set()
                await asyncio.wait_for(worker, 5)
            await assert_settled(app, first.id)
            group = await app.reconcile_task_group("owned")
            assert group.quiescence.finalizer_status is TaskGroupFinalizerStatus.RELEASED
        finally:
            await app.aclose()

    asyncio.run(scenario())
