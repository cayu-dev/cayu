"""Revision-fenced cancellation does not replace the worker's execution claim."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from tests.core._settlement_retry import retry_until_settled
from tests.core.test_task_execution_settlement_owner import assert_settled, create_group

from cayu import CayuApp
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import TaskCreate, TaskQuery, TaskScheduleCancelRequest, TaskSchedulePolicy
from cayu.tasks._execution_settlement import pending_task_execution_settlements
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.worker import run_task_worker


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_lost_entry_ack_reconciles_after_scheduled_cancellation(backend, tmp_path, monkeypatch):
    async def scenario():
        store = InMemoryTaskStore() if backend == "memory" else SQLiteTaskStore(tmp_path / "job.db")
        app = CayuApp(task_store=store, enable_logging=False)
        original = type(store).mark_claimed_task_execution_started
        starts = []

        async def lose_ack(self, *args, **kwargs):
            starts.append(await original(self, *args, **kwargs))
            raise ConnectionError("lost start acknowledgement")

        async def unexpected_handler(*args):
            pytest.fail("The handler must not be dispatched after a failed entry")

        try:
            await create_group(
                app,
                TaskCreate(
                    task_id="member",
                    type="member",
                    available_at=datetime.now(UTC) - timedelta(seconds=1),
                    schedule_policy=TaskSchedulePolicy(),
                ),
            )
            monkeypatch.setattr(type(store), "mark_claimed_task_execution_started", lose_ack)
            with pytest.raises(ConnectionError) as failed:
                await run_task_worker(
                    app,
                    store,
                    unexpected_handler,
                    worker_id="owner",
                    query=TaskQuery(type="member"),
                    max_tasks=1,
                )
            [pending] = pending_task_execution_settlements(failed.value)
            [started] = starts
            await store.cancel_scheduled_task(
                TaskScheduleCancelRequest(
                    task_id=started.id,
                    operation_id="stop",
                    expected_revision=started.schedule.revision,
                )
            )
            current = await store.load_task(started.id)
            assert current.status_reason == "cancellation_requested"
            assert current.schedule.revision == started.schedule.revision + 1
            assert current.claim_generation == started.claim_generation
            assert current.worker_id == started.worker_id
            assert current.lease_expires_at == started.lease_expires_at
            assert current.started_at == started.started_at
            await retry_until_settled(pending)
            await assert_settled(app, started.id)
            assert len(starts) == 1
            assert await store.load_task(started.id) == current
        finally:
            await app.aclose()

    asyncio.run(scenario())
