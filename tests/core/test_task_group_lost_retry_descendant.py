"""A lost retry descendant must retain group ownership of its successor."""

import asyncio
from datetime import UTC, datetime, timedelta

from tests.core.test_task_group_quiescence import retry_group, schedule_retry

from cayu import CayuApp
from cayu.storage.tasks_sqlite import SQLiteTaskStore
from cayu.tasks import TaskQuery, TaskStatus, retry_lost_task_attempt


def test_retry_of_lost_descendant_stays_in_the_group_until_election(sqlite_resources):
    async def scenario():
        now = datetime(2026, 1, 1, tzinfo=UTC)
        async with sqlite_resources as resources:
            store = resources.own(
                SQLiteTaskStore(resources.path(), clock=lambda: now, ownership_clock=lambda: now)
            )
            app = CayuApp(task_store=store, enable_logging=False)
            try:
                await retry_group(app)
                root = await store.claim_task("first", TaskQuery(type="b"))
                retry = await schedule_retry(store, root, "first-failure")
                child = await store.claim_task("second", TaskQuery(type="b"), lease_seconds=10)
                assert child.id == retry.successor.id and child.graph_id is None
                await store.mark_claimed_task_execution_started(
                    child.id, "second", claim_generation=child.claim_generation
                )
                now += timedelta(seconds=11)
                await store.reclaim_expired()
                lost = await store.load_task(child.id)
                assert lost.status_reason == "retry_cancellation_requested"
                settlement = await retry_lost_task_attempt(
                    store,
                    lost,
                    validator_id="single-worker",
                    validator_version="1",
                    evidence_id="second-stopped",
                )
                assert settlement.successor is not None
                await store.complete_task("a", {"won": True})
                assert (
                    await store.load_task(settlement.successor.id)
                ).status is TaskStatus.CANCELLED
                assert (await store.load_task("finalize")).status is TaskStatus.PENDING
            finally:
                await app.aclose()

    asyncio.run(scenario())
