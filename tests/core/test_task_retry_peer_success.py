"""A successful event can close while another worker is reporting a retry."""

import asyncio

from cayu.storage.tasks_sqlite import SQLiteTaskStore
from cayu.tasks import (
    TaskCreate,
    TaskQuery,
    TaskRetryAttemptDisposition,
    TaskRetryPolicy,
    TaskRetrySettlementRequest,
    TaskStatus,
)


def test_retryable_failure_after_peer_success_settles_without_a_successor(sqlite_resources):
    async def scenario():
        async with sqlite_resources as resources:
            store = resources.own(SQLiteTaskStore(resources.path()))
            await store.create_task(
                TaskCreate(
                    type="delivery",
                    retry_key="order-1",
                    retry_policy=TaskRetryPolicy(max_attempts=3),
                )
            )
            other = await store.create_task(TaskCreate(type="peer", retry_key="order-1"))
            claim = await store.claim_task("worker", TaskQuery(type="delivery"))
            await store.mark_claimed_task_execution_started(
                claim.id, "worker", claim_generation=claim.claim_generation
            )
            report = TaskRetrySettlementRequest(
                task_id=claim.id,
                worker_id="worker",
                claim_generation=claim.claim_generation,
                causal_budget_id=claim.retry_series.causal_budget_id,
                idempotency_key="attempt-one",
                disposition=TaskRetryAttemptDisposition.RETRYABLE_FAILURE,
                error={"code": "temporary"},
            )
            # Success commits after the worker prepared its report, before
            # maintenance has requested cancellation of the other attempts.
            await store.complete_task(other.id, {"delivered": True})
            receipt = await store.settle_task_retry_attempt(report)
            assert receipt.successor is None
            assert receipt.task.status is TaskStatus.CANCELLED
            assert await store.load_task(claim.id) == receipt.task
            assert (await store.load_task_retry_key("order-1")).settled_attempts == 2

    asyncio.run(scenario())
