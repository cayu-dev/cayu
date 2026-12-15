"""Rejected worker configuration must not retain a polling-cohort subscription."""

from __future__ import annotations

import asyncio

import pytest

from cayu.applications import CayuApp
from cayu.runtime._durable_worker_loop import DurableWorkerMetrics
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.until_idle import run_task_worker_until_idle
from cayu.tasks.worker import run_task_worker


def test_rejected_metrics_do_not_block_a_later_worker():
    async def scenario():
        class ObservedStore(InMemoryTaskStore):
            verified_work_mutations_are_cancellation_quiescent = True

            def __init__(self):
                super().__init__()
                self.claim_attempted = asyncio.Event()

            async def claim_task(self, *args, **kwargs):
                task = await super().claim_task(*args, **kwargs)
                self.claim_attempted.set()
                return task

        store = ObservedStore()
        app = CayuApp(task_store=store, enable_logging=False)
        stop = asyncio.Event()

        async def handler(*_args):
            raise AssertionError("The queue is empty.")

        options = {
            "poll_interval_s": 0.01,
            "reclaim": False,
            "recover_interrupted_handoffs": False,
        }
        first = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handler,
                worker_id="first-worker",
                metrics=DurableWorkerMetrics(),
                stop=stop,
                **options,
            )
        )
        try:
            await asyncio.wait_for(store.claim_attempted.wait(), 5)
            # Concurrent workers in the same cohort must share metrics. This
            # rejection must not leave the unsuccessful worker subscribed.
            with pytest.raises(ValueError, match="share one metrics instance"):
                await run_task_worker(
                    app,
                    store,
                    handler,
                    worker_id="rejected-worker",
                    metrics=DurableWorkerMetrics(),
                    **options,
                )
            stop.set()
            assert await asyncio.wait_for(first, 5) == 0

            # No workers are running now, so a new run can select fresh metrics.
            result = await asyncio.wait_for(
                run_task_worker_until_idle(
                    app,
                    store,
                    handler,
                    worker_id="next-worker",
                    metrics=DurableWorkerMetrics(),
                    **options,
                ),
                5,
            )
            assert result.idle and result.handled == 0
        finally:
            stop.set()
            await asyncio.wait_for(asyncio.gather(first, return_exceptions=True), 5)
            await app.aclose()

    asyncio.run(scenario())
