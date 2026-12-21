"""A dispatcher started on a sealed app must not take the cohort's polling turn."""

from __future__ import annotations

import asyncio

import pytest
from tests.core.test_dispatch import _batch, _build, _create_resumable_session, _dispatch_request

from cayu.runtime import DurableWorkerMetrics
from cayu.tasks import InMemoryTaskStore, TaskStatus


@pytest.mark.parametrize("start_sealed", [False, True])
def test_worker_polls_preexisting_work_after_sealed_app_exits(start_sealed):
    tasks = InMemoryTaskStore()
    h = _build([_batch("initial"), _batch("queued")], task_store=tasks)
    _create_resumable_session(h.app, "session")

    async def scenario():
        old = _build([], task_store=tasks)
        old.app.seal_admissions()
        # No subscribers yet: this already queued task relies on ordinary polling.
        submitted = await h.app.dispatch(_dispatch_request("session", "work"))
        metrics = DurableWorkerMetrics()
        stop = asyncio.Event()
        try:
            if start_sealed:
                await old.dispatcher.run_worker(
                    old.app, worker_id="old", stop=stop, metrics=metrics, poll_interval_s=0.02
                )
            worker = asyncio.create_task(
                h.dispatcher.run_worker(
                    h.app, worker_id="live", stop=stop, metrics=metrics, poll_interval_s=0.02
                )
            )
            try:
                # Allow many full rotations, but stop as soon as a poll succeeds.
                until = asyncio.get_running_loop().time() + 1
                while not metrics.snapshot().successful_claims and not worker.done():
                    if asyncio.get_running_loop().time() >= until:
                        break
                    await asyncio.sleep(0.01)
            finally:
                stop.set()
                await asyncio.wait_for(worker, 10)
            task = await tasks.load_task(submitted.metadata["queue_task_id"])
            assert task is not None
            assert task.status is TaskStatus.COMPLETED, metrics.snapshot().claim_attempts
            assert len(h.provider.requests) == 2
        finally:
            await old.app.aclose()
            await h.app.aclose()

    asyncio.run(scenario())
