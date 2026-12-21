"""A fully returned dispatch can settle reclaim's cancellation fence of its own claim."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.test_dispatch import _batch, _build, _create_resumable_session, _dispatch_request

from cayu.tasks import DispatchStatus, InMemoryTaskStore, TaskStatus, TaskStoreDispatcher


@pytest.mark.parametrize("reclaim_before_commit", [False, True])
def test_reclaim_winning_terminal_write_still_settles_drained_dispatch(reclaim_before_commit):
    now = datetime.now(UTC)

    class ReclaimAtCommit(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True
        reclaimed = False

        async def terminalize_task(self, request):
            nonlocal now
            if reclaim_before_commit and not self.reclaimed:
                self.reclaimed = True
                # The session already finished. Store time crosses expiry before
                # this write gets the lock, and a maintenance pass gets it first.
                current = await self.load_task(request.task_id)
                assert current.started_at is not None
                now = current.lease_expires_at + timedelta(seconds=1)
                await self.reclaim_expired()
                fenced = await self.load_task(current.id)
                assert fenced.claim_generation == current.claim_generation + 1
                assert fenced.status_reason == "cancellation_requested"
            return await super().terminalize_task(request)

    tasks = ReclaimAtCommit(ownership_clock=lambda: now)
    h = _build([_batch("initial"), _batch("done")], task_store=tasks)
    _create_resumable_session(h.app, "terminal-race")

    async def scenario():
        try:
            submitted = await h.app.dispatch(_dispatch_request("terminal-race", "queued"))
            handle = await h.dispatcher.process_next(h.app, worker_id="owner")
            assert tasks.reclaimed == reclaim_before_commit
            await tasks.reclaim_expired()
            replacement = TaskStoreDispatcher(tasks)
            assert await replacement.process_next(h.app, worker_id="other") is None
            assert len(h.provider.requests) == 2
            task = await tasks.load_task(submitted.metadata["queue_task_id"])
            assert task is not None and handle is not None
            assert task.status is (
                TaskStatus.CANCELLED if reclaim_before_commit else TaskStatus.COMPLETED
            ), (task.status_reason, handle.status)
            assert handle.status is (
                DispatchStatus.CANCELLED if reclaim_before_commit else DispatchStatus.COMPLETED
            )
        finally:
            await h.app.aclose()

    asyncio.run(scenario())
