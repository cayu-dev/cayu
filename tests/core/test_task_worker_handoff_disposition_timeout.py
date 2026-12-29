"""A stalled handoff must respect the ordinary worker's disposition deadline."""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest
from tests.core.task_invocation_fixtures import stored_session_invocation
from tests.core.test_task_worker import _seed_interrupted_worker_handoff
from tests.lost_worker_lease import LoopTime, StoreTime

import cayu.tasks.worker as worker_module
from cayu.applications import CayuApp
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import TaskHandlerOutcome, run_task_worker
from cayu.tasks.memory import InMemoryTaskStore


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("handoff", [False, True])
def test_ordinary_disposition_deadline_stops_renewing_a_stalled_handoff(
    backend, handoff, tmp_path, monkeypatch
):
    async def scenario():
        base = InMemoryTaskStore if backend == "memory" else SQLiteTaskStore

        class DelayedDispositionStore(base):
            supports_interrupted_task_handoffs = True
            verified_work_mutations_are_cancellation_quiescent = True

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.disposing = asyncio.Event()
                self.release_disposition = asyncio.Event()
                self.delay_failure_read = False
                self._active_heartbeats = 0
                self.heartbeat_calls = 0
                self.heartbeat_idle = asyncio.Event()
                self.heartbeat_idle.set()

            async def heartbeat(self, *args, **kwargs):
                self.heartbeat_calls += 1
                self._active_heartbeats += 1
                self.heartbeat_idle.clear()
                try:
                    return await super().heartbeat(*args, **kwargs)
                finally:
                    self._active_heartbeats -= 1
                    if self._active_heartbeats == 0:
                        self.heartbeat_idle.set()

            async def release_interrupted_task_worker(self, request):
                self.disposing.set()
                # This is cancellation-cooperative, like a pending storage call.
                await self.release_disposition.wait()
                return await super().release_interrupted_task_worker(request)

            async def load_task(self, task_id):
                if self.delay_failure_read:
                    self.disposing.set()
                    await self.release_disposition.wait()
                return await super().load_task(task_id)

        clock = StoreTime()
        loop_time = LoopTime()
        lease_seconds = 60
        store = DelayedDispositionStore(
            *(() if backend == "memory" else (tmp_path / "tasks.sqlite",)),
            clock=clock,
            ownership_clock=clock,
        )
        app = CayuApp(task_store=store, enable_logging=False)
        # Keep the production max(lease_seconds, floor) rule while using a
        # controlled clock so busy storage cannot expire the lease early.
        monkeypatch.setattr(worker_module, "_MIN_TASK_DISPOSITION_DEADLINE_S", 0.05)
        await _seed_interrupted_worker_handoff(
            app, store, task_id="job", session_id="interrupted-session"
        )

        async def handler(_app, task, worker_id):
            if not handoff:
                store.delay_failure_read = True
                return None
            await store.attach_task(
                task.id,
                session_id="interrupted-session",
                session_invocation=await stored_session_invocation(
                    app.session_store, "interrupted-session"
                ),
                worker_id=worker_id,
                claim_generation=task.claim_generation,
            )
            return TaskHandlerOutcome.SESSION_INTERRUPTED

        worker = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handler,
                worker_id="owner",
                lease_seconds=lease_seconds,
                max_tasks=1,
                reclaim=False,
                recover_interrupted_handoffs=False,
            )
        )
        try:
            await asyncio.wait_for(store.disposing.wait(), 30)
            # Do not deliver test cancellation to the worker. Advance the loop
            # past the disposition deadline so renewal stops, let any in-flight
            # renewal finish, then advance store time by half a lease while the
            # claim is still live so a still-running heartbeat would renew it.
            loop_time.advance(lease_seconds + 1)
            await asyncio.sleep(0.01)
            await asyncio.wait_for(store.heartbeat_idle.wait(), 30)
            held_lease = (await base.load_task(store, "job")).lease_expires_at
            heartbeats_after_deadline = store.heartbeat_calls

            clock.value += timedelta(seconds=lease_seconds // 2)
            loop_time.advance(5)
            await asyncio.sleep(0.05)
            await asyncio.wait_for(store.heartbeat_idle.wait(), 30)
            assert store.heartbeat_calls == heartbeats_after_deadline, (
                "The handoff kept issuing heartbeats after the disposition deadline elapsed",
                store.heartbeat_calls,
                heartbeats_after_deadline,
            )
            mid_lease = (await base.load_task(store, "job")).lease_expires_at
            assert mid_lease == held_lease, (
                "The handoff extended its lease after the disposition deadline elapsed",
                mid_lease,
                held_lease,
            )

            # Now advance past the rest of the last acknowledged lease and verify
            # it has expired without renewal.
            clock.value += timedelta(seconds=lease_seconds // 2 + 1)
            loop_time.advance(5)
            await asyncio.sleep(0.05)
            await asyncio.wait_for(store.heartbeat_idle.wait(), 30)
            current = await base.load_task(store, "job")
            assert current.lease_expires_at is None or current.lease_expires_at <= clock.value, (
                "The handoff swallowed the disposition timeout and kept its "
                "claim renewing after the handler had already stopped",
                current.lease_expires_at,
                clock.value,
            )
            if worker.done():
                assert await worker == 1
        finally:
            store.delay_failure_read = False
            store.release_disposition.set()
            await asyncio.wait_for(asyncio.gather(worker, return_exceptions=True), 30)
            await app.aclose()
            if backend == "sqlite":
                await store.close()

    asyncio.run(scenario())
