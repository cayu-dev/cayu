"""Restartable tasks return to pending when a live worker loses its lease."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from uuid import uuid4

import pytest
from tests.core.test_local_execution_attempts import _receipt, _settlement, _start
from tests.core.test_task_worker_lease_renewal_outage import _expire_postgres_lease

from cayu.applications import CayuApp
from cayu.approvals.tools import ResolutionActor, ResolutionActorSource
from cayu.deadlines import current_handler_time_limit
from cayu.runtime import (
    LocalExecutionAttemptEffectOutcome,
    LocalExecutionAttemptRequest,
    build_local_execution_attempt_authority,
)
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    AbandonedTaskRestartRequest,
    InMemoryTaskStore,
    TaskCancellationReconciliationConflict,
    TaskCancellationReconciliationEvidence,
    TaskCancellationReconciliationOutcome,
    TaskCancellationReconciliationRequest,
    TaskClaimLost,
    TaskCreate,
    TaskQuery,
    TaskRestartReason,
    TaskSchedulePolicy,
    TaskStatus,
    TaskTerminalizationConflict,
    cancelled_at_restart_limit,
    complete_managed_task,
    fenced_by_worker_loss,
    run_task_worker,
)
from cayu.tasks import (
    worker as task_worker,
)
from cayu.tasks.restart import WORKER_LOSS_FENCE_CODES, counted_restart


def _open_store(backend: str, resources, request, *, clock=None):
    """Build a store of ``backend`` whose renewals a test can fail or hold."""

    if backend == "postgres":
        from cayu.storage.migrations import SchemaMode
        from cayu.storage.tasks_postgres import PostgresTaskStore

        base = PostgresTaskStore
    else:
        base = SQLiteTaskStore if backend == "sqlite" else InMemoryTaskStore

    class ControlledStore(base):
        verified_work_mutations_are_cancellation_quiescent = True

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.unreachable = False
            self.held: asyncio.Event | None = None
            self.error_by_task: dict[str, Exception] = {}

        async def heartbeat(self, task_id, worker_id, **kwargs):
            if self.held is not None:
                await self.held.wait()
            if task_id in self.error_by_task:
                raise self.error_by_task[task_id]
            if self.unreachable:
                raise ConnectionError("store connection lost")
            return await super().heartbeat(task_id, worker_id, **kwargs)

    if backend == "postgres":
        dsn = request.getfixturevalue("postgres_dsn")
        store = ControlledStore(dsn, schema_mode=SchemaMode.CREATE, min_size=1, max_size=4)
        maintenance = PostgresTaskStore(dsn, min_size=1, max_size=2)
        return store, maintenance, dsn

    kwargs = {} if clock is None else {"ownership_clock": clock}
    if backend == "sqlite":
        store = resources.own(ControlledStore(resources.path(), **kwargs))
    else:
        store = ControlledStore(**kwargs)
    return store, store, None


async def _close_stores(backend: str, app: CayuApp, store, maintenance) -> None:
    await app.aclose()
    if backend == "postgres":
        await maintenance.close()
        await store.close()


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("loss", ["renewals_failed", "lease_expired"])
@pytest.mark.parametrize("slots", [1, 2])
def test_restartable_tasks_return_to_pending_on_worker_lease_loss(
    backend, loss, slots, sqlite_resources, request
):
    async def scenario():
        async with sqlite_resources as resources:
            skew = timedelta()
            store, maintenance, dsn = _open_store(
                backend,
                resources,
                request,
                clock=lambda: datetime.now(UTC) + skew,
            )
            app = CayuApp(task_store=store, enable_logging=False)
            job_type = f"restart-loss-{uuid4().hex[:8]}"
            query = TaskQuery(type=job_type)
            try:
                task_ids = [f"{job_type}-{index}" for index in range(slots)]
                for task_id in task_ids:
                    await store.create_task(
                        TaskCreate(task_id=task_id, type=job_type, restartable=True)
                    )

                started = 0
                all_started = asyncio.Event()

                async def stalling_handler(_app, _task, _worker_id):
                    nonlocal started
                    started += 1
                    if started == slots:
                        if loss == "renewals_failed":
                            store.unreachable = True
                        all_started.set()
                    await asyncio.sleep(60)

                worker_task = asyncio.create_task(
                    run_task_worker(
                        app,
                        store,
                        stalling_handler,
                        worker_id="owner",
                        query=query,
                        concurrency=slots,
                        lease_seconds=3 if loss == "renewals_failed" else 30,
                        reclaim=False,
                        recover_interrupted_handoffs=False,
                    )
                )

                if loss == "lease_expired":
                    await asyncio.wait_for(all_started.wait(), 15)
                    held = asyncio.Event()
                    store.held = held
                    await asyncio.sleep(0.3)
                    if backend == "postgres":
                        assert dsn is not None
                        for task_id in task_ids:
                            await _expire_postgres_lease(dsn, task_id)
                    else:
                        skew = timedelta(seconds=60)
                    assert await maintenance.reclaim_expired(query=query) == []
                    held.set()

                with pytest.raises(TaskClaimLost) as lost:
                    await asyncio.wait_for(worker_task, 30)

                if slots == 2:
                    assert isinstance(lost.value.__cause__, ExceptionGroup)
                    assert len(lost.value.__cause__.exceptions) == 2
                    assert all(
                        isinstance(exc, TaskClaimLost) for exc in lost.value.__cause__.exceptions
                    )

                for task_id in task_ids:
                    task = await store.load_task(task_id)
                    assert task is not None
                    assert task.status is TaskStatus.PENDING, (task.status, task.error)
                    assert task.error is None
                    assert task.restart_count == 1
                    assert len(task.restart_history) == 1
                    record = task.restart_history[0]
                    assert record.reason is TaskRestartReason.WORKER_LOST
                    assert record.validator_id == "cayu.task-worker"
                    assert record.validator_version == "1"
                    assert record.previous_worker_id == "owner"
                    assert counted_restart(record)

                # Reset outage/clock and verify the next worker completes every task.
                store.unreachable = False
                store.held = None
                skew = timedelta()
                completed: list[str] = []

                async def completing_handler(_app, task, worker_id):
                    completed.append(task.id)
                    await complete_managed_task(store, task, worker_id, {"ok": True})

                handled = await asyncio.wait_for(
                    run_task_worker(
                        app,
                        store,
                        completing_handler,
                        worker_id="replacement",
                        query=query,
                        max_tasks=slots,
                        concurrency=slots,
                        lease_seconds=30,
                        reclaim=False,
                        recover_interrupted_handoffs=False,
                    ),
                    30,
                )
                assert handled == slots
                assert sorted(completed) == sorted(task_ids)
                for task_id in task_ids:
                    done = await store.load_task(task_id)
                    assert done is not None and done.status is TaskStatus.COMPLETED
                    assert done.result == {"ok": True}
            finally:
                await _close_stores(backend, app, store, maintenance)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_restartable_task_returns_to_pending_when_lease_expires_without_reclaim(
    backend, sqlite_resources, request
):
    """A stalled worker whose expired lease was not yet reclaimed still restarts its task."""

    async def scenario():
        async with sqlite_resources as resources:
            skew = timedelta()
            store, maintenance, dsn = _open_store(
                backend,
                resources,
                request,
                clock=lambda: datetime.now(UTC) + skew,
            )
            app = CayuApp(task_store=store, enable_logging=False)
            job_type = f"expired-no-reclaim-{uuid4().hex[:8]}"
            query = TaskQuery(type=job_type)
            try:
                created = await store.create_task(TaskCreate(type=job_type, restartable=True))
                started = asyncio.Event()

                async def handler(_app, _task, _worker_id):
                    started.set()
                    await asyncio.sleep(60)

                worker_task = asyncio.create_task(
                    run_task_worker(
                        app,
                        store,
                        handler,
                        worker_id="stalled",
                        query=query,
                        lease_seconds=30,
                        reclaim=False,
                        recover_interrupted_handoffs=False,
                    )
                )
                await asyncio.wait_for(started.wait(), 15)
                held = asyncio.Event()
                store.held = held
                await asyncio.sleep(0.3)
                if backend == "postgres":
                    assert dsn is not None
                    await _expire_postgres_lease(dsn, created.id)
                else:
                    skew = timedelta(seconds=60)
                held.set()

                with pytest.raises(TaskClaimLost):
                    await asyncio.wait_for(worker_task, 30)

                task = await store.load_task(created.id)
                assert task is not None
                assert task.status is TaskStatus.PENDING, (task.status, task.error)
                assert task.restart_count == 1
                assert len(task.restart_history) == 1
                assert task.restart_history[0].validator_id == "cayu.task-worker"
            finally:
                await _close_stores(backend, app, store, maintenance)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("cap_source", ["task", "worker"])
def test_restartable_task_at_restart_cap_ends_cancelled_on_lease_loss(
    backend, cap_source, sqlite_resources, request
):
    async def scenario():
        async with sqlite_resources as resources:
            store, maintenance, _dsn = _open_store(backend, resources, request)
            app = CayuApp(task_store=store, enable_logging=False)
            job_type = f"restart-cap-{cap_source}-{uuid4().hex[:8]}"
            query = TaskQuery(type=job_type)
            try:
                created = await store.create_task(
                    TaskCreate(
                        type=job_type,
                        restartable=True,
                        max_restarts=1 if cap_source == "task" else None,
                    )
                )

                worker_options = (
                    {
                        "reconcile_abandoned_after_s": 60,
                        "restart_abandoned": True,
                        "max_abandoned_restarts": 1,
                    }
                    if cap_source == "worker"
                    else {}
                )

                notified: list[str] = []

                for attempt in range(2):
                    store.unreachable = False

                    async def handler(_app, _task, _worker_id):
                        store.unreachable = True
                        await asyncio.sleep(60)

                    with pytest.raises(TaskClaimLost):
                        await asyncio.wait_for(
                            run_task_worker(
                                app,
                                store,
                                handler,
                                # Same worker_id on both attempts verifies evidence ids
                                # do not collide across repeated losses of one worker name.
                                worker_id="owner",
                                query=query,
                                lease_seconds=3,
                                reclaim=False,
                                recover_interrupted_handoffs=False,
                                on_restart_limit_reached=lambda ended: notified.append(ended.id),
                                **worker_options,
                            ),
                            30,
                        )
                    task = await store.load_task(created.id)
                    assert task is not None
                    if attempt == 0:
                        assert task.status is TaskStatus.PENDING
                        assert task.restart_count == 1
                        assert len(task.restart_history) == 1
                        assert notified == []
                    else:
                        assert task.status is TaskStatus.CANCELLED
                        assert task.restart_count == 1
                        assert task.error is not None
                        assert task.error.get("code") in WORKER_LOSS_FENCE_CODES
                        assert fenced_by_worker_loss(task)
                        assert cancelled_at_restart_limit(task)
                        assert notified == [created.id]
            finally:
                await _close_stores(backend, app, store, maintenance)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("loss", ["renewals_failed", "lease_expired"])
def test_explicit_cancellation_during_lease_loss_prevents_restart(
    backend, loss, sqlite_resources, request
):
    async def scenario():
        async with sqlite_resources as resources:
            skew = timedelta()
            store, maintenance, dsn = _open_store(
                backend,
                resources,
                request,
                clock=lambda: datetime.now(UTC) + skew,
            )
            app = CayuApp(task_store=store, enable_logging=False)
            job_type = f"cancel-wins-{loss}-{uuid4().hex[:8]}"
            query = TaskQuery(type=job_type)
            try:
                created = await store.create_task(TaskCreate(type=job_type, restartable=True))
                started = asyncio.Event()
                unwind_cancelled = asyncio.Event()

                async def handler(_app, task, _worker_id):
                    started.set()
                    if loss == "renewals_failed":
                        store.unreachable = True
                    try:
                        await asyncio.sleep(60)
                    except asyncio.CancelledError:
                        # Operator cancels the task while the handler is unwinding.
                        await maintenance.cancel_task(task.id)
                        unwind_cancelled.set()
                        raise

                worker_task = asyncio.create_task(
                    run_task_worker(
                        app,
                        store,
                        handler,
                        worker_id="owner",
                        query=query,
                        lease_seconds=3 if loss == "renewals_failed" else 30,
                        reclaim=False,
                        recover_interrupted_handoffs=False,
                    )
                )

                if loss == "lease_expired":
                    await asyncio.wait_for(started.wait(), 15)
                    held = asyncio.Event()
                    store.held = held
                    await asyncio.sleep(0.3)
                    if backend == "postgres":
                        assert dsn is not None
                        await _expire_postgres_lease(dsn, created.id)
                    else:
                        skew = timedelta(seconds=60)
                    assert await maintenance.reclaim_expired(query=query) == []
                    held.set()

                with pytest.raises(TaskClaimLost):
                    await asyncio.wait_for(worker_task, 30)

                assert unwind_cancelled.is_set()
                task = await store.load_task(created.id)
                assert task is not None
                assert task.status is TaskStatus.CANCELLED, (task.status, task.error)
                assert task.restart_count == 0
                assert task.error == {"code": "cancelled"}
                assert not fenced_by_worker_loss(task)
            finally:
                await _close_stores(backend, app, store, maintenance)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("loss", ["renewals_failed", "lease_expired"])
def test_non_restartable_task_ends_cancelled_with_fenced_by_worker_loss_true(
    backend, loss, sqlite_resources, request
):
    async def scenario():
        async with sqlite_resources as resources:
            skew = timedelta()
            store, maintenance, dsn = _open_store(
                backend,
                resources,
                request,
                clock=lambda: datetime.now(UTC) + skew,
            )
            app = CayuApp(task_store=store, enable_logging=False)
            job_type = f"non-restartable-{loss}-{uuid4().hex[:8]}"
            query = TaskQuery(type=job_type)
            try:
                created = await store.create_task(TaskCreate(type=job_type, restartable=False))
                started = asyncio.Event()

                async def handler(_app, _task, _worker_id):
                    started.set()
                    if loss == "renewals_failed":
                        store.unreachable = True
                    await asyncio.sleep(60)

                worker_task = asyncio.create_task(
                    run_task_worker(
                        app,
                        store,
                        handler,
                        worker_id="owner",
                        query=query,
                        lease_seconds=3 if loss == "renewals_failed" else 30,
                        reclaim=False,
                        recover_interrupted_handoffs=False,
                    )
                )

                if loss == "lease_expired":
                    await asyncio.wait_for(started.wait(), 15)
                    held = asyncio.Event()
                    store.held = held
                    await asyncio.sleep(0.3)
                    if backend == "postgres":
                        assert dsn is not None
                        await _expire_postgres_lease(dsn, created.id)
                    else:
                        skew = timedelta(seconds=60)
                    assert await maintenance.reclaim_expired(query=query) == []
                    held.set()

                with pytest.raises(TaskClaimLost):
                    await asyncio.wait_for(worker_task, 30)

                task = await store.load_task(created.id)
                assert task is not None
                assert task.status is TaskStatus.CANCELLED, (task.status, task.error)
                assert task.restart_count == 0
                assert task.error is not None
                assert task.error.get("code") in WORKER_LOSS_FENCE_CODES
                assert fenced_by_worker_loss(task) is True
            finally:
                await _close_stores(backend, app, store, maintenance)

    asyncio.run(scenario())


def test_mixed_slot_failures_remain_an_exception_group(sqlite_resources, request):
    async def scenario():
        async with sqlite_resources as resources:
            store, maintenance, _dsn = _open_store("memory", resources, request)
            app = CayuApp(task_store=store, enable_logging=False)
            job_type = f"mixed-slots-{uuid4().hex[:8]}"
            query = TaskQuery(type=job_type)
            try:
                t0 = await store.create_task(TaskCreate(type=job_type, restartable=True))
                t1 = await store.create_task(TaskCreate(type=job_type, restartable=True))
                started = 0

                async def handler(_app, _task, _worker_id):
                    nonlocal started
                    started += 1
                    if started == 2:
                        store.error_by_task[t0.id] = TaskClaimLost("lost claim")
                        store.error_by_task[t1.id] = RuntimeError("unexpected store failure")
                    await asyncio.sleep(60)

                with pytest.raises(ExceptionGroup) as grouped:
                    await asyncio.wait_for(
                        run_task_worker(
                            app,
                            store,
                            handler,
                            worker_id="owner",
                            query=query,
                            concurrency=2,
                            lease_seconds=3,
                            reclaim=False,
                            recover_interrupted_handoffs=False,
                        ),
                        30,
                    )
                assert not isinstance(grouped.value, TaskClaimLost)
                types = {type(exc) for exc in grouped.value.exceptions}
                assert types == {TaskClaimLost, RuntimeError}
            finally:
                await _close_stores("memory", app, store, maintenance)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_restart_abandoned_task_requires_claim_generation_for_live_lease(
    backend, sqlite_resources, request
):
    async def scenario():
        async with sqlite_resources as resources:
            store, maintenance, _dsn = _open_store(backend, resources, request)
            app = CayuApp(task_store=store, enable_logging=False)
            job_type = f"live-lease-gen-{uuid4().hex[:8]}"
            query = TaskQuery(type=job_type)
            try:
                created = await store.create_task(TaskCreate(type=job_type, restartable=True))
                claimed = await store.claim_task("owner", query=query, lease_seconds=60)
                assert claimed is not None and claimed.lease_expires_at is not None
                await store.mark_claimed_task_execution_started(
                    claimed.id, "owner", claim_generation=claimed.claim_generation
                )
                fenced = await store.request_claimed_task_cancellation(
                    claimed.id,
                    "owner",
                    error={"code": "task_worker_lease_authority_lost"},
                    claim_generation=claimed.claim_generation,
                )
                assert fenced.lease_expires_at is not None

                # Without claim_generation, a live lease is still refused.
                with pytest.raises(TaskClaimLost, match="has not expired yet"):
                    await store.restart_abandoned_task(
                        AbandonedTaskRestartRequest(
                            task_id=fenced.id,
                            original_worker_id="owner",
                            original_lease_expires_at=fenced.lease_expires_at,
                            validator_id="cayu.task-worker",
                            validator_version="1",
                            evidence_id="live-without-gen",
                        )
                    )

                # A mismatched claim_generation is also refused.
                with pytest.raises(TaskClaimLost, match="no longer held"):
                    await store.restart_abandoned_task(
                        AbandonedTaskRestartRequest(
                            task_id=fenced.id,
                            original_worker_id="owner",
                            original_lease_expires_at=fenced.lease_expires_at,
                            claim_generation=fenced.claim_generation + 1,
                            validator_id="cayu.task-worker",
                            validator_version="1",
                            evidence_id="live-wrong-gen",
                        )
                    )

                # With the exact claim_generation, a live lease is accepted.
                live_request = AbandonedTaskRestartRequest(
                    task_id=fenced.id,
                    original_worker_id="owner",
                    original_lease_expires_at=fenced.lease_expires_at,
                    claim_generation=fenced.claim_generation,
                    validator_id="cayu.task-worker",
                    validator_version="1",
                    evidence_id="live-exact-gen",
                )
                restarted = await store.restart_abandoned_task(live_request)
                assert restarted.status is TaskStatus.PENDING
                assert restarted.restart_count == 1
                assert len(restarted.restart_history) == 1
                assert restarted.restart_history[0].validator_id == "cayu.task-worker"

                # Replaying the exact request is idempotent even after another worker claims it.
                reclaimed = await store.claim_task("next-worker", query=query, lease_seconds=60)
                assert reclaimed is not None and reclaimed.id == created.id
                replayed = await store.restart_abandoned_task(live_request)
                assert replayed.status is TaskStatus.CLAIMED
                assert replayed.worker_id == "next-worker"
                assert replayed.claim_generation == reclaimed.claim_generation
            finally:
                await _close_stores(backend, app, store, maintenance)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_stale_worker_quiescence_does_not_clobber_replacement_claim(
    backend, sqlite_resources, request, monkeypatch
):
    """If another worker already restarted and claimed the task, the unwinding worker leaves it alone."""

    async def scenario():
        async with sqlite_resources as resources:
            skew = timedelta()
            store, maintenance, _dsn = _open_store(
                backend,
                resources,
                request,
                clock=lambda: datetime.now(UTC) + skew,
            )
            app = CayuApp(task_store=store, enable_logging=False)
            job_type = f"no-clobber-{uuid4().hex[:8]}"
            query = TaskQuery(type=job_type)
            try:
                created = await store.create_task(TaskCreate(type=job_type, restartable=True))
                started = asyncio.Event()
                unwinding = asyncio.Event()
                fence_seen = asyncio.Event()
                release_unwind = asyncio.Event()
                restart_calls: list[str] = []

                original_fence = task_worker._request_task_cancellation_fence
                original_try_restart = task_worker._try_restart_ordinary_task_after_worker_loss

                async def wrapped_fence(*args, **kwargs):
                    result = await original_fence(*args, **kwargs)
                    fence_seen.set()
                    return result

                async def wrapped_try_restart(task_store, task_id, *args, **kwargs):
                    restart_calls.append(task_id)
                    return await original_try_restart(task_store, task_id, *args, **kwargs)

                monkeypatch.setattr(task_worker, "_request_task_cancellation_fence", wrapped_fence)
                monkeypatch.setattr(
                    task_worker,
                    "_try_restart_ordinary_task_after_worker_loss",
                    wrapped_try_restart,
                )

                async def slow_unwind_handler(_app, _task, _worker_id):
                    started.set()
                    try:
                        await asyncio.sleep(60)
                    except asyncio.CancelledError:
                        unwinding.set()
                        await release_unwind.wait()
                        raise

                worker_task = asyncio.create_task(
                    run_task_worker(
                        app,
                        store,
                        slow_unwind_handler,
                        worker_id="old-worker",
                        query=query,
                        lease_seconds=30,
                        reclaim=False,
                        recover_interrupted_handoffs=False,
                    )
                )
                await asyncio.wait_for(started.wait(), 15)
                held = asyncio.Event()
                store.held = held
                await asyncio.sleep(0.3)
                skew = timedelta(seconds=60)
                assert await maintenance.reclaim_expired(query=query) == []
                held.set()

                # Wait until the old worker observed the fence and its handler entered
                # unwind before restarting and claiming under a replacement worker.
                await asyncio.wait_for(unwinding.wait(), 15)
                await asyncio.wait_for(fence_seen.wait(), 15)

                fenced = await store.load_task(created.id)
                assert fenced is not None and fenced.lease_expires_at is not None
                await maintenance.restart_abandoned_task(
                    AbandonedTaskRestartRequest(
                        task_id=fenced.id,
                        original_worker_id="old-worker",
                        original_lease_expires_at=fenced.lease_expires_at,
                        validator_id="external.check",
                        validator_version="1",
                        evidence_id="external-evidence-1",
                    )
                )
                replacement = await maintenance.claim_task(
                    "new-worker", query=query, lease_seconds=60
                )
                assert replacement is not None and replacement.id == created.id
                release_unwind.set()

                with pytest.raises(TaskClaimLost):
                    await asyncio.wait_for(worker_task, 30)

                assert restart_calls == [created.id]
                current = await store.load_task(created.id)
                assert current is not None
                assert current.status is TaskStatus.CLAIMED
                assert current.worker_id == "new-worker"
                assert current.claim_generation == replacement.claim_generation
                assert current.restart_count == 1
            finally:
                await _close_stores(backend, app, store, maintenance)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_timed_out_scheduled_restartable_task_is_not_requeued_on_lease_loss(
    backend, sqlite_resources, request, monkeypatch
):
    """A scheduled restartable task whose hard time limit fired must not requeue if its lease is lost."""

    async def scenario():
        async with sqlite_resources as resources:
            store, maintenance, _dsn = _open_store(backend, resources, request)
            app = CayuApp(task_store=store, enable_logging=False)
            job_type = f"timeout-scheduled-{uuid4().hex[:8]}"
            query = TaskQuery(type=job_type)
            try:
                created = await store.create_task(
                    TaskCreate(
                        task_id=f"{job_type}-0",
                        type=job_type,
                        restartable=True,
                        available_at=datetime.now(UTC) - timedelta(seconds=1),
                        schedule_policy=TaskSchedulePolicy(),
                    )
                )
                fence_recorded = asyncio.Event()
                original_fence = task_worker._request_task_cancellation_fence

                async def wrapped_fence(*args, **kwargs):
                    result = await original_fence(*args, **kwargs)
                    fence_recorded.set()
                    return result

                monkeypatch.setattr(task_worker, "_request_task_cancellation_fence", wrapped_fence)

                async def handler(_app, task, _worker_id):
                    try:
                        await asyncio.sleep(60)
                    except asyncio.CancelledError:
                        limit = current_handler_time_limit()
                        assert limit is not None and limit.cancelled
                        # Lose the lease during timeout cleanup so the drain settles under lease loss.
                        store.error_by_task[task.id] = TaskClaimLost("lost during timeout cleanup")
                        await asyncio.wait_for(fence_recorded.wait(), 15)
                        raise

                with pytest.raises(TaskClaimLost):
                    await asyncio.wait_for(
                        run_task_worker(
                            app,
                            store,
                            handler,
                            worker_id="owner",
                            query=query,
                            lease_seconds=3,
                            execution_timeout_s=0.3,
                            execution_grace_s=0.1,
                            reclaim=False,
                            recover_interrupted_handoffs=False,
                        ),
                        30,
                    )

                task = await store.load_task(created.id)
                assert task is not None
                assert task.status is TaskStatus.CANCELLED, (task.status, task.error)
                assert task.restart_count == 0
                assert task.restart_history == ()
            finally:
                await _close_stores(backend, app, store, maintenance)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_scheduled_restartable_task_with_unknown_local_execution_is_not_requeued(
    backend, sqlite_resources, request
):
    """A scheduled restartable task with an unknown local execution outcome must not requeue."""

    async def scenario():
        async with sqlite_resources as resources:
            store, maintenance, _dsn = _open_store(backend, resources, request)
            app = CayuApp(task_store=store, enable_logging=False)
            job_type = f"scheduled-unknown-local-{uuid4().hex[:8]}"
            query = TaskQuery(type=job_type)
            try:
                created = await store.create_task(
                    TaskCreate(
                        task_id=f"{job_type}-0",
                        type=job_type,
                        restartable=True,
                        available_at=datetime.now(UTC) - timedelta(seconds=1),
                        schedule_policy=TaskSchedulePolicy(),
                    )
                )
                direct_blocked = asyncio.Event()

                async def handler(worker_app, task, worker_id):
                    authority = build_local_execution_attempt_authority(
                        app=worker_app,
                        task=task,
                        worker_id=worker_id,
                        request=LocalExecutionAttemptRequest(
                            effect_lineage_id="effect",
                            argv=("job",),
                        ),
                    )
                    await store.prepare_local_execution_attempt(authority)
                    start = _start(authority, root=True)
                    await store.start_local_execution_attempt(start)
                    receipt = _receipt(
                        start, outcome=LocalExecutionAttemptEffectOutcome.OUTCOME_UNKNOWN
                    )
                    record = await store.settle_local_execution_attempt(
                        _settlement(authority, receipt)
                    )
                    assert not record.retry_admissible
                    # Fence and check direct restart refusal on a scheduled task too.
                    fenced = await store.request_claimed_task_cancellation(
                        task.id,
                        worker_id,
                        error={"code": "task_worker_lease_authority_lost"},
                        claim_generation=task.claim_generation,
                    )
                    assert fenced.lease_expires_at is not None
                    with pytest.raises(TaskTerminalizationConflict):
                        await store.restart_abandoned_task(
                            AbandonedTaskRestartRequest(
                                task_id=fenced.id,
                                original_worker_id=worker_id,
                                original_lease_expires_at=fenced.lease_expires_at,
                                claim_generation=fenced.claim_generation,
                                validator_id="cayu.task-worker",
                                validator_version="1",
                                evidence_id="direct-scheduled-unknown",
                            )
                        )
                    direct_blocked.set()
                    store.error_by_task[task.id] = TaskClaimLost("lost after unknown effect")
                    await asyncio.sleep(60)

                with pytest.raises(TaskClaimLost):
                    await asyncio.wait_for(
                        run_task_worker(
                            app,
                            store,
                            handler,
                            worker_id="owner",
                            query=query,
                            lease_seconds=3,
                            reclaim=False,
                            recover_interrupted_handoffs=False,
                        ),
                        30,
                    )

                assert direct_blocked.is_set()
                task = await store.load_task(created.id)
                assert task is not None
                assert task.status is TaskStatus.CANCELLED, (task.status, task.error)
                assert task.restart_count == 0
                assert task.restart_history == ()
                assert fenced_by_worker_loss(task)
            finally:
                await _close_stores(backend, app, store, maintenance)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_ordinary_cancellation_reconciliation_refuses_live_lease_even_with_claim_generation(
    backend, sqlite_resources, request
):
    """Supplying claim_generation must not let ordinary reconciliations bypass a live lease."""

    async def scenario():
        async with sqlite_resources as resources:
            store, maintenance, _dsn = _open_store(backend, resources, request)
            app = CayuApp(task_store=store, enable_logging=False)
            job_type = f"live-reconcile-refused-{uuid4().hex[:8]}"
            query = TaskQuery(type=job_type)
            try:
                # Case 1: Explicitly cancelled non-restartable task with EFFECT_COMPLETED.
                await store.create_task(TaskCreate(type=job_type, restartable=False))
                claimed = await store.claim_task("owner", query=query, lease_seconds=600)
                assert claimed is not None and claimed.lease_expires_at is not None
                await store.mark_claimed_task_execution_started(
                    claimed.id, "owner", claim_generation=claimed.claim_generation
                )
                fenced = await store.cancel_task(claimed.id)
                assert fenced.lease_expires_at is not None
                assert isinstance(fenced.status_payload, dict)
                requested_at = datetime.fromisoformat(fenced.status_payload["event"]["occurred_at"])
                key = fenced.status_payload["terminalization_idempotency_key"]

                operator_request = TaskCancellationReconciliationRequest(
                    task_id=fenced.id,
                    original_worker_id="owner",
                    original_lease_expires_at=fenced.lease_expires_at,
                    claim_generation=fenced.claim_generation,
                    cancellation_requested_at=requested_at,
                    cancellation_idempotency_key=key,
                    reconciliation_idempotency_key=f"op-live-{uuid4().hex[:8]}",
                    reconciliation_requested_at=requested_at,
                    reconciled_by=ResolutionActor(
                        subject="operator:audit",
                        source=ResolutionActorSource.SYSTEM,
                    ),
                    evidence=TaskCancellationReconciliationEvidence(
                        outcome=TaskCancellationReconciliationOutcome.EFFECT_COMPLETED,
                        validator_id="operator.audit",
                        validator_version="1",
                        evidence_id="external-receipt-1",
                        evidence_sha256=sha256(b"external-receipt-1").hexdigest(),
                        validated_at=requested_at,
                    ),
                )
                with pytest.raises(
                    TaskCancellationReconciliationConflict,
                    match="owner lease is still active",
                ):
                    await store.reconcile_task_cancellation(operator_request)

                still_claimed = await store.load_task(fenced.id)
                assert still_claimed is not None
                assert still_claimed.status is TaskStatus.CLAIMED
                assert still_claimed.worker_id == "owner"

                # Case 2: Worker-loss-fenced restartable task with an external validator.
                await store.create_task(TaskCreate(type=job_type, restartable=True))
                claimed2 = await store.claim_task("owner", query=query, lease_seconds=600)
                assert claimed2 is not None and claimed2.lease_expires_at is not None
                await store.mark_claimed_task_execution_started(
                    claimed2.id, "owner", claim_generation=claimed2.claim_generation
                )
                fenced2 = await store.request_claimed_task_cancellation(
                    claimed2.id,
                    "owner",
                    error={"code": "task_worker_lease_authority_lost"},
                    claim_generation=claimed2.claim_generation,
                )
                assert fenced2.lease_expires_at is not None
                assert isinstance(fenced2.status_payload, dict)
                requested_at2 = datetime.fromisoformat(
                    fenced2.status_payload["event"]["occurred_at"]
                )
                key2 = fenced2.status_payload["terminalization_idempotency_key"]

                external_request = TaskCancellationReconciliationRequest(
                    task_id=fenced2.id,
                    original_worker_id="owner",
                    original_lease_expires_at=fenced2.lease_expires_at,
                    claim_generation=fenced2.claim_generation,
                    cancellation_requested_at=requested_at2,
                    cancellation_idempotency_key=key2,
                    reconciliation_idempotency_key=f"ext-live-{uuid4().hex[:8]}",
                    reconciliation_requested_at=requested_at2,
                    reconciled_by=ResolutionActor(
                        subject="external-validator",
                        source=ResolutionActorSource.SYSTEM,
                    ),
                    evidence=TaskCancellationReconciliationEvidence(
                        outcome=TaskCancellationReconciliationOutcome.QUIESCENT,
                        validator_id="external.check",
                        validator_version="1",
                        evidence_id="external-check-1",
                        evidence_sha256=sha256(b"external-check-1").hexdigest(),
                        validated_at=requested_at2,
                    ),
                )
                with pytest.raises(
                    TaskCancellationReconciliationConflict,
                    match="owner lease is still active",
                ):
                    await store.reconcile_task_cancellation(external_request)

                still_claimed2 = await store.load_task(fenced2.id)
                assert still_claimed2 is not None
                assert still_claimed2.status is TaskStatus.CLAIMED
                assert still_claimed2.worker_id == "owner"
            finally:
                await _close_stores(backend, app, store, maintenance)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_stalled_restart_limit_callback_is_cancellable_when_worker_is_cancelled(
    backend, sqlite_resources, request
):
    """Cancelling run_task_worker interrupts a stalled async on_restart_limit_reached callback."""

    async def scenario():
        async with sqlite_resources as resources:
            store, maintenance, _dsn = _open_store(backend, resources, request)
            app = CayuApp(task_store=store, enable_logging=False)
            job_type = f"stalled-cap-cb-{uuid4().hex[:8]}"
            query = TaskQuery(type=job_type)
            try:
                created = await store.create_task(
                    TaskCreate(type=job_type, restartable=True, max_restarts=0)
                )
                callback_entered = asyncio.Event()
                callback_cancelled = asyncio.Event()

                async def stalled_callback(_task):
                    callback_entered.set()
                    try:
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        callback_cancelled.set()
                        raise

                async def handler(_app, task, _worker_id):
                    store.error_by_task[task.id] = TaskClaimLost("lost at cap")
                    await asyncio.sleep(60)

                worker_task = asyncio.create_task(
                    run_task_worker(
                        app,
                        store,
                        handler,
                        worker_id="owner",
                        query=query,
                        lease_seconds=3,
                        reclaim=False,
                        recover_interrupted_handoffs=False,
                        on_restart_limit_reached=stalled_callback,
                    )
                )
                await asyncio.wait_for(callback_entered.wait(), 15)
                worker_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(worker_task, 5)

                assert callback_cancelled.is_set()
                task = await store.load_task(created.id)
                assert task is not None
                assert task.status is TaskStatus.CANCELLED, (task.status, task.error)
                assert cancelled_at_restart_limit(task)
                assert fenced_by_worker_loss(task)
            finally:
                await _close_stores(backend, app, store, maintenance)

    asyncio.run(scenario())
