"""Late task lease renewals must be rejected when the event loop stalls past the deadline."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import threading
from contextlib import closing
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from cayu.applications import CayuApp
from cayu.runtime._durable_worker_loop import run_durable_lease_heartbeat
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskClaimLost,
    TaskCreate,
    TaskRetryAttemptDisposition,
    TaskRetryAttemptReport,
    TaskRetryBudget,
    TaskRetryPolicy,
    TaskStatus,
    current_task_cancellation,
    run_task_worker,
    worker,
)
from cayu.tasks.dispatch import TaskStoreDispatcher, _DispatchLeaseAuthority
from cayu.tasks.records import Task


def _make_store(backend: str, resources: Any, **kwargs: Any) -> InMemoryTaskStore | SQLiteTaskStore:
    if backend == "sqlite":
        return resources.own(SQLiteTaskStore(resources.path(), **kwargs))
    return InMemoryTaskStore(**kwargs)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_normal_renewal_rejects_post_deadline_acknowledgement_on_blocked_loop(
    backend: str, sqlite_resources: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        async with sqlite_resources as resources:
            store = _make_store(backend, resources)
            await store.create_task(TaskCreate(type="job"))
            claim = await store.claim_task("owner", lease_seconds=30)
            assert claim is not None and claim.lease_expires_at is not None

            now = 100.0
            prior_deadline = 115.0
            authority = worker._TaskLeaseAuthority(
                claim.lease_expires_at,
                claim_generation=claim.claim_generation,
                task_id=claim.id,
                worker_id="owner",
                deadline_monotonic=prior_deadline,
            )
            original_heartbeat = store.heartbeat

            async def blocked_heartbeat(*args: Any, **kwargs: Any) -> Task:
                nonlocal now
                updated = await original_heartbeat(*args, **kwargs)
                # Loop stalled past prior_deadline (115) while remaining before
                # renewed_deadline (renewal_started 100 + 20 = 120).
                now = 117.0
                return updated

            monkeypatch.setattr(store, "heartbeat", blocked_heartbeat)
            monkeypatch.setattr(worker, "monotonic", lambda: now)

            with pytest.raises(TaskClaimLost):
                await worker._renew_task_lease_before_deadline(
                    store,
                    claim.id,
                    "owner",
                    30,
                    lease_authority=authority,
                    claim_deadline_monotonic=prior_deadline,
                    busy_retry=False,
                )
            assert authority.deadline_monotonic == prior_deadline
            assert authority.lease_expires_at == claim.lease_expires_at

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_worker_rejects_post_deadline_first_renewal_on_blocked_loop(
    backend: str, sqlite_resources: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        async with sqlite_resources as resources:
            store = _make_store(backend, resources)
            app = CayuApp(task_store=store, enable_logging=False)
            created = await store.create_task(TaskCreate(type="job"))

            now = 100.0
            renewals = 0
            interrupted = asyncio.Event()
            release_handler = asyncio.Event()
            original_heartbeat = store.heartbeat

            async def stalled_heartbeat(*args: Any, **kwargs: Any) -> Task:
                nonlocal now, renewals
                renewals += 1
                updated = await original_heartbeat(*args, **kwargs)
                # First call is pre-dispatch renewal (deadline = 100 + 20 = 120);
                # second is the first periodic renewal at 101 (renewed_deadline = 121,
                # busy_retry=False). Advance past prior deadline (120) while staying
                # below renewed_deadline (121).
                if renewals == 2:
                    now = 120.5
                return updated

            async def fast_wait(seconds: float, stop: asyncio.Event) -> bool:
                nonlocal now
                if stop.is_set():
                    return True
                now += seconds
                await asyncio.sleep(0)
                return stop.is_set()

            async def handler(_app: CayuApp, _task: Task, _worker_id: str) -> None:
                try:
                    await release_handler.wait()
                except asyncio.CancelledError:
                    interrupted.set()
                    raise

            monkeypatch.setattr(store, "heartbeat", stalled_heartbeat)
            monkeypatch.setattr(worker, "monotonic", lambda: now)
            monkeypatch.setattr(worker, "_wait_or_stop", fast_wait)
            worker_task = asyncio.create_task(
                run_task_worker(
                    app,
                    store,
                    handler,
                    worker_id="owner",
                    lease_seconds=30,
                    max_tasks=1,
                    reclaim=False,
                    recover_interrupted_handoffs=False,
                    execution_grace_s=60,
                )
            )
            try:
                done, _ = await asyncio.wait({worker_task}, timeout=1.5)
                assert done, "worker did not stop after post-deadline first renewal"
                with pytest.raises(TaskClaimLost):
                    worker_task.result()
                assert interrupted.is_set()
                assert renewals == 2
                loaded = await store.load_task(created.id)
                assert loaded is not None and loaded.status is TaskStatus.CANCELLED
            finally:
                release_handler.set()
                if not worker_task.done():
                    worker_task.cancel()
                    await asyncio.gather(worker_task, return_exceptions=True)
                await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 15))


def test_sqlite_first_renewal_contention_past_deadline_is_rejected(
    sqlite_resources: Any,
) -> None:
    async def scenario() -> None:
        async with sqlite_resources as resources:
            store = resources.own(SQLiteTaskStore(resources.path()))
            # Let SQLite wait past the 3s lease before succeeding on BEGIN IMMEDIATE.
            store._connection.execute("PRAGMA busy_timeout = 5000")
            await store.create_task(TaskCreate(type="job"))
            claim = await store.claim_task("owner", lease_seconds=3)
            assert claim is not None and claim.lease_expires_at is not None

            prior_deadline = worker.monotonic() + 1.0
            authority = worker._TaskLeaseAuthority(
                claim.lease_expires_at,
                claim_generation=claim.claim_generation,
                task_id=claim.id,
                worker_id="owner",
                deadline_monotonic=prior_deadline,
            )
            lock_held = threading.Event()
            release_lock = threading.Event()

            def hold_writer() -> None:
                with closing(sqlite3.connect(store.path)) as writer:
                    writer.execute("BEGIN IMMEDIATE")
                    lock_held.set()
                    release_lock.wait(timeout=5.0)
                    writer.rollback()

            thread = resources.thread(hold_writer)
            thread.start()
            assert lock_held.wait(timeout=5.0)

            def release_after_deadline() -> None:
                while worker.monotonic() < prior_deadline + 0.15:
                    threading.Event().wait(0.02)
                release_lock.set()

            releaser = resources.thread(release_after_deadline)
            releaser.start()
            try:
                with pytest.raises(TaskClaimLost):
                    await worker._renew_task_lease_before_deadline(
                        store,
                        claim.id,
                        "owner",
                        3,
                        lease_authority=authority,
                        claim_deadline_monotonic=prior_deadline,
                        busy_retry=False,
                    )
                assert authority.deadline_monotonic == prior_deadline
                assert authority.lease_expires_at == claim.lease_expires_at
            finally:
                release_lock.set()
                thread.join(timeout=5.0)
                releaser.join(timeout=5.0)

    asyncio.run(asyncio.wait_for(scenario(), 15))


def test_deadline_expired_before_renewal_starts_does_not_call_heartbeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        # 1. run_durable_lease_heartbeat skips heartbeat() if wait() stalled past deadline.
        now = 10.0
        heartbeat_calls = 0

        async def stalled_wait(_seconds: float, _stop: asyncio.Event | None) -> bool:
            nonlocal now
            now = 20.0
            return False

        async def unexpected_heartbeat() -> None:
            nonlocal heartbeat_calls
            heartbeat_calls += 1

        with pytest.raises(TaskClaimLost, match="expired"):
            await run_durable_lease_heartbeat(
                unexpected_heartbeat,
                lease_seconds=10,
                stop=asyncio.Event(),
                stopped_outcome="stopped",
                wait=stalled_wait,
                lease_deadline=lambda: 20.0,
                deadline_failure=lambda: TaskClaimLost("expired"),
                clock=lambda: now,
            )
        assert heartbeat_calls == 0

        # 2. _renew_task_lease_before_deadline skips store.heartbeat when lock wait
        # pushes renewal_started >= claim_deadline_monotonic (busy_retry=False).
        store = InMemoryTaskStore()
        await store.create_task(TaskCreate(type="job"))
        claim = await store.claim_task("owner", lease_seconds=30)
        assert claim is not None and claim.lease_expires_at is not None

        worker_now = 10.0
        prior_deadline = 20.0
        store_heartbeats = 0
        authority = worker._TaskLeaseAuthority(
            claim.lease_expires_at,
            claim_generation=claim.claim_generation,
            task_id=claim.id,
            worker_id="owner",
            deadline_monotonic=prior_deadline,
        )

        async def fail_if_called(*args: Any, **kwargs: Any) -> Task:
            nonlocal store_heartbeats
            store_heartbeats += 1
            raise AssertionError("heartbeat must not be called after deadline")

        monkeypatch.setattr(store, "heartbeat", fail_if_called)
        monkeypatch.setattr(worker, "monotonic", lambda: worker_now)

        await authority.lock.acquire()

        async def release_lock_late() -> None:
            nonlocal worker_now
            await asyncio.sleep(0)
            worker_now = 20.0
            authority.lock.release()

        releaser = asyncio.create_task(release_lock_late())
        try:
            with pytest.raises(TaskClaimLost):
                await worker._renew_task_lease_before_deadline(
                    store,
                    claim.id,
                    "owner",
                    30,
                    lease_authority=authority,
                    claim_deadline_monotonic=prior_deadline,
                    busy_retry=False,
                )
        finally:
            await releaser
        assert store_heartbeats == 0
        assert authority.deadline_monotonic == prior_deadline
        assert authority.lease_expires_at == claim.lease_expires_at

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize("phase", ["event_deadline", "retry_deadline"])
def test_inspect_heartbeat_rejects_post_deadline_completion(
    phase: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        created = await store.create_task(
            TaskCreate(
                type="job",
                retry_policy=(
                    TaskRetryPolicy(max_attempts=2, max_elapsed_seconds=1.0)
                    if phase == "retry_deadline"
                    else None
                ),
            )
        )
        claim = await store.claim_task("owner", lease_seconds=30)
        assert claim is not None and claim.lease_expires_at is not None

        now = 100.0
        authority = worker._TaskLeaseAuthority(
            claim.lease_expires_at,
            claim_generation=claim.claim_generation,
            task_id=claim.id,
            worker_id="owner",
            deadline_monotonic=120.0,
        )

        async def fast_wait(seconds: float, stop: asyncio.Event) -> bool:
            nonlocal now
            now += seconds
            return stop.is_set()

        if phase == "event_deadline":
            await store.mark_claimed_task_execution_started(
                created.id, "owner", claim_generation=claim.claim_generation
            )
            cancelled = await store.cancel_task(created.id, {"code": "operator"})

            async def slow_enforce(_task_store: Any, _task: Task) -> Task:
                nonlocal now
                # After heartbeat renewed to 101 + 30 = 131, advance past it.
                now = 132.0
                return cancelled

            monkeypatch.setattr(worker, "enforce_task_event_deadline", slow_enforce)
        else:

            async def slow_retry_elapsed(
                _task_id: str, _worker_id: str, *, claim_generation: int | None = None
            ) -> bool:
                nonlocal now
                del claim_generation
                now = 132.0
                return True

            monkeypatch.setattr(store, "task_retry_deadline_elapsed", slow_retry_elapsed)

        monkeypatch.setattr(worker, "monotonic", lambda: now)
        monkeypatch.setattr(worker, "_wait_or_stop", fast_wait)

        with pytest.raises(TaskClaimLost):
            await worker._heartbeat_until(
                store,
                claim.id,
                "owner",
                30,
                asyncio.Event(),
                lease_authority=authority,
                claim_deadline_monotonic=authority.deadline_monotonic,
                enforce_retry_deadline=(phase == "retry_deadline"),
            )

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("mode", ["ordinary_cancel", "retry_cancel", "retry_elapsed"])
def test_quiescence_drain_rejects_post_deadline_renewal_and_settles_cleanly(
    backend: str,
    mode: str,
    sqlite_resources: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        async with sqlite_resources as resources:
            store_now = [datetime(2026, 1, 1, tzinfo=UTC)]
            store = _make_store(
                backend,
                resources,
                clock=lambda: store_now[0],
                ownership_clock=lambda: store_now[0],
            )
            app = CayuApp(task_store=store, enable_logging=False)
            policy = (
                TaskRetryPolicy(
                    max_attempts=2,
                    max_elapsed_seconds=1.0 if mode == "retry_elapsed" else None,
                )
                if mode != "ordinary_cancel"
                else None
            )
            created = await store.create_task(
                TaskCreate(
                    type="job",
                    retry_policy=policy,
                    retry_budget=(
                        TaskRetryBudget(max_elapsed_seconds=None)
                        if mode == "retry_elapsed"
                        else None
                    ),
                )
            )

            now = 100.0
            in_drain = False
            drain_renewals = 0
            handler_started = asyncio.Event()
            handler_interrupted = asyncio.Event()
            drain_entered = asyncio.Event()
            release_handler = asyncio.Event()
            recorded_deadline_before_late: list[float | None] = []
            recorded_expiry_before_late: list[datetime | None] = []
            captured_authority: list[worker._TaskLeaseAuthority] = []

            original_heartbeat = store.heartbeat
            original_quiesce = worker._quiesce_task_retry_handler_before_terminalization

            async def wrapped_quiesce(*args: Any, **kwargs: Any) -> Any:
                nonlocal in_drain
                in_drain = True
                authority = args[6] if len(args) > 6 else kwargs["lease_authority"]
                captured_authority.append(authority)
                drain_entered.set()
                return await original_quiesce(*args, **kwargs)

            async def stalled_drain_heartbeat(*args: Any, **kwargs: Any) -> Task:
                nonlocal now, drain_renewals
                if in_drain:
                    drain_renewals += 1
                    authority = captured_authority[0]
                    recorded_deadline_before_late.append(authority.deadline_monotonic)
                    recorded_expiry_before_late.append(authority.lease_expires_at)
                    updated = await original_heartbeat(*args, **kwargs)
                    assert authority.deadline_monotonic is not None
                    # Advance past the prior deadline while staying below renewed_deadline.
                    now = authority.deadline_monotonic + 0.25
                    return updated
                return await original_heartbeat(*args, **kwargs)

            async def fast_wait(seconds: float, stop: asyncio.Event) -> bool:
                nonlocal now
                if stop.is_set():
                    return True
                await asyncio.sleep(0.01)
                if stop.is_set():
                    return True
                now += seconds
                return False

            async def handler(_app: CayuApp, _task: Task, _worker_id: str) -> Any:
                handler_started.set()
                try:
                    await release_handler.wait()
                except asyncio.CancelledError:
                    handler_interrupted.set()
                    if mode != "ordinary_cancel":
                        return TaskRetryAttemptReport(
                            idempotency_key="cancelled-during-drain",
                            disposition=TaskRetryAttemptDisposition.CANCELLED,
                            error={"code": "worker_lost"},
                            token_count=3,
                            estimated_cost=Decimal("0.01"),
                        )
                    raise
                return {}

            monkeypatch.setattr(
                worker,
                "_quiesce_task_retry_handler_before_terminalization",
                wrapped_quiesce,
            )
            monkeypatch.setattr(store, "heartbeat", stalled_drain_heartbeat)
            monkeypatch.setattr(worker, "monotonic", lambda: now)
            monkeypatch.setattr(worker, "_wait_or_stop", fast_wait)

            worker_task = asyncio.create_task(
                run_task_worker(
                    app,
                    store,
                    handler,
                    worker_id="owner",
                    lease_seconds=3,
                    max_tasks=1,
                    poll_interval_s=0.01,
                    reclaim=False,
                    recover_interrupted_handoffs=False,
                    interrupt_on_cancel=True,
                    execution_grace_s=60,
                )
            )
            try:
                await asyncio.wait_for(handler_started.wait(), 5)
                if mode == "retry_elapsed":
                    store_now[0] += timedelta(seconds=2)
                else:
                    await store.cancel_task(created.id, {"code": "operator"})
                await asyncio.wait_for(drain_entered.wait(), 5)
                done, _ = await asyncio.wait({worker_task}, timeout=2.0)
                assert done, "worker did not stop after post-deadline renewal during drain"
                with pytest.raises(TaskClaimLost):
                    worker_task.result()
                assert handler_interrupted.is_set()
                assert drain_renewals == 1
                authority = captured_authority[0]
                assert authority.deadline_monotonic == recorded_deadline_before_late[0]
                assert authority.lease_expires_at == recorded_expiry_before_late[0]
                loaded = await store.load_task(created.id)
                assert loaded is not None and loaded.status is TaskStatus.CANCELLED
            finally:
                release_handler.set()
                if not worker_task.done():
                    worker_task.cancel()
                    await asyncio.gather(worker_task, return_exceptions=True)
                await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize("case", ["opt_out", "already_interrupted"])
def test_quiescence_drain_lease_loss_respects_interrupt_opt_out_and_single_cancel(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        app = CayuApp(task_store=store, enable_logging=False)
        created = await store.create_task(TaskCreate(type="job"))

        now = 100.0
        in_drain = False
        drain_entered = asyncio.Event()
        handler_started = asyncio.Event()
        in_cleanup = asyncio.Event()
        allow_finish = asyncio.Event()
        lease_lost_in_drain = asyncio.Event()
        cancel_count = 0
        captured_authority: list[worker._TaskLeaseAuthority] = []

        original_heartbeat = store.heartbeat
        original_quiesce = worker._quiesce_task_retry_handler_before_terminalization

        async def wrapped_quiesce(*args: Any, **kwargs: Any) -> Any:
            nonlocal in_drain
            in_drain = True
            authority = args[6] if len(args) > 6 else kwargs["lease_authority"]
            captured_authority.append(authority)
            drain_entered.set()
            return await original_quiesce(*args, **kwargs)

        async def stalled_drain_heartbeat(*args: Any, **kwargs: Any) -> Task:
            nonlocal now
            if in_drain:
                if case == "already_interrupted":
                    await in_cleanup.wait()
                updated = await original_heartbeat(*args, **kwargs)
                authority = captured_authority[0]
                assert authority.deadline_monotonic is not None
                now = authority.deadline_monotonic + 0.25
                lease_lost_in_drain.set()
                return updated
            return await original_heartbeat(*args, **kwargs)

        async def fast_wait(seconds: float, stop: asyncio.Event) -> bool:
            nonlocal now
            if stop.is_set():
                return True
            await asyncio.sleep(0.01)
            if stop.is_set():
                return True
            now += seconds
            return False

        async def handler(_app: CayuApp, _task: Task, _worker_id: str) -> None:
            nonlocal cancel_count
            signal = current_task_cancellation()
            assert signal is not None
            handler_started.set()
            if case == "opt_out":
                try:
                    await signal.wait()
                    await allow_finish.wait()
                except asyncio.CancelledError:
                    cancel_count += 1
                    raise
                return
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancel_count += 1
                in_cleanup.set()
                try:
                    await allow_finish.wait()
                except asyncio.CancelledError:
                    cancel_count += 1
                    raise
                raise

        monkeypatch.setattr(
            worker, "_quiesce_task_retry_handler_before_terminalization", wrapped_quiesce
        )
        monkeypatch.setattr(store, "heartbeat", stalled_drain_heartbeat)
        monkeypatch.setattr(worker, "monotonic", lambda: now)
        monkeypatch.setattr(worker, "_wait_or_stop", fast_wait)

        worker_task = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handler,
                worker_id="owner",
                lease_seconds=3,
                max_tasks=1,
                poll_interval_s=0.01,
                reclaim=False,
                recover_interrupted_handoffs=False,
                interrupt_on_cancel=(case == "already_interrupted"),
                execution_grace_s=0.05,
            )
        )
        try:
            await asyncio.wait_for(handler_started.wait(), 5)
            await store.cancel_task(created.id, {"code": "operator"})
            await asyncio.wait_for(drain_entered.wait(), 5)
            await asyncio.wait_for(lease_lost_in_drain.wait(), 5)
            # Give the event loop a few turns to deliver any spurious cancellation.
            for _ in range(5):
                await asyncio.sleep(0.01)
            allow_finish.set()
            done, _ = await asyncio.wait({worker_task}, timeout=2.0)
            assert done, "worker did not finish after drain lease loss"
            with pytest.raises(TaskClaimLost):
                worker_task.result()
            expected_cancels = 0 if case == "opt_out" else 1
            assert cancel_count == expected_cancels
            loaded = await store.load_task(created.id)
            assert loaded is not None and loaded.status is TaskStatus.CANCELLED
        finally:
            in_cleanup.set()
            allow_finish.set()
            if not worker_task.done():
                worker_task.cancel()
                await asyncio.gather(worker_task, return_exceptions=True)
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 15))


def test_quiescence_drain_exits_promptly_when_handler_stops_during_hung_heartbeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        await store.create_task(TaskCreate(type="job"))
        claim = await store.claim_task("owner", lease_seconds=30)
        assert claim is not None and claim.lease_expires_at is not None

        heartbeat_started = asyncio.Event()
        release_heartbeat = asyncio.Event()
        release_handler = asyncio.Event()

        async def hung_heartbeat(*args: Any, **kwargs: Any) -> Task:
            del args, kwargs
            heartbeat_started.set()
            await release_heartbeat.wait()
            return claim

        async def fast_wait(_seconds: float, stop: asyncio.Event) -> bool:
            if stop.is_set():
                return True
            await asyncio.sleep(0)
            return stop.is_set()

        monkeypatch.setattr(store, "heartbeat", hung_heartbeat)
        monkeypatch.setattr(worker, "_wait_or_stop", fast_wait)

        authority = worker._TaskLeaseAuthority(
            claim.lease_expires_at,
            claim_generation=claim.claim_generation,
            task_id=claim.id,
            worker_id="owner",
            deadline_monotonic=worker.monotonic() + 0.25,
        )
        handler_task = asyncio.create_task(release_handler.wait())
        quiesce_task = asyncio.create_task(
            worker._quiesce_task_retry_handler_before_terminalization(
                store,
                claim.id,
                "owner",
                30,
                handler_task,
                cancellation_baseline=0,
                lease_authority=authority,
            )
        )
        try:
            await asyncio.wait_for(heartbeat_started.wait(), 5)
            before_count = len(worker._ABANDONED_TASK_LEASE_OPERATIONS)
            release_handler.set()
            with pytest.raises(TaskClaimLost):
                await asyncio.wait_for(quiesce_task, 2)
            assert len(worker._ABANDONED_TASK_LEASE_OPERATIONS) > before_count
        finally:
            release_handler.set()
            release_heartbeat.set()
            if not quiesce_task.done():
                quiesce_task.cancel()
            await asyncio.gather(quiesce_task, handler_task, return_exceptions=True)
            # Let retained abandoned heartbeat finish cleanly.
            await asyncio.sleep(0.02)

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_store_committed_late_renewal_crash_boundary_reclaims_safely(
    backend: str, sqlite_resources: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        async with sqlite_resources as resources:
            store_now = [datetime(2026, 1, 1, tzinfo=UTC)]
            store = _make_store(
                backend,
                resources,
                clock=lambda: store_now[0],
                ownership_clock=lambda: store_now[0],
            )
            created = await store.create_task(TaskCreate(type="job"))
            claim = await store.claim_task("owner-1", lease_seconds=30)
            assert claim is not None and claim.lease_expires_at is not None
            await store.mark_claimed_task_execution_started(
                created.id, "owner-1", claim_generation=claim.claim_generation
            )

            now = 100.0
            prior_deadline = 115.0
            authority = worker._TaskLeaseAuthority(
                claim.lease_expires_at,
                claim_generation=claim.claim_generation,
                task_id=claim.id,
                worker_id="owner-1",
                deadline_monotonic=prior_deadline,
            )
            original_heartbeat = store.heartbeat

            async def committed_late_heartbeat(*args: Any, **kwargs: Any) -> Task:
                nonlocal now
                store_now[0] += timedelta(seconds=10)
                updated = await original_heartbeat(*args, **kwargs)
                now = 117.0
                return updated

            monkeypatch.setattr(store, "heartbeat", committed_late_heartbeat)
            monkeypatch.setattr(worker, "monotonic", lambda: now)

            # Worker rejects the late renewal locally even though the store committed it.
            with pytest.raises(TaskClaimLost):
                await worker._renew_task_lease_before_deadline(
                    store,
                    claim.id,
                    "owner-1",
                    30,
                    lease_authority=authority,
                    claim_deadline_monotonic=prior_deadline,
                    busy_retry=False,
                )
            # Simulate worker process death before fencing: stored lease was extended,
            # so another worker cannot claim it while that lease is live.
            loaded = await store.load_task(created.id)
            assert loaded is not None and loaded.lease_expires_at is not None
            assert loaded.lease_expires_at > claim.lease_expires_at
            assert len(await store.reclaim_expired()) == 0
            assert await store.claim_task("owner-2") is None

            # Once the committed stored lease expires, reclaim fences the started task
            # as cancellation_requested and prevents duplicate execution.
            store_now[0] = loaded.lease_expires_at + timedelta(seconds=1)
            reclaimed = await store.reclaim_expired()
            assert reclaimed == []
            fenced = await store.load_task(created.id)
            assert fenced is not None
            assert fenced.status_reason == "cancellation_requested"
            assert await store.claim_task("owner-2") is None

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize("case", ["post_wait", "pre_call"])
def test_dispatcher_heartbeat_rejects_post_deadline_acknowledgement_on_blocked_loop(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        app = CayuApp(task_store=store, enable_logging=False)
        try:
            await store.create_task(TaskCreate(type="job"))
            claim = await store.claim_task("dispatch-worker", lease_seconds=30)
            assert claim is not None and claim.lease_expires_at is not None

            dispatcher = TaskStoreDispatcher(store, lease_seconds=30)
            authority = _DispatchLeaseAuthority(
                claim.lease_expires_at,
                claim_generation=claim.claim_generation,
            )

            stop = asyncio.Event()
            loop = asyncio.get_running_loop()
            started = loop.time()
            now = started
            prior_deadline = started + 15.0
            calls = 0
            original_heartbeat = store.heartbeat

            async def wrapped_heartbeat(*args: Any, **kwargs: Any) -> Task:
                nonlocal now, calls
                calls += 1
                updated = await original_heartbeat(*args, **kwargs)
                if case == "pre_call" or calls > 1:
                    stop.set()
                    return updated
                now = started + 17.0
                return updated

            async def fast_wait(seconds: float, stop: asyncio.Event | None) -> bool:
                nonlocal now
                if stop is not None and stop.is_set():
                    return True
                now += seconds
                return False

            monkeypatch.setattr(loop, "time", lambda: now)
            monkeypatch.setattr(store, "heartbeat", wrapped_heartbeat)
            monkeypatch.setattr(
                "cayu.tasks.dispatch.run_durable_lease_heartbeat",
                lambda heartbeat, **kwargs: run_durable_lease_heartbeat(
                    heartbeat, wait=fast_wait, **kwargs
                ),
            )

            if case == "pre_call":
                await authority.lock.acquire()

                async def release_late() -> None:
                    nonlocal now
                    await asyncio.sleep(0)
                    now = prior_deadline
                    authority.lock.release()

                releaser = asyncio.create_task(release_late())
            else:
                releaser = None

            try:
                with pytest.raises(TaskClaimLost):
                    await dispatcher._heartbeat(
                        claim.id,
                        "dispatch-worker",
                        app,
                        stop,
                        claim_deadline_monotonic=prior_deadline,
                        lease_authority=authority,
                    )
            finally:
                if releaser is not None:
                    await releaser
            assert authority.lease_expires_at == claim.lease_expires_at
            assert calls == (0 if case == "pre_call" else 1)
        finally:
            await app.aclose()

    # This timeout is on the loop's clock too, so it is longer than what the scenario adds to it.
    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("retry_series", [False, True])
def test_quiescence_drain_lease_loss_with_expired_store_lease_reconciles_cancelled(
    backend: str,
    retry_series: bool,
    sqlite_resources: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        async with sqlite_resources as resources:
            store_now = [datetime(2026, 1, 1, tzinfo=UTC)]
            store = _make_store(
                backend,
                resources,
                clock=lambda: store_now[0],
                ownership_clock=lambda: store_now[0],
            )
            app = CayuApp(task_store=store, enable_logging=False)
            created = await store.create_task(
                TaskCreate(
                    type="job",
                    retry_policy=TaskRetryPolicy(max_attempts=2) if retry_series else None,
                )
            )

            now = 100.0
            in_drain = False
            handler_started = asyncio.Event()
            drain_entered = asyncio.Event()
            release_handler = asyncio.Event()
            captured_authority: list[worker._TaskLeaseAuthority] = []

            original_heartbeat = store.heartbeat
            original_quiesce = worker._quiesce_task_retry_handler_before_terminalization

            async def wrapped_quiesce(*args: Any, **kwargs: Any) -> Any:
                nonlocal in_drain
                in_drain = True
                authority = args[6] if len(args) > 6 else kwargs["lease_authority"]
                captured_authority.append(authority)
                drain_entered.set()
                return await original_quiesce(*args, **kwargs)

            async def expired_drain_heartbeat(*args: Any, **kwargs: Any) -> Task:
                nonlocal now
                if in_drain:
                    authority = captured_authority[0]
                    assert authority.deadline_monotonic is not None
                    # Expire the store lease before the drain renewal runs, simulating
                    # a worker whose lease lapsed during cancellation drain.
                    store_now[0] += timedelta(seconds=10)
                    now = authority.deadline_monotonic + 0.5
                    return await original_heartbeat(*args, **kwargs)
                return await original_heartbeat(*args, **kwargs)

            async def fast_wait(seconds: float, stop: asyncio.Event) -> bool:
                nonlocal now
                if stop.is_set():
                    return True
                await asyncio.sleep(0.01)
                if stop.is_set():
                    return True
                now += seconds
                return False

            async def handler(_app: CayuApp, _task: Task, _worker_id: str) -> Any:
                handler_started.set()
                try:
                    await release_handler.wait()
                except asyncio.CancelledError:
                    if retry_series:
                        return TaskRetryAttemptReport(
                            idempotency_key="expired-drain-cancel",
                            disposition=TaskRetryAttemptDisposition.CANCELLED,
                            error={"code": "worker_lost"},
                        )
                    raise
                return {}

            monkeypatch.setattr(
                worker,
                "_quiesce_task_retry_handler_before_terminalization",
                wrapped_quiesce,
            )
            monkeypatch.setattr(store, "heartbeat", expired_drain_heartbeat)
            monkeypatch.setattr(worker, "monotonic", lambda: now)
            monkeypatch.setattr(worker, "_wait_or_stop", fast_wait)

            worker_task = asyncio.create_task(
                run_task_worker(
                    app,
                    store,
                    handler,
                    worker_id="owner",
                    lease_seconds=3,
                    max_tasks=1,
                    poll_interval_s=0.01,
                    reclaim=False,
                    recover_interrupted_handoffs=False,
                    interrupt_on_cancel=True,
                    execution_grace_s=60,
                )
            )
            try:
                await asyncio.wait_for(handler_started.wait(), 5)
                await store.cancel_task(created.id, {"code": "operator"})
                await asyncio.wait_for(drain_entered.wait(), 5)
                done, _ = await asyncio.wait({worker_task}, timeout=2.0)
                assert done, "worker did not settle expired drain lease loss"
                with pytest.raises(TaskClaimLost):
                    worker_task.result()
                loaded = await store.load_task(created.id)
                assert loaded is not None and loaded.status is TaskStatus.CANCELLED
            finally:
                release_handler.set()
                if not worker_task.done():
                    worker_task.cancel()
                    await asyncio.gather(worker_task, return_exceptions=True)
                await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize("prior_cancel", [False, True])
def test_owner_cancellation_during_quiescence_drain_heartbeat_join_still_settles(
    prior_cancel: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        settlement_started = asyncio.Event()
        settlement_finished = asyncio.Event()

        class SlowTerminalizeStore(InMemoryTaskStore):
            verified_work_mutations_are_cancellation_quiescent = True

            async def terminalize_task(self, request: Any) -> Any:
                settlement_started.set()
                await asyncio.sleep(0.02)
                result = await super().terminalize_task(request)
                settlement_finished.set()
                return result

        store = SlowTerminalizeStore()
        app = CayuApp(task_store=store, enable_logging=False)
        created = await store.create_task(TaskCreate(type="job", restartable=False))

        handler_started = asyncio.Event()
        drain_heartbeat_waiting = asyncio.Event()
        release_handler = asyncio.Event()
        cancel_during_join_started = asyncio.Event()
        release_drain_heartbeat_exit = asyncio.Event()

        original_heartbeat_until = worker._heartbeat_until
        original_quiesce = worker._quiesce_task_retry_handler_before_terminalization
        quiesce_exit_state: list[tuple[int, bool]] = []
        heartbeat_calls = 0

        async def wrapped_quiesce(*args: Any, **kwargs: Any) -> Any:
            result = await original_quiesce(*args, **kwargs)
            current = asyncio.current_task()
            assert current is not None
            quiesce_exit_state.append(
                (current.cancelling(), getattr(current, "_must_cancel", False) is True)
            )
            return result

        async def wrapped_heartbeat_until(*args: Any, **kwargs: Any) -> Any:
            nonlocal heartbeat_calls
            heartbeat_calls += 1
            if heartbeat_calls == 2:
                # Delay drain heartbeat exit after stop_drain_heartbeat is set so owner
                # cancellation arrives while finally: is joining drain_heartbeat.
                stop_event = args[4]
                drain_heartbeat_waiting.set()
                await stop_event.wait()
                cancel_during_join_started.set()
                await release_drain_heartbeat_exit.wait()
                return worker._TaskHeartbeatOutcome.STOPPED
            return await original_heartbeat_until(*args, **kwargs)

        async def handler(_app: CayuApp, _task: Task, _worker_id: str) -> None:
            signal = current_task_cancellation()
            assert signal is not None
            handler_started.set()
            await signal.wait()
            await release_handler.wait()

        monkeypatch.setattr(worker, "_heartbeat_until", wrapped_heartbeat_until)
        monkeypatch.setattr(
            worker, "_quiesce_task_retry_handler_before_terminalization", wrapped_quiesce
        )

        worker_task = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handler,
                worker_id="owner",
                lease_seconds=30,
                max_tasks=1,
                poll_interval_s=0.01,
                reclaim=False,
                recover_interrupted_handoffs=False,
                interrupt_on_cancel=False,
            )
        )
        try:
            await asyncio.wait_for(handler_started.wait(), 5)
            await store.cancel_task(created.id, {"code": "operator"})
            await asyncio.wait_for(drain_heartbeat_waiting.wait(), 5)
            if prior_cancel:
                worker_task.cancel("owner-stop-1")
                await asyncio.sleep(0.02)
            release_handler.set()
            await asyncio.wait_for(cancel_during_join_started.wait(), 5)
            worker_task.cancel("owner-stop-2" if prior_cancel else "owner-stop")
            await asyncio.sleep(0.02)
            release_drain_heartbeat_exit.set()

            done, _ = await asyncio.wait({worker_task}, timeout=3.0)
            assert done, "worker did not finish after owner cancellation during drain join"
            with pytest.raises(asyncio.CancelledError) as cancelled:
                worker_task.result()
            expected_msg = "owner-stop-1" if prior_cancel else "owner-stop"
            assert cancelled.value.args == (expected_msg,)
            assert quiesce_exit_state == [(2 if prior_cancel else 1, False)]
            assert settlement_started.is_set()
            assert settlement_finished.is_set()
            loaded = await store.load_task(created.id)
            assert loaded is not None and loaded.status is TaskStatus.CANCELLED
            current = asyncio.current_task()
            stray = [
                t
                for t in asyncio.all_tasks()
                if t is not current and not t.done() and "settle" in repr(t.get_coro())
            ]
            assert stray == []
        finally:
            release_handler.set()
            release_drain_heartbeat_exit.set()
            if not worker_task.done():
                worker_task.cancel()
                await asyncio.gather(worker_task, return_exceptions=True)
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize("mode", ["ordinary_non_root", "retry_cancel", "retry_elapsed"])
def test_owner_cancellation_coinciding_with_expired_drain_lease_loss_settles_cleanly(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        store_now = [datetime(2026, 1, 1, tzinfo=UTC)]
        store = InMemoryTaskStore(
            clock=lambda: store_now[0],
            ownership_clock=lambda: store_now[0],
        )
        app = CayuApp(task_store=store, enable_logging=False)
        policy = (
            TaskRetryPolicy(
                max_attempts=2,
                max_elapsed_seconds=1.0 if mode == "retry_elapsed" else None,
            )
            if mode != "ordinary_non_root"
            else None
        )
        created = await store.create_task(
            TaskCreate(
                type="job",
                restartable=False,
                retry_policy=policy,
                retry_budget=(
                    TaskRetryBudget(max_elapsed_seconds=None) if mode == "retry_elapsed" else None
                ),
            )
        )

        now = 100.0
        in_drain = False
        handler_started = asyncio.Event()
        drain_entered = asyncio.Event()
        in_cleanup = asyncio.Event()
        allow_cleanup_finish = asyncio.Event()
        captured_authority: list[worker._TaskLeaseAuthority] = []

        original_heartbeat = store.heartbeat
        original_quiesce = worker._quiesce_task_retry_handler_before_terminalization

        async def wrapped_quiesce(*args: Any, **kwargs: Any) -> Any:
            nonlocal in_drain
            in_drain = True
            authority = args[6] if len(args) > 6 else kwargs["lease_authority"]
            captured_authority.append(authority)
            drain_entered.set()
            return await original_quiesce(*args, **kwargs)

        async def expired_drain_heartbeat(*args: Any, **kwargs: Any) -> Task:
            nonlocal now
            if in_drain:
                authority = captured_authority[0]
                assert authority.deadline_monotonic is not None
                store_now[0] += timedelta(seconds=10)
                now = authority.deadline_monotonic + 0.5
                return await original_heartbeat(*args, **kwargs)
            return await original_heartbeat(*args, **kwargs)

        async def fast_wait(seconds: float, stop: asyncio.Event) -> bool:
            nonlocal now
            if stop.is_set():
                return True
            await asyncio.sleep(0.01)
            if stop.is_set():
                return True
            now += seconds
            return False

        async def handler(_app: CayuApp, _task: Task, _worker_id: str) -> Any:
            handler_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                in_cleanup.set()
                await allow_cleanup_finish.wait()
                if mode != "ordinary_non_root":
                    return TaskRetryAttemptReport(
                        idempotency_key="expired-drain-owner-cancel",
                        disposition=TaskRetryAttemptDisposition.CANCELLED,
                        error={"code": "worker_lost"},
                    )
                raise

        monkeypatch.setattr(
            worker,
            "_quiesce_task_retry_handler_before_terminalization",
            wrapped_quiesce,
        )
        monkeypatch.setattr(store, "heartbeat", expired_drain_heartbeat)
        monkeypatch.setattr(worker, "monotonic", lambda: now)
        monkeypatch.setattr(worker, "_wait_or_stop", fast_wait)

        worker_task = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handler,
                worker_id="owner",
                lease_seconds=3,
                max_tasks=1,
                poll_interval_s=0.01,
                reclaim=False,
                recover_interrupted_handoffs=False,
                interrupt_on_cancel=True,
                execution_grace_s=60,
            )
        )
        try:
            await asyncio.wait_for(handler_started.wait(), 5)
            if mode == "retry_elapsed":
                store_now[0] += timedelta(seconds=2)
            else:
                await store.cancel_task(created.id, {"code": "operator"})
            await asyncio.wait_for(drain_entered.wait(), 5)
            await asyncio.wait_for(in_cleanup.wait(), 5)
            worker_task.cancel("owner-stop")
            await asyncio.sleep(0.02)
            allow_cleanup_finish.set()

            done, _ = await asyncio.wait({worker_task}, timeout=3.0)
            assert done, "worker did not settle expired drain lease loss with owner cancel"
            with pytest.raises(asyncio.CancelledError) as cancelled:
                worker_task.result()
            assert cancelled.value.args == ("owner-stop",)
            cause = cancelled.value.__cause__
            assert isinstance(cause, TaskClaimLost), repr(cause)
            loaded = await store.load_task(created.id)
            assert loaded is not None and loaded.status is TaskStatus.CANCELLED
        finally:
            allow_cleanup_finish.set()
            if not worker_task.done():
                worker_task.cancel()
                await asyncio.gather(worker_task, return_exceptions=True)
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 15))


def test_quiescence_drain_cancel_mid_sqlite_busy_reconciliation_with_valid_lease_succeeds(
    sqlite_resources: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        async with sqlite_resources as resources:
            store = resources.own(SQLiteTaskStore(resources.path()))
            store._connection.execute("PRAGMA busy_timeout = 1")
            app = CayuApp(task_store=store, enable_logging=False)
            created = await store.create_task(TaskCreate(type="job", restartable=False))

            handler_started = asyncio.Event()
            in_drain = False
            drain_entered = asyncio.Event()
            reconcile_read_started = asyncio.Event()
            release_reconcile_read = asyncio.Event()
            release_handler = asyncio.Event()

            original_quiesce = worker._quiesce_task_retry_handler_before_terminalization
            original_load_task = store.load_task
            paused_once = False

            async def wrapped_quiesce(*args: Any, **kwargs: Any) -> Any:
                nonlocal in_drain
                in_drain = True
                drain_entered.set()
                return await original_quiesce(*args, **kwargs)

            async def paused_load_task(task_id: str) -> Task | None:
                nonlocal paused_once
                if in_drain and not paused_once:
                    paused_once = True
                    reconcile_read_started.set()
                    await release_reconcile_read.wait()
                return await original_load_task(task_id)

            async def fast_wait(_seconds: float, stop: asyncio.Event) -> bool:
                if stop.is_set():
                    return True
                await asyncio.sleep(0.01)
                return stop.is_set()

            async def handler(_app: CayuApp, _task: Task, _worker_id: str) -> None:
                signal = current_task_cancellation()
                assert signal is not None
                handler_started.set()
                await signal.wait()
                await release_handler.wait()

            monkeypatch.setattr(
                worker, "_quiesce_task_retry_handler_before_terminalization", wrapped_quiesce
            )
            monkeypatch.setattr(store, "load_task", paused_load_task)
            monkeypatch.setattr(worker, "_wait_or_stop", fast_wait)

            worker_task = asyncio.create_task(
                run_task_worker(
                    app,
                    store,
                    handler,
                    worker_id="owner",
                    lease_seconds=30,
                    max_tasks=1,
                    poll_interval_s=0.01,
                    reclaim=False,
                    recover_interrupted_handoffs=False,
                    interrupt_on_cancel=False,
                )
            )
            with closing(sqlite3.connect(store.path)) as writer:
                try:
                    await asyncio.wait_for(handler_started.wait(), 5)
                    await store.cancel_task(created.id, {"code": "operator"})
                    await asyncio.wait_for(drain_entered.wait(), 5)
                    writer.execute("BEGIN IMMEDIATE")
                    await asyncio.wait_for(reconcile_read_started.wait(), 5)
                    # Handler finishes cleanly while drain_heartbeat is mid-reconciliation
                    # for a retryable SQLITE_BUSY with ~30s remaining on its lease.
                    writer.rollback()
                    release_handler.set()
                    asyncio.get_running_loop().call_later(0.05, release_reconcile_read.set)
                    done, _ = await asyncio.wait({worker_task}, timeout=5.0)
                    assert done, "worker did not complete after handler finished"
                    assert worker_task.result() == 1
                    loaded = await original_load_task(created.id)
                    assert loaded is not None and loaded.status is TaskStatus.CANCELLED
                finally:
                    writer.rollback()
                    release_reconcile_read.set()
                    release_handler.set()
                    if not worker_task.done():
                        worker_task.cancel()
                        await asyncio.gather(worker_task, return_exceptions=True)
                    await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize(
    "settled_kind",
    ["mid_reconciliation_cancelled", "completed_before_lease_loss_settlement"],
)
def test_quiescence_drain_cancel_mid_reconciliation_after_own_claim_settlement_succeeds(
    settled_kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        app = CayuApp(task_store=store, enable_logging=False)
        created = await store.create_task(TaskCreate(type="job", restartable=False))

        handler_started = asyncio.Event()
        in_drain = False
        drain_entered = asyncio.Event()
        reconcile_read_started = asyncio.Event()
        release_reconcile_read = asyncio.Event()
        release_handler = asyncio.Event()
        trigger_stale_cancel = asyncio.Event()

        original_quiesce = worker._quiesce_task_retry_handler_before_terminalization
        original_load_task = store.load_task
        original_heartbeat = store.heartbeat
        paused_once = False
        synthetic_cancel_returned = False

        async def wrapped_quiesce(*args: Any, **kwargs: Any) -> Any:
            nonlocal in_drain
            in_drain = True
            drain_entered.set()
            return await original_quiesce(*args, **kwargs)

        async def wrapped_heartbeat(*args: Any, **kwargs: Any) -> Task:
            nonlocal synthetic_cancel_returned
            updated = await original_heartbeat(*args, **kwargs)
            if (
                settled_kind == "completed_before_lease_loss_settlement"
                and not in_drain
                and trigger_stale_cancel.is_set()
                and not synthetic_cancel_returned
            ):
                synthetic_cancel_returned = True
                return updated.model_copy(
                    update={"status_reason": "cancellation_requested"},
                    deep=True,
                )
            return updated

        async def paused_load_task(task_id: str) -> Task | None:
            nonlocal paused_once
            if settled_kind == "mid_reconciliation_cancelled" and in_drain and not paused_once:
                paused_once = True
                reconcile_read_started.set()
                await release_reconcile_read.wait()
            return await original_load_task(task_id)

        async def fast_wait(_seconds: float, stop: asyncio.Event) -> bool:
            if stop.is_set():
                return True
            await asyncio.sleep(0.01)
            return stop.is_set()

        async def handler(_app: CayuApp, claimed: Task, worker_id: str) -> None:
            signal = current_task_cancellation()
            assert signal is not None
            handler_started.set()
            await signal.wait()
            await drain_entered.wait()
            if settled_kind == "completed_before_lease_loss_settlement":
                await store.complete_task(
                    claimed.id,
                    {"ok": True},
                    worker_id=worker_id,
                    claim_generation=claimed.claim_generation,
                )
                # Let drain_heartbeat observe TaskClaimLost after completion.
                await release_handler.wait()
            else:
                current = await original_load_task(claimed.id)
                assert current is not None
                req = worker._task_cancellation_terminalization_request(
                    current,
                    worker_id=worker_id,
                    claim_generation=claimed.claim_generation,
                )
                assert req is not None
                await store.terminalize_task(req)
                await reconcile_read_started.wait()
                await release_handler.wait()

        monkeypatch.setattr(
            worker, "_quiesce_task_retry_handler_before_terminalization", wrapped_quiesce
        )
        monkeypatch.setattr(store, "heartbeat", wrapped_heartbeat)
        monkeypatch.setattr(store, "load_task", paused_load_task)
        monkeypatch.setattr(worker, "_wait_or_stop", fast_wait)

        worker_task = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handler,
                worker_id="owner",
                lease_seconds=30,
                max_tasks=1,
                poll_interval_s=0.01,
                reclaim=False,
                recover_interrupted_handoffs=False,
                interrupt_on_cancel=False,
            )
        )
        try:
            await asyncio.wait_for(handler_started.wait(), 5)
            if settled_kind == "completed_before_lease_loss_settlement":
                trigger_stale_cancel.set()
                await asyncio.wait_for(drain_entered.wait(), 5)
                await asyncio.sleep(0.05)
                release_handler.set()
            else:
                await store.cancel_task(created.id, {"code": "operator"})
                await asyncio.wait_for(reconcile_read_started.wait(), 5)
                release_handler.set()
                asyncio.get_running_loop().call_later(0.05, release_reconcile_read.set)
            done, _ = await asyncio.wait({worker_task}, timeout=5.0)
            assert done, "worker did not finish after own-claim settlement during drain"
            assert worker_task.result() == 1
            loaded = await original_load_task(created.id)
            assert loaded is not None
            expected = (
                TaskStatus.COMPLETED
                if settled_kind == "completed_before_lease_loss_settlement"
                else TaskStatus.CANCELLED
            )
            assert loaded.status is expected
        finally:
            release_reconcile_read.set()
            release_handler.set()
            if not worker_task.done():
                worker_task.cancel()
                await asyncio.gather(worker_task, return_exceptions=True)
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize("mode", ["ordinary_non_root", "retry_cancel", "retry_elapsed"])
def test_owner_cancellation_during_settle_quiescence_lease_loss_does_not_reenter_drain(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        store_now = [datetime(2026, 1, 1, tzinfo=UTC)]
        store = InMemoryTaskStore(
            clock=lambda: store_now[0],
            ownership_clock=lambda: store_now[0],
        )
        app = CayuApp(task_store=store, enable_logging=False)
        policy = (
            TaskRetryPolicy(
                max_attempts=2,
                max_elapsed_seconds=1.0 if mode == "retry_elapsed" else None,
            )
            if mode != "ordinary_non_root"
            else None
        )
        created = await store.create_task(
            TaskCreate(
                type="job",
                restartable=False,
                retry_policy=policy,
                retry_budget=(
                    TaskRetryBudget(max_elapsed_seconds=None) if mode == "retry_elapsed" else None
                ),
            )
        )

        now = 100.0
        in_drain = False
        handler_started = asyncio.Event()
        drain_entered = asyncio.Event()
        fence_started = asyncio.Event()
        release_fence = asyncio.Event()
        captured_authority: list[worker._TaskLeaseAuthority] = []
        reentered_owner_cancel = False

        original_heartbeat = store.heartbeat
        original_quiesce = worker._quiesce_task_retry_handler_before_terminalization
        original_fence = worker._request_task_cancellation_fence
        original_retry_owner_cancel = worker._raise_task_retry_owner_cancellation

        async def wrapped_quiesce(*args: Any, **kwargs: Any) -> Any:
            nonlocal in_drain
            in_drain = True
            authority = args[6] if len(args) > 6 else kwargs["lease_authority"]
            captured_authority.append(authority)
            drain_entered.set()
            return await original_quiesce(*args, **kwargs)

        async def expired_drain_heartbeat(*args: Any, **kwargs: Any) -> Task:
            nonlocal now
            if in_drain:
                authority = captured_authority[0]
                assert authority.deadline_monotonic is not None
                store_now[0] += timedelta(seconds=10)
                now = authority.deadline_monotonic + 0.5
                return await original_heartbeat(*args, **kwargs)
            return await original_heartbeat(*args, **kwargs)

        async def paused_fence(*args: Any, **kwargs: Any) -> Task | None:
            fence_started.set()
            await release_fence.wait()
            return await original_fence(*args, **kwargs)

        async def spy_retry_owner_cancel(*args: Any, **kwargs: Any) -> Any:
            nonlocal reentered_owner_cancel
            reentered_owner_cancel = True
            return await original_retry_owner_cancel(*args, **kwargs)

        async def fast_wait(seconds: float, stop: asyncio.Event) -> bool:
            nonlocal now
            if stop.is_set():
                return True
            await asyncio.sleep(0.01)
            if stop.is_set():
                return True
            now += seconds
            return False

        async def handler(_app: CayuApp, _task: Task, _worker_id: str) -> Any:
            handler_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                if mode != "ordinary_non_root":
                    return TaskRetryAttemptReport(
                        idempotency_key="settle-lease-loss-owner-cancel",
                        disposition=TaskRetryAttemptDisposition.CANCELLED,
                        error={"code": "worker_lost"},
                    )
                raise

        monkeypatch.setattr(
            worker, "_quiesce_task_retry_handler_before_terminalization", wrapped_quiesce
        )
        monkeypatch.setattr(store, "heartbeat", expired_drain_heartbeat)
        monkeypatch.setattr(worker, "_request_task_cancellation_fence", paused_fence)
        monkeypatch.setattr(worker, "_raise_task_retry_owner_cancellation", spy_retry_owner_cancel)
        monkeypatch.setattr(worker, "monotonic", lambda: now)
        monkeypatch.setattr(worker, "_wait_or_stop", fast_wait)

        worker_task = asyncio.create_task(
            run_task_worker(
                app,
                store,
                handler,
                worker_id="owner",
                lease_seconds=3,
                max_tasks=1,
                poll_interval_s=0.01,
                reclaim=False,
                recover_interrupted_handoffs=False,
                interrupt_on_cancel=True,
                execution_grace_s=60,
            )
        )
        try:
            await asyncio.wait_for(handler_started.wait(), 5)
            if mode == "retry_elapsed":
                store_now[0] += timedelta(seconds=2)
            else:
                await store.cancel_task(created.id, {"code": "operator"})
            await asyncio.wait_for(drain_entered.wait(), 5)
            # Wait until settle_quiescence_lease_loss is inside the cancellation-fence drain.
            await asyncio.wait_for(fence_started.wait(), 5)
            # Owner cancellation arrives mid-settlement inside settle_quiescence_lease_loss.
            worker_task.cancel("owner-stop")
            await asyncio.sleep(0.02)
            release_fence.set()

            done, _ = await asyncio.wait({worker_task}, timeout=5.0)
            assert done, (
                "worker did not finish after owner cancel during settle_quiescence_lease_loss"
            )
            with pytest.raises(asyncio.CancelledError) as cancelled:
                worker_task.result()
            assert cancelled.value.args == ("owner-stop",)
            assert isinstance(cancelled.value.__cause__, TaskClaimLost), repr(
                cancelled.value.__cause__
            )
            assert not reentered_owner_cancel
            loaded = await store.load_task(created.id)
            assert loaded is not None and loaded.status is TaskStatus.CANCELLED
        finally:
            release_fence.set()
            if not worker_task.done():
                worker_task.cancel()
                await asyncio.gather(worker_task, return_exceptions=True)
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 15))


def test_quiescence_finally_cancels_hung_drain_heartbeat_when_unwinding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _SupervisoryStop(BaseException):
        pass

    async def scenario() -> None:
        store = InMemoryTaskStore()
        await store.create_task(TaskCreate(type="job", restartable=False))
        claim = await store.claim_task("owner", lease_seconds=30)
        assert claim is not None and claim.lease_expires_at is not None

        authority = worker._TaskLeaseAuthority(
            claim.lease_expires_at,
            claim_generation=claim.claim_generation,
            task_id=claim.id,
            worker_id="owner",
            deadline_monotonic=worker.monotonic() + 30.0,
        )
        heartbeat_started = asyncio.Event()
        release_heartbeat = asyncio.Event()
        release_handler = asyncio.Event()

        async def hung_heartbeat(*args: Any, **kwargs: Any) -> Task:
            del args, kwargs
            heartbeat_started.set()
            await release_heartbeat.wait()
            return claim

        async def fast_wait(_seconds: float, stop: asyncio.Event) -> bool:
            if stop.is_set():
                return True
            await asyncio.sleep(0)
            return stop.is_set()

        real_wait = asyncio.wait
        injected = False

        async def failing_wait(*args: Any, **kwargs: Any) -> Any:
            nonlocal injected
            if not injected:
                injected = True
                await heartbeat_started.wait()
                raise _SupervisoryStop("unwinding try block")
            return await real_wait(*args, **kwargs)

        monkeypatch.setattr(store, "heartbeat", hung_heartbeat)
        monkeypatch.setattr(worker, "_wait_or_stop", fast_wait)
        monkeypatch.setattr(worker.asyncio, "wait", failing_wait)

        handler_task = asyncio.create_task(release_handler.wait())
        quiesce_task = asyncio.create_task(
            worker._quiesce_task_retry_handler_before_terminalization(
                store,
                claim.id,
                "owner",
                30,
                handler_task,
                cancellation_baseline=0,
                lease_authority=authority,
            )
        )
        try:
            await asyncio.wait_for(heartbeat_started.wait(), 5)
            before_count = len(worker._ABANDONED_TASK_LEASE_OPERATIONS)
            with pytest.raises(_SupervisoryStop):
                await asyncio.wait_for(quiesce_task, 2)
            assert len(worker._ABANDONED_TASK_LEASE_OPERATIONS) > before_count
        finally:
            release_handler.set()
            release_heartbeat.set()
            if not quiesce_task.done():
                quiesce_task.cancel()
            await asyncio.gather(quiesce_task, handler_task, return_exceptions=True)
            await asyncio.sleep(0.02)

    asyncio.run(asyncio.wait_for(scenario(), 15))


def test_quiescence_finally_records_unexpected_drain_heartbeat_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        await store.create_task(TaskCreate(type="job", restartable=False))
        claim = await store.claim_task("owner", lease_seconds=30)
        assert claim is not None and claim.lease_expires_at is not None

        authority = worker._TaskLeaseAuthority(
            claim.lease_expires_at,
            claim_generation=claim.claim_generation,
            task_id=claim.id,
            worker_id="owner",
            deadline_monotonic=worker.monotonic() + 30.0,
        )
        drain_started = asyncio.Event()
        release_handler = asyncio.Event()
        captured_drain: list[asyncio.Task[Any]] = []

        async def fake_heartbeat_until(*args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            current = asyncio.current_task()
            assert current is not None
            captured_drain.append(current)
            drain_started.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(worker, "_heartbeat_until", fake_heartbeat_until)

        handler_task = asyncio.create_task(release_handler.wait())
        quiesce_task = asyncio.create_task(
            worker._quiesce_task_retry_handler_before_terminalization(
                store,
                claim.id,
                "owner",
                30,
                handler_task,
                cancellation_baseline=0,
                lease_authority=authority,
            )
        )
        try:
            await asyncio.wait_for(drain_started.wait(), 5)
            # Deliver an owner cancellation first so owner_task.cancelling() > baseline,
            # then cancel drain_heartbeat externally in the same turn handler_task finishes
            # so finally: observes drain_outcome.error=CancelledError with we_cancelled_drain=False.
            quiesce_task.cancel("owner-stop")
            await asyncio.sleep(0.01)
            captured_drain[0].cancel("external-drain-cancel")
            release_handler.set()
            quiescence = await asyncio.wait_for(quiesce_task, 5)
            assert isinstance(quiescence.owner_cancellation, asyncio.CancelledError)
            assert quiescence.owner_cancellation.args == ("owner-stop",)
            assert isinstance(authority.authority_lost, TaskClaimLost)
            assert isinstance(authority.authority_lost.__cause__, asyncio.CancelledError)
        finally:
            release_handler.set()
            if not quiesce_task.done():
                quiesce_task.cancel()
            await asyncio.gather(quiesce_task, handler_task, return_exceptions=True)

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_elapsed_retry_drain_awaits_in_flight_renewal_before_deadline_settlement(
    backend: str, sqlite_resources: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        async with sqlite_resources as resources:
            store_now = [datetime(2026, 1, 1, tzinfo=UTC)]
            store = _make_store(
                backend,
                resources,
                clock=lambda: store_now[0],
                ownership_clock=lambda: store_now[0],
            )
            app = CayuApp(task_store=store, enable_logging=False)
            created = await store.create_task(
                TaskCreate(
                    type="job",
                    retry_policy=TaskRetryPolicy(max_attempts=2, max_elapsed_seconds=1.0),
                    retry_budget=TaskRetryBudget(max_elapsed_seconds=None),
                )
            )

            handler_started = asyncio.Event()
            in_drain = False
            drain_entered = asyncio.Event()
            drain_renewal_committed = asyncio.Event()
            release_renewal_ack = asyncio.Event()
            release_handler = asyncio.Event()

            original_heartbeat = store.heartbeat
            original_quiesce = worker._quiesce_task_retry_handler_before_terminalization
            paused_drain_ack = False

            async def wrapped_quiesce(*args: Any, **kwargs: Any) -> Any:
                nonlocal in_drain
                in_drain = True
                drain_entered.set()
                return await original_quiesce(*args, **kwargs)

            async def delayed_ack_heartbeat(*args: Any, **kwargs: Any) -> Task:
                nonlocal paused_drain_ack
                if in_drain and not paused_drain_ack:
                    paused_drain_ack = True
                    # Move the store clock so the committed renewal advances lease_expires_at.
                    store_now[0] += timedelta(seconds=5)
                    updated = await original_heartbeat(*args, **kwargs)
                    drain_renewal_committed.set()
                    await release_renewal_ack.wait()
                    return updated
                return await original_heartbeat(*args, **kwargs)

            async def fast_wait(_seconds: float, stop: asyncio.Event) -> bool:
                if stop.is_set():
                    return True
                await asyncio.sleep(0.01)
                return stop.is_set()

            async def handler(_app: CayuApp, _task: Task, _worker_id: str) -> Any:
                handler_started.set()
                await release_handler.wait()
                return TaskRetryAttemptReport(
                    idempotency_key="elapsed-handler-finished",
                    disposition=TaskRetryAttemptDisposition.SUCCEEDED,
                    result={"ok": True},
                    token_count=4,
                    estimated_cost=Decimal("0.02"),
                )

            monkeypatch.setattr(
                worker, "_quiesce_task_retry_handler_before_terminalization", wrapped_quiesce
            )
            monkeypatch.setattr(store, "heartbeat", delayed_ack_heartbeat)
            monkeypatch.setattr(worker, "_wait_or_stop", fast_wait)

            worker_task = asyncio.create_task(
                run_task_worker(
                    app,
                    store,
                    handler,
                    worker_id="owner",
                    lease_seconds=30,
                    max_tasks=1,
                    poll_interval_s=0.01,
                    reclaim=False,
                    recover_interrupted_handoffs=False,
                    interrupt_on_cancel=False,
                )
            )
            try:
                await asyncio.wait_for(handler_started.wait(), 5)
                store_now[0] += timedelta(seconds=2)
                await asyncio.wait_for(drain_entered.wait(), 5)
                await asyncio.wait_for(drain_renewal_committed.wait(), 5)
                # Handler finishes while the committed drain renewal is still returning its ack.
                release_handler.set()
                asyncio.get_running_loop().call_later(0.05, release_renewal_ack.set)

                done, _ = await asyncio.wait({worker_task}, timeout=5.0)
                assert done, "worker did not settle elapsed retry after in-flight drain renewal"
                assert worker_task.result() == 1
                loaded = await store.load_task(created.id)
                assert loaded is not None and loaded.status is TaskStatus.FAILED
                assert loaded.retry_series is not None
                assert loaded.retry_series.cumulative_tokens == 4
            finally:
                release_handler.set()
                release_renewal_ack.set()
                if not worker_task.done():
                    worker_task.cancel()
                    await asyncio.gather(worker_task, return_exceptions=True)
                await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 15))


def test_heartbeat_until_pre_renewal_deadline_expiry_preserves_store_failure_cause_and_log(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        created = await store.create_task(TaskCreate(type="job"))
        claim = await store.claim_task("owner", lease_seconds=30)
        assert claim is not None and claim.lease_expires_at is not None

        prior_deadline = 20.0
        now = 10.0
        authority = worker._TaskLeaseAuthority(
            claim.lease_expires_at,
            claim_generation=claim.claim_generation,
            task_id=claim.id,
            worker_id="owner",
            deadline_monotonic=prior_deadline,
        )
        heartbeat_calls = 0
        load_calls = 0
        original_load_task = store.load_task
        releaser: asyncio.Task[None] | None = None

        async def failing_heartbeat(*args: Any, **kwargs: Any) -> Task:
            nonlocal heartbeat_calls
            heartbeat_calls += 1
            raise ConnectionError("store connection lost")

        async def counting_load_task(task_id: str) -> Task | None:
            nonlocal load_calls
            load_calls += 1
            return await original_load_task(task_id)

        async def fast_wait(seconds: float, stop: asyncio.Event) -> bool:
            nonlocal now, releaser
            if stop.is_set():
                return True
            if heartbeat_calls == 1 and releaser is None:
                # Wake just before the deadline, while a lock holder delays
                # renewal_started past claim_deadline_monotonic.
                now = prior_deadline - 0.001
                await authority.lock.acquire()

                async def release_after_deadline() -> None:
                    nonlocal now
                    await asyncio.sleep(0)
                    now = prior_deadline
                    authority.lock.release()

                releaser = asyncio.create_task(release_after_deadline())
                return False
            now += seconds
            return False

        monkeypatch.setattr(store, "heartbeat", failing_heartbeat)
        monkeypatch.setattr(store, "load_task", counting_load_task)
        monkeypatch.setattr(worker, "monotonic", lambda: now)
        monkeypatch.setattr(worker, "_wait_or_stop", fast_wait)

        caplog.set_level(logging.WARNING, logger="cayu.tasks.worker")
        try:
            with pytest.raises(TaskClaimLost, match="expired before lease renewal") as lost:
                await worker._heartbeat_until(
                    store,
                    created.id,
                    "owner",
                    30,
                    asyncio.Event(),
                    lease_authority=authority,
                    claim_deadline_monotonic=prior_deadline,
                )
        finally:
            if releaser is not None:
                await releaser
        assert isinstance(lost.value.__cause__, ConnectionError)
        assert heartbeat_calls == 1
        assert load_calls == 0
        lost_lines = [
            record.getMessage()
            for record in caplog.records
            if "was not renewed before its deadline" in record.getMessage()
        ]
        assert len(lost_lines) == 1

    asyncio.run(asyncio.wait_for(scenario(), 15))
