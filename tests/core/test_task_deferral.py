"""A stopped worker can delay the same queue job without consuming an attempt."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest
from tests.core._settlement_retry import retry_until_settled
from tests.core.test_completion_verifier_adapters import _contract
from tests.core.test_local_execution_attempts import _receipt, _settlement, _start

import cayu.tasks.worker as task_worker
from cayu import CayuApp
from cayu.deadlines import current_handler_time_limit
from cayu.runtime import (
    LocalExecutionAttemptEffectOutcome,
    LocalExecutionAttemptRequest,
    LocalExecutionEffectPolicy,
    build_local_execution_attempt_authority,
)
from cayu.sessions import SessionInvocationBinding, session_invocation_from_task
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskClaimLost,
    TaskCreate,
    TaskDeferred,
    TaskExecutionSettlementPending,
    TaskRetryBudget,
    TaskRetryPolicy,
    TaskSchedulePolicy,
    TaskStatus,
    TaskTerminalizationConflict,
    TaskTerminalizationRequest,
    TaskTerminalKind,
    complete_managed_task,
    current_task_cancellation,
    reconcile_abandoned_task_cancellation,
    run_task_worker,
)
from cayu.tasks._deferral import DeferralAttemptFenced, DeferralEventClosed
from cayu.tasks._execution_settlement import pending_task_execution_settlements
from cayu.tasks._process_stop import process_stop
from cayu.tasks._terminalization import _terminalize_claimed_task_or_requested_cancellation
from cayu.tasks.abandoned import reconcile_abandoned_tasks
from cayu.tasks.restart import fenced_by_worker_loss, restart_observed_abandoned_task
from cayu.tasks.retry_budgets import reconcile_task_event_deadlines


class Clock:
    def __init__(self):
        self.now = datetime.now(UTC).replace(microsecond=0)
        self.lease = self.now + timedelta(hours=1)


@asynccontextmanager
async def queue(backend, sqlite_resources):
    clock = Clock()
    options = {"clock": lambda: clock.now, "ownership_clock": lambda: clock.lease}
    async with sqlite_resources as resources:
        store = (
            InMemoryTaskStore(**options)
            if backend == "memory"
            else resources.own(SQLiteTaskStore(resources.path(), **options))
        )
        yield store, clock


async def defer(store, task, delay=5):
    return await store.release_task(
        task.id, "owner", claim_generation=task.claim_generation, defer_seconds=delay
    )


@pytest.mark.parametrize("bad", [True, False, None, "1", 0, -1, float("inf"), float("nan"), 1e100])
def test_invalid_delay(bad):
    with pytest.raises(ValueError, match="delay_seconds"):
        TaskDeferred(delay_seconds=bad)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_worker_defers_after_cleanup_and_completes_same_event(backend, sqlite_resources):
    async def scenario():
        async with queue(backend, sqlite_resources) as (store, clock):
            task = await store.create_task(
                TaskCreate(
                    type="message",
                    restartable=True,
                    max_restarts=0,
                    concurrency_key="thread",
                    event_id="first",
                    input={"text": "hello"},
                    retry_budget=TaskRetryBudget(max_attempts=1, max_elapsed_seconds=60),
                )
            )
            key = task.invocation.event_retry_key
            before = await store.load_task_retry_key(key)
            calls = []
            entered, finish = asyncio.Event(), asyncio.Event()

            async def handler(app, claimed, worker_id):
                calls.append(claimed.claim_generation)
                if len(calls) == 1:
                    try:
                        return TaskDeferred(delay_seconds=2.5)
                    finally:
                        entered.set()
                        await finish.wait()
                await complete_managed_task(store, claimed, worker_id, {"ok": True})

            async with CayuApp(task_store=store, enable_logging=False) as app:
                worker = sqlite_resources.task(
                    run_task_worker(app, store, handler, worker_id="owner", max_tasks=1)
                )
                try:
                    await asyncio.wait_for(entered.wait(), 10)
                    assert (await store.load_task(task.id)).status is TaskStatus.CLAIMED
                    assert await store.claim_task("peer") is None
                    clock.now += timedelta(seconds=1)
                    finish.set()
                    assert await asyncio.wait_for(worker, 10) == 1
                finally:
                    finish.set()
                    if not worker.done():
                        worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                pending = await store.load_task(task.id)
                assert pending.status is TaskStatus.PENDING
                assert pending.worker_id is pending.lease_expires_at is pending.started_at is None
                assert pending.first_started_at is not None
                assert pending.result is pending.error is pending.completed_at is None
                assert pending.available_at == clock.now + timedelta(seconds=2.5)
                assert pending.claim_generation == calls[0] + 1
                assert pending.invocation == task.invocation and pending.input == task.input
                assert pending.created_at == task.created_at and pending.concurrency_key == "thread"
                assert pending.restart_count == 0 and pending.restart_history == ()
                assert await store.load_task_retry_key(key) == before
                assert await store.claim_task("peer") is None
                clock.now = pending.available_at - timedelta.resolution
                assert await store.claim_task("peer") is None
                clock.now = pending.available_at
                assert (
                    await asyncio.wait_for(
                        run_task_worker(app, store, handler, worker_id="owner", max_tasks=1), 10
                    )
                    == 1
                )
                assert calls == [1, 3]
                done = await store.load_task(task.id)
                assert done.status is TaskStatus.COMPLETED and done.invocation == task.invocation
                assert done.first_started_at == pending.first_started_at
                after = await store.load_task_retry_key(key)
                assert after.attempts == after.settled_attempts == 1
                assert after.elapsed_deadline == before.elapsed_deadline

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_generation_lease_and_delay_fences(backend, sqlite_resources):
    async def scenario():
        async with queue(backend, sqlite_resources) as (store, clock):
            await store.create_task(
                TaskCreate(type="job", restartable=True, available_at=clock.now)
            )
            original = await store.claim_task("owner")
            released = await store.release_task(
                original.id, "owner", claim_generation=original.claim_generation
            )
            assert released.available_at == clock.now
            replacement = await store.claim_task("owner")
            assert original.lease_expires_at == replacement.lease_expires_at
            with pytest.raises(TaskClaimLost):
                await defer(store, original)
            with pytest.raises(TaskClaimLost):
                await store.release_task(
                    original.id,
                    "owner",
                    lease_expires_at=original.lease_expires_at,
                    defer_seconds=1,
                )
            for delay in (True, 0, -1, float("nan"), float("inf"), 1e100, 1e12):
                with pytest.raises(ValueError):
                    await defer(store, replacement, delay)
            assert await store.load_task(original.id) == replacement
            clock.lease += timedelta(seconds=1)
            renewed = await store.heartbeat(
                original.id, "owner", claim_generation=replacement.claim_generation
            )
            assert renewed.lease_expires_at > replacement.lease_expires_at
            pending = await defer(store, replacement, 1e-10)
            assert pending.available_at == clock.now + timedelta.resolution
            assert await store.claim_task("peer") is None
            clock.now = pending.available_at
            final = await store.claim_task("owner")
            clock.lease = final.lease_expires_at
            with pytest.raises(TaskClaimLost):
                await defer(store, final)
            assert await store.load_task(original.id) == final

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("reason", ["cancel", "elapsed", "attempt"])
def test_atomic_release_refuses_fenced_claim(backend, sqlite_resources, reason):
    async def scenario():
        async with queue(backend, sqlite_resources) as (store, clock):
            await store.create_task(
                TaskCreate(
                    type="job",
                    restartable=True,
                    retry_budget=TaskRetryBudget(max_elapsed_seconds=10),
                )
            )
            task = await store.claim_task("owner")
            if reason == "cancel":
                await store.cancel_task(task.id, {"code": "operator"})
            elif reason == "elapsed":
                clock.now += timedelta(seconds=10)
            else:
                prior = task
                await store.release_task(prior.id, "owner", claim_generation=prior.claim_generation)
                task = await store.claim_task("owner")
                async with CayuApp(task_store=store, enable_logging=False) as app:
                    authority = build_local_execution_attempt_authority(
                        app=app,
                        task=task,
                        worker_id="owner",
                        request=LocalExecutionAttemptRequest(
                            effect_lineage_id="effect",
                            argv=("example",),
                            effect_policy=LocalExecutionEffectPolicy.LOCAL_ONLY,
                        ),
                    )
                    assert not (
                        await store.prepare_local_execution_attempt(authority)
                    ).retry_admissible
                with pytest.raises(TaskClaimLost):
                    await defer(store, prior)
                assert await store.load_task(prior.id) == task
            before = await store.load_task(task.id)
            with pytest.raises(
                DeferralAttemptFenced if reason == "attempt" else TaskTerminalizationConflict
            ):
                await defer(store, task)
            assert await store.load_task(task.id) == before

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("attempt", ["prepared", "unknown"])
@pytest.mark.parametrize(
    "exit_path",
    [
        "return",
        "owner",
        "process",
        "operator",
        "heartbeat",
        "expired",
        "peer",
        "elapsed",
        "before",
        "after",
        "timeout",
        "timeout_expired",
        "timeout_operator",
        "timeout_loss",
        "loss",
    ],
)
def test_blocked_deferral_requires_cancellation_evidence(
    backend, sqlite_resources, attempt, exit_path, monkeypatch
):
    async def scenario():
        async with queue(backend, sqlite_resources) as (store, clock):
            budget = TaskRetryBudget(max_elapsed_seconds=60) if exit_path == "elapsed" else None
            request = TaskCreate(
                type="job", restartable=True, event_id="shared", retry_budget=budget
            )
            job = await store.create_task(request)
            stopping, ready, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()
            record = None
            timeout = exit_path.startswith("timeout")
            loss = exit_path.endswith("loss")
            writes = []
            request_cancel = type(store).request_claimed_task_cancellation

            async def interrupt(self, *args, **kwargs):
                writes.append(kwargs["claim_generation"])
                if len(writes) == 1 and exit_path == "before":
                    raise ConnectionError("before commit")
                result = await request_cancel(self, *args, **kwargs)
                if len(writes) == 1 and exit_path == "after":
                    raise ConnectionError("after commit")
                return result

            async def handler(app, task, worker_id):
                nonlocal record
                authority = build_local_execution_attempt_authority(
                    app=app,
                    task=task,
                    worker_id=worker_id,
                    request=LocalExecutionAttemptRequest(effect_lineage_id="effect", argv=("job",)),
                )
                record = await store.prepare_local_execution_attempt(authority)
                if attempt == "unknown":
                    start = _start(authority, root=True)
                    await store.start_local_execution_attempt(start)
                    receipt = _receipt(
                        start, outcome=LocalExecutionAttemptEffectOutcome.OUTCOME_UNKNOWN
                    )
                    record = await store.settle_local_execution_attempt(
                        _settlement(authority, receipt)
                    )
                    assert record.containment_settled
                assert not record.retry_admissible
                if exit_path in {"before", "after"}:
                    monkeypatch.setattr(type(store), "request_claimed_task_cancellation", interrupt)
                ready.set()
                with suppress(asyncio.CancelledError):
                    if exit_path == "heartbeat" or loss:
                        await current_task_cancellation().wait()
                    else:
                        await finish.wait()
                if timeout:
                    # Cross the soft deadline without waiting for the hard timer.
                    now = asyncio.get_running_loop().time()
                    monkeypatch.setattr(
                        "cayu.deadlines.time", SimpleNamespace(monotonic=lambda: now + 60)
                    )
                return TaskDeferred(delay_seconds=5)

            async with CayuApp(task_store=store, enable_logging=False) as app:
                with (
                    process_stop(stopping),
                    patch.object(store, "release_task", wraps=store.release_task) as release,
                    patch.object(store, "restart_task", wraps=store.restart_task) as restart,
                ):

                    async def run():
                        work = run_task_worker(
                            app,
                            store,
                            handler,
                            worker_id="owner",
                            max_tasks=1,
                            lease_seconds=3 if loss else 300,
                            execution_timeout_s=60 if timeout else None,
                        )
                        if loss:
                            with pytest.raises(TaskClaimLost):
                                await work
                            return None
                        return await work

                    worker = sqlite_resources.task(run())
                    try:
                        await asyncio.wait_for(ready.wait(), 10)
                        held = await store.load_task(job.id)
                        if exit_path in {"operator", "heartbeat", "timeout_operator"}:
                            await store.cancel_task(job.id, {"code": "operator"})
                        elif loss or exit_path in {"expired", "timeout_expired"}:
                            clock.lease = held.lease_expires_at
                        elif exit_path == "elapsed":
                            clock.now += timedelta(seconds=60)
                        elif exit_path == "peer":
                            await store.create_task(request)
                            peer = await store.claim_task("peer")
                            await complete_managed_task(store, peer, "peer", {"ok": True})
                        if exit_path == "owner":
                            worker.cancel()
                            with pytest.raises(asyncio.CancelledError):
                                await asyncio.wait_for(worker, 10)
                        elif loss:
                            await asyncio.wait_for(worker, 10)
                        else:
                            if exit_path in {"process", "before", "timeout_expired"}:
                                stopping.set()
                            else:
                                finish.set()
                            assert await asyncio.wait_for(worker, 10) == 1
                    finally:
                        finish.set()
                        if not worker.done():
                            worker.cancel()
                        await asyncio.gather(worker, return_exceptions=True)
                    if timeout or loss:
                        release.assert_not_awaited()
                    else:
                        release.assert_awaited_once()
                    if exit_path in {"before", "after"}:
                        assert writes == [held.claim_generation] * (
                            2 if exit_path == "before" else 1
                        )
                    restart.assert_not_awaited()

            fenced = await store.load_task(job.id)
            assert fenced.status is TaskStatus.CLAIMED and fenced.started_at == held.started_at
            assert fenced.worker_id == "owner" and fenced.claim_generation == held.claim_generation
            assert fenced.restart_count == 0 and fenced.available_at is None
            assert fenced.status_reason == "cancellation_requested"
            code = {
                "operator": "operator",
                "heartbeat": "operator",
                "timeout": "task_handler_timeout",
                "timeout_expired": "task_handler_timeout",
                "timeout_operator": "operator",
                "timeout_loss": "task_handler_timeout",
                "loss": "task_worker_lease_authority_lost",
                "peer": "event_completed",
                "elapsed": "event_elapsed_exhausted",
            }.get(exit_path, "task_deferral_execution_fenced")
            assert fenced.status_payload["error"]["code"] == code
            assert fenced_by_worker_loss(fenced) == (exit_path == "loss")
            if timeout:
                key = task_worker._worker_failure_terminalization_key(
                    job.id, "owner", held.claim_generation
                )
                assert await store.load_task_terminalization_receipt(job.id, key) is None
            if exit_path == "elapsed":
                assert fenced.status_payload["error"]["event_max_elapsed_seconds"] == 60
            if exit_path in {"peer", "elapsed"}:
                assert fenced.status_payload["error"]["retry_key"] == job.invocation.event_retry_key
            evidence = dict(
                validator_id="application", validator_version="1", evidence_id="checked"
            )
            if clock.lease < fenced.lease_expires_at:
                with pytest.raises(TaskTerminalizationConflict):
                    await reconcile_abandoned_task_cancellation(store, job.id, **evidence)
            clock.lease = fenced.lease_expires_at + timedelta(seconds=1)
            assert await store.reclaim_expired() == []
            assert await store.claim_task("peer") is None
            for mode, cap in [("restart", 2), ("restart", 0), ("cancel", 0)]:
                assert (
                    await reconcile_abandoned_tasks(
                        store,
                        live_worker_ids=[],
                        validator_id="exit",
                        validator_version="1",
                        settlement=mode,
                        max_restarts=cap,
                    )
                    == []
                )
                assert await store.load_task(job.id) == fenced
            if exit_path == "loss":
                with pytest.raises(TaskTerminalizationConflict, match="local execution"):
                    await restart_observed_abandoned_task(
                        store,
                        fenced,
                        validator_id="exit",
                        validator_version="1",
                        evidence_id="planned-stop:stopped",
                        max_restarts=0,
                    )
            settled = await reconcile_abandoned_task_cancellation(store, job.id, **evidence)
            assert settled.status is TaskStatus.CANCELLED and settled.error["code"] == code
            assert (
                settled.status_payload["cancellation_reconciliation"]["evidence"]["evidence_id"]
                == "checked"
            )
            assert await store.load_local_execution_attempt(record.authority.attempt_id) == record
            assert await store.claim_task("peer") is None

    asyncio.run(scenario())


# Advance less than one heartbeat interval, only once the callback is ready.
_HANDLER_TIMEOUT = 0.25


def _hold_handler_clock(monkeypatch):
    loop = asyncio.get_running_loop()
    real_time = loop.time
    start, wall = real_time(), datetime.now(UTC)
    offset = None

    def now():
        current = real_time()
        if offset is None:
            # Let the scenario's watchdog run even if setup never completes.
            return start if current - start < 15 else current
        return current + offset

    def advance(seconds=_HANDLER_TIMEOUT):
        nonlocal offset
        assert offset is None
        offset = start + seconds - real_time()
        loop.call_soon(lambda: None)

    # The soft deadline uses the earlier of UTC and monotonic time. The hard
    # cancellation and its marker are scheduled on the event loop.
    monkeypatch.setattr(loop, "time", now)
    monkeypatch.setattr("cayu.deadlines.time", SimpleNamespace(monotonic=now))
    monkeypatch.setattr(
        "cayu.deadlines.datetime",
        SimpleNamespace(now=lambda tz: wall + timedelta(seconds=now() - start)),
    )
    return advance


async def _wait_for_entry(worker, entered):
    await asyncio.wait((worker, entered), return_when=asyncio.FIRST_COMPLETED)
    if worker.done():
        pytest.fail(f"Worker exited before entry with result {worker.result()!r}")


async def _attach_session(store, task):
    return await store.attach_task(
        task.id,
        session_id="session",
        worker_id="owner",
        claim_generation=task.claim_generation,
        session_invocation=SessionInvocationBinding(
            id="session",
            session_instance_id=str(uuid4()),
            invocation=session_invocation_from_task(task.invocation, session_id="session"),
        ),
    )


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(
    "case",
    [
        "live",
        "expired",
        "process",
        "operator",
        "reclaim",
        "heartbeat",
        "hold",
        "successor",
        "attached",
        "attached_late",
        "attached_operator",
    ],
)
def test_timeout_deferral_disposition(backend, sqlite_resources, monkeypatch, case):
    async def scenario():
        async with queue(backend, sqlite_resources) as (store, clock):
            job = await store.create_task(TaskCreate(type="job", restartable=True))
            stopping = asyncio.Event()
            seen = []
            advance = _hold_handler_clock(monkeypatch)
            observed = None
            write = store._terminalize_task
            requests = []

            async def lose_reply(request, *, deferred):
                nonlocal observed
                if case == "attached_late":
                    # The worker has read the unattached claim for disposition.
                    observed = await _attach_session(store, await store.load_task(job.id))
                    clock.lease = observed.lease_expires_at
                requests.append(request)
                result = await write(request, deferred=deferred)
                if case == "live":
                    raise ConnectionError("lost terminal receipt")
                return result

            monkeypatch.setattr(store, "_terminalize_task", lose_reply)
            reconcile = store._reconcile_task_cancellation
            reconciled = []

            async def lose_reconciliation(request, *, observed):
                result = await reconcile(request, observed=observed)
                reconciled.append((request, result))
                if len(reconciled) == 1:
                    raise ConnectionError("lost reconciliation reply")
                return result

            monkeypatch.setattr(store, "_reconcile_task_cancellation", lose_reconciliation)
            ask_to_stop = task_worker._ask_task_handler_to_stop
            claim_lost = asyncio.Event()

            def tell_claim_lost(*args, worker_loss=False, **kwargs):
                if worker_loss:
                    claim_lost.set()
                return ask_to_stop(*args, worker_loss=worker_loss, **kwargs)

            monkeypatch.setattr(task_worker, "_ask_task_handler_to_stop", tell_claim_lost)

            async def handler(app, task, worker_id):
                nonlocal observed
                seen.append(task.claim_generation)
                if case in {"attached", "attached_operator"}:
                    observed = await _attach_session(store, task)
                if case == "process":
                    stopping.set()
                else:
                    advance()
                with suppress(asyncio.CancelledError):
                    await asyncio.Event().wait()
                limit = current_handler_time_limit()
                if case == "process":
                    advance()
                assert limit.cancelled == (case != "process") and limit.expired
                if case in {"operator", "attached_operator"}:
                    await store.cancel_task(job.id, {"code": "operator"})
                elif case == "successor":
                    await store.release_task(
                        job.id, worker_id, claim_generation=task.claim_generation
                    )
                    observed = await store.claim_task(worker_id)
                elif case == "hold":
                    await store.pause_task(job.id)
                    await store.resume_task(job.id)
                    successor = await store.claim_task(worker_id, lease_seconds=3)
                    successor = await store.mark_claimed_task_execution_started(
                        job.id, worker_id, claim_generation=successor.claim_generation
                    )
                    assert successor.started_at == task.started_at
                    assert successor.lease_expires_at == task.lease_expires_at
                    clock.lease = task.lease_expires_at
                    observed = await store.request_claimed_task_cancellation(
                        job.id,
                        worker_id,
                        claim_generation=successor.claim_generation,
                        error={"code": "task_worker_lease_expired_after_dispatch"},
                    )
                elif case not in {"live", "attached_late"}:
                    if case == "reclaim":
                        clock.lease += timedelta(seconds=1)
                        task = await store.heartbeat(
                            job.id, worker_id, claim_generation=task.claim_generation
                        )
                    clock.lease = task.lease_expires_at
                    if case in {"reclaim", "heartbeat"}:
                        await store.reclaim_expired()
                        observed = await store.load_task(job.id)
                        if case == "heartbeat":
                            # The time limit has set the stop signal already.
                            await claim_lost.wait()
                return TaskDeferred(delay_seconds=60)

            async with CayuApp(task_store=store, enable_logging=False) as app:
                with process_stop(stopping):
                    work = run_task_worker(
                        app,
                        store,
                        handler,
                        worker_id="owner",
                        max_tasks=1,
                        lease_seconds=3,
                        execution_timeout_s=_HANDLER_TIMEOUT,
                        execution_grace_s=0,
                    )
                    if case == "heartbeat":
                        with pytest.raises(TaskClaimLost):
                            await work
                    else:
                        assert await work == 1
            row = await store.load_task(job.id)
            assert seen == [1] and row.restart_count == 0
            key = task_worker._worker_failure_terminalization_key(job.id, "owner", 1)
            receipt = await store.load_task_terminalization_receipt(job.id, key)
            if case == "live":
                [request] = requests
                assert receipt.task == row and row.status is TaskStatus.FAILED
                assert await write(request, deferred=True) == row
                assert row.error["error"] == "ExecutionDeadlineExceeded"
                return
            assert receipt is None
            if case in {"operator", "attached_operator"}:
                assert row.status is TaskStatus.CANCELLED and row.error["code"] == "operator"
            elif case in {"reclaim", "heartbeat"}:
                assert observed.claim_generation == row.claim_generation == 2
                assert row.status is TaskStatus.CANCELLED
                first, replay = reconciled
                assert first == replay and first[1].task == row
                key = observed.status_payload["terminalization_idempotency_key"]
                assert (
                    await store.load_task_terminalization_receipt(job.id, key)
                    == first[1].terminalization_receipt
                )
                assert (
                    await _terminalize_claimed_task_or_requested_cancellation(store, requests[0])
                    == row
                )
                assert (
                    await reconcile_abandoned_tasks(
                        store,
                        live_worker_ids=[],
                        validator_id="app",
                        validator_version="1",
                        settlement="restart",
                    )
                    == []
                )
                assert await store.claim_task("replacement") is None
            elif case in {"attached", "attached_late"}:
                assert row == observed and row.status is TaskStatus.RUNNING
                assert row.status_reason is None and not reconciled
                assert [request.kind for request in requests] == [TaskTerminalKind.FAILED]
            elif observed is not None:
                assert not reconciled and row == observed
                assert row.claim_generation == (2 if case == "hold" else 3)
            else:
                assert row.claim_generation == 1 and row.status_reason == "cancellation_requested"
                assert row.status_payload["error"]["code"] == "task_handler_timeout"
                assert await store.reclaim_expired() == []
                [settled] = await reconcile_abandoned_tasks(
                    store,
                    live_worker_ids=[],
                    validator_id="app",
                    validator_version="1",
                    settlement="restart",
                )
                assert settled.status is TaskStatus.CANCELLED and settled.restart_count == 0
                first, replay = reconciled
                assert first == replay and first[1].task == settled
                assert await store.claim_task("replacement") is None

    asyncio.run(asyncio.wait_for(scenario(), 30))


async def _prepare_effect(store, app, task, worker_id):
    authority = build_local_execution_attempt_authority(
        app=app,
        task=task,
        worker_id=worker_id,
        request=LocalExecutionAttemptRequest(effect_lineage_id="effect", argv=("job",)),
    )
    await store.prepare_local_execution_attempt(authority)


async def _assert_no_restart(store, clock, row):
    clock.lease += timedelta(hours=1)
    await store.reclaim_expired()
    settled = await reconcile_abandoned_tasks(
        store, live_worker_ids=[], validator_id="exit", validator_version="1", settlement="restart"
    )
    assert settled == [] and await store.load_task(row.id) == row and row.restart_count == 0
    assert await store.claim_task("next") is None


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("phase", ["dispatch", "callback"])
def test_acknowledged_cancellation_needs_no_readback(backend, sqlite_resources, monkeypatch, phase):
    async def scenario():
        async with queue(backend, sqlite_resources) as (store, _):
            job = await store.create_task(TaskCreate(type="job", restartable=True))
            check, write = store.check_claimed_task_event, store._terminalize_task
            calls, commits, reads = [], [], []

            async def unavailable(task_id, **kwargs):
                reads.append(task_id)
                raise ConnectionError("unavailable after cancellation")

            async def terminalize(request, *, deferred):
                row = await write(request, deferred=deferred)
                if row.status is TaskStatus.CANCELLED:
                    commits.append((request.idempotency_key, row))
                    monkeypatch.setattr(store, "load_task", unavailable)
                return row

            async def cancel_before_dispatch(opened):
                await store.cancel_task(opened.id, {"code": "operator"})
                return await check(opened)

            async def handler(app, task, worker_id):
                calls.append(task.id)
                await store.cancel_task(task.id, {"code": "operator"})
                await current_task_cancellation().wait()

            monkeypatch.setattr(store, "_terminalize_task", terminalize)
            if phase == "dispatch":
                monkeypatch.setattr(store, "check_claimed_task_event", cancel_before_dispatch)
            async with CayuApp(task_store=store, enable_logging=False) as app:
                assert (
                    await run_task_worker(
                        app, store, handler, worker_id="owner", lease_seconds=3, max_tasks=1
                    )
                    == 1
                )
            assert calls == ([] if phase == "dispatch" else [job.id])
            assert not reads
            [(key, row)] = commits
            assert row.error["code"] == "operator"
            assert (await store.load_task_terminalization_receipt(job.id, key)).task == row

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(
    "case", ["live", "prepared", "operator", "successor", "reclaim", "refusal"]
)
def test_joined_disposition_retries_only_the_ambiguous_read(
    backend, sqlite_resources, monkeypatch, case
):
    async def scenario():
        async with queue(backend, sqlite_resources) as (store, clock):
            job = await store.create_task(TaskCreate(type="job", restartable=True))
            load, write = store.load_task, store._terminalize_task
            calls, reads, writes = [], [], []
            successor = None
            if case != "refusal":
                advance = _hold_handler_clock(monkeypatch)

            async def interrupted(task_id):
                nonlocal successor
                reads.append(task_id)
                if len(reads) == 1:
                    if case == "operator":
                        await store.cancel_task(task_id, {"code": "operator"})
                    elif case == "successor":
                        await store.release_task(task_id, "owner", claim_generation=calls[0])
                        successor = await store.claim_task("owner")
                    raise ConnectionError("read lost")
                monkeypatch.setattr(store, "load_task", load)
                return await load(task_id)

            async def terminalize(request, *, deferred):
                writes.append(request.kind)
                try:
                    return await write(request, deferred=deferred)
                except TaskClaimLost:
                    # Arm after the refused failure (first drain read) or
                    # cancellation (second drain read), independent of call frames.
                    if case in {"reclaim", "refusal"}:
                        monkeypatch.setattr(store, "load_task", interrupted)
                    raise

            monkeypatch.setattr(store, "_terminalize_task", terminalize)

            async def handler(app, task, worker_id):
                calls.append(task.claim_generation)
                if case == "refusal":
                    await store.cancel_task(job.id, {"code": "operator"})
                    clock.lease = task.lease_expires_at
                    return TaskDeferred(delay_seconds=5)
                if case == "prepared":
                    await _prepare_effect(store, app, task, worker_id)
                advance()
                with suppress(asyncio.CancelledError):
                    await asyncio.Event().wait()
                assert current_handler_time_limit().cancelled
                if case == "reclaim":
                    clock.lease = task.lease_expires_at
                    await store.reclaim_expired()
                else:
                    monkeypatch.setattr(store, "load_task", interrupted)
                return TaskDeferred(delay_seconds=5)

            async with CayuApp(task_store=store, enable_logging=False) as app:
                assert (
                    await run_task_worker(
                        app,
                        store,
                        handler,
                        worker_id="owner",
                        max_tasks=1,
                        execution_timeout_s=None if case == "refusal" else _HANDLER_TIMEOUT,
                        execution_grace_s=0,
                    )
                    == 1
                )
            assert calls == [1] and reads == [job.id, job.id]
            row = await load(job.id)
            if case == "successor":
                assert successor is not None and row == successor and row.claim_generation == 3
                assert writes == [TaskTerminalKind.FAILED]
                return
            if case == "refusal":
                assert writes == [TaskTerminalKind.CANCELLED]
            elif case == "operator":
                assert writes == [TaskTerminalKind.FAILED, TaskTerminalKind.CANCELLED]
            else:
                assert writes == [TaskTerminalKind.FAILED]
            if case == "live":
                assert row.status is TaskStatus.FAILED and row.error["handler_cancelled"]
            elif case == "prepared":
                assert row.status_reason == "cancellation_requested"
                assert row.status_payload["error"]["code"] == "task_handler_timeout"
            else:
                assert row.status is TaskStatus.CANCELLED
                if case != "reclaim":
                    assert row.error["code"] == "operator"
            await _assert_no_restart(store, clock, row)

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize(
    ("outcome", "cancel_at", "caller"),
    [(result, None, True) for result in ("restart", "delay", "failure", "read_error")]
    + [
        (result, phase, caller)
        for result, phase in (
            ("restart", "save"),
            ("restart", "read"),
            ("failure", "read"),
            ("delay", "forget"),
        )
        for caller in (False, True)
    ],
)
def test_process_handback_joins_stop_record_under_repeated_cancellation(
    monkeypatch, outcome, cancel_at, caller
):
    async def scenario():
        store = InMemoryTaskStore()
        job = await store.create_task(
            TaskCreate(
                type="job",
                restartable=True,
                event_id="job",
                retry_budget=TaskRetryBudget(max_attempts=1),
            )
        )
        stopping, joined = asyncio.Event(), asyncio.Event()
        finish = asyncio.Event()
        loop = asyncio.get_running_loop()
        gates = {
            phase: (loop.create_future(), loop.create_future())
            for phase in ("cleanup", "save", "read", "forget")
        }
        save, load, forget = (
            store.save_task_worker_stop,
            store.load_task,
            store.delete_task_worker_stop,
        )
        handback = task_worker._restart_task_handler_after_shutdown
        failed = RuntimeError("restart failed")
        unreadable = ConnectionError("readback failed")

        async def gate(phase):
            entered, release = gates[phase]
            entered.set_result(None)
            await release

        async def handler(*args):
            stopping.set()
            try:
                await finish.wait()
            except asyncio.CancelledError:
                await gate("cleanup")
                if outcome == "delay":
                    return TaskDeferred(delay_seconds=7)
                raise

        async def record(stop):
            await save(stop)
            await joined.wait()
            await gate("save")

        async def readback(task_id):
            monkeypatch.setattr(store, "load_task", load)
            await gate("read")
            if outcome == "read_error":
                raise unreadable
            return await load(task_id)

        async def cleanup(*args, **kwargs):
            await handback(*args, **kwargs)
            if cancel_at != "save":
                monkeypatch.setattr(store, "load_task", readback)
            joined.set()

        async def remove(task_id):
            await gate("forget")
            await forget(task_id)

        monkeypatch.setattr(task_worker, "_restart_task_handler_after_shutdown", cleanup)
        monkeypatch.setattr(store, "save_task_worker_stop", record)
        monkeypatch.setattr(store, "delete_task_worker_stop", remove)
        async with CayuApp(task_store=store, enable_logging=False) as app:
            with (
                process_stop(stopping),
                patch.object(store, "restart_task", wraps=store.restart_task) as restart,
                patch.object(store, "release_task", wraps=store.release_task) as release,
            ):
                if outcome == "failure":
                    restart.side_effect = failed
                worker = asyncio.create_task(
                    run_task_worker(app, store, handler, worker_id="owner", max_tasks=1)
                )
                try:
                    requests = 0
                    for phase, (entered, proceed) in gates.items():
                        if phase == "forget" and outcome in {"failure", "read_error"}:
                            break
                        await _wait_for_entry(worker, entered)
                        if caller and (cancel_at is None or phase == cancel_at):
                            assert worker.cancel(phase)
                            requests += 1
                            await asyncio.sleep(0)
                            assert not worker.done()
                        if phase == cancel_at:
                            if caller and outcome == "failure":
                                assert worker.cancel("later")
                                requests += 1
                                await asyncio.sleep(0)
                            assert proceed.cancel("store closed")
                            break
                        proceed.set_result(None)
                    message = (cancel_at or "cleanup") if caller else "store closed"
                    with pytest.raises(asyncio.CancelledError, match=message) as caught:
                        await worker
                    assert worker.cancelling() == requests
                finally:
                    finish.set()
                    joined.set()
                    for _, proceed in gates.values():
                        proceed.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                assert restart.await_count == int(outcome != "delay")
                assert release.await_count == int(outcome == "delay")
        row = await load(job.id)
        stops = await store.load_task_worker_stops([job.id])
        error = caught.value
        if caller and cancel_at:
            error = error.__cause__
            assert isinstance(error, asyncio.CancelledError) and error.args == ("store closed",)
        assert error.__cause__ is {"failure": failed, "read_error": unreadable}.get(outcome)
        event = await store.load_task_retry_key(job.invocation.event_retry_key)
        assert (event.attempts, event.settled_attempts) == (1, 0)
        if outcome == "failure":
            assert row.status is TaskStatus.CLAIMED and stops[0].names(row)
        else:
            assert row.status is TaskStatus.PENDING and row.claim_generation == 2
            assert row.restart_count == int(outcome != "delay")
            assert len(stops) == int(outcome == "read_error" or cancel_at is not None)

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(
    "outcome", ["return", "operator", "defer", "caller_timeout", "read", "read_overlap"]
)
def test_process_stop_owns_timeout_through_readback(
    backend, sqlite_resources, monkeypatch, outcome
):
    async def scenario():
        async with queue(backend, sqlite_resources) as (store, _):
            job = await store.create_task(
                TaskCreate(
                    type="job",
                    restartable=True,
                    event_id="job",
                    retry_budget=TaskRetryBudget(max_attempts=1),
                )
            )
            advance = _hold_handler_clock(monkeypatch)
            loop = asyncio.get_running_loop()
            stopping, selected, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
            blocked, again = loop.create_future(), loop.create_future()
            reading, response = loop.create_future(), loop.create_future()
            acknowledge = type(store)._settle_task_group_execution
            restart = task_worker._restart_task_handler_after_shutdown
            write, load, timeout = store._terminalize_task, store.load_task, asyncio.timeout
            scopes, writes, reads, calls = [], [], [], []
            target = (
                TaskTerminalKind.CANCELLED if outcome == "operator" else TaskTerminalKind.FAILED
            )

            def observe(seconds):
                scope = timeout(seconds)
                if seconds == task_worker._MIN_TASK_DISPOSITION_DEADLINE_S:
                    scopes.append(scope)
                return scope

            async def gate_ack(self, task):
                stopping.set()
                await selected.wait()
                await acknowledge(self, task)

            async def handback(*args, **kwargs):
                selected.set()
                await restart(*args, **kwargs)

            async def readback(task_id):
                monkeypatch.setattr(store, "load_task", load)
                # Force a suspension at the first read after process cleanup.
                await asyncio.sleep(0)
                reads.append(task_id)
                if outcome in {"read", "read_overlap"}:
                    reading.set_result(None)
                    return await response
                return await load(task_id)

            async def gate_write(request, *, deferred):
                writes.append((request.kind, request.claim_generation, deferred))
                if request.kind is target:
                    if not blocked.done():
                        monkeypatch.setattr(store, "load_task", readback)
                        blocked.set_result(None)
                    else:
                        again.set_result(None)
                    await release.wait()
                return await write(request, deferred=deferred)

            async def handler(app, task, worker_id):
                calls.append(task.claim_generation)
                if outcome == "operator":
                    await store.cancel_task(task.id, {"code": "operator"})
                advance()
                limit = current_handler_time_limit()
                assert limit.expired and not limit.cancelled
                if outcome == "defer":
                    return TaskDeferred(delay_seconds=5)
                return None

            monkeypatch.setattr(type(store), "_settle_task_group_execution", gate_ack)
            monkeypatch.setattr(task_worker, "_restart_task_handler_after_shutdown", handback)
            monkeypatch.setattr(store, "_terminalize_task", gate_write)
            monkeypatch.setattr(asyncio, "timeout", observe)
            caller = asyncio.timeout(None)

            async def run():
                async with caller:
                    return await run_task_worker(
                        app,
                        store,
                        handler,
                        worker_id="owner",
                        max_tasks=1,
                        execution_timeout_s=2 * _HANDLER_TIMEOUT,
                        execution_grace_s=_HANDLER_TIMEOUT,
                    )

            async with CayuApp(task_store=store, enable_logging=False) as app:
                with process_stop(stopping):
                    worker = asyncio.create_task(run())
                    try:
                        await _wait_for_entry(worker, blocked)
                        if outcome == "caller_timeout":
                            caller.reschedule(loop.time())
                        elif outcome not in {"read", "read_overlap"}:
                            worker.cancel("caller")
                        await asyncio.sleep(0)
                        [scope] = scopes
                        scope.reschedule(loop.time())
                        if outcome in {"read", "read_overlap"}:
                            await _wait_for_entry(worker, reading)
                            if outcome == "read_overlap":
                                worker.cancel("caller")
                                await asyncio.sleep(0)
                            assert response.cancel("store closed")
                        await asyncio.wait((worker, again), return_when=asyncio.FIRST_COMPLETED)
                        assert scope.expired()
                        assert len(scopes) == 1, writes
                        assert worker.done() and not again.done()
                        if outcome == "caller_timeout":
                            with pytest.raises(TimeoutError):
                                await worker
                            assert caller.expired()
                        else:
                            message = "store closed" if outcome == "read" else "caller"
                            with pytest.raises(asyncio.CancelledError, match=message) as caught:
                                await worker
                            if outcome == "read_overlap":
                                assert caught.value.__cause__.args == ("store closed",)
                    finally:
                        response.cancel()
                        release.set()
                        selected.set()
                        await asyncio.gather(worker, return_exceptions=True)
            expected = [(TaskTerminalKind.FAILED, 1, True)]
            if outcome == "operator":
                expected.append((TaskTerminalKind.CANCELLED, 1, True))
            assert calls == [1] and writes == expected and reads == [job.id]
            row = await load(job.id)
            assert row.status is TaskStatus.CLAIMED and row.restart_count == 0
            if outcome == "operator":
                assert row.status_reason == "cancellation_requested"
                assert row.status_payload["error"]["code"] == "operator"
            else:
                assert row.status_reason is None
            event = await store.load_task_retry_key(job.invocation.event_retry_key)
            assert (event.attempts, event.settled_attempts) == (1, 0)
            [stop] = await store.load_task_worker_stops([job.id])
            assert stop.names(row)
            assert await store.claim_task("peer") is None

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("shutdown", ["ordinary", "owner", "process"])
@pytest.mark.parametrize("outcome", ["return", "raise", "defer"])
def test_soft_timeout_before_acknowledgement(
    backend, sqlite_resources, monkeypatch, shutdown, outcome
):
    async def scenario():
        async with queue(backend, sqlite_resources) as (store, clock):
            job = await store.create_task(TaskCreate(type="job", restartable=True))
            advance = _hold_handler_clock(monkeypatch)
            entered = asyncio.get_running_loop().create_future()
            stopping, release = asyncio.Event(), asyncio.Event()
            acknowledge = type(store)._settle_task_group_execution
            restart = task_worker._restart_task_handler_after_shutdown
            calls = []

            async def gate(self, task):
                entered.set_result(None)
                await release.wait()
                await acknowledge(self, task)

            async def selected(*args, **kwargs):
                release.set()
                await restart(*args, **kwargs)

            async def handler(app, task, worker_id):
                calls.append(task.claim_generation)
                advance()
                limit = current_handler_time_limit()
                assert limit.expired and not limit.cancelled
                if outcome == "raise":
                    raise RuntimeError("after soft limit")
                if outcome == "defer":
                    return TaskDeferred(delay_seconds=5)
                return None

            monkeypatch.setattr(type(store), "_settle_task_group_execution", gate)
            monkeypatch.setattr(task_worker, "_restart_task_handler_after_shutdown", selected)
            async with CayuApp(task_store=store, enable_logging=False) as app:
                with process_stop(stopping):
                    worker = sqlite_resources.task(
                        run_task_worker(
                            app,
                            store,
                            handler,
                            worker_id="owner",
                            max_tasks=1,
                            execution_timeout_s=2 * _HANDLER_TIMEOUT,
                            execution_grace_s=_HANDLER_TIMEOUT,
                        )
                    )
                    try:
                        await _wait_for_entry(worker, entered)
                        if shutdown == "owner":
                            worker.cancel("caller")
                            with pytest.raises(asyncio.CancelledError, match="caller"):
                                await worker
                        else:
                            if shutdown == "process":
                                stopping.set()
                            else:
                                release.set()
                            assert await worker == 1
                    finally:
                        release.set()
            row = await store.load_task(job.id)
            assert calls == [1] and row.status is TaskStatus.FAILED
            assert (
                row.error["error"] == "ExecutionDeadlineExceeded"
                and not row.error["handler_cancelled"]
            )
            if outcome == "raise":
                assert row.error["handler_failure"]["error"] == "RuntimeError"
            key = task_worker._worker_failure_terminalization_key(job.id, "owner", 1)
            assert (await store.load_task_terminalization_receipt(job.id, key)).task == row
            await _assert_no_restart(store, clock, row)

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(
    "case",
    [
        "swallow",
        "propagate",
        "raise",
        "defer",
        "prepared",
        "ordinary",
        "deadline",
        "operator",
        "operator_blocked",
        "operator_refusal",
        "operator_failed_deadline",
        "operator_deadline",
    ],
)
def test_owner_cancellation_joins_only_decided_worker_timeout(
    backend, sqlite_resources, monkeypatch, case
):
    async def scenario():
        async with queue(backend, sqlite_resources) as (store, clock):
            job = await store.create_task(TaskCreate(type="job", restartable=True))
            advance = _hold_handler_clock(monkeypatch)
            entered = asyncio.get_running_loop().create_future()
            release = asyncio.Event()
            write = store._terminalize_task
            writes = []
            operator = case.startswith("operator")
            expires = case.endswith("deadline")
            deadline = None
            timeout = asyncio.timeout

            def observe_timeout(seconds):
                nonlocal deadline
                scope = timeout(seconds)
                if seconds == task_worker._MIN_TASK_DISPOSITION_DEADLINE_S:
                    deadline = scope
                return scope

            async def gate(request, *, deferred):
                assert request.claim_generation == 1
                writes.append((request.kind, deferred))
                if (
                    operator
                    and request.kind is TaskTerminalKind.FAILED
                    and case != "operator_failed_deadline"
                ):
                    if case == "operator_blocked":
                        # Force the fallback even though the first locked check
                        # would already retain this prepared attempt.
                        raise TaskTerminalizationConflict("operator request won")
                    return await write(request, deferred=deferred)
                entered.set_result(None)
                await release.wait()
                return await write(request, deferred=deferred)

            async def handler(app, task, worker_id):
                if case == "ordinary":
                    advance(0)
                    raise RuntimeError("ordinary failure")
                if case in {"prepared", "operator_blocked"}:
                    await _prepare_effect(store, app, task, worker_id)
                if operator:
                    await store.cancel_task(job.id, {"code": "operator"})
                advance()
                if case == "operator_refusal":
                    app.seal_admissions()
                    raise task_worker.ApplicationAdmissionsSealed("closing")
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    assert current_handler_time_limit().cancelled
                    if case == "propagate":
                        raise
                    if case == "raise":
                        raise RuntimeError("cleanup failed") from None
                    if case == "defer":
                        return TaskDeferred(delay_seconds=5)
                    return None

            if expires:
                monkeypatch.setattr(asyncio, "timeout", observe_timeout)
            monkeypatch.setattr(store, "_terminalize_task", gate)
            async with CayuApp(task_store=store, enable_logging=False) as app:
                worker = asyncio.create_task(
                    run_task_worker(
                        app,
                        store,
                        handler,
                        worker_id="owner",
                        max_tasks=1,
                        execution_timeout_s=_HANDLER_TIMEOUT,
                        execution_grace_s=0,
                    )
                )
                try:
                    await _wait_for_entry(worker, entered)
                    worker.cancel("caller")
                    await asyncio.sleep(0)
                    if case != "ordinary":
                        assert not worker.done()
                    if expires:
                        # Expire the child's actual disposition deadline while its write is blocked.
                        deadline.reschedule(asyncio.get_running_loop().time())
                        done, _ = await asyncio.wait({worker}, timeout=5)
                        assert worker in done and deadline.expired()
                    else:
                        release.set()
                    with pytest.raises(asyncio.CancelledError, match="caller"):
                        await asyncio.wait_for(worker, 5)
                finally:
                    release.set()
                    if not worker.done():
                        worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
            expected = [(TaskTerminalKind.FAILED, case != "ordinary")]
            if operator and case != "operator_failed_deadline":
                expected.append((TaskTerminalKind.CANCELLED, case != "operator_refusal"))
            row = await store.load_task(job.id)
            if operator and (expires or case == "operator_blocked"):
                assert row.status_reason == "cancellation_requested"
                assert row.status_payload["error"]["code"] == "operator"
                assert await store.claim_task("next") is None
                if case == "operator_blocked":
                    await _assert_no_restart(store, clock, row)
                assert writes == expected
                return
            assert writes == expected
            if case in {"ordinary", "deadline"}:
                assert row.status is TaskStatus.CLAIMED and row.status_reason is None
                return
            if operator:
                assert row.status is TaskStatus.CANCELLED and row.error["code"] == "operator"
            elif case == "prepared":
                assert row.status_reason == "cancellation_requested"
                assert row.status_payload["error"]["code"] == "task_handler_timeout"
            else:
                assert row.status is TaskStatus.FAILED and row.error["handler_cancelled"]
                if case == "raise":
                    assert row.error["handler_failure"]["error"] == "RuntimeError"
            await _assert_no_restart(store, clock, row)

    asyncio.run(asyncio.wait_for(scenario(), 15))


def test_disposition_read_stays_bounded_and_preserves_cancellation():
    async def scenario():
        store = InMemoryTaskStore()
        job = await store.create_task(TaskCreate(type="job", restartable=True))
        claim = await store.claim_task("owner")
        root = await store.mark_claimed_task_execution_started(
            job.id, "owner", claim_generation=claim.claim_generation
        )
        with pytest.raises(TaskTerminalizationConflict, match="lost its durable cancellation"):
            await task_worker._settle_ordinary_task_cancellation_after_quiescence(
                store, root.id, "owner", claim_generation=root.claim_generation, original=root
            )
        assert await store.load_task(root.id) == root
        for original, error, count in [
            (None, ConnectionError, 1),
            (root, ConnectionError, 2),
            (root, ValueError, 1),
            (root, asyncio.CancelledError, 1),
        ]:
            with patch.object(store, "load_task", side_effect=error("stop")) as load:
                with pytest.raises(error, match="stop"):
                    await task_worker._settle_ordinary_task_cancellation_after_quiescence(
                        store,
                        root.id,
                        "owner",
                        claim_generation=root.claim_generation,
                        original=original,
                    )
                assert load.await_count == count

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "case", ["operator", "successor", "cancel", "unavailable", "before", "after", "unreadable"]
)
def test_deferral_request_readback_keeps_original_authority(monkeypatch, case):
    async def scenario():
        store = InMemoryTaskStore()
        job = await store.create_task(TaskCreate(type="job", restartable=True))
        claimed = await store.claim_task("owner")
        held = await store.mark_claimed_task_execution_started(
            job.id, "owner", claim_generation=claimed.claim_generation
        )
        calls = []
        winner = None
        write = store.request_claimed_task_cancellation
        load = store.load_task
        reads = []

        async def read(task_id):
            reads.append(task_id)
            if case == "unreadable" or (case in {"before", "after"} and len(reads) == 1):
                raise ConnectionError("unavailable readback")
            return await load(task_id)

        monkeypatch.setattr(store, "load_task", read)

        async def interrupt(*args, **kwargs):
            nonlocal winner
            calls.append(kwargs["claim_generation"])
            if case == "operator":
                winner = await store.cancel_task(job.id, {"code": "operator"})
            elif case == "successor":
                await store.release_task(job.id, "owner", claim_generation=held.claim_generation)
                winner = await store.claim_task("owner")
            elif case == "cancel":
                raise asyncio.CancelledError("caller")
            elif case == "after":
                winner = await write(*args, **kwargs)
            elif case == "before" and len(calls) == 2:
                winner = await write(*args, **kwargs)
                return winner
            raise ConnectionError("no acknowledgement")

        monkeypatch.setattr(store, "request_claimed_task_cancellation", interrupt)
        pending = task_worker._request_deferral_cancellation(
            store, held, "owner", {"code": "event_completed"}
        )
        if case == "cancel":
            with pytest.raises(asyncio.CancelledError, match="caller"):
                await pending
        elif case in {"unavailable", "unreadable"}:
            with pytest.raises(ConnectionError):
                await pending
        else:
            assert await pending == (case != "successor")
            assert await load(job.id) == winner
        if case in {"before", "after", "unreadable"}:
            assert reads == [job.id, job.id]
        assert calls == [held.claim_generation] * (2 if case in {"unavailable", "before"} else 1)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("reason", ["cancel", "elapsed"])
def test_worker_settles_cancellation_or_expiry_at_return(backend, sqlite_resources, reason):
    async def scenario():
        async with queue(backend, sqlite_resources) as (store, clock):
            task = await store.create_task(
                TaskCreate(
                    type="job",
                    restartable=True,
                    retry_budget=TaskRetryBudget(max_elapsed_seconds=60),
                )
            )

            async def handler(app, claimed, worker_id):
                if reason == "cancel":
                    await store.cancel_task(claimed.id, {"code": "operator"})
                else:
                    clock.now += timedelta(seconds=60)
                return TaskDeferred(delay_seconds=1)

            async with CayuApp(task_store=store, enable_logging=False) as app:
                assert (
                    await run_task_worker(app, store, handler, worker_id="owner", max_tasks=1) == 1
                )
            final = await store.load_task(task.id)
            if reason == "cancel":
                assert final.status is TaskStatus.CANCELLED
                assert final.error["code"] == "operator"
            else:
                assert final.status is TaskStatus.FAILED
                assert final.error["code"] == "event_elapsed_exhausted"
            assert final.available_at is None and final.restart_count == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("mode", ["ordinary", "scheduled", "retry", "contract", "attached"])
def test_unsupported_modes_keep_the_claim(backend, sqlite_resources, mode):
    async def scenario():
        async with queue(backend, sqlite_resources) as (store, clock):
            options = {}
            if mode == "scheduled":
                options.update(
                    restartable=True, available_at=clock.now, schedule_policy=TaskSchedulePolicy()
                )
            elif mode == "retry":
                options["retry_policy"] = TaskRetryPolicy(max_attempts=2)
            elif mode == "contract":
                contract = _contract()
                await store.publish_work_contract(contract)
                options["work_contract"] = contract.reference()
            elif mode == "attached":
                options["restartable"] = True
            await store.create_task(TaskCreate(task_id="job", type="job", **options))
            task = await store.claim_task("owner")
            if mode == "attached":
                task = await _attach_session(store, task)
            with pytest.raises(ValueError, match="unattached|already attached"):
                await defer(store, task)
            assert await store.load_task(task.id) == task

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_waiting_does_not_extend_the_event(backend, sqlite_resources):
    async def scenario():
        async with queue(backend, sqlite_resources) as (store, clock):
            await store.create_task(
                TaskCreate(
                    type="job",
                    restartable=True,
                    retry_budget=TaskRetryBudget(max_elapsed_seconds=10),
                )
            )
            task = await store.claim_task("owner")
            await defer(store, task, 20)
            clock.now += timedelta(seconds=10)
            await reconcile_task_event_deadlines(store)
            cancelled = await store.load_task(task.id)
            assert cancelled.status is TaskStatus.CANCELLED
            assert cancelled.error["code"] == "event_elapsed_exhausted"
            clock.now += timedelta(seconds=10)
            assert await store.claim_task("peer") is None

    asyncio.run(scenario())


@pytest.mark.parametrize("phase", ["ack", "lost_ack", "lock", "after", "operator"])
def test_shutdown_preserves_observed_deferral(phase):
    async def scenario():
        clock = Clock()
        entered, proceed = asyncio.Event(), asyncio.Event()
        releasing, commit = asyncio.Event(), asyncio.Event()
        releases = []
        unavailable = phase == "lost_ack"

        async def block():
            entered.set()
            await proceed.wait()

        class Store(InMemoryTaskStore):
            verified_work_mutations_are_cancellation_quiescent = True

            async def _settle_task_group_execution(self, task):
                if phase in {"ack", "lost_ack"}:
                    await block()
                    if unavailable:
                        raise ConnectionError("acknowledgement unavailable")
                await super()._settle_task_group_execution(task)

            async def release_task(self, *args, **kwargs):
                releases.append(kwargs["claim_generation"])
                if phase == "lock":
                    # Leave the real release waiting to enter the store transaction.
                    await self._lock.acquire()
                    entered.set()
                elif phase == "operator":
                    await block()
                elif phase == "ack":
                    releasing.set()
                    await commit.wait()
                result = await super().release_task(*args, **kwargs)
                if phase == "after":
                    await block()
                return result

        store = Store(clock=lambda: clock.now, ownership_clock=lambda: clock.lease)
        task = await store.create_task(
            TaskCreate(type="job", restartable=True, max_restarts=0, concurrency_key="thread")
        )

        async def handler(*args):
            return TaskDeferred(delay_seconds=3)

        async with CayuApp(task_store=store, enable_logging=False) as app:
            worker = asyncio.create_task(
                run_task_worker(app, store, handler, worker_id="owner", max_tasks=1)
            )
            try:
                await asyncio.wait_for(entered.wait(), 10)
                if phase == "operator":
                    await store.cancel_task(task.id, {"code": "operator"})
                worker.cancel()
                await asyncio.sleep(0)
                worker.cancel()
                if phase == "ack":
                    proceed.set()
                    await asyncio.wait_for(releasing.wait(), 10)
                    worker.cancel()
                    await asyncio.sleep(0)
                    assert not worker.done()
            finally:
                commit.set()
                if phase == "lock" and entered.is_set():
                    store._lock.release()
                proceed.set()
                if not entered.is_set():
                    worker.cancel()
                with pytest.raises(asyncio.CancelledError) as caught:
                    await asyncio.wait_for(worker, 10)
            if phase == "lost_ack":
                pending = caught.value.__cause__
                assert isinstance(pending, TaskExecutionSettlementPending)
                unavailable = False
                assert await retry_until_settled(pending.settlement) == TaskDeferred(
                    delay_seconds=3
                )
        row = await store.load_task(task.id)
        assert releases == [1] and row.restart_count == 0
        assert await store.claim_task("peer") is None
        if phase == "operator":
            assert row.status is TaskStatus.CANCELLED and row.error["code"] == "operator"
        else:
            assert row.status is TaskStatus.PENDING and row.claim_generation == 2
            assert row.available_at == clock.now + timedelta(seconds=3)
            clock.now = row.available_at
            assert (await store.claim_task("peer")).claim_generation == 3

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "case", ["transient", "lost_reply", "successor", "operator", "reclaim", "expiry"]
)
def test_release_reconciles_only_the_original_claim(monkeypatch, case):
    async def scenario():
        clock = Clock()
        store = InMemoryTaskStore(clock=lambda: clock.now, ownership_clock=lambda: clock.lease)
        task = await store.create_task(TaskCreate(type="job", restartable=True))
        original = store.release_task
        generations = []
        observed = None

        async def release(*args, **kwargs):
            nonlocal observed
            generations.append(kwargs["claim_generation"])
            if len(generations) == 1:
                held = await store.load_task(task.id)
                if case in {"transient", "lost_reply", "successor"}:
                    if case != "transient":
                        pending = await original(*args, **kwargs)
                        clock.now = pending.available_at
                        if case == "successor":
                            observed = await store.claim_task("owner")
                    raise ConnectionError("release interrupted")
                if case == "operator":
                    await store.cancel_task(task.id, {"code": "operator"})
                clock.lease = held.lease_expires_at
                if case == "reclaim":
                    await store.reclaim_expired()
                observed = held
            return await original(*args, **kwargs)

        async def handler(*args):
            return TaskDeferred(delay_seconds=3)

        monkeypatch.setattr(store, "release_task", release)
        due = clock.now + timedelta(seconds=3)
        async with CayuApp(task_store=store, enable_logging=False) as app:
            assert await run_task_worker(app, store, handler, worker_id="owner", max_tasks=1) == 1
        row = await store.load_task(task.id)
        ambiguous = case in {"transient", "lost_reply", "successor"}
        assert generations == ([1, 1] if ambiguous else [1])
        assert row.restart_count == 0
        if case in {"successor", "expiry"}:
            assert row == observed and row.status is TaskStatus.CLAIMED
        elif case in {"transient", "lost_reply"}:
            assert row.status is TaskStatus.PENDING and row.available_at == due
            assert row.claim_generation == 2
        else:
            assert row.status is TaskStatus.CANCELLED
            assert row.error["code"] == (
                "operator" if case == "operator" else "task_worker_lease_expired_after_dispatch"
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("reconcile", [False, True])
def test_successful_peer_cancels_deferred_sibling(backend, sqlite_resources, reconcile):
    async def scenario():
        async with queue(backend, sqlite_resources) as (store, _):
            request = TaskCreate(
                type="job",
                event_id="shared",
                restartable=True,
                retry_budget=TaskRetryBudget(max_attempts=2),
            )
            task = await store.create_task(request)

            async def handler(app, claimed, worker_id):
                await store.create_task(request)
                peer = await store.claim_task("peer")
                await complete_managed_task(store, peer, "peer", {"ok": True})
                if reconcile:
                    await reconcile_task_event_deadlines(store)
                return TaskDeferred(delay_seconds=3)

            async with CayuApp(task_store=store, enable_logging=False) as app:
                assert (
                    await run_task_worker(app, store, handler, worker_id="owner", max_tasks=1) == 1
                )
            row = await store.load_task(task.id)
            event = await store.load_task_retry_key(task.invocation.event_retry_key)
            assert row.status is TaskStatus.CANCELLED and row.error["code"] == "event_completed"
            assert (
                event.status.value == "succeeded" and event.attempts == event.settled_attempts == 2
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(
    "order",
    [
        "return_first",
        "cancel_first",
        "caught",
        "propagated",
        "operator",
        "peer",
        "expiry",
        "timeout",
    ],
)
def test_shutdown_uses_joined_callback_result(backend, sqlite_resources, order):
    async def scenario():
        async with queue(backend, sqlite_resources) as (store, clock):
            request = TaskCreate(
                type="job",
                restartable=True,
                max_restarts=0,
                event_id="delivery",
                retry_budget=TaskRetryBudget(max_attempts=2),
            )
            job = await store.create_task(request)
            started, finish = asyncio.Event(), asyncio.Event()
            interrupted = asyncio.Event()

            async def handler(app, task, worker_id):
                started.set()
                try:
                    await finish.wait()
                except asyncio.CancelledError:
                    interrupted.set()
                    if order == "propagated":
                        raise
                    await finish.wait()
                return TaskDeferred(delay_seconds=7)

            async with CayuApp(task_store=store, enable_logging=False) as app:
                options = (
                    {"execution_timeout_s": 0.1, "execution_grace_s": 0}
                    if order == "timeout"
                    else {}
                )
                worker = sqlite_resources.task(
                    run_task_worker(app, store, handler, worker_id="owner", max_tasks=1, **options)
                )
                try:
                    await asyncio.wait_for(started.wait(), 10)
                    if order == "return_first":
                        finish.set()
                    if order == "timeout":
                        await asyncio.wait_for(interrupted.wait(), 10)
                    worker.cancel()
                    if order in {"caught", "operator", "peer", "expiry"}:
                        await asyncio.wait_for(interrupted.wait(), 10)
                        if order == "operator":
                            await store.cancel_task(job.id, {"code": "operator"})
                        elif order == "peer":
                            await store.create_task(request)
                            peer = await store.claim_task("peer")
                            await complete_managed_task(store, peer, "peer", {"ok": True})
                        elif order == "expiry":
                            held = await store.load_task(job.id)
                            clock.lease = held.lease_expires_at
                        worker.cancel()
                    if order != "propagated":
                        finish.set()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(worker, 10)
                finally:
                    finish.set()
                    if not worker.done():
                        worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
            row = await store.load_task(job.id)
            if order == "propagated":
                assert row.restart_count == 1 and await store.claim_task("peer") is not None
                return
            assert row.restart_count == 0
            if order == "expiry":
                assert row == held
                return
            assert await store.claim_task("peer") is None
            if order in {"operator", "peer"}:
                assert row.status is TaskStatus.CANCELLED
                assert row.error["code"] == (
                    "operator" if order == "operator" else "event_completed"
                )
            elif order == "timeout":
                assert row.status is TaskStatus.FAILED and row.available_at is None
            else:
                assert interrupted.is_set() == (order == "caught")
                assert row.status is TaskStatus.PENDING and row.claim_generation == 2
                assert row.available_at == clock.now + timedelta(seconds=7)
                clock.now = row.available_at
                assert (await store.claim_task("peer")).claim_generation == 3

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(
    "outcome",
    [
        "restart",
        "cleanup_delay",
        "published_delay",
        "published_delay_worker",
        "published_delay_event",
    ],
)
def test_process_stop_hands_back_joined_result(backend, sqlite_resources, monkeypatch, outcome):
    async def scenario():
        async with queue(backend, sqlite_resources) as (store, clock):
            published = outcome.startswith("published_delay")
            budget = (
                TaskRetryBudget(max_elapsed_seconds=60)
                if outcome == "published_delay_event"
                else None
            )
            timeout = 60 if outcome == "published_delay_worker" else None
            job = await store.create_task(
                TaskCreate(type="job", restartable=True, retry_budget=budget)
            )
            stopping, entered = asyncio.Event(), asyncio.Event()
            recorded, finish = asyncio.Event(), asyncio.Event()
            cleaning = asyncio.Event()
            save = store.save_task_worker_stop

            async def record(stop):
                await save(stop)
                recorded.set()

            monkeypatch.setattr(store, "save_task_worker_stop", record)
            if published:
                acknowledge = type(store)._settle_task_group_execution

                async def delayed_ack(self, task):
                    entered.set()
                    await finish.wait()
                    await acknowledge(self, task)

                monkeypatch.setattr(type(store), "_settle_task_group_execution", delayed_ack)

            async def handler(app, task, worker_id):
                if budget or timeout:
                    limit = current_handler_time_limit()
                    assert limit and limit.source == ("task_event" if budget else "task_worker")
                if not published:
                    entered.set()
                    try:
                        await finish.wait()
                    except asyncio.CancelledError:
                        cleaning.set()
                        await finish.wait()
                        if outcome == "restart":
                            raise
                return TaskDeferred(delay_seconds=7)

            async with CayuApp(task_store=store, enable_logging=False) as app:
                with (
                    patch.object(store, "release_task", wraps=store.release_task) as release,
                    patch.object(store, "restart_task", wraps=store.restart_task) as restart,
                    process_stop(stopping),
                ):
                    worker = sqlite_resources.task(
                        run_task_worker(
                            app, store, handler, worker_id="owner", execution_timeout_s=timeout
                        )
                    )
                    try:
                        await asyncio.wait_for(entered.wait(), 10)
                        stopping.set()
                        if not published:
                            await asyncio.wait_for(cleaning.wait(), 10)
                        await asyncio.wait_for(recorded.wait(), 10)
                        [stop] = await store.load_task_worker_stops([job.id])
                        held = await store.load_task(job.id)
                        assert stop.names(held) and held.status is TaskStatus.CLAIMED
                        assert not worker.done() and await store.claim_task("peer") is None
                        release.assert_not_awaited()
                        restart.assert_not_awaited()
                        clock.now += timedelta(seconds=1)
                        finish.set()
                        assert await asyncio.wait_for(worker, 10) == 1
                    finally:
                        finish.set()
                        if not worker.done():
                            worker.cancel()
                        await asyncio.gather(worker, return_exceptions=True)
            assert await store.load_task_worker_stops([job.id]) == []
            row = await store.load_task(job.id)
            assert row.status is TaskStatus.PENDING and row.invocation == job.invocation
            assert row.worker_id is row.lease_expires_at is None
            assert row.claim_generation == held.claim_generation + 1
            if outcome == "restart":
                restart.assert_awaited_once()
                release.assert_not_awaited()
                assert row.restart_count == 1 and row.restart_history == ()
            else:
                release.assert_awaited_once()
                restart.assert_not_awaited()
                assert row.restart_count == 0 and row.available_at == clock.now + timedelta(
                    seconds=7
                )
                clock.now = row.available_at - timedelta.resolution
                assert await store.claim_task("peer") is None
                clock.now = row.available_at
            peer = await store.claim_task("peer")
            assert peer.id == job.id and peer.claim_generation == row.claim_generation + 1

    asyncio.run(scenario())


def test_owner_shutdown_joins_deferred_cleanup_past_hard_limit():
    async def scenario():
        store = InMemoryTaskStore()
        job = await store.create_task(TaskCreate(type="job", restartable=True))
        entered, cleaning = asyncio.Event(), asyncio.Event()
        finish, joined = asyncio.Event(), asyncio.Event()
        timeout = 0.5

        async def handler(app, task, worker_id):
            entered.set()
            try:
                await finish.wait()
            except asyncio.CancelledError:
                assert not current_handler_time_limit().cancelled
                cleaning.set()
                await finish.wait()
                joined.set()
                return TaskDeferred(delay_seconds=7)

        async with CayuApp(task_store=store, enable_logging=False) as app:
            worker = asyncio.create_task(
                run_task_worker(
                    app,
                    store,
                    handler,
                    worker_id="owner",
                    max_tasks=1,
                    execution_timeout_s=timeout,
                    execution_grace_s=0,
                )
            )
            try:
                await asyncio.wait_for(entered.wait(), 5)
                worker.cancel()
                await asyncio.wait_for(cleaning.wait(), 5)
                # The handler started its timer before cleanup began.
                done, _ = await asyncio.wait({worker}, timeout=timeout)
                assert not done and await store.claim_task("peer") is None
                finish.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(worker, 5)
            finally:
                finish.set()
                if not worker.done():
                    worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
        assert joined.is_set()
        row = await store.load_task(job.id)
        assert row.status is TaskStatus.FAILED and row.restart_count == 0
        assert row.error["error"] == "ExecutionDeadlineExceeded"
        assert row.error["handler_cancelled"] is False

    asyncio.run(scenario())


def test_shutdown_retains_replacement_heartbeat_and_release_failures(monkeypatch):
    async def scenario():
        store = InMemoryTaskStore()
        job = await store.create_task(TaskCreate(type="job", restartable=True))
        started, joining, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()
        heartbeat_error = RuntimeError("heartbeat failed")
        release_error = RuntimeError("release failed")
        heartbeats = []

        async def heartbeat(store, task_id, worker_id, lease_seconds, stop, **kwargs):
            heartbeats.append(asyncio.current_task())
            if len(heartbeats) == 1:
                await started.wait()
                worker.cancel()
                return task_worker._TaskHeartbeatOutcome.CANCELLATION_REQUESTED
            await stop.wait()
            joining.set()
            await finish.wait()
            raise heartbeat_error

        async def handler(*args):
            started.set()
            try:
                await finish.wait()
            except asyncio.CancelledError:
                return TaskDeferred(delay_seconds=7)

        monkeypatch.setattr(task_worker, "_heartbeat_until", heartbeat)
        async with CayuApp(task_store=store, enable_logging=False) as app:
            with patch.object(store, "release_task", side_effect=release_error) as release:
                worker = asyncio.create_task(
                    run_task_worker(app, store, handler, worker_id="owner", max_tasks=1)
                )
                try:
                    await asyncio.wait_for(joining.wait(), 5)
                    release.assert_awaited_once()
                    assert not worker.done()
                    finish.set()
                    with pytest.raises(asyncio.CancelledError) as caught:
                        await asyncio.wait_for(worker, 5)
                finally:
                    finish.set()
                    if not worker.done():
                        worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
        assert len(heartbeats) == 2 and all(task.done() for task in heartbeats)
        failures = caught.value.__cause__
        assert isinstance(failures, BaseExceptionGroup)
        assert failures.exceptions == (heartbeat_error, release_error)
        row = await store.load_task(job.id)
        assert row.status is TaskStatus.CLAIMED and row.restart_count == 0

    asyncio.run(scenario())


def test_malformed_deferral_cannot_trigger_an_immediate_release():
    async def scenario():
        store = InMemoryTaskStore()
        job = await store.create_task(TaskCreate(type="job", restartable=True))

        async def handler(*args):
            result = TaskDeferred(delay_seconds=7)
            object.__setattr__(result, "delay_seconds", None)
            return result

        async with CayuApp(task_store=store, enable_logging=False) as app:
            with patch.object(store, "release_task", wraps=store.release_task) as release:
                assert (
                    await run_task_worker(app, store, handler, worker_id="owner", max_tasks=1) == 1
                )
                release.assert_not_awaited()
        row = await store.load_task(job.id)
        assert row.status is TaskStatus.FAILED and row.error["error"] == "ValueError"

    asyncio.run(scenario())


@pytest.mark.parametrize("order", ["terminal_first", "owner_first", "process_first"])
def test_shutdown_preserves_timer_when_heartbeat_reports_completion(monkeypatch, order):
    async def scenario():
        store = InMemoryTaskStore()
        job = await store.create_task(TaskCreate(type="job", restartable=True))
        terminal, publish = asyncio.Event(), asyncio.Event()
        stopping, finish = asyncio.Event(), asyncio.Event()
        interrupts = []
        heartbeat = task_worker._heartbeat_until
        quiesce = task_worker._heartbeat_during_quiescence

        async def observe_heartbeat(*args, **kwargs):
            result = await heartbeat(*args, **kwargs)
            if result is task_worker._TaskHeartbeatOutcome.TERMINAL:
                terminal.set()
                if order != "terminal_first":
                    await publish.wait()
            return result

        def begin_cleanup(*args, **kwargs):
            # Let the real terminal result reach the worker after shutdown
            # selection but before the shielded cleanup gets its first turn.
            current = quiesce(*args, **kwargs)
            assert current.done() == (order == "terminal_first")
            publish.set()
            return current

        async def handler(app, task, worker_id):
            await complete_managed_task(store, task, worker_id, {"ok": True})
            try:
                await finish.wait()
            except asyncio.CancelledError:
                interrupts.append(current_handler_time_limit().cancelled)
                raise

        monkeypatch.setattr(task_worker, "_heartbeat_until", observe_heartbeat)
        monkeypatch.setattr(task_worker, "_heartbeat_during_quiescence", begin_cleanup)
        async with CayuApp(task_store=store, enable_logging=False) as app:
            with process_stop(stopping):
                worker = asyncio.create_task(
                    run_task_worker(
                        app,
                        store,
                        handler,
                        worker_id="owner",
                        max_tasks=1,
                        execution_timeout_s=3,
                        execution_grace_s=0,
                    )
                )
                try:
                    await asyncio.wait_for(terminal.wait(), 5)
                    completed = await store.load_task(job.id)
                    assert completed.status is TaskStatus.COMPLETED and not interrupts
                    if order == "process_first":
                        stopping.set()
                    else:
                        worker.cancel()
                    done, _ = await asyncio.wait({worker}, timeout=5)
                    assert done and publish.is_set() and interrupts == [True]
                    if order == "process_first":
                        assert await worker == 1
                    else:
                        with pytest.raises(asyncio.CancelledError):
                            await worker
                finally:
                    finish.set()
                    publish.set()
                    if not worker.done():
                        worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
        assert await store.load_task(job.id) == completed
        assert await store.load_task_worker_stops([job.id]) == []

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("shutdown", ["owner", "process", "ordinary"])
@pytest.mark.parametrize(
    "exit_path", ["propagate", "swallow", "raise", "prepared", "live_prepared", "defer"]
)
def test_worker_timeout_keeps_evidence(backend, sqlite_resources, monkeypatch, shutdown, exit_path):
    async def scenario():
        async with queue(backend, sqlite_resources) as (store, clock):
            job = await store.create_task(TaskCreate(type="job", restartable=True))
            stopping, interrupted = asyncio.Event(), asyncio.Event()
            entered = asyncio.get_running_loop().create_future()
            advance = _hold_handler_clock(monkeypatch)
            handback = task_worker._restart_task_handler_after_shutdown
            calls = []
            attempt = None

            async def selected(*args, **kwargs):
                # Shutdown selected handback. Let the hard timer interrupt first,
                # advancing less than the heartbeat interval.
                advance()
                await interrupted.wait()
                await handback(*args, **kwargs)

            async def handler(app, task, worker_id):
                nonlocal attempt
                calls.append(task.claim_generation)
                if exit_path in {"prepared", "live_prepared"}:
                    authority = build_local_execution_attempt_authority(
                        app=app,
                        task=task,
                        worker_id=worker_id,
                        request=LocalExecutionAttemptRequest(
                            effect_lineage_id="effect", argv=("job",)
                        ),
                    )
                    attempt = await store.prepare_local_execution_attempt(authority)
                    assert not attempt.retry_admissible
                entered.set_result(None)
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    interrupted.set()
                    assert current_handler_time_limit().cancelled
                    if exit_path != "live_prepared":
                        clock.lease = task.lease_expires_at
                    if exit_path == "swallow":
                        return None
                    if exit_path == "raise":
                        raise RuntimeError("cleanup failed") from None
                    if exit_path == "defer":
                        return TaskDeferred(delay_seconds=9)
                    raise

            monkeypatch.setattr(task_worker, "_restart_task_handler_after_shutdown", selected)
            with process_stop(stopping):
                async with CayuApp(task_store=store, enable_logging=False) as app:
                    worker = sqlite_resources.task(
                        run_task_worker(
                            app,
                            store,
                            handler,
                            worker_id="owner",
                            max_tasks=1,
                            execution_timeout_s=_HANDLER_TIMEOUT,
                            execution_grace_s=0,
                        )
                    )
                    await _wait_for_entry(worker, entered)
                    if shutdown == "owner":
                        worker.cancel("caller")
                        with pytest.raises(asyncio.CancelledError, match="caller"):
                            await worker
                    else:
                        if shutdown == "ordinary":
                            advance()
                        else:
                            stopping.set()
                        assert await worker == 1

            before = await store.load_task(job.id)
            clock.lease += timedelta(hours=1)
            await store.reclaim_expired()
            settled = await reconcile_abandoned_tasks(
                store,
                live_worker_ids=[],
                validator_id="app",
                validator_version="1",
                settlement="restart",
            )
            assert calls == [1] and interrupted.is_set()
            assert before.status is TaskStatus.CLAIMED and before.claim_generation == 1
            assert before.status_reason == "cancellation_requested"
            error = before.status_payload["error"]
            assert error["code"] == "task_handler_timeout" and error["handler_cancelled"]
            if exit_path == "raise":
                assert error["handler_failure"]["error"] == "RuntimeError"
            key = task_worker._worker_failure_terminalization_key(job.id, "owner", 1)
            assert await store.load_task_terminalization_receipt(job.id, key) is None
            assert await store.claim_task("next") is None
            if attempt is None:
                [cancelled] = settled
                assert cancelled.status is TaskStatus.CANCELLED and cancelled.restart_count == 0
            else:
                assert settled == [] and await store.load_task(job.id) == before
                assert (
                    await store.load_local_execution_attempt(attempt.authority.attempt_id)
                    == attempt
                )

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize("shutdown", ["owner", "process"])
@pytest.mark.parametrize(
    ("winner", "outcome"),
    [
        ("return", "defer"),
        ("deadline", "defer"),
        ("deadline", "propagate"),
        ("deadline", "raise"),
        ("deadline", "swallow"),
        ("deadline", "operator"),
        ("deadline", "lost_ack"),
        ("event", "propagate"),
        ("shutdown", "propagate"),
        ("shutdown", "raise"),
        ("shutdown", "swallow"),
    ],
)
def test_shutdown_checks_live_callback_when_cleanup_starts(monkeypatch, shutdown, winner, outcome):
    async def scenario():
        # Advance the real asyncio timer and the handler's monotonic deadline
        # together. Keep the store clock fixed so event reconciliation cannot win.
        loop = asyncio.get_running_loop()
        now = loop.time
        offset = 0
        monkeypatch.setattr(loop, "time", lambda: now() + offset)
        monkeypatch.setattr("cayu.deadlines.time", SimpleNamespace(monotonic=loop.time))
        timeout = 10
        budget = TaskRetryBudget(max_elapsed_seconds=timeout) if winner == "event" else None
        clock = Clock()
        store = InMemoryTaskStore(clock=lambda: clock.now)
        job = await store.create_task(TaskCreate(type="job", restartable=True, retry_budget=budget))
        entered, selected, ready = asyncio.Event(), asyncio.Event(), asyncio.Event()
        stopping, finish = asyncio.Event(), asyncio.Event()
        interrupts = []
        restart = task_worker._restart_task_handler_after_shutdown
        acknowledge = type(store)._settle_task_group_execution
        unavailable = outcome == "lost_ack"

        async def delayed_shutdown(*args, **kwargs):
            # Let the callback return or the hard timer fire after shutdown
            # selects this claim but before cleanup can decide to interrupt.
            selected.set()
            if winner != "shutdown":
                await ready.wait()
            await restart(*args, **kwargs)

        async def delayed_ack(self, task):
            if unavailable:
                raise ConnectionError("acknowledgement unavailable")
            if winner == "return":
                ready.set()
                await finish.wait()
            await acknowledge(self, task)

        async def handler(app, task, worker_id):
            entered.set()
            try:
                await selected.wait()
                if winner != "return":
                    await finish.wait()
            except asyncio.CancelledError:
                interrupts.append(current_handler_time_limit())
                ready.set()
                await finish.wait()
                if outcome in {"propagate", "operator", "lost_ack"}:
                    raise
                if outcome == "raise":
                    raise RuntimeError("cleanup failed") from None
                if outcome == "swallow":
                    return None
            return TaskDeferred(delay_seconds=7)

        monkeypatch.setattr(task_worker, "_restart_task_handler_after_shutdown", delayed_shutdown)
        monkeypatch.setattr(type(store), "_settle_task_group_execution", delayed_ack)
        async with CayuApp(task_store=store, enable_logging=False) as app:
            with (
                patch.object(store, "restart_task", wraps=store.restart_task) as requeue,
                patch.object(store, "release_task", wraps=store.release_task) as release,
                process_stop(stopping),
            ):
                worker = asyncio.create_task(
                    run_task_worker(
                        app,
                        store,
                        handler,
                        worker_id="owner",
                        max_tasks=1,
                        execution_timeout_s=None if budget else timeout,
                        execution_grace_s=0,
                    )
                )
                try:
                    await asyncio.wait_for(entered.wait(), 5)
                    if shutdown == "owner":
                        worker.cancel()
                    else:
                        stopping.set()
                    await asyncio.wait_for(selected.wait(), 5)
                    if winner in {"deadline", "event"}:
                        offset += timeout
                    await asyncio.wait_for(ready.wait(), 5)
                    if winner == "shutdown":
                        # Only the join crosses the deadline. Shutdown owns the interrupt.
                        offset += timeout
                    await asyncio.sleep(0)
                    assert not worker.done()
                    assert (await store.load_task(job.id)).status is TaskStatus.CLAIMED
                    if outcome == "operator":
                        await store.cancel_task(job.id, {"code": "operator"})
                    finish.set()
                    if unavailable:
                        error = (
                            asyncio.CancelledError
                            if shutdown == "owner"
                            else TaskExecutionSettlementPending
                        )
                        with pytest.raises(error) as caught:
                            await asyncio.wait_for(worker, 5)
                        [pending] = pending_task_execution_settlements(caught.value)
                        unavailable = False
                        assert await retry_until_settled(pending) is None
                    elif shutdown == "owner":
                        with pytest.raises(asyncio.CancelledError):
                            await asyncio.wait_for(worker, 5)
                    else:
                        assert await asyncio.wait_for(worker, 5) == 1
                finally:
                    finish.set()
                    ready.set()
                    if not worker.done():
                        worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
        row = await store.load_task(job.id)
        assert await store.load_task_worker_stops([job.id]) == []
        if winner == "shutdown":
            [limit] = interrupts
            assert limit.expired and not limit.cancelled
            requeue.assert_awaited_once()
            release.assert_not_awaited()
            assert row.status is TaskStatus.PENDING and row.restart_count == 1
            assert (await store.claim_task("peer")).id == job.id
            return
        requeue.assert_not_awaited()
        assert row.restart_count == 0 and await store.claim_task("peer") is None
        if winner in {"deadline", "event"}:
            [limit] = interrupts
            assert limit.cancelled
            release.assert_not_awaited()
            if outcome == "operator":
                assert row.status is TaskStatus.CANCELLED and row.error["code"] == "operator"
                return
            assert row.status is TaskStatus.FAILED and row.error["handler_cancelled"] is True
            assert row.error["error"] == "ExecutionDeadlineExceeded"
            if outcome == "raise":
                assert row.error["handler_failure"]["error"] == "RuntimeError"
            if winner == "event":
                assert row.error["code"] == "event_elapsed_exhausted"
                assert row.error["event_max_elapsed_seconds"] == timeout
        else:
            assert not interrupts
            release.assert_awaited_once()
            assert row.status is TaskStatus.PENDING and row.available_at is not None

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_restart_replay_survives_a_blocked_successor(backend, sqlite_resources):
    async def scenario():
        async with queue(backend, sqlite_resources) as (store, clock):
            job = await store.create_task(TaskCreate(type="job", restartable=True))
            evidence = dict(
                validator_id="app", validator_version="1", evidence_id="gone", max_restarts=1
            )

            async def enter():
                claim = await store.claim_task("owner")
                return await store.mark_claimed_task_execution_started(
                    job.id, "owner", claim_generation=claim.claim_generation
                )

            first = await enter()
            clock.lease = first.lease_expires_at
            await store.reclaim_expired()
            lost = await store.load_task(job.id)
            restarted = await restart_observed_abandoned_task(store, lost, **evidence)
            assert restarted.restart_count == 1
            current = await enter()
            authority = build_local_execution_attempt_authority(
                app=CayuApp(task_store=store, enable_logging=False),
                task=current,
                worker_id="owner",
                request=LocalExecutionAttemptRequest(effect_lineage_id="effect", argv=("job",)),
            )
            await store.prepare_local_execution_attempt(authority)
            clock.lease = current.lease_expires_at
            pending = await store.request_claimed_task_cancellation(
                job.id,
                "owner",
                claim_generation=current.claim_generation,
                error={"code": "task_worker_lease_authority_lost"},
            )
            # The previous reply was lost. A new recovery can race the worker's drain.
            assert await restart_observed_abandoned_task(store, lost, **evidence) == pending
            with pytest.raises(TaskTerminalizationConflict, match="local execution"):
                await restart_observed_abandoned_task(
                    store, pending, **{**evidence, "evidence_id": "second"}
                )
            await task_worker._settle_ordinary_task_cancellation_after_quiescence(
                store,
                job.id,
                "owner",
                claim_generation=first.claim_generation,
                original=first,
            )
            assert await store.load_task(job.id) == pending

    asyncio.run(scenario())


@pytest.mark.parametrize("blocked", [False, True])
def test_postgres_guarded_root_recovery(postgres_test_dsn, blocked):
    from cayu.storage.migrations import SchemaMode
    from cayu.storage.tasks_postgres import PostgresTaskStore

    async def scenario():
        store = PostgresTaskStore(postgres_test_dsn, schema_mode=SchemaMode.CREATE, max_size=1)
        try:
            job = await store.create_task(TaskCreate(type="job", restartable=True))
            claim = await store.claim_task("owner")
            entered = await store.mark_claimed_task_execution_started(
                job.id, "owner", claim_generation=claim.claim_generation
            )
            if blocked:
                authority = build_local_execution_attempt_authority(
                    app=CayuApp(task_store=store, enable_logging=False),
                    task=entered,
                    worker_id="owner",
                    request=LocalExecutionAttemptRequest(effect_lineage_id="effect", argv=("job",)),
                )
                await store.prepare_local_execution_attempt(authority)
                await store.request_claimed_task_cancellation(
                    job.id,
                    "owner",
                    claim_generation=entered.claim_generation,
                    error={"code": "task_worker_lease_authority_lost"},
                )
            async with store._pool.connection() as conn:
                await conn.execute(
                    "UPDATE cayu_tasks SET lease_expires_at = clock_timestamp() WHERE id = %s",
                    (job.id,),
                )
                await conn.execute(
                    "SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL REPEATABLE READ"
                )
                await conn.commit()
            await store.reclaim_expired()
            held = await store.load_task(job.id)
            assert held.claim_generation == entered.claim_generation + (not blocked)
            await task_worker._settle_ordinary_task_cancellation_after_quiescence(
                store,
                job.id,
                "owner",
                claim_generation=entered.claim_generation,
                original=entered,
            )
            for mode in ("restart", "cancel"):
                assert (
                    await reconcile_abandoned_tasks(
                        store,
                        live_worker_ids=[],
                        validator_id="exit",
                        validator_version="1",
                        settlement=mode,
                        max_restarts=0,
                    )
                    == []
                )
            if blocked:
                assert await store.load_task(job.id) == held
                await reconcile_abandoned_task_cancellation(
                    store, job.id, validator_id="app", validator_version="1", evidence_id="checked"
                )
            row = await store.load_task(job.id)
            assert row.status is TaskStatus.CANCELLED and row.restart_count == 0
            key = held.status_payload["terminalization_idempotency_key"]
            assert (await store.load_task_terminalization_receipt(job.id, key)).task == row
            assert await store.claim_task("replacement") is None
        finally:
            await store.close()

    asyncio.run(asyncio.wait_for(scenario(), 30))


@pytest.mark.parametrize("waiting_on", ["event", "attempt"])
def test_postgres_deferral_sees_success_committed_during_event_lock_wait(
    postgres_test_dsn, monkeypatch, waiting_on
):
    from cayu.storage.migrations import SchemaMode
    from cayu.storage.tasks_postgres import PostgresTaskStore

    async def scenario():
        writer = PostgresTaskStore(postgres_test_dsn, schema_mode=SchemaMode.CREATE)
        reader = PostgresTaskStore(postgres_test_dsn, max_size=1)
        try:
            request = TaskCreate(
                type="job",
                restartable=True,
                event_id="shared",
                retry_budget=TaskRetryBudget(max_attempts=2, max_elapsed_seconds=None),
            )
            await writer.create_task(request)
            held = await writer.claim_task("owner")
            await writer.create_task(request)
            peer = await writer.claim_task("peer")
            key = held.invocation.event_retry_key
            assert key is not None and peer.invocation.event_retry_key == key
            if waiting_on == "attempt":
                held = await writer.mark_claimed_task_execution_started(
                    held.id, "owner", claim_generation=held.claim_generation
                )
                authority = build_local_execution_attempt_authority(
                    app=CayuApp(task_store=writer, enable_logging=False),
                    task=held,
                    worker_id="owner",
                    request=LocalExecutionAttemptRequest(effect_lineage_id="effect", argv=("job",)),
                )
                target = ("local-execution-retry-admission", f"task:{held.id}")
            else:
                target = ("retry-key", key)
            await reader.ensure_schema()
            async with reader._pool.connection() as conn:
                await conn.execute(
                    "SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL REPEATABLE READ"
                )
                await conn.commit()
                pid = conn.info.backend_pid
                assert await (await conn.execute("SHOW transaction_isolation")).fetchone() == (
                    "repeatable read",
                )

            locked = asyncio.Event()
            lock = writer._lock_verified_work_identity

            async def hold_writer_lock(cur, namespace, identity):
                await lock(cur, namespace, identity)
                if (namespace, identity) == target and not locked.is_set():
                    locked.set()
                    # Commit only after the reader has established its first snapshot
                    # and is waiting on the event lock or the prepared attempt's task row.
                    async with asyncio.timeout(10):
                        while True:
                            await cur.execute(
                                "SELECT pg_backend_pid() = ANY(pg_blocking_pids(%s))", (pid,)
                            )
                            if (await cur.fetchone())[0]:
                                break

            monkeypatch.setattr(writer, "_lock_verified_work_identity", hold_writer_lock)
            async with asyncio.timeout(20), asyncio.TaskGroup() as group:
                if waiting_on == "attempt":
                    group.create_task(writer.prepare_local_execution_attempt(authority))
                    await locked.wait()
                    failure = TaskTerminalizationRequest(
                        task_id=held.id,
                        worker_id="owner",
                        claim_generation=held.claim_generation,
                        kind=TaskTerminalKind.FAILED,
                        error={"message": "Handler timed out."},
                        idempotency_key="timeout",
                    )
                    recovery = await reader._terminalize_task(failure, deferred=True)
                    assert recovery.status_reason == "cancellation_requested"
                    assert recovery.status_payload["error"]["code"] == "task_handler_timeout"
                    assert await writer.load_task(held.id) == recovery
                    assert (
                        await writer.load_task_terminalization_receipt(held.id, "timeout") is None
                    )
                else:
                    group.create_task(complete_managed_task(writer, peer, "peer", {"ok": True}))
                    await locked.wait()
                    with pytest.raises(DeferralEventClosed) as closed:
                        await defer(reader, held)
                    event = await writer.load_task_retry_key(key)
                    assert closed.value.state == event and event.status.value == "succeeded"
                    assert (event.attempts, event.settled_attempts) == (2, 1)
                    assert await writer.load_task(held.id) == held
                    assert (await writer.load_task(peer.id)).status is TaskStatus.COMPLETED
            async with reader._pool.connection() as conn:
                assert await (await conn.execute("SHOW transaction_isolation")).fetchone() == (
                    "repeatable read",
                )
        finally:
            await reader.close()
            await writer.close()

    asyncio.run(scenario())
