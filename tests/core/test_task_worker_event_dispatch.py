"""Revalidate a delayed task's event after execution entry and access admission."""

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

import pytest

from cayu import CayuApp, resource_access
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskClaimLost,
    TaskCreate,
    TaskDeferred,
    TaskRetryBudget,
    TaskStatus,
    complete_managed_task,
    run_task_worker,
)


def _hold_lease_renewals(monkeypatch):
    """Keep the worker's one-second renewal out of a test that moves the lease clock.

    A renewal that lands after the clock passes the lease ends the worker with
    TaskClaimLost before the dispatch check under test can settle the task.
    """
    import cayu.tasks.worker as worker

    maintain = worker.run_durable_lease_heartbeat

    async def until_stopped(_seconds, stop):
        await stop.wait()
        return True

    async def held(*args, **kwargs):
        return await maintain(*args, **{**kwargs, "wait": until_stopped})

    monkeypatch.setattr(worker, "run_durable_lease_heartbeat", held)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(
    ("gate", "outcome"),
    [
        (gate, outcome)
        for gate in ("refresh", "start", "access", "decision")
        for outcome in ("peer", "expiry", "operator", "active")
    ]
    + [("decision", outcome) for outcome in ("replacement", "lease", "renewal")]
    + [("expired_lease", outcome) for outcome in ("peer", "expiry", "operator")]
    + [("write", "operator"), ("blocked", "operator")],
)
def test_deferred_event_at_dispatch(backend, gate, outcome, sqlite_resources, monkeypatch):
    async def scenario(resources):
        now = datetime.now(UTC)
        ownership = now
        clocks = {"clock": lambda: now, "ownership_clock": lambda: ownership}
        store = (
            InMemoryTaskStore(**clocks)
            if backend == "memory"
            else resources.own(SQLiteTaskStore(resources.path(), **clocks))
        )
        decision = gate in {"decision", "expired_lease", "write", "blocked"}
        sibling = outcome == "peer" or (outcome == "operator" and not decision)
        allowed = outcome in {"active", "renewal"}
        request = TaskCreate(
            type="job",
            event_id="shared",
            restartable=True,
            retry_budget=TaskRetryBudget(
                max_attempts=2 if sibling else 1,
                max_elapsed_seconds=60 if outcome == "expiry" else None,
            ),
        )
        root = await store.create_task(request)
        key = root.invocation.event_retry_key
        calls = []

        async def handler(app, task, worker_id):
            calls.append(task.claim_generation)
            if len(calls) == 1 or not allowed:
                return TaskDeferred(delay_seconds=1)
            await complete_managed_task(store, task, worker_id, {"ok": True})

        async with CayuApp(task_store=store, enable_logging=False) as app:

            async def run():
                return await run_task_worker(app, store, handler, worker_id="owner", max_tasks=1)

            assert await run() == 1
            pending = await store.load_task(root.id)
            assert pending.status is TaskStatus.PENDING
            if sibling:
                other = await store.create_task(request)
                peer = await store.claim_task("peer")
                assert peer.id == other.id
            now = pending.available_at
            before = await store.load_task_retry_key(key)
            assert before.attempts == request.retry_budget.max_attempts

            entered, release = asyncio.Event(), asyncio.Event()
            starts, acknowledgements = [], []
            start = type(store).mark_claimed_task_execution_started
            settle = type(store)._settle_task_group_execution

            async def hold():
                entered.set()
                await release.wait()

            async def mark(self, *args, **kwargs):
                receipt = await start(self, *args, **kwargs)
                if receipt.id == root.id:
                    starts.append(receipt)
                    if gate == "start":
                        await hold()
                return receipt

            async def acknowledge(self, receipt):
                await settle(self, receipt)
                if receipt.id == root.id:
                    acknowledgements.append(receipt)

            monkeypatch.setattr(type(store), "mark_claimed_task_execution_started", mark)
            monkeypatch.setattr(type(store), "_settle_task_group_execution", acknowledge)
            if decision:
                check = store.check_claimed_task_event

                async def delayed_check(opened):
                    assert starts == [opened]
                    await hold()
                    pair = await check(opened)
                    if outcome == "expiry":
                        assert pair[1].status.value == "given_up"
                        assert await store.load_task_retry_key(key) == pair[1]
                    return pair

                monkeypatch.setattr(store, "check_claimed_task_event", delayed_check)
            elif gate == "refresh":
                refresh = store.refresh_task_retry_key

                async def delayed_refresh(retry_key):
                    state = await refresh(retry_key)
                    if retry_key == key and not entered.is_set():
                        assert state.status.value == "active"
                        await hold()
                    return state

                monkeypatch.setattr(store, "refresh_task_retry_key", delayed_refresh)
            elif gate == "access":
                access = resource_access.execution_access

                @asynccontextmanager
                async def delayed_access(*args, **kwargs):
                    async with access(*args, **kwargs):
                        if kwargs.get("kind") == "tasks":
                            await hold()
                        yield

                monkeypatch.setattr(resource_access, "execution_access", delayed_access)

            _hold_lease_renewals(monkeypatch)
            worker = resources.task(run())
            try:
                await asyncio.wait_for(entered.wait(), 10)
                current = await store.load_task(root.id)
                assert current.status is TaskStatus.CLAIMED
                assert (current.started_at is None) == (gate == "refresh")
                assert calls == [1]
                if gate == "blocked":
                    from tests.core.test_task_deferral import _prepare_effect

                    await _prepare_effect(store, app, current, "owner")
                if gate == "write":
                    terminalize = store._terminalize_task

                    async def expire_at_write(request, *, deferred):
                        nonlocal ownership
                        ownership = current.lease_expires_at
                        return await terminalize(request, deferred=deferred)

                    monkeypatch.setattr(store, "_terminalize_task", expire_at_write)
                if outcome == "operator" and gate == "refresh":
                    # Let the operator win after the start and the final event read.
                    request_cancel = store.request_claimed_task_cancellation

                    async def raced_cancel(*args, **kwargs):
                        await store.cancel_task(root.id, {"code": "operator"})
                        return await request_cancel(*args, **kwargs)

                    monkeypatch.setattr(store, "request_claimed_task_cancellation", raced_cancel)
                elif outcome == "operator":
                    await store.cancel_task(root.id, {"code": "operator"})
                elif outcome == "replacement":
                    await store.release_task(
                        root.id, "owner", claim_generation=current.claim_generation
                    )
                    replacement = await store.claim_task("owner")
                    assert replacement.claim_generation > current.claim_generation
                elif outcome == "lease":
                    ownership = current.lease_expires_at
                elif outcome == "renewal":
                    ownership = current.lease_expires_at - timedelta(seconds=1)
                    renewed = await store.heartbeat(
                        root.id,
                        "owner",
                        claim_generation=current.claim_generation,
                        extend_seconds=300,
                    )
                    ownership = current.lease_expires_at
                    assert renewed.lease_expires_at > ownership
                if sibling:
                    await complete_managed_task(store, peer, "peer", {"ok": True})
                elif outcome == "expiry":
                    # Store event time can expire before the local timer.
                    now = before.elapsed_deadline
                if gate in {"expired_lease", "blocked"}:
                    ownership = current.lease_expires_at
                release.set()
                assert await asyncio.wait_for(worker, 10) == 1
            finally:
                release.set()
                if not worker.done():
                    worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)

        final = await store.load_task(root.id)
        event = await store.load_task_retry_key(key)
        assert calls == ([1, current.claim_generation] if allowed else [1])
        assert acknowledgements == starts
        assert len(starts) == 1
        assert starts[0].claim_generation == current.claim_generation
        assert final.restart_count == 0
        if outcome in {"replacement", "lease"}:
            assert final == (replacement if outcome == "replacement" else current)
            assert event == before
            return
        if gate == "blocked":
            assert final.status_reason == "cancellation_requested"
            assert final.status_payload["error"]["code"] == "operator"
            assert event == before
            return
        if gate in {"expired_lease", "write"}:
            evidence = final.status_payload["cancellation_reconciliation"]
            assert evidence["original_worker_id"] == "owner"
            receipt = await store.load_task_terminalization_receipt(
                root.id, evidence["cancellation_idempotency_key"]
            )
            assert receipt.task == final and final.claim_generation == current.claim_generation
        assert event.attempts == event.settled_attempts == before.attempts
        assert event.elapsed_deadline == before.elapsed_deadline
        if allowed:
            assert final.status is TaskStatus.COMPLETED
        else:
            assert final.status is TaskStatus.CANCELLED
            if outcome != "operator":
                assert final.error["retry_key"] == key
            if outcome == "expiry":
                assert final.error["event_max_elapsed_seconds"] == 60
            assert (
                final.error["code"]
                == {
                    "peer": "event_completed",
                    "expiry": "event_elapsed_exhausted",
                    "operator": "operator",
                }[outcome]
            )

    async def main():
        async with sqlite_resources as resources:
            await scenario(resources)

    asyncio.run(main())


@pytest.mark.parametrize("fault", ["before", "after", "permanent", "invalid", "replacement"])
def test_event_cancellation_uses_only_the_opened_generation(fault, monkeypatch):
    async def scenario():
        store = InMemoryTaskStore()
        request = TaskCreate(type="job", event_id="shared", restartable=True)
        other = await store.create_task(request)
        peer = await store.claim_task("peer")
        assert peer.id == other.id
        root = await store.create_task(request)
        start = type(store).mark_claimed_task_execution_started
        cancel = store.request_claimed_task_cancellation
        attempts, calls, replacements = [], [], []

        async def mark(self, *args, **kwargs):
            receipt = await start(self, *args, **kwargs)
            await complete_managed_task(store, peer, "peer", {"ok": True})
            return receipt

        async def request_cancel(self, task_id, worker_id, *, claim_generation, error):
            attempts.append(claim_generation)
            if fault == "replacement":
                await store.release_task(task_id, worker_id, claim_generation=claim_generation)
                replacements.append(await store.claim_task(worker_id))
                raise ConnectionError("lost reply")
            if fault == "invalid":
                raise ValueError("invalid request")
            if fault == "permanent" or (fault == "before" and len(attempts) == 1):
                raise ConnectionError("write unavailable")
            result = await cancel(
                task_id, worker_id, claim_generation=claim_generation, error=error
            )
            if fault == "after":
                raise ConnectionError("lost reply")
            return result

        async def handler(app, task, worker_id):
            calls.append(task.id)

        monkeypatch.setattr(type(store), "mark_claimed_task_execution_started", mark)
        monkeypatch.setattr(type(store), "request_claimed_task_cancellation", request_cancel)
        async with CayuApp(task_store=store, enable_logging=False) as app:
            assert await run_task_worker(app, store, handler, worker_id="owner", max_tasks=1) == 1
        assert not calls
        assert attempts == ([1, 1] if fault in {"before", "permanent"} else [1])
        final = await store.load_task(root.id)
        if fault == "replacement":
            assert final == replacements[0]
            assert final.worker_id == "owner" and final.claim_generation > 1
            assert final.status_reason is None
        elif fault in {"invalid", "permanent"}:
            assert final.status is TaskStatus.FAILED
            assert final.error["error"] == (
                "ValueError" if fault == "invalid" else "ConnectionError"
            )
        else:
            assert final.status is TaskStatus.CANCELLED
            assert final.error["code"] == "event_completed"

    asyncio.run(scenario())


@pytest.mark.parametrize("outcome", ["missing", "error", "lease", "monotonic", "active"])
def test_final_event_read_is_private_and_fails_closed(outcome, monkeypatch):
    from tests.core.test_resource_execution_access import Policy

    import cayu.tasks.worker as worker
    from cayu.runtime._task_lease_authority import active_task_lease_authority

    async def scenario():
        store = InMemoryTaskStore()
        async with CayuApp(
            task_store=store, resource_access_policy=Policy(), enable_logging=False
        ) as app:
            access = await app.access("alice")
            root = await access.tasks.create(
                TaskCreate(
                    type="job",
                    restartable=True,
                    retry_budget=TaskRetryBudget(max_elapsed_seconds=60),
                ),
                labels={"organization": "acme"},
            )
            check = store.check_claimed_task_event
            admit = resource_access.execution_access
            reads, calls = [], []

            @asynccontextmanager
            async def scoped_access(*args, **kwargs):
                async with admit(*args, **kwargs), resource_access.model_data_access():
                    yield

            async def inspect(opened):
                reads.append(opened.invocation.event_retry_key)
                assert resource_access.current_binding() == root.invocation.resource_access
                assert await resource_access.current_data_bounds("tasks") is None
                if outcome == "error":
                    raise ValueError("event read failed")
                current, event = await check(opened)
                if outcome == "missing":
                    return current, None
                if outcome == "lease":
                    authority = active_task_lease_authority(task_id=root.id, worker_id="owner")
                    authority.deadline_monotonic = 0
                if outcome == "monotonic":
                    # Consume only the worker's original event projection, not its lease.
                    monotonic = worker.monotonic
                    monkeypatch.setattr(worker, "monotonic", lambda: monotonic() + 60)
                return current, event

            async def handler(app, task, worker_id):
                calls.append(task.id)
                assert resource_access.current_binding() == root.invocation.resource_access
                assert await resource_access.current_data_bounds("tasks") is not None
                with pytest.raises(NotImplementedError, match="trusted operator interface"):
                    await check(task)
                return TaskDeferred(delay_seconds=1)

            monkeypatch.setattr(resource_access, "execution_access", scoped_access)
            monkeypatch.setattr(store, "check_claimed_task_event", inspect)
            assert await run_task_worker(app, store, handler, worker_id="owner", max_tasks=1) == 1
            assert reads == [root.invocation.event_retry_key]
            assert calls == ([root.id] if outcome == "active" else [])
            final = await store.load_task(root.id)
            if outcome == "active":
                assert final.status is TaskStatus.PENDING, final.error
            else:
                assert final.status is TaskStatus.FAILED
                assert (
                    final.error["error"]
                    == {
                        "missing": "RuntimeError",
                        "error": "ValueError",
                        "lease": "TaskClaimLost",
                        "monotonic": "ExecutionDeadlineExceeded",
                    }[outcome]
                )

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "reply", ["forward", "unsupported", "generation", "start", "task", "key", "worker"]
)
def test_dispatch_adapter_must_return_the_opened_claim_and_event(reply):
    from cayu.tasks.store import TaskStore

    async def scenario():
        checks, calls, acknowledgements = [], [], []

        class Adapter(InMemoryTaskStore):
            verified_work_mutations_are_cancellation_quiescent = True

            async def check_claimed_task_event(self, opened):
                checks.append(opened.model_copy(deep=True))
                if reply == "unsupported":
                    return await TaskStore.check_claimed_task_event(self, opened)
                current, event = await super().check_claimed_task_event(opened)
                if reply == "generation":
                    current.claim_generation += 1
                elif reply == "start":
                    current.started_at += timedelta.resolution
                elif reply == "task":
                    current.id = "another"
                elif reply == "worker":
                    current.worker_id = "another"
                elif reply == "key":
                    event = event.model_copy(update={"retry_key": "another"})
                # Adapter-owned arguments must not become acknowledgment authority.
                opened.claim_generation += 1
                return current, event

            async def _settle_task_group_execution(self, receipt):
                await super()._settle_task_group_execution(receipt)
                acknowledgements.append(receipt)

        store = Adapter()
        root = await store.create_task(TaskCreate(type="job", restartable=True))

        async def handler(app, task, worker_id):
            calls.append(task.id)
            await complete_managed_task(store, task, worker_id, {"ok": True})

        async with CayuApp(task_store=store, enable_logging=False) as app:
            assert await run_task_worker(app, store, handler, worker_id="owner", max_tasks=1) == 1
        assert len(checks) == 1 and acknowledgements == checks
        final = await store.load_task(root.id)
        if reply == "forward":
            assert calls == [root.id] and final.status is TaskStatus.COMPLETED
        else:
            assert not calls and final.status is TaskStatus.FAILED
            assert final.error["error"] == {
                "unsupported": "NotImplementedError",
                "key": "RuntimeError",
            }.get(reply, "TaskClaimLost")

    asyncio.run(scenario())


async def _opened_root(store, request):
    created = await store.create_task(request)
    claim = await store.claim_task("owner")
    assert claim.id == created.id
    return await store.mark_claimed_task_execution_started(
        claim.id, "owner", claim_generation=claim.claim_generation
    )


def test_sqlite_dispatch_samples_lease_after_writer_wait(sqlite_resources):
    import sqlite3
    import threading

    async def scenario():
        async with sqlite_resources as resources:
            now = datetime.now(UTC)
            path = resources.path()
            store = resources.own(SQLiteTaskStore(path, ownership_clock=lambda: now))
            opened = await _opened_root(store, TaskCreate(type="job", restartable=True))
            blocker = resources.own(
                sqlite3.connect(path, check_same_thread=False), kind="connection"
            )
            blocker.execute("BEGIN IMMEDIATE")
            waiting = threading.Event()

            def observe(statement):
                if statement.strip().upper() == "BEGIN IMMEDIATE":
                    waiting.set()

            def release():
                nonlocal now
                assert waiting.wait(5)
                now = opened.lease_expires_at
                blocker.commit()

            store._connection.set_trace_callback(observe)
            resources.thread(release).start()
            try:
                with pytest.raises(TaskClaimLost, match="lease.*expired"):
                    await store.check_claimed_task_event(opened)
            finally:
                store._connection.set_trace_callback(None)
            assert waiting.is_set() and await store.load_task(opened.id) == opened

    asyncio.run(scenario())


@pytest.mark.parametrize("winner", ["peer", "operator", "lease"])
def test_postgres_dispatch_reads_after_lock_wait(postgres_test_dsn, monkeypatch, winner):
    from cayu.storage.migrations import SchemaMode
    from cayu.storage.tasks_postgres import PostgresTaskStore

    async def scenario():
        writer = PostgresTaskStore(postgres_test_dsn, schema_mode=SchemaMode.CREATE)
        reader = PostgresTaskStore(postgres_test_dsn, max_size=1)
        try:
            request = TaskCreate(type="job", restartable=True, event_id="shared")
            opened = await _opened_root(writer, request)
            key = opened.invocation.event_retry_key
            assert key is not None
            if winner == "peer":
                await writer.create_task(request)
                peer = await writer.claim_task("peer")
                assert peer.invocation.event_retry_key == key
            await reader.ensure_schema()
            async with reader._pool.connection() as conn:
                await conn.execute(
                    "SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL REPEATABLE READ"
                )
                await conn.commit()
                pid = conn.info.backend_pid

            target = ("task", opened.id) if winner == "operator" else ("retry-key", key)
            lock = writer._lock_verified_work_identity
            locked, blocked = asyncio.Event(), asyncio.Event()

            async def hold_lock(cur, namespace, identity):
                await lock(cur, namespace, identity)
                if (namespace, identity) != target or locked.is_set():
                    return
                locked.set()
                # Keep the writer uncommitted until the reader is demonstrably waiting.
                async with asyncio.timeout(10):
                    while True:
                        await cur.execute(
                            "SELECT pg_backend_pid() = ANY(pg_blocking_pids(%s))", (pid,)
                        )
                        if (await cur.fetchone())[0]:
                            blocked.set()
                            return

            monkeypatch.setattr(writer, "_lock_verified_work_identity", hold_lock)
            if winner == "lease":
                database_now = reader._database_now

                async def ownership_clock(cur):
                    # Inject equality only after the real advisory lock wait.
                    return opened.lease_expires_at if blocked.is_set() else await database_now(cur)

                monkeypatch.setattr(reader, "_database_now", ownership_clock)
            async with asyncio.timeout(20), asyncio.TaskGroup() as group:
                if winner == "peer":
                    group.create_task(complete_managed_task(writer, peer, "peer", {"ok": True}))
                elif winner == "operator":
                    group.create_task(writer.cancel_task(opened.id, {"code": "operator"}))
                else:
                    group.create_task(writer.refresh_task_retry_key(key))
                await locked.wait()
                if winner == "lease":
                    with pytest.raises(TaskClaimLost, match="lease.*expired"):
                        await reader.check_claimed_task_event(opened)
                else:
                    current, event = await reader.check_claimed_task_event(opened)
                    assert event == await writer.load_task_retry_key(key)
                    assert current == await writer.load_task(opened.id)
                    if winner == "operator":
                        assert current.status_payload["error"]["code"] == "operator"
                    else:
                        assert event.status.value == "succeeded"
                assert blocked.is_set()
            async with reader._pool.connection() as conn:
                assert await (await conn.execute("SHOW transaction_isolation")).fetchone() == (
                    "repeatable read",
                )
        finally:
            await reader.close()
            await writer.close()

    asyncio.run(scenario())
