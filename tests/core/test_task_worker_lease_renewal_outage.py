"""A task lease survives a store that drops connections, and a lost one stops its handler."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock
from uuid import uuid4

import psycopg
import pytest

from cayu.applications import CayuApp
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskClaimLost,
    TaskCreate,
    TaskRetryPolicy,
    TaskStatus,
    complete_managed_task,
    current_task_cancellation,
    run_task_worker,
    worker,
)
from cayu.tasks._execution_settlement import TaskExecutionSettlement, TaskExecutionSettlementPending
from cayu.tasks.retry import TaskRetryAttemptDisposition, TaskRetrySettlementRequest
from cayu.vaults.redaction import SecretRedactor

_RETRYING = "lease renewal failed"
_LOST = "was not renewed before its deadline"
_RENEWED = "lease renewed again after"

# A worker renews every second whatever the lease is, and each lost connection
# costs one renewal. The lease only has to outlast them, on a slow machine too.
_SURVIVED_LEASE_SECONDS = 60

# What a store raises when its pool hands out a connection the server closed.
_LOSSES = {
    "connection": lambda: ConnectionError("store connection lost"),
    "postgres-closed": lambda: psycopg.OperationalError("server closed the connection"),
}


def _renewal_store(backend: str, resources, **kwargs):
    """A store of ``backend`` whose renewals the test can fail or hang."""

    base = SQLiteTaskStore if backend == "sqlite" else InMemoryTaskStore

    class RenewalStore(base):
        verified_work_mutations_are_cancellation_quiescent = True

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.renewals = 0
            # Renewal numbers that raise what ``loss`` makes; the first is the
            # claim's renewal before dispatch.
            self.failing: set[int] = set()
            self.loss = _LOSSES["connection"]
            self.hang_from: int | None = None
            # While set, renewals wait for it to be released.
            self.held: asyncio.Event | None = None
            self.renewed_after_failures = asyncio.Event()

        async def heartbeat(self, task_id, worker_id, **kwargs):
            if self.held is not None:
                await self.held.wait()
            self.renewals += 1
            if self.hang_from is not None and self.renewals >= self.hang_from:
                await asyncio.Event().wait()
            if self.renewals in self.failing:
                raise self.loss()
            renewed = await super().heartbeat(task_id, worker_id, **kwargs)
            if self.failing and self.renewals > max(self.failing):
                self.renewed_after_failures.set()
            return renewed

    if backend == "sqlite":
        return resources.own(RenewalStore(resources.path(), **kwargs))
    return RenewalStore(**kwargs)


def _lines(caplog: pytest.LogCaptureFixture, text: str) -> int:
    return sum(text in record.getMessage() for record in caplog.records)


def _sqlite_store(resources):
    store = resources.own(SQLiteTaskStore(resources.path()))
    store._connection.execute("PRAGMA busy_timeout = 1")
    return store


async def _failed_entry(store, claim):
    with closing(sqlite3.connect(store.path)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError) as failed:
            await store.heartbeat(claim.id, "owner", claim_generation=claim.claim_generation)
    assert failed.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
    assert not store._connection.in_transaction
    return failed.value


@pytest.mark.parametrize("source", ["direct", "periodic"])
def test_sqlite_busy_proof_expires_with_the_renewal(source, sqlite_resources, monkeypatch, caplog):
    async def scenario():
        async with sqlite_resources as resources:
            store = _sqlite_store(resources)
            await store.create_task(TaskCreate(type="job"))
            claim = await store.claim_task("owner")
            assert claim and claim.lease_expires_at
            deadline = worker.monotonic() + 30
            authority = worker._TaskLeaseAuthority(
                claim.lease_expires_at,
                claim_generation=claim.claim_generation,
                deadline_monotonic=deadline,
            )
            saved = await _failed_entry(store, claim) if source == "direct" else None
            heartbeat = store.heartbeat
            clock = store._ownership_clock
            entered = []
            attempts = 0

            def replay_once():
                # The separate read after a busy BEGIN also checks the lease clock.
                if not entered and store._connection.in_transaction:
                    entered.append(store._connection.in_transaction)
                    assert saved is not None
                    raise saved
                return clock()

            async def renew(*args, **kwargs):
                nonlocal attempts, saved
                attempts += 1
                if saved is None:
                    with closing(sqlite3.connect(store.path)) as writer:
                        writer.execute("BEGIN IMMEDIATE")
                        try:
                            return await heartbeat(*args, **kwargs)
                        except sqlite3.OperationalError as exc:
                            assert exc.sqlite_errorcode == sqlite3.SQLITE_BUSY
                            saved = exc
                            raise
                return await heartbeat(*args, **kwargs)

            async def wait(*args):
                assert not entered, "transaction body failure must not trigger another attempt"
                return False

            monkeypatch.setattr(store, "_ownership_clock", replay_once)
            monkeypatch.setattr(store, "heartbeat", renew)
            monkeypatch.setattr(worker, "_wait_or_stop", wait)
            with pytest.raises(sqlite3.OperationalError) as raised:
                await worker._heartbeat_until(
                    store,
                    claim.id,
                    "owner",
                    30,
                    asyncio.Event(),
                    lease_authority=authority,
                    claim_deadline_monotonic=deadline,
                )
            assert raised.value is saved
            assert entered == [True] and not store._connection.in_transaction
            assert attempts == (1 if source == "direct" else 2)
            assert _lines(caplog, "retrying for") == attempts - 1
            assert authority.deadline_monotonic == deadline
            assert authority.lease_expires_at == claim.lease_expires_at
            assert await store.load_task(claim.id) == claim

    asyncio.run(asyncio.wait_for(scenario(), 15))


def test_sqlite_subclass_busy_cannot_prove_the_whole_call_failed(
    sqlite_resources, monkeypatch, caplog
):
    class TwoWrites(SQLiteTaskStore):
        async def heartbeat(self, task_id, worker_id, **kwargs):
            await super().heartbeat(task_id, worker_id, **kwargs)
            with closing(sqlite3.connect(self.path)) as writer:
                writer.execute("BEGIN IMMEDIATE")
                return await super().heartbeat(task_id, worker_id, **kwargs)

    async def scenario():
        async with sqlite_resources as resources:
            store = resources.own(TwoWrites(resources.path()))
            store._connection.execute("PRAGMA busy_timeout = 1")
            await store.create_task(TaskCreate(type="job"))
            claim = await store.claim_task("owner", lease_seconds=30)
            assert claim and claim.lease_expires_at
            authority = worker._TaskLeaseAuthority(
                claim.lease_expires_at, claim_generation=claim.claim_generation
            )
            ticks = 0

            async def wait(*args):
                nonlocal ticks
                ticks += 1
                assert ticks == 1
                return False

            monkeypatch.setattr(worker, "_wait_or_stop", wait)
            with pytest.raises(sqlite3.OperationalError) as raised:
                await worker._heartbeat_until(
                    store, claim.id, "owner", 60, asyncio.Event(), lease_authority=authority
                )
            assert raised.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
            assert "retrying for" not in caplog.text
            updated = await store.load_task(claim.id)
            assert (
                updated
                and updated.lease_expires_at
                and updated.lease_expires_at > claim.lease_expires_at
            )
            assert authority.lease_expires_at == claim.lease_expires_at

    asyncio.run(asyncio.wait_for(scenario(), 15))


def test_sqlite_busy_entering_periodic_renewal_keeps_one_claim(
    sqlite_resources, monkeypatch, caplog
):
    async def scenario():
        async with sqlite_resources as resources:
            store = _sqlite_store(resources)
            app = CayuApp(task_store=store, enable_logging=False)
            created = await store.create_task(TaskCreate(type="job"))
            generations = []
            renewed = asyncio.Event()
            heartbeat = store.heartbeat

            async def contend(task_id, worker_id, **kwargs):
                generations.append(kwargs["claim_generation"])
                if len(generations) == 2:  # First renewal after dispatch.
                    with closing(sqlite3.connect(store.path)) as writer:
                        writer.execute("BEGIN IMMEDIATE")
                        return await heartbeat(task_id, worker_id, **kwargs)
                result = await heartbeat(task_id, worker_id, **kwargs)
                if len(generations) > 2:
                    renewed.set()
                return result

            monkeypatch.setattr(store, "heartbeat", contend)
            dispatches = []

            async def handler(_app, task, worker_id):
                dispatches.append(task.id)
                await renewed.wait()
                signal = current_task_cancellation()
                assert signal is not None and not signal.requested
                await complete_managed_task(store, task, worker_id, {"done": True})

            try:
                async with asyncio.timeout(30):
                    handled = await run_task_worker(
                        app,
                        store,
                        handler,
                        worker_id="owner",
                        max_tasks=1,
                        reclaim=False,
                        recover_interrupted_handoffs=False,
                    )
                assert handled == 1
                current = await store.load_task(created.id)
                assert current.status is TaskStatus.COMPLETED
                assert dispatches == [created.id]
                assert len(generations) >= 3 and set(generations) == {current.claim_generation}
                assert _lines(caplog, "SQLite renewal code=5") == 1
                assert _lines(caplog, _RENEWED) == 1
            finally:
                await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "cut",
    [
        "cancel",
        "retry",
        "worker_loss",
        "drain",
        "other_owner",
        "replaced",
        "expired",
        "held",
        "unreadable",
        "late_read",
    ],
)
def test_busy_renewal_reads_committed_claim_before_retry(cut, sqlite_resources, monkeypatch):
    async def scenario():
        async with sqlite_resources as resources:
            store = _sqlite_store(resources)
            policy = TaskRetryPolicy(max_attempts=2) if cut == "retry" else None
            await store.create_task(TaskCreate(type="job", retry_policy=policy))
            claim = await store.claim_task("owner", lease_seconds=30)
            assert claim and claim.lease_expires_at
            deadline = worker.monotonic() + 30
            authority = worker._TaskLeaseAuthority(
                claim.lease_expires_at,
                claim_generation=claim.claim_generation,
                deadline_monotonic=deadline,
            )
            authority.keep_renewing_on_cancellation = cut == "drain"
            if cut == "replaced":
                await store.release_task(claim.id, "owner", claim_generation=claim.claim_generation)
                replacement = await store.claim_task("owner")
                assert replacement.claim_generation != claim.claim_generation
            elif cut == "held":
                await store.pause_task(claim.id)
            elif cut == "expired":
                monkeypatch.setattr(store, "_ownership_clock", lambda: claim.lease_expires_at)
            elif cut in {"unreadable", "late_read"}:
                load = store.load_task

                async def read(task_id):
                    if cut == "unreadable":
                        raise ConnectionError("read failed")
                    current = await load(task_id)
                    monkeypatch.setattr(worker, "monotonic", lambda: deadline)
                    return current

                monkeypatch.setattr(store, "load_task", read)
            else:
                await store.mark_claimed_task_execution_started(
                    claim.id, "owner", claim_generation=claim.claim_generation
                )
                error = (
                    {"code": "task_worker_lease_authority_lost"} if cut == "worker_loss" else None
                )
                requested = await store.cancel_task(claim.id, error=error)
                assert requested.status_reason == (
                    "retry_cancellation_requested" if cut == "retry" else "cancellation_requested"
                )

            ticks = 0

            async def wait(*args):
                nonlocal ticks
                ticks += 1
                return ticks > 1

            monkeypatch.setattr(worker, "_wait_or_stop", wait)
            with closing(sqlite3.connect(store.path)) as writer:
                writer.execute("BEGIN IMMEDIATE")
                run = worker._heartbeat_until(
                    store,
                    claim.id,
                    "other" if cut == "other_owner" else "owner",
                    30,
                    asyncio.Event(),
                    lease_authority=authority,
                    claim_deadline_monotonic=deadline,
                )
                if cut in {"other_owner", "replaced", "expired", "late_read"}:
                    with pytest.raises(TaskClaimLost):
                        await run
                elif cut == "unreadable":
                    with pytest.raises(sqlite3.OperationalError) as lost:
                        await run
                    assert isinstance(lost.value.__cause__, ConnectionError)
                elif cut == "held":
                    assert await run is worker._TaskHeartbeatOutcome.TERMINAL
                elif cut == "drain":
                    assert await run is worker._TaskHeartbeatOutcome.STOPPED
                else:
                    assert await run is worker._TaskHeartbeatOutcome.CANCELLATION_REQUESTED
                    assert authority.cancelled_by_worker_loss is (cut == "worker_loss")
                assert writer.in_transaction
            assert ticks == (2 if cut == "drain" else 1)
            assert authority.deadline_monotonic == deadline
            assert authority.lease_expires_at == claim.lease_expires_at

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize("replaced", [False, True])
def test_busy_renewal_checks_generation_before_elapsed_receipt(
    replaced, sqlite_resources, monkeypatch
):
    async def scenario():
        async with sqlite_resources as resources:
            store = _sqlite_store(resources)
            policy = TaskRetryPolicy(max_attempts=2, max_elapsed_seconds=60)
            await store.create_task(TaskCreate(type="job", retry_policy=policy))
            original = await store.claim_task("owner")
            assert original and original.lease_expires_at
            claim = original
            if replaced:
                await store.release_task(
                    original.id, "owner", claim_generation=original.claim_generation
                )
                claim = await store.claim_task("owner")
                assert claim and claim.claim_generation != original.claim_generation
            assert claim.retry_series and claim.retry_series.elapsed_deadline
            late = claim.retry_series.elapsed_deadline + timedelta(seconds=1)
            monkeypatch.setattr(store, "_clock", lambda: late)
            receipt = await store.settle_task_retry_attempt(
                TaskRetrySettlementRequest(
                    task_id=claim.id,
                    worker_id="owner",
                    claim_generation=claim.claim_generation,
                    causal_budget_id=claim.retry_series.causal_budget_id,
                    idempotency_key="late-success",
                    disposition=TaskRetryAttemptDisposition.SUCCEEDED,
                    result={"done": True},
                )
            )
            assert receipt.task.error == {"code": "elapsed_exhausted"}
            lookup = AsyncMock(wraps=store.load_task_retry_settlement)
            monkeypatch.setattr(store, "load_task_retry_settlement", lookup)
            monkeypatch.setattr(worker, "_wait_or_stop", AsyncMock(side_effect=[False, True]))
            heartbeat = store.heartbeat
            failures = []

            async def renew(*args, **kwargs):
                try:
                    return await heartbeat(*args, **kwargs)
                except sqlite3.OperationalError as error:
                    failures.append(error)
                    raise

            monkeypatch.setattr(store, "heartbeat", renew)
            with closing(sqlite3.connect(store.path)) as writer:
                writer.execute("BEGIN IMMEDIATE")
                run = worker._heartbeat_until(
                    store,
                    original.id,
                    "owner",
                    30,
                    asyncio.Event(),
                    lease_authority=worker._TaskLeaseAuthority(
                        original.lease_expires_at, claim_generation=original.claim_generation
                    ),
                )
                if replaced:
                    with pytest.raises(sqlite3.OperationalError) as lost:
                        await run
                    assert lost.value is failures[0]
                    lookup.assert_not_called()
                else:
                    assert await run is worker._TaskHeartbeatOutcome.ELAPSED
                    lookup.assert_awaited_once_with(original.id, receipt.idempotency_key)
                assert len(failures) == 1 and failures[0].sqlite_errorcode == sqlite3.SQLITE_BUSY

    asyncio.run(asyncio.wait_for(scenario(), 15))


def test_busy_retry_preserves_time_to_signal_handler(sqlite_resources, monkeypatch):
    async def scenario():
        async with sqlite_resources as resources:
            store = _sqlite_store(resources)
            app = CayuApp(task_store=store, enable_logging=False)
            created = await store.create_task(TaskCreate(type="job"))
            heartbeat = store.heartbeat
            ask = worker._ask_task_handler_to_stop
            signals = []
            attempts = []
            renewals = 0
            expiry = None

            async def renew(*args, **kwargs):
                nonlocal renewals
                renewals += 1
                try:
                    return await heartbeat(*args, **kwargs)
                except sqlite3.OperationalError as exc:
                    assert exc.sqlite_errorcode == sqlite3.SQLITE_BUSY
                    # A second synchronous wait would consume the drain reserve.
                    store._connection.execute("PRAGMA busy_timeout = 3000")
                    raise

            with closing(sqlite3.connect(store.path)) as writer:

                async def handler(_app, task, _worker_id):
                    nonlocal expiry
                    expiry = task.lease_expires_at
                    writer.execute("BEGIN IMMEDIATE")
                    store._connection.set_trace_callback(
                        lambda sql: attempts.append(sql) if sql == "BEGIN IMMEDIATE" else None
                    )
                    await asyncio.Event().wait()

                def signal(cancellation, *args, **kwargs):
                    result = ask(cancellation, *args, **kwargs)
                    if kwargs.get("worker_loss"):
                        signals.append((cancellation.signal.requested, datetime.now(UTC)))
                        store._connection.set_trace_callback(None)
                        writer.rollback()  # Let the cancellation fence proceed.
                    return result

                monkeypatch.setattr(store, "heartbeat", renew)
                monkeypatch.setattr(worker, "_ask_task_handler_to_stop", signal)
                try:
                    async with asyncio.timeout(20):
                        with pytest.raises(TaskClaimLost, match="writer wait"):
                            await run_task_worker(
                                app,
                                store,
                                handler,
                                worker_id="owner",
                                max_tasks=1,
                                lease_seconds=4,
                                reclaim=False,
                                recover_interrupted_handoffs=False,
                            )
                    assert attempts == ["BEGIN IMMEDIATE"]
                    assert renewals == 3
                    assert len(signals) == 1 and signals[0][0]
                    assert expiry is not None and signals[0][1] < expiry
                    assert (await store.load_task(created.id)).status is TaskStatus.CANCELLED
                    assert store._connection.execute("PRAGMA busy_timeout").fetchone()[0] == 3000
                finally:
                    store._connection.set_trace_callback(None)
                    writer.rollback()
                    await app.aclose()

    asyncio.run(scenario())


def test_busy_budget_is_local_to_one_store_claim_and_retry(sqlite_resources, monkeypatch):
    async def scenario():
        async with sqlite_resources as resources:
            store = resources.own(SQLiteTaskStore(resources.path()))
            other = resources.own(SQLiteTaskStore(resources.path("other.sqlite")))
            for target in (store, other):
                await target.create_task(TaskCreate(task_id="shared", type="job"))
                await target.claim_task("owner")
                target._connection.execute("PRAGMA busy_timeout = 3000")
            claim = await store.load_task("shared")
            await store.create_task(TaskCreate(task_id="other", type="job"))
            sibling = await store.claim_task("owner")
            heartbeat = store.heartbeat
            renewed = []

            async def renew(*args, **kwargs):
                renewed.append(await other.heartbeat(*args, **kwargs))
                renewed.append(
                    await heartbeat("other", "owner", claim_generation=sibling.claim_generation)
                )
                return await heartbeat(*args, **kwargs)

            monkeypatch.setattr(store, "heartbeat", renew)
            monkeypatch.setattr(worker, "monotonic", lambda: 0.0)
            with pytest.raises(TaskClaimLost, match="writer wait"):
                await worker._renew_task_lease_before_deadline(
                    store,
                    "shared",
                    "owner",
                    30,
                    lease_authority=worker._TaskLeaseAuthority(
                        claim.lease_expires_at, claim_generation=claim.claim_generation
                    ),
                    claim_deadline_monotonic=2,
                    busy_retry=True,
                )
            assert [task.id for task in renewed] == ["shared", "other"]
            # The same claim outside the retry child still renews normally.
            await heartbeat("shared", "owner", claim_generation=claim.claim_generation)

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize(
    "cut",
    [
        "deadline",
        "late",
        "sustained",
        "stop",
        "cancel",
        "replaced",
        "lock",
        "equal",
        "sticky",
    ],
)
def test_busy_renewal_respects_authority(cut, sqlite_resources, monkeypatch):
    async def scenario():
        async with sqlite_resources as resources:
            store = _sqlite_store(resources)
            created = await store.create_task(TaskCreate(type="job"))
            claim = await store.claim_task("owner", lease_seconds=30)
            authority = worker._TaskLeaseAuthority(
                claim.lease_expires_at,
                claim_generation=claim.claim_generation,
                deadline_monotonic=20,
            )
            elapsed = 0.0
            stop = asyncio.Event()
            heartbeat = store.heartbeat
            renewals = 0

            def unlock():
                nonlocal elapsed
                elapsed = 20
                store._lock.release()

            async def renew(*args, **kwargs):
                nonlocal elapsed, renewals
                renewals += 1
                assert renewals <= (3 if cut == "sticky" else 2)
                if cut == "sticky" and renewals == 2:
                    raise ConnectionError("store connection lost")
                if renewals == 1 or cut == "sustained":
                    with closing(sqlite3.connect(store.path)) as writer:
                        writer.execute("BEGIN IMMEDIATE")
                        try:
                            return await heartbeat(*args, **kwargs)
                        finally:
                            if renewals == 2:
                                elapsed = 20
                if cut == "lock":
                    await store._lock.acquire()
                    asyncio.get_running_loop().call_soon(unlock)
                updated = await heartbeat(*args, **kwargs)
                assert cut == "late"
                elapsed = 20
                return updated

            async def wait(seconds, signal):
                nonlocal elapsed
                elapsed += seconds
                if renewals:
                    if cut == "deadline":
                        elapsed = 20
                    elif cut == "equal" or (cut == "sticky" and renewals == 2):
                        elapsed = 19.5
                        store._connection.execute("PRAGMA busy_timeout = 500")
                    elif cut == "stop":
                        stop.set()
                    elif cut == "cancel":
                        raise asyncio.CancelledError
                    elif cut == "replaced":
                        await store.release_task(
                            created.id, "owner", claim_generation=claim.claim_generation
                        )
                        new = await store.claim_task("owner")
                        assert new.claim_generation != claim.claim_generation
                return signal.is_set()

            monkeypatch.setattr(store, "heartbeat", renew)
            monkeypatch.setattr(worker, "monotonic", lambda: elapsed)
            monkeypatch.setattr(worker, "_wait_or_stop", wait)
            run = worker._heartbeat_until(
                store,
                created.id,
                "owner",
                30,
                stop,
                lease_authority=authority,
                claim_deadline_monotonic=authority.deadline_monotonic,
            )
            if cut == "stop":
                assert await run is worker._TaskHeartbeatOutcome.STOPPED
            elif cut == "cancel":
                with pytest.raises(asyncio.CancelledError):
                    await run
            else:
                with pytest.raises(TaskClaimLost) as lost:
                    await run
                if cut == "sustained":
                    assert isinstance(lost.value.__cause__, sqlite3.OperationalError)
                if cut in {"equal", "lock", "sticky"}:
                    assert "writer wait" in str(lost.value)
                    assert (
                        await store.load_task(created.id)
                    ).lease_expires_at == claim.lease_expires_at
            expected = {"deadline": 1, "stop": 1, "cancel": 1, "sticky": 3}
            assert renewals == expected.get(cut, 2)
            assert authority.deadline_monotonic == 20
            assert authority.lease_expires_at == claim.lease_expires_at

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize(
    "cut",
    [
        "unmarked",
        "extended",
        "locked",
        "text",
        "schema",
        "dirty",
        "before",
        "body",
        "commit",
        "pending",
        "inspection",
    ],
)
def test_sqlite_renewal_does_not_retry_other_failures(cut, sqlite_resources, monkeypatch, caplog):
    async def scenario():
        async with sqlite_resources as resources:
            store = _sqlite_store(resources)
            created = await store.create_task(TaskCreate(type="job"))
            claim = await store.claim_task("owner")
            error = sqlite3.OperationalError("database is locked: private detail")
            error.sqlite_errorname = "private name"
            if cut != "text":
                error.sqlite_errorcode = {
                    "extended": sqlite3.SQLITE_BUSY_SNAPSHOT,
                    "locked": sqlite3.SQLITE_LOCKED,
                    "schema": sqlite3.SQLITE_SCHEMA,
                }.get(cut, sqlite3.SQLITE_BUSY)
            original = store._verified_transaction_unlocked

            @contextmanager
            def transaction():
                if cut in {"body", "commit"}:
                    # Either the clock fails inside the body, or the acknowledgement
                    # is lost after the real transaction has committed.
                    with original():
                        yield
                elif cut == "dirty":
                    store._connection.execute("BEGIN IMMEDIATE")
                elif cut == "before":
                    store._connection.rollback()
                elif cut == "pending":
                    raise error from TaskExecutionSettlementPending(TaskExecutionSettlement(store))
                raise error

            async def inspect(*args, **kwargs):
                raise error

            waited = False

            async def wait(*args):
                nonlocal waited
                assert not waited, "unexpected retry"
                waited = True
                return False

            def fail_clock():
                raise error

            if cut == "inspection":
                error = await _failed_entry(store, claim)
                monkeypatch.setattr(worker, "enforce_task_event_deadline", inspect)
            elif cut == "unmarked":
                monkeypatch.setattr(store, "heartbeat", inspect)
            else:
                monkeypatch.setattr(store, "_verified_transaction_unlocked", transaction)
                if cut == "body":
                    monkeypatch.setattr(store, "_ownership_clock", fail_clock)
                if cut == "before":
                    store._connection.execute("BEGIN IMMEDIATE")
            monkeypatch.setattr(worker, "_wait_or_stop", wait)
            try:
                with pytest.raises(sqlite3.OperationalError) as raised:
                    await worker._heartbeat_until(
                        store,
                        created.id,
                        "owner",
                        30,
                        asyncio.Event(),
                        lease_authority=worker._TaskLeaseAuthority(
                            claim.lease_expires_at, claim_generation=claim.claim_generation
                        ),
                    )
                assert raised.value is error
                assert "private" not in caplog.text
                assert "retrying for" not in caplog.text
                if cut == "inspection":
                    assert _lines(caplog, "SQLite inspection code=5") == 1
            finally:
                store._connection.rollback()

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("loss", sorted(_LOSSES))
def test_renewal_retries_after_lost_connections_and_logs_each(
    backend, loss, sqlite_resources, caplog
):
    async def scenario():
        async with sqlite_resources as resources:
            store = _renewal_store(backend, resources)
            # Two periodic renewals in a row lose their connection, as when a
            # pool hands out connections the server has closed.
            store.failing = {2, 3}
            store.loss = _LOSSES[loss]
            app = CayuApp(task_store=store, enable_logging=False)
            created = await store.create_task(TaskCreate(type="job"))

            async def handler(_app, task, worker_id):
                await asyncio.wait_for(store.renewed_after_failures.wait(), 30)
                signal = current_task_cancellation()
                assert signal is not None and not signal.requested
                await complete_managed_task(store, task, worker_id, {"done": True})

            caplog.set_level(logging.WARNING, logger="cayu.tasks.worker")
            handled = await asyncio.wait_for(
                run_task_worker(
                    app,
                    store,
                    handler,
                    worker_id="owner",
                    max_tasks=1,
                    lease_seconds=_SURVIVED_LEASE_SECONDS,
                    reclaim=False,
                    recover_interrupted_handoffs=False,
                ),
                50,
            )
            assert handled == 1
            current = await store.load_task(created.id)
            assert current is not None
            assert current.status is TaskStatus.COMPLETED, (current.status, current.error)
            assert _lines(caplog, _RETRYING) == 2
            assert _lines(caplog, _RENEWED) == 1
            assert _lines(caplog, _LOST) == 0
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("interrupt_on_cancel", [True, False])
def test_lost_lease_stops_the_handler(backend, interrupt_on_cancel, sqlite_resources, caplog):
    async def scenario():
        async with sqlite_resources as resources:
            store = _renewal_store(backend, resources)
            # Every periodic renewal hangs, so the lease runs out under the handler.
            store.hang_from = 2
            app = CayuApp(task_store=store, enable_logging=False)
            created = await store.create_task(TaskCreate(type="job"))
            stopped: list[str] = []

            async def handler(_app, _task, _worker_id):
                signal = current_task_cancellation()
                assert signal is not None
                try:
                    # Bounded, so a handler nothing stops fails the test instead of hanging it.
                    await asyncio.wait_for(signal.wait(), 15)
                    stopped.append("signalled")
                except asyncio.CancelledError:
                    assert signal.requested
                    stopped.append("cancelled")
                    raise

            caplog.set_level(logging.WARNING, logger="cayu.tasks.worker")
            with pytest.raises(TaskClaimLost):
                await asyncio.wait_for(
                    run_task_worker(
                        app,
                        store,
                        handler,
                        worker_id="owner",
                        max_tasks=1,
                        lease_seconds=2,
                        # Far longer than the test: a lost lease gets no grace.
                        execution_grace_s=60,
                        interrupt_on_cancel=interrupt_on_cancel,
                        reclaim=False,
                        recover_interrupted_handoffs=False,
                    ),
                    30,
                )
            # Cancelled at once; a worker that doesn't interrupt only signals.
            assert stopped == ["cancelled" if interrupt_on_cancel else "signalled"]
            assert _lines(caplog, _LOST) + _lines(caplog, _RETRYING) >= 1
            current = await store.load_task(created.id)
            assert current is not None
            assert current.status is TaskStatus.CANCELLED, (current.status, current.error)
            assert current.error == {"code": "task_worker_lease_authority_lost"}
            await app.aclose()

    asyncio.run(scenario())


def test_postgres_renewal_survives_the_server_closing_pooled_connections(postgres_dsn, caplog):
    from psycopg.conninfo import make_conninfo

    from cayu.storage.migrations import SchemaMode
    from cayu.storage.tasks_postgres import PostgresTaskStore

    application = f"lease-renewal-{uuid4().hex[:8]}"
    dropped = asyncio.Event()

    class CountingStore(PostgresTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.renewals_after_drop = 0
            self.renewed = asyncio.Event()

        async def heartbeat(self, *args, **kwargs):
            renewed = await super().heartbeat(*args, **kwargs)
            if dropped.is_set():
                self.renewals_after_drop += 1
                if self.renewals_after_drop >= 2:
                    self.renewed.set()
            return renewed

    async def scenario():
        store = CountingStore(
            make_conninfo(postgres_dsn, application_name=application),
            schema_mode=SchemaMode.CREATE,
            min_size=2,
            max_size=2,
        )
        app = CayuApp(task_store=store, enable_logging=False)
        try:
            created = await store.create_task(TaskCreate(type="job"))

            async def handler(_app, task, worker_id):
                await asyncio.sleep(1.5)
                # The server ends every connection the store's pool holds.
                async with await psycopg.AsyncConnection.connect(
                    postgres_dsn, autocommit=True
                ) as admin:
                    await admin.execute(
                        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                        "WHERE application_name = %s",
                        (application,),
                    )
                dropped.set()
                await asyncio.wait_for(store.renewed.wait(), 30)
                signal = current_task_cancellation()
                assert signal is not None and not signal.requested
                await complete_managed_task(store, task, worker_id, {"done": True})

            caplog.set_level(logging.WARNING, logger="cayu.tasks.worker")
            handled = await asyncio.wait_for(
                run_task_worker(
                    app,
                    store,
                    handler,
                    worker_id="owner",
                    max_tasks=1,
                    lease_seconds=_SURVIVED_LEASE_SECONDS,
                    reclaim=False,
                    recover_interrupted_handoffs=False,
                ),
                50,
            )
            assert handled == 1
            current = await store.load_task(created.id)
            assert current is not None
            assert current.status is TaskStatus.COMPLETED, (current.status, current.error)
            assert _lines(caplog, _RETRYING) >= 1
            assert _lines(caplog, _LOST) == 0
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_renewal_that_keeps_losing_its_connection_gives_the_claim_up(
    backend, sqlite_resources, caplog
):
    async def scenario():
        async with sqlite_resources as resources:
            store = _renewal_store(backend, resources)
            store.failing = set(range(2, 10_000))
            app = CayuApp(task_store=store, enable_logging=False)
            created = await store.create_task(TaskCreate(type="job"))
            stopped = asyncio.Event()

            async def handler(_app, _task, _worker_id):
                try:
                    await asyncio.sleep(15)
                except asyncio.CancelledError:
                    stopped.set()
                    raise

            caplog.set_level(logging.WARNING, logger="cayu.tasks.worker")
            with pytest.raises(TaskClaimLost, match="expired before lease renewal") as lost:
                await asyncio.wait_for(
                    run_task_worker(
                        app,
                        store,
                        handler,
                        worker_id="owner",
                        max_tasks=1,
                        lease_seconds=3,
                        reclaim=False,
                        recover_interrupted_handoffs=False,
                    ),
                    30,
                )
            # The deadline's error keeps the store error that used it up.
            assert isinstance(lost.value.__cause__, ConnectionError)
            assert stopped.is_set()
            assert _lines(caplog, _RETRYING) >= 1
            assert _lines(caplog, _LOST) == 1
            assert _lines(caplog, _RENEWED) == 0
            current = await store.load_task(created.id)
            assert current is not None
            assert current.status is TaskStatus.CANCELLED, (current.status, current.error)
            assert current.error == {"code": "task_worker_lease_authority_lost"}
            await app.aclose()

    asyncio.run(scenario())


def test_renewal_warnings_redact_the_task_id_and_leave_out_the_error_text(sqlite_resources, caplog):
    secret = "lease-renewal-secret-value"

    async def scenario():
        async with sqlite_resources as resources:
            store = _renewal_store("memory", resources)
            store.failing = {2}
            store.loss = lambda: ConnectionError(f"lost connection to {secret}")
            app = CayuApp(
                task_store=store, enable_logging=False, secret_redactor=SecretRedactor(secret)
            )
            created = await store.create_task(TaskCreate(task_id=f"task-{secret}", type="job"))

            async def handler(_app, task, worker_id):
                await asyncio.wait_for(store.renewed_after_failures.wait(), 30)
                await complete_managed_task(store, task, worker_id, {"done": True})

            caplog.set_level(logging.WARNING, logger="cayu.tasks.worker")
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    store,
                    handler,
                    worker_id="owner",
                    max_tasks=1,
                    lease_seconds=_SURVIVED_LEASE_SECONDS,
                    reclaim=False,
                    recover_interrupted_handoffs=False,
                ),
                50,
            )
            current = await store.load_task(created.id)
            assert current is not None and current.status is TaskStatus.COMPLETED
            await app.aclose()

    asyncio.run(scenario())

    renewal_lines = [
        record.getMessage()
        for record in caplog.records
        if _RETRYING in record.getMessage() or _RENEWED in record.getMessage()
    ]
    assert len(renewal_lines) == 2
    assert all(secret not in line for line in renewal_lines)
    assert all("ConnectionError" in line for line in renewal_lines if _RETRYING in line)


async def _expire_postgres_lease(dsn: str, task_id: str) -> None:
    async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as admin:
        await admin.execute(
            "UPDATE cayu_tasks SET lease_expires_at = clock_timestamp() - interval '1 second' "
            "WHERE id = %s",
            (task_id,),
        )


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_handler_is_cancelled_at_once_when_maintenance_fences_its_expired_claim(
    backend, sqlite_resources, request
):
    """The worker stalls past its lease and another worker's maintenance fences it."""

    async def scenario():
        async with sqlite_resources as resources:
            skew = timedelta()
            clock = {"ownership_clock": lambda: datetime.now(UTC) + skew}
            if backend == "postgres":
                from cayu.storage.migrations import SchemaMode
                from cayu.storage.tasks_postgres import PostgresTaskStore

                dsn = request.getfixturevalue("postgres_dsn")

                class Store(PostgresTaskStore):
                    verified_work_mutations_are_cancellation_quiescent = True
                    held: asyncio.Event | None = None

                    async def heartbeat(self, *args, **kwargs):
                        if self.held is not None:
                            await self.held.wait()
                        return await super().heartbeat(*args, **kwargs)

                store = Store(dsn, schema_mode=SchemaMode.CREATE, min_size=1, max_size=2)
                maintenance = PostgresTaskStore(dsn, min_size=1, max_size=1)
            else:
                store = _renewal_store(backend, resources, **clock)
                maintenance = store
            app = CayuApp(task_store=store, enable_logging=False)
            try:
                created = await store.create_task(TaskCreate(type="job"))
                started = asyncio.Event()
                cancelled = asyncio.Event()

                async def handler(_app, _task, _worker_id):
                    started.set()
                    try:
                        await asyncio.sleep(30)
                    except asyncio.CancelledError:
                        cancelled.set()
                        raise

                worker = asyncio.create_task(
                    run_task_worker(
                        app,
                        store,
                        handler,
                        worker_id="stalled",
                        max_tasks=1,
                        lease_seconds=30,
                        # Long, so only the lost lease can stop the handler.
                        execution_grace_s=60,
                        reclaim=False,
                        recover_interrupted_handoffs=False,
                    )
                )
                await asyncio.wait_for(started.wait(), 15)
                first = await store.load_task(created.id)
                assert first is not None

                # Hold the stalled worker's renewals while its lease runs out and
                # maintenance fences it, so its own renewal can't see the expiry first.
                held = asyncio.Event()
                store.held = held
                # Let a renewal already in flight finish before the lease runs out.
                await asyncio.sleep(0.5)
                if backend == "postgres":
                    await _expire_postgres_lease(dsn, created.id)
                else:
                    skew = timedelta(seconds=60)
                # A dispatched claim is fenced under a new generation, never handed out.
                assert await maintenance.reclaim_expired() == []
                fenced = await store.load_task(created.id)
                assert fenced is not None
                assert fenced.claim_generation == first.claim_generation + 1
                assert fenced.status_reason == "cancellation_requested"
                assert await maintenance.claim_task("replacement") is None
                held.set()

                # The stalled worker's next renewal presents its old generation.
                with pytest.raises(TaskClaimLost):
                    await asyncio.wait_for(worker, 15)
                assert cancelled.is_set()
                # A write under the old claim is refused.
                with pytest.raises(TaskClaimLost):
                    await store.complete_task(
                        created.id,
                        {"late": True},
                        worker_id="stalled",
                        claim_generation=first.claim_generation,
                    )
                settled = await store.load_task(created.id)
                assert settled is not None
                assert settled.status is TaskStatus.CANCELLED, (settled.status, settled.error)
                assert settled.result is None
            finally:
                await app.aclose()
                if backend == "postgres":
                    await maintenance.close()
                    await store.close()

    asyncio.run(scenario())
