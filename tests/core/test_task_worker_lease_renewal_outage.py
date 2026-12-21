"""A task lease survives a store that drops connections, and a lost one stops its handler."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import psycopg
import pytest

from cayu.applications import CayuApp
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskClaimLost,
    TaskCreate,
    TaskStatus,
    complete_managed_task,
    current_task_cancellation,
    run_task_worker,
)
from cayu.vaults.redaction import SecretRedactor

_RETRYING = "lease renewal failed"
_LOST = "was not renewed before its deadline"
_RENEWED = "lease renewed again after"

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
                await asyncio.wait_for(store.renewed_after_failures.wait(), 10)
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
                    lease_seconds=3,
                    reclaim=False,
                    recover_interrupted_handoffs=False,
                ),
                20,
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
                await asyncio.wait_for(store.renewed.wait(), 15)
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
                    lease_seconds=3,
                    reclaim=False,
                    recover_interrupted_handoffs=False,
                ),
                30,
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
                await asyncio.wait_for(store.renewed_after_failures.wait(), 10)
                await complete_managed_task(store, task, worker_id, {"done": True})

            caplog.set_level(logging.WARNING, logger="cayu.tasks.worker")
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
                20,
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
