"""PostgreSQL stores run writes under READ COMMITTED even under stricter session defaults."""

from __future__ import annotations

import asyncio
import threading
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import partial
from typing import Any

import pytest
from tests.core._execution_unit_fixtures import model_attempt_identity
from tests.core.test_knowledge_maintenance_persistence import (
    _PRIVILEGED,
    _accepted,
    _publisher,
)
from tests.memberships_support import _create as create_membership_tables

from cayu.approvals import (
    ToolAuthorizationGrantActor,
    ToolCallPreauthorization,
    ToolCallPreauthorizationUse,
)
from cayu.budgets import BudgetLimit, ModelPrice, PriceBook
from cayu.embeddings import TextEmbedding, TextEmbeddingProvider, TextEmbeddingResult
from cayu.events import Event, EventType
from cayu.knowledge.maintenance_persistence import (
    _accepted_plan,
    _publication_key,
)
from cayu.memberships import LastAdmin, NotAnAdmin, PostgresMemberships, RemoveMember
from cayu.sessions.event_delivery import PersistedEventSideEffectClaimLost
from cayu.sessions.records import SessionIdentity
from cayu.sessions.requests import RunRequest
from cayu.storage import (
    KnowledgeAccessScope,
    KnowledgeActorType,
    KnowledgeEntry,
    KnowledgeMaintenanceStale,
    KnowledgeStatus,
    KnowledgeVisibility,
    PostgresBudgetLedger,
    PostgresKnowledgeStore,
    PostgresSessionStore,
    PostgresToolCallPreauthorizationStore,
)
from cayu.storage import migrations as schema_migrations
from cayu.storage.budget_postgres import (
    _budget_advisory_lock_key,
    _ensure_effective_budget_limit,
)
from cayu.storage.knowledge_postgres import _lock_knowledge_write_identities
from cayu.storage.tool_call_preauthorizations_postgres import _task_lock
from cayu.tasks.outbox import PostgresTaskOutbox

pytestmark = [pytest.mark.postgres, pytest.mark.store_semantics]

_ISOLATION_LEVELS = ("repeatable read", "serializable")
_NOW = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)


def _strict_dsn(dsn: str, level: str) -> str:
    from psycopg.conninfo import make_conninfo

    escaped = level.replace(" ", "\\ ")
    return make_conninfo(dsn, options=f"-c default_transaction_isolation={escaped}")


async def _wait_for_advisory_waiter(dsn: str, task: asyncio.Task[Any]) -> None:
    import psycopg

    query = "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted"
    async with (
        asyncio.timeout(10),
        await psycopg.AsyncConnection.connect(dsn, autocommit=True) as watch,
    ):
        while True:
            row = await (await watch.execute(query)).fetchone()
            if row is not None and row[0] > 0:
                return
            assert not task.done(), task.result()
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("level", _ISOLATION_LEVELS)
def test_publish_maintenance_proposal_rejects_stale_source_under_strict_default(
    postgres_test_dsn: str,
    level: str,
) -> None:
    import psycopg

    strict = _strict_dsn(postgres_test_dsn, level)

    async def scenario() -> None:
        store = PostgresKnowledgeStore(
            strict,
            min_size=1,
            max_size=4,
            schema_mode=schema_migrations.SchemaMode.CREATE,
        )
        try:
            request, routing, planning = await _accepted(store, f"stale-{level.replace(' ', '-')}")
            source_ref = planning.plan.source_references[0]
            source_entry = await store.get_entry(source_ref.entry_id, access_scope=_PRIVILEGED)
            assert source_entry is not None
            publisher = _publisher(store)
            accepted_plan = _accepted_plan(request, routing, planning)
            publication_key = _publication_key(
                accepted_plan,
                access_scope=publisher._access_scope,
                config=publisher._config,
            )
            operation_id = f"maintenance-proposal-publication-{publication_key}"

            async with await psycopg.AsyncConnection.connect(postgres_test_dsn) as blocker:
                async with blocker.cursor() as cur:
                    await _lock_knowledge_write_identities(cur, operation_ids=(operation_id,))
                publish_task = asyncio.create_task(publisher.publish(request, routing, planning))
                await _wait_for_advisory_waiter(postgres_test_dsn, publish_task)

                # Advance the source entry after publish_maintenance_proposal has begun
                # its transaction and blocked on its operation advisory lock.
                await store.append_entry_revision(
                    source_entry.model_copy(
                        update={
                            "revision": source_entry.revision + 1,
                            "text": "Revised source content committed while proposal waited.",
                            "updated_at": _NOW,
                        }
                    ),
                    expected_revision=source_entry.revision,
                    access_scope=_PRIVILEGED,
                )
                await blocker.commit()

            with pytest.raises(KnowledgeMaintenanceStale):
                await publish_task
        finally:
            await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("level", _ISOLATION_LEVELS)
def test_publish_entry_revision_replays_concurrent_operation_under_strict_default(
    postgres_test_dsn: str,
    level: str,
) -> None:
    import psycopg

    strict = _strict_dsn(postgres_test_dsn, level)

    async def scenario() -> None:
        store = PostgresKnowledgeStore(
            strict,
            min_size=1,
            max_size=4,
            schema_mode=schema_migrations.SchemaMode.CREATE,
        )
        try:
            await store.ensure_schema()
            entry = KnowledgeEntry(
                id=f"entry-{level.replace(' ', '-')}",
                text="Durable fact written once and replayed cleanly.",
                namespace="project:demo",
                labels={"project": "demo"},
                visibility=KnowledgeVisibility.PROJECT,
                status=KnowledgeStatus.ACTIVE,
                created_by_type=KnowledgeActorType.APP,
                created_by="test-suite",
                created_at=_NOW,
                updated_at=_NOW,
            )
            op_id = f"op-{level.replace(' ', '-')}"
            scope = KnowledgeAccessScope.privileged()

            from cayu.storage import KnowledgeChunk

            chunk = KnowledgeChunk(
                id=f"{entry.id}:chunk:0",
                entry_id=entry.id,
                chunk_index=0,
                text=entry.text,
            )

            async with await psycopg.AsyncConnection.connect(postgres_test_dsn) as blocker:
                async with blocker.cursor() as cur:
                    await _lock_knowledge_write_identities(cur, operation_ids=(op_id,))
                first = asyncio.create_task(
                    store.publish_entry_revision(
                        entry,
                        [chunk],
                        operation_id=op_id,
                        access_scope=scope,
                    )
                )
                second = asyncio.create_task(
                    store.publish_entry_revision(
                        entry,
                        [chunk],
                        operation_id=op_id,
                        access_scope=scope,
                    )
                )
                # Wait until both writers have started their transactions and blocked.
                query = "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted"
                async with (
                    asyncio.timeout(10),
                    await psycopg.AsyncConnection.connect(
                        postgres_test_dsn, autocommit=True
                    ) as watch,
                ):
                    while True:
                        row = await (await watch.execute(query)).fetchone()
                        if row is not None and row[0] >= 2:
                            break
                        assert not first.done(), first.result()
                        assert not second.done(), second.result()
                        await asyncio.sleep(0.01)
                await blocker.commit()

            receipts = await asyncio.gather(first, second)
            assert sorted(receipt.replayed for receipt in receipts) == [False, True]
            assert receipts[0].entry_id == entry.id
            assert receipts[1].entry_id == entry.id
        finally:
            await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("level", _ISOLATION_LEVELS)
def test_budget_reserve_enforces_cap_on_shared_pool_under_strict_default(
    postgres_test_dsn: str,
    level: str,
) -> None:
    import psycopg
    from psycopg_pool import AsyncConnectionPool

    strict = _strict_dsn(postgres_test_dsn, level)

    async def scenario() -> None:
        pool = AsyncConnectionPool(
            strict,
            min_size=1,
            max_size=4,
            open=False,
            kwargs={"prepare_threshold": None},
        )
        ledger = PostgresBudgetLedger(
            pool=pool,
            schema_mode=schema_migrations.SchemaMode.CREATE,
        )
        try:
            await ledger.ensure_schema()
            limit = BudgetLimit(
                scope="app",
                max_estimated_cost=Decimal("1.00"),
                currency="USD",
                pricing=PriceBook(
                    prices=(
                        ModelPrice.fixed(
                            provider_name="fake",
                            model="fake-model",
                            match="exact",
                            input_per_million=Decimal("1"),
                            output_per_million=Decimal("0"),
                        ),
                    )
                ),
            )
            lock_key = _budget_advisory_lock_key(
                _ensure_effective_budget_limit(limit, identity_namespace="app_policy")
            )

            async with await psycopg.AsyncConnection.connect(postgres_test_dsn) as blocker:
                async with blocker.cursor() as cur:
                    await cur.execute("SELECT pg_advisory_xact_lock(%s)", (lock_key,))
                first = asyncio.create_task(
                    ledger.reserve(
                        limit=limit,
                        session_id=f"session-{level.replace(' ', '-')}",
                        agent_name="assistant",
                        provider_name="fake",
                        model="fake-model",
                        model_attempt_identity=model_attempt_identity(),
                        requested_amount=Decimal("0.75"),
                    )
                )
                second = asyncio.create_task(
                    ledger.reserve(
                        limit=limit,
                        session_id=f"session-{level.replace(' ', '-')}",
                        agent_name="assistant",
                        provider_name="fake",
                        model="fake-model",
                        model_attempt_identity=model_attempt_identity(),
                        requested_amount=Decimal("0.75"),
                    )
                )
                query = "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted"
                async with (
                    asyncio.timeout(10),
                    await psycopg.AsyncConnection.connect(
                        postgres_test_dsn, autocommit=True
                    ) as watch,
                ):
                    while True:
                        row = await (await watch.execute(query)).fetchone()
                        if row is not None and row[0] >= 2:
                            break
                        await asyncio.sleep(0.01)
                await blocker.commit()

            results = await asyncio.gather(first, second)
            assert sorted(result.accepted for result in results) == [False, True]

            # Returning the connection to the shared external pool must not leak READ COMMITTED.
            async with pool.connection() as conn:
                assert conn.isolation_level is None
                shown = await (await conn.execute("SHOW transaction_isolation")).fetchone()
                assert shown == (level,)
        finally:
            await ledger.close()
            await pool.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("level", _ISOLATION_LEVELS)
def test_tool_call_preauthorization_single_use_under_strict_default(
    postgres_test_dsn: str,
    level: str,
) -> None:
    import psycopg

    strict = _strict_dsn(postgres_test_dsn, level)

    async def scenario() -> None:
        store = PostgresToolCallPreauthorizationStore(
            strict,
            min_size=1,
            max_size=4,
            schema_mode=schema_migrations.SchemaMode.CREATE,
        )
        try:
            task_id = f"task-{level.replace(' ', '-')}"
            record = ToolCallPreauthorization.for_call(
                preauthorization_id=f"pre-{level.replace(' ', '-')}",
                task_id=task_id,
                tool_name="send_email",
                arguments={"to": ["recipient@example.com"]},
                authorized_by=ToolAuthorizationGrantActor(subject="operator"),
                created_at=_NOW,
            )
            await store.issue(record)

            async with await psycopg.AsyncConnection.connect(postgres_test_dsn) as blocker:
                async with blocker.cursor() as cur:
                    await cur.execute(
                        "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                        (_task_lock(task_id),),
                    )
                first = asyncio.create_task(
                    store.use(
                        task_id=task_id,
                        tool_name="send_email",
                        arguments_digest=record.arguments_digest,
                        agent_name="mailer",
                        use=ToolCallPreauthorizationUse(
                            session_id="s-1",
                            session_instance_id="inst-1",
                            tool_round_id="r-1",
                            tool_call_id="call-1",
                            used_at=_NOW + timedelta(seconds=1),
                        ),
                    )
                )
                second = asyncio.create_task(
                    store.use(
                        task_id=task_id,
                        tool_name="send_email",
                        arguments_digest=record.arguments_digest,
                        agent_name="mailer",
                        use=ToolCallPreauthorizationUse(
                            session_id="s-2",
                            session_instance_id="inst-2",
                            tool_round_id="r-2",
                            tool_call_id="call-2",
                            used_at=_NOW + timedelta(seconds=2),
                        ),
                    )
                )
                query = "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted"
                async with (
                    asyncio.timeout(10),
                    await psycopg.AsyncConnection.connect(
                        postgres_test_dsn, autocommit=True
                    ) as watch,
                ):
                    while True:
                        row = await (await watch.execute(query)).fetchone()
                        if row is not None and row[0] >= 2:
                            break
                        await asyncio.sleep(0.01)
                await blocker.commit()

            results = await asyncio.gather(first, second)
            assert sum(result is not None for result in results) == 1
        finally:
            await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("level", _ISOLATION_LEVELS)
def test_checked_write_connection_sees_concurrent_update_under_strict_default(
    postgres_test_dsn: str,
    level: str,
) -> None:
    import psycopg

    strict = _strict_dsn(postgres_test_dsn, level)

    async def scenario() -> None:
        store = PostgresSessionStore(
            strict,
            min_size=1,
            max_size=4,
            schema_mode=schema_migrations.SchemaMode.CREATE,
        )
        try:
            session_id = f"sess-{level.replace(' ', '-')}"
            await store.create(
                RunRequest(agent_name="assistant", session_id=session_id, messages=[]),
                identity=SessionIdentity(provider_name="fake", model="fake"),
            )
            claim = await store.append_event_and_claim_side_effect(
                session_id,
                Event(id="evt-1", type=EventType.TURN_COMPLETED, session_id=session_id),
            )
            assert claim is not None

            # Hold a row lock on the delivery row and update its claim_id before committing,
            # while mark_persisted_event_side_effect_delivered waits on that row lock.
            async with await psycopg.AsyncConnection.connect(postgres_test_dsn) as blocker:
                async with blocker.cursor() as cur:
                    await cur.execute(
                        "UPDATE cayu_persisted_event_side_effects "
                        "SET claim_id = 'stolen-claim', attempts = attempts + 1 "
                        "WHERE session_id = %s AND event_id = %s",
                        (session_id, "evt-1"),
                    )
                deliver_task = asyncio.create_task(
                    store.mark_persisted_event_side_effect_delivered(claim)
                )
                query = (
                    "SELECT count(*) FROM pg_locks WHERE locktype = 'transactionid' AND NOT granted"
                )
                async with (
                    asyncio.timeout(10),
                    await psycopg.AsyncConnection.connect(
                        postgres_test_dsn, autocommit=True
                    ) as watch,
                ):
                    while True:
                        row = await (await watch.execute(query)).fetchone()
                        if row is not None and row[0] > 0:
                            break
                        assert not deliver_task.done(), deliver_task.result()
                        await asyncio.sleep(0.01)
                await blocker.commit()

            with pytest.raises(PersistedEventSideEffectClaimLost):
                await deliver_task
        finally:
            await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("level", _ISOLATION_LEVELS)
def test_memberships_concurrent_admin_changes_under_strict_default(
    postgres_test_dsn: str,
    level: str,
) -> None:
    import psycopg

    strict = _strict_dsn(postgres_test_dsn, level)
    create_membership_tables(postgres_test_dsn)
    store = PostgresMemberships(partial(psycopg.connect, strict))
    asyncio.run(store.add("alice", "acme", role="admin"))
    asyncio.run(store.add("bob", "acme", role="admin"))

    started = threading.Barrier(2, timeout=10)

    class _OverlappingConnection:
        def __init__(self, connection: Any) -> None:
            self._connection = connection
            self._first = True

        def __getattr__(self, name: str) -> Any:
            return getattr(self._connection, name)

        def cursor(self, *args: Any, **kwargs: Any) -> Any:
            if self._first:
                self._first = False
                started.wait()
            return self._connection.cursor(*args, **kwargs)

    def connect() -> _OverlappingConnection:
        return _OverlappingConnection(psycopg.connect(strict))

    racing = PostgresMemberships(connect)

    async def remove(caller: str, member: str) -> str:
        try:
            await racing.change_as_admin(caller, "acme", RemoveMember(member))
        except (NotAnAdmin, LastAdmin) as exc:
            return type(exc).__name__
        return "removed"

    async def run() -> list[str]:
        return list(await asyncio.gather(remove("alice", "bob"), remove("bob", "alice")))

    results = asyncio.run(run())
    assert sorted(results) == ["NotAnAdmin", "removed"]
    assert len(asyncio.run(store.of_organization("acme"))) == 1


@pytest.mark.parametrize("level", _ISOLATION_LEVELS)
def test_task_outbox_concurrent_remove_under_strict_default(
    postgres_test_dsn: str,
    level: str,
) -> None:
    import psycopg

    strict = _strict_dsn(postgres_test_dsn, level)

    async def scenario() -> None:
        async with await psycopg.AsyncConnection.connect(postgres_test_dsn) as setup:
            await setup.execute(
                "CREATE TABLE IF NOT EXISTS task_outbox ("
                "position BIGSERIAL PRIMARY KEY, id TEXT UNIQUE NOT NULL, request_json TEXT NOT NULL"
                ")"
            )
            await setup.execute("TRUNCATE task_outbox")
            await setup.execute(
                "INSERT INTO task_outbox (id, request_json) VALUES (%s, %s)",
                ("row-1", "{}"),
            )
            await setup.commit()

        outbox = PostgresTaskOutbox(strict)

        async with await psycopg.AsyncConnection.connect(postgres_test_dsn) as blocker:
            await blocker.execute("DELETE FROM task_outbox WHERE id = %s", ("row-1",))
            remove_task = asyncio.create_task(outbox.remove(["row-1"]))
            query = "SELECT count(*) FROM pg_locks WHERE locktype = 'transactionid' AND NOT granted"
            async with (
                asyncio.timeout(10),
                await psycopg.AsyncConnection.connect(postgres_test_dsn, autocommit=True) as watch,
            ):
                while True:
                    row = await (await watch.execute(query)).fetchone()
                    if row is not None and row[0] > 0:
                        break
                    assert not remove_task.done(), remove_task.result()
                    await asyncio.sleep(0.01)
            await blocker.commit()

        await remove_task
        assert await outbox.read(10) == []

    asyncio.run(scenario())


def test_explicit_repeatable_read_snapshots_and_read_only_embedding_search_preserved(
    postgres_test_dsn: str,
) -> None:
    from cayu.storage.knowledge_embedding_postgres import PostgresEmbeddingKnowledgeStore
    from cayu.storage.knowledge_postgres import _begin_knowledge_read_snapshot

    async def scenario() -> None:
        store = PostgresKnowledgeStore(
            postgres_test_dsn,
            min_size=1,
            max_size=2,
            schema_mode=schema_migrations.SchemaMode.CREATE,
        )
        try:
            await store.ensure_schema()
            async with store._connection() as conn, conn.cursor() as cur:
                await _begin_knowledge_read_snapshot(cur)
                shown = await (await cur.execute("SHOW transaction_isolation")).fetchone()
                ro = await (await cur.execute("SHOW transaction_read_only")).fetchone()
                assert shown == ("repeatable read",)
                assert ro == ("on",)
        finally:
            await store.close()

        # Verify read_only=True embedding store can run search without subtransaction crash.
        from cayu.storage._diagnostic_inspection import diagnostic_store_inspection

        class _FakeEmbeddingProvider(TextEmbeddingProvider):
            name = "fake-embed"

            async def embed_texts(self, request):
                return TextEmbeddingResult(
                    model=request.model,
                    embeddings=[
                        TextEmbedding(index=index, vector=[0.5, 0.5, 0.5, 0.5])
                        for index in range(len(request.texts))
                    ],
                )

        provider = _FakeEmbeddingProvider()
        writer = PostgresEmbeddingKnowledgeStore(
            postgres_test_dsn,
            embedding_provider=provider,
            embedding_model="fake-embed",
            embedding_dimensions=4,
            schema_mode=schema_migrations.SchemaMode.CREATE,
        )
        try:
            await writer.ensure_schema()
        finally:
            await writer.close()

        with diagnostic_store_inspection():
            reader = PostgresEmbeddingKnowledgeStore(
                postgres_test_dsn,
                embedding_provider=provider,
                embedding_model="fake-embed",
                embedding_dimensions=4,
                schema_mode=schema_migrations.SchemaMode.VALIDATE,
            )
        assert reader._read_only is True
        try:
            from cayu.storage import KnowledgeQuery, KnowledgeSearchMode

            result = await reader.search(
                KnowledgeQuery(text="durable fact", mode=KnowledgeSearchMode.HYBRID, limit=5),
                access_scope=KnowledgeAccessScope.privileged(),
            )
            assert result.hits == []
        finally:
            await reader.close()

    asyncio.run(scenario())


def test_external_pool_restores_isolation_after_error_and_handles_aborted_connection(
    postgres_test_dsn: str,
) -> None:
    from psycopg.pq import TransactionStatus
    from psycopg_pool import AsyncConnectionPool

    from cayu.storage._postgres_alias_checks import ServerCheckedConnection
    from cayu.storage._postgres_base import checkout_read_committed_connection
    from cayu.storage._postgres_verified_work import _abort_postgres_connection

    strict = _strict_dsn(postgres_test_dsn, "serializable")

    async def scenario() -> None:
        pool = AsyncConnectionPool(
            strict,
            min_size=1,
            max_size=2,
            open=False,
            kwargs={"prepare_threshold": None},
        )
        await pool.open()
        try:
            # Error/rollback inside checkout restores prior isolation_level on return.
            with pytest.raises(RuntimeError, match="boom"):
                async with checkout_read_committed_connection(pool) as conn:
                    shown = await (await conn.execute("SHOW transaction_isolation")).fetchone()
                    assert shown == ("read committed",)
                    raise RuntimeError("boom")

            async with pool.connection() as conn:
                assert conn.isolation_level is None
                assert conn.info.transaction_status == TransactionStatus.IDLE
                shown = await (await conn.execute("SHOW transaction_isolation")).fetchone()
                assert shown == ("serializable",)

            # Synchronously aborted connection unwinds cleanly without calling set_isolation_level.
            with pytest.raises(RuntimeError, match="aborted"):
                async with checkout_read_committed_connection(pool) as conn:
                    await conn.execute("SELECT 1")
                    _abort_postgres_connection(conn)
                    assert conn.closed is True
                    raise RuntimeError("aborted")

            # Pool recovers cleanly with a fresh connection at the caller's original default.
            async with pool.connection() as conn:
                assert conn.isolation_level is None
                shown = await (await conn.execute("SHOW transaction_isolation")).fetchone()
                assert shown == ("serializable",)

            # Failed ServerCheckedConnection pipeline rolls back and leaves connection IDLE.
            async with pool.connection() as raw_conn:
                await raw_conn.set_autocommit(True)
                try:
                    checked = ServerCheckedConnection(raw_conn)
                    with pytest.raises(Exception):
                        async with checked.cursor() as cur:
                            await cur.execute("SELECT 1 / 0")
                    assert raw_conn.info.transaction_status == TransactionStatus.IDLE
                finally:
                    await raw_conn.set_autocommit(False)
        finally:
            await pool.close()

    asyncio.run(scenario())


def test_cancelled_lock_blocked_checked_write_does_not_double_return_close_returns_pool(
    postgres_test_dsn: str,
) -> None:
    import psycopg
    from psycopg_pool import AsyncConnectionPool

    class _TrackingPool(AsyncConnectionPool[Any]):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.active_checkouts: set[int] = set()
            self.double_returns = 0
            self.returned_open_autocommit = 0

        async def getconn(self, timeout: float | None = None) -> Any:
            conn = await super().getconn(timeout=timeout)
            self.active_checkouts.add(id(conn))
            return conn

        async def putconn(self, conn: Any) -> None:
            key = id(conn)
            if key not in self.active_checkouts:
                self.double_returns += 1
            else:
                self.active_checkouts.discard(key)
            if not conn.closed and conn.autocommit:
                self.returned_open_autocommit += 1
            await super().putconn(conn)

    async def scenario() -> None:
        pool = _TrackingPool(
            postgres_test_dsn,
            min_size=1,
            max_size=2,
            open=False,
            close_returns=True,
            kwargs={"prepare_threshold": None},
        )
        store = PostgresSessionStore(
            pool=pool,
            schema_mode=schema_migrations.SchemaMode.CREATE,
        )
        try:
            session_id = "cancel-checked-write-close-returns"
            await store.create(
                RunRequest(agent_name="assistant", session_id=session_id, messages=[]),
                identity=SessionIdentity(provider_name="fake", model="fake"),
            )
            claim = await store.append_event_and_claim_side_effect(
                session_id,
                Event(id="evt-cancel-1", type=EventType.TURN_COMPLETED, session_id=session_id),
            )
            assert claim is not None

            async with await psycopg.AsyncConnection.connect(postgres_test_dsn) as blocker:
                async with blocker.cursor() as cur:
                    await cur.execute(
                        "UPDATE cayu_persisted_event_side_effects "
                        "SET attempts = attempts + 1 "
                        "WHERE session_id = %s AND event_id = %s",
                        (session_id, "evt-cancel-1"),
                    )
                deliver_task = asyncio.create_task(
                    store.mark_persisted_event_side_effect_delivered(claim)
                )
                query = (
                    "SELECT count(*) FROM pg_locks WHERE locktype = 'transactionid' AND NOT granted"
                )
                async with (
                    asyncio.timeout(10),
                    await psycopg.AsyncConnection.connect(
                        postgres_test_dsn, autocommit=True
                    ) as watch,
                ):
                    while True:
                        row = await (await watch.execute(query)).fetchone()
                        if row is not None and row[0] > 0:
                            break
                        assert not deliver_task.done(), deliver_task.result()
                        await asyncio.sleep(0.01)

                deliver_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await deliver_task
                await blocker.rollback()

            assert pool.double_returns == 0
            assert pool.returned_open_autocommit == 0
            async with pool.connection() as conn:
                assert conn.autocommit is False
                row = await (await conn.execute("SELECT 1")).fetchone()
                assert row == (1,)
        finally:
            await store.close()
            await pool.close()

    asyncio.run(scenario())


def test_embedding_knowledge_snapshots_honor_repeatable_read_and_set_local_on_autocommit_and_read_only_pools(
    postgres_test_dsn: str,
) -> None:
    from psycopg_pool import AsyncConnectionPool

    from cayu.storage import KnowledgeQuery, KnowledgeSearchMode
    from cayu.storage._diagnostic_inspection import diagnostic_store_inspection
    from cayu.storage.knowledge_embedding_postgres import PostgresEmbeddingKnowledgeStore

    class _FakeEmbeddingProvider(TextEmbeddingProvider):
        name = "fake-embed"

        async def embed_texts(self, request: Any) -> TextEmbeddingResult:
            return TextEmbeddingResult(
                model=request.model,
                embeddings=[
                    TextEmbedding(index=index, vector=[0.5, 0.5, 0.5, 0.5])
                    for index in range(len(request.texts))
                ],
            )

    class _ProbingEmbeddingStore(PostgresEmbeddingKnowledgeStore):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.snapshot_states: list[tuple[str, str, str]] = []
            self.planner_states: list[tuple[str, str, str, str, str]] = []

        async def _record_snapshot_state(self, cur: Any, label: str) -> None:
            iso = await (await cur.execute("SHOW transaction_isolation")).fetchone()
            ro = await (await cur.execute("SHOW transaction_read_only")).fetchone()
            assert iso is not None and ro is not None
            self.snapshot_states.append((label, str(iso[0]), str(ro[0])))

        async def _keyword_search_in_snapshot(self, cur: Any, *args: Any, **kwargs: Any) -> Any:
            await self._record_snapshot_state(cur, "keyword")
            return await super()._keyword_search_in_snapshot(cur, *args, **kwargs)

        async def _index_coverage_in_snapshot(self, cur: Any, *args: Any, **kwargs: Any) -> Any:
            await self._record_snapshot_state(cur, "coverage")
            return await super()._index_coverage_in_snapshot(cur, *args, **kwargs)

        async def _semantic_search_rows_in_snapshot(
            self, cur: Any, *args: Any, **kwargs: Any
        ) -> Any:
            result = await super()._semantic_search_rows_in_snapshot(cur, *args, **kwargs)
            iso = await (await cur.execute("SHOW transaction_isolation")).fetchone()
            ro = await (await cur.execute("SHOW transaction_read_only")).fetchone()
            idx = await (await cur.execute("SHOW enable_indexscan")).fetchone()
            seq = await (await cur.execute("SHOW enable_seqscan")).fetchone()
            pcm = await (await cur.execute("SHOW plan_cache_mode")).fetchone()
            assert (
                iso is not None
                and ro is not None
                and idx is not None
                and seq is not None
                and pcm is not None
            )
            self.planner_states.append(
                (str(iso[0]), str(ro[0]), str(idx[0]), str(seq[0]), str(pcm[0]))
            )
            return result

    async def exercise_store(store: _ProbingEmbeddingStore) -> None:
        scope = KnowledgeAccessScope.privileged()
        # 1. KEYWORD snapshot path
        await store.search(
            KnowledgeQuery(text="durable", mode=KnowledgeSearchMode.KEYWORD, limit=5),
            access_scope=scope,
        )
        # 2. HYBRID snapshot path (HNSW plan_cache_mode SET LOCAL)
        await store.search(
            KnowledgeQuery(text="durable", mode=KnowledgeSearchMode.HYBRID, limit=5),
            access_scope=scope,
        )
        # 3. Exact semantic snapshot path (enable_indexscan/enable_seqscan SET LOCAL)
        await store.search(
            KnowledgeQuery(
                text="durable",
                mode=KnowledgeSearchMode.SEMANTIC,
                none_terms=["excluded"],
                limit=5,
            ),
            access_scope=scope,
        )
        # 4. Exact frontier without ready semantic candidates path
        await store.search_at_frontier(
            KnowledgeQuery(text="durable", mode=KnowledgeSearchMode.HYBRID, limit=5),
            knowledge_sequence=0,
            index_readiness_sequence=0,
            access_scope=scope,
        )
        # 5. Direct _semantic_search_rows path
        await store._semantic_search_rows(
            KnowledgeQuery(
                text="durable",
                mode=KnowledgeSearchMode.SEMANTIC,
                none_terms=["excluded"],
                limit=5,
            ),
            [0.5, 0.5, 0.5, 0.5],
            access_scope=scope,
        )

        assert len(store.snapshot_states) >= 6
        for label, iso, ro in store.snapshot_states:
            assert (iso, ro) == ("repeatable read", "on"), (label, iso, ro)

        # Planner states: HNSW search, then exact search, then direct exact _semantic_search_rows.
        assert len(store.planner_states) == 3
        hnsw_state, exact_state, direct_exact_state = store.planner_states
        assert hnsw_state == ("repeatable read", "on", "on", "on", "force_custom_plan")
        assert exact_state == ("repeatable read", "on", "off", "on", "auto")
        assert direct_exact_state == ("repeatable read", "on", "off", "on", "auto")

    async def scenario() -> None:
        provider = _FakeEmbeddingProvider()
        setup_store = PostgresEmbeddingKnowledgeStore(
            postgres_test_dsn,
            embedding_provider=provider,
            embedding_model="fake-embed",
            embedding_dimensions=4,
            schema_mode=schema_migrations.SchemaMode.CREATE,
        )
        try:
            await setup_store.ensure_schema()
        finally:
            await setup_store.close()

        # External pool configured with autocommit=True.
        autocommit_pool = AsyncConnectionPool(
            postgres_test_dsn,
            min_size=1,
            max_size=2,
            open=False,
            kwargs={"autocommit": True, "prepare_threshold": None},
        )
        autocommit_store = _ProbingEmbeddingStore(
            pool=autocommit_pool,
            embedding_provider=provider,
            embedding_model="fake-embed",
            embedding_dimensions=4,
            schema_mode=schema_migrations.SchemaMode.VALIDATE,
        )
        try:
            await exercise_store(autocommit_store)
            async with autocommit_pool.connection() as conn:
                assert conn.autocommit is True
                idx = await (await conn.execute("SHOW enable_indexscan")).fetchone()
                pcm = await (await conn.execute("SHOW plan_cache_mode")).fetchone()
                assert idx == ("on",)
                assert pcm == ("auto",)
        finally:
            await autocommit_store.close()
            await autocommit_pool.close()

        # Normal non-autocommit store with read_only=True.
        with diagnostic_store_inspection():
            readonly_store = _ProbingEmbeddingStore(
                postgres_test_dsn,
                embedding_provider=provider,
                embedding_model="fake-embed",
                embedding_dimensions=4,
                schema_mode=schema_migrations.SchemaMode.VALIDATE,
            )
        assert readonly_store._read_only is True
        try:
            await exercise_store(readonly_store)
        finally:
            await readonly_store.close()

    asyncio.run(scenario())
