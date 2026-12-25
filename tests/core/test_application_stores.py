"""Environment-selected application stores, shared pools, and the SQLite guard."""

from __future__ import annotations

import asyncio
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

import pytest

from cayu.sessions import SessionQuery
from cayu.storage import KnowledgeAccessScope, KnowledgeQuery
from cayu.storage.application import (
    ApplicationStores,
    open_agent_snapshot_store,
    open_application_stores,
)
from cayu.storage.targets import (
    PostgresRequiredError,
    SessionStoreBackend,
    SessionStoreTargetError,
    configured_database_pool_max,
    configured_database_url,
    require_sqlite_store_allowed,
)
from cayu.tasks import TaskCreate, TaskQuery

_SCOPE = KnowledgeAccessScope(allowed_namespaces=["project:app"])


@pytest.fixture(autouse=True)
def _clear_database_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "CAYU_DATABASE_URL",
        "CAYU_DATABASE_DIRECT_URL",
        "CAYU_DATABASE_POOL_MAX",
        "CAYU_REQUIRE_POSTGRES",
    ):
        monkeypatch.delenv(name, raising=False)


def _sqlite_store_constructors(path: Path):
    from cayu.browser_profiles import SQLiteBrowserProfileStore
    from cayu.collaboration import SQLiteCollaborationStore
    from cayu.memory.execution import SQLiteMemoryInterventionExecutionStore
    from cayu.snapshots import SQLiteAgentSnapshotStore
    from cayu.storage import (
        SQLiteAgentWorkContextStore,
        SQLiteBudgetLedger,
        SQLiteEvalStore,
        SQLiteEventWatcherStore,
        SQLiteKnowledgeStore,
        SQLiteProductOperationStore,
        SQLiteSessionStore,
        SQLiteTaskStore,
    )

    return {
        "SQLiteSessionStore": lambda: SQLiteSessionStore(path),
        "SQLiteTaskStore": lambda: SQLiteTaskStore(path),
        "SQLiteKnowledgeStore": lambda: SQLiteKnowledgeStore(path),
        "SQLiteEvalStore": lambda: SQLiteEvalStore(path),
        "SQLiteBudgetLedger": lambda: SQLiteBudgetLedger(path),
        "SQLiteEventWatcherStore": lambda: SQLiteEventWatcherStore(path),
        "SQLiteCollaborationStore": lambda: SQLiteCollaborationStore(path),
        "SQLiteAgentWorkContextStore": lambda: SQLiteAgentWorkContextStore(path),
        "SQLiteBrowserProfileStore": lambda: SQLiteBrowserProfileStore(path),
        "SQLiteMemoryInterventionExecutionStore": (
            lambda: SQLiteMemoryInterventionExecutionStore(path)
        ),
        "SQLiteAgentSnapshotStore": lambda: SQLiteAgentSnapshotStore(path),
        "SQLiteProductOperationStore": lambda: SQLiteProductOperationStore(path),
    }


_SQLITE_STORE_NAMES = tuple(_sqlite_store_constructors(Path("unused.db")))


@pytest.mark.parametrize("store_name", _SQLITE_STORE_NAMES)
def test_required_postgres_refuses_every_sqlite_store_before_touching_disk(
    store_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CAYU_REQUIRE_POSTGRES", "1")
    database = tmp_path / "state" / "cayu.db"

    with pytest.raises(PostgresRequiredError) as excinfo:
        _sqlite_store_constructors(database)[store_name]()

    message = str(excinfo.value)
    assert store_name in message
    assert "CAYU_REQUIRE_POSTGRES=1" in message
    assert "CAYU_DATABASE_URL" in message
    assert "cayu storage migrate" in message
    assert not database.parent.exists()


@pytest.mark.parametrize("value", [None, "", "0"])
def test_sqlite_stores_open_normally_without_the_postgres_requirement(
    value: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if value is not None:
        monkeypatch.setenv("CAYU_REQUIRE_POSTGRES", value)
    from cayu.storage import SQLiteSessionStore

    async def scenario() -> None:
        store = SQLiteSessionStore(tmp_path / "cayu.db")
        try:
            assert (await store.list_sessions(SessionQuery())).sessions == []
        finally:
            await store.close()

    asyncio.run(scenario())
    require_sqlite_store_allowed("AnyStore")


@pytest.mark.parametrize("value", ["true", "yes", "2"])
def test_unrecognized_postgres_requirement_fails_closed(
    value: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CAYU_REQUIRE_POSTGRES", value)
    from cayu.storage import SQLiteSessionStore

    with pytest.raises(PostgresRequiredError, match="must be 1"):
        SQLiteSessionStore(tmp_path / "cayu.db")


def test_default_application_stores_use_sqlite_at_the_absolute_path(tmp_path: Path) -> None:
    from cayu.storage import SQLiteKnowledgeStore, SQLiteSessionStore, SQLiteTaskStore

    database = tmp_path / "data" / "cayu.db"

    async def scenario() -> None:
        async with open_application_stores(
            configured_database_url(),
            sqlite_path=database,
            knowledge_scope=_SCOPE,
        ) as stores:
            assert isinstance(stores, ApplicationStores)
            assert stores.backend is SessionStoreBackend.SQLITE
            assert stores.connection_budget == 0
            assert isinstance(stores.session_store, SQLiteSessionStore)
            assert isinstance(stores.task_store, SQLiteTaskStore)
            assert isinstance(stores.knowledge_store, SQLiteKnowledgeStore)
            assert stores.session_store.path == database
            assert stores.task_store.path == database
            await stores.task_store.create_task(TaskCreate(task_id="local", type="job"))
            result = await stores.knowledge_store.search(KnowledgeQuery(text="nothing"))
            assert result.hits == []
        assert database.is_file()

    asyncio.run(scenario())


def test_optional_application_stores_follow_the_selected_capabilities(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with open_application_stores(
            None,
            sqlite_path=tmp_path / "cayu.db",
            tasks=False,
        ) as stores:
            assert stores.task_store is None
            assert stores.knowledge_store is None
            assert stores.product_store is None

    asyncio.run(scenario())


def test_product_operation_store_is_opt_in_and_shares_the_sqlite_database(
    tmp_path: Path,
) -> None:
    from cayu.storage import SQLiteProductOperationStore

    database = tmp_path / "data" / "cayu.db"

    async def scenario() -> None:
        async with open_application_stores(
            None, sqlite_path=database, product_operations=True
        ) as stores:
            assert isinstance(stores.product_store, SQLiteProductOperationStore)
            assert stores.product_store.path == database
            assert stores.connection_budget == 0
            reservation = await stores.product_store.reserve(
                tenant_id="tenant-a",
                subject_id="alice",
                idempotency_key="local",
                request_fingerprint="fingerprint",
                public_id="op_local",
                work_id="work_local",
                session_id="session_local",
                task_id="task_local",
                request_text="work",
            )
            assert reservation.created
        async with open_application_stores(
            None, sqlite_path=database, product_operations=True
        ) as reopened:
            assert reopened.product_store is not None
            assert (
                await reopened.product_store.find(tenant_id="tenant-a", public_id="op_local")
                == reservation.operation
            )

    asyncio.run(scenario())
    with pytest.raises(TypeError, match="product_operations"):
        open_application_stores(None, sqlite_path=database, product_operations="yes")


def test_agent_snapshot_store_is_opt_in_and_shares_the_sqlite_database(
    tmp_path: Path,
) -> None:
    from tests.core.test_agent_snapshot_merkle import _access, _snapshot

    from cayu.snapshots import SQLiteAgentSnapshotStore

    database = tmp_path / "data" / "cayu.db"
    snapshot = _snapshot()

    async def scenario() -> None:
        async with open_application_stores(None, sqlite_path=database) as stores:
            assert stores.agent_snapshot_store is None
        async with open_application_stores(
            None, sqlite_path=database, agent_snapshots=True
        ) as stores:
            assert isinstance(stores.agent_snapshot_store, SQLiteAgentSnapshotStore)
            assert stores.agent_snapshot_store.path == database
            assert "agent_snapshots=True" in repr(stores)
            await stores.agent_snapshot_store.put_snapshot(snapshot, snapshot.identity_binding)
        standalone = open_agent_snapshot_store(None, sqlite_path=database)
        assert isinstance(standalone, SQLiteAgentSnapshotStore)
        assert await standalone.get_snapshot(_access(snapshot)) == snapshot

    asyncio.run(scenario())
    with pytest.raises(TypeError, match="agent_snapshots"):
        open_application_stores(None, sqlite_path=database, agent_snapshots="yes")


def test_diagnostic_inspection_reads_sqlite_snapshots_without_changing_files(
    tmp_path: Path,
) -> None:
    from tests.core.test_agent_snapshot_merkle import _access, _snapshot

    from cayu.storage._diagnostic_inspection import diagnostic_store_inspection

    missing = tmp_path / "missing" / "cayu.db"
    with diagnostic_store_inspection() as inspection:
        stores = open_application_stores(None, sqlite_path=missing, agent_snapshots=True)
        assert stores.agent_snapshot_store is not None
        assert (
            asyncio.run(stores.agent_snapshot_store.load_snapshot(_snapshot().snapshot_root))
            is None
        )
        asyncio.run(stores.close())
    inspection.verify()
    assert not missing.exists()

    existing = tmp_path / "existing" / "snapshots.db"
    snapshot = _snapshot()
    asyncio.run(
        open_agent_snapshot_store(None, sqlite_path=existing).put_snapshot(
            snapshot, snapshot.identity_binding
        )
    )
    before = existing.stat().st_mtime_ns, existing.stat().st_size
    with diagnostic_store_inspection() as inspection:
        store = open_agent_snapshot_store(None, sqlite_path=existing)
        assert asyncio.run(store.get_snapshot(_access(snapshot))) == snapshot
    inspection.verify()
    assert (existing.stat().st_mtime_ns, existing.stat().st_size) == before


def test_tool_authorization_grant_store_is_opt_in_beside_the_sessions(tmp_path: Path) -> None:
    from cayu.storage import PostgresToolAuthorizationGrantStore, SQLiteToolAuthorizationGrantStore
    from cayu.storage.migrations import SchemaMode

    database = tmp_path / "data" / "cayu.db"

    async def scenario() -> None:
        async with open_application_stores(None, sqlite_path=database) as stores:
            assert stores.tool_authorization_grant_store is None
        async with open_application_stores(
            None, sqlite_path=database, tool_authorization_grants=True
        ) as stores:
            assert isinstance(
                stores.tool_authorization_grant_store, SQLiteToolAuthorizationGrantStore
            )
            assert stores.tool_authorization_grant_store.path == database
            assert "tool_authorization_grants=True" in repr(stores)

    asyncio.run(scenario())
    with pytest.raises(TypeError, match="tool_authorization_grants"):
        open_application_stores(
            None,
            sqlite_path=database,
            tool_authorization_grants="yes",  # ty: ignore[invalid-argument-type]
        )

    url = "postgresql://app@127.0.0.1:1/unreachable"
    stores = open_application_stores(url, sqlite_path=database, tool_authorization_grants=True)
    store = stores.tool_authorization_grant_store
    assert isinstance(store, PostgresToolAuthorizationGrantStore)
    assert store._pool is stores.session_store._pool  # ty: ignore[unresolved-attribute]
    assert store._owns_pool is False
    assert store._schema_mode is SchemaMode.VALIDATE
    asyncio.run(stores.close())


def test_required_postgres_refuses_the_sqlite_agent_snapshot_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CAYU_REQUIRE_POSTGRES", "1")
    database = tmp_path / "state" / "snapshots.db"

    with pytest.raises(PostgresRequiredError, match="SQLiteAgentSnapshotStore"):
        open_agent_snapshot_store(configured_database_url(), sqlite_path=database)
    assert not database.parent.exists()


def test_postgres_selects_the_postgres_agent_snapshot_store_without_connecting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from cayu.storage import PostgresAgentSnapshotStore
    from cayu.storage.migrations import SchemaMode

    monkeypatch.setenv("CAYU_REQUIRE_POSTGRES", "1")
    monkeypatch.setenv("CAYU_DATABASE_POOL_MAX", "3")
    url = "postgresql://app@127.0.0.1:1/unreachable"
    stores = open_application_stores(url, sqlite_path=tmp_path / "cayu.db", agent_snapshots=True)
    assert isinstance(stores.agent_snapshot_store, PostgresAgentSnapshotStore)
    assert stores.agent_snapshot_store._pool is stores.session_store._pool
    assert stores.agent_snapshot_store._owns_pool is False
    assert stores.agent_snapshot_store._schema_mode is SchemaMode.VALIDATE
    assert stores.connection_budget == 4
    asyncio.run(stores.close())

    standalone = open_agent_snapshot_store(url, sqlite_path=tmp_path / "snapshots.db")
    assert isinstance(standalone, PostgresAgentSnapshotStore)
    assert standalone._owns_pool is True
    assert standalone._pool.max_size == 3
    assert standalone._schema_mode is SchemaMode.VALIDATE
    asyncio.run(standalone.close())
    with pytest.raises(ValueError, match="pool_max_size"):
        open_agent_snapshot_store(url, sqlite_path=tmp_path / "snapshots.db", pool_max_size=0)
    assert not (tmp_path / "cayu.db").exists()
    assert not (tmp_path / "snapshots.db").exists()


def test_application_sqlite_path_must_be_absolute() -> None:
    with pytest.raises(SessionStoreTargetError, match="absolute"):
        open_application_stores(None, sqlite_path="data/cayu.db")


def test_application_stores_accept_an_absolute_sqlite_database_url(tmp_path: Path) -> None:
    selected = tmp_path / "selected.db"

    async def scenario() -> None:
        async with open_application_stores(
            f"sqlite://{quote(str(selected))}",
            sqlite_path=tmp_path / "default.db",
        ) as stores:
            assert stores.backend is SessionStoreBackend.SQLITE
            assert stores.session_store.path == selected.resolve()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("", "non-empty"),
        ("   ", "non-empty"),
        ("mysql://admin:do-not-print@db.example/app", "unsupported database URL scheme"),
        ("sqlite:relative.db", "absolute SQLite URL"),
    ],
)
def test_application_stores_reject_unusable_database_urls(
    url: str,
    message: str,
    tmp_path: Path,
) -> None:
    with pytest.raises(SessionStoreTargetError, match=message) as excinfo:
        open_application_stores(url, sqlite_path=tmp_path / "cayu.db")
    assert "do-not-print" not in str(excinfo.value)
    assert not (tmp_path / "cayu.db").exists()


def test_required_postgres_rejects_the_sqlite_default_before_creating_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CAYU_REQUIRE_POSTGRES", "1")
    database = tmp_path / "data" / "cayu.db"

    with pytest.raises(PostgresRequiredError, match="CAYU_DATABASE_URL"):
        open_application_stores(configured_database_url(), sqlite_path=database)
    assert not database.parent.exists()


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, 5), ("1", 1), (" 12 ", 12)],
)
def test_pool_max_defaults_to_five_and_reads_the_environment(
    value: str | None,
    expected: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if value is not None:
        monkeypatch.setenv("CAYU_DATABASE_POOL_MAX", value)
    assert configured_database_pool_max() == expected


@pytest.mark.parametrize("value", ["", "0", "-1", "five", "2.5"])
def test_pool_max_rejects_non_positive_integers(
    value: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CAYU_DATABASE_POOL_MAX", value)
    with pytest.raises(SessionStoreTargetError, match="CAYU_DATABASE_POOL_MAX"):
        configured_database_pool_max()


def test_direct_database_url_must_be_postgres(tmp_path: Path) -> None:
    with pytest.raises(SessionStoreTargetError, match="CAYU_DATABASE_DIRECT_URL"):
        open_application_stores(
            "postgresql://app@db.example/app",
            sqlite_path=tmp_path / "cayu.db",
            direct_database_url=f"sqlite://{tmp_path / 'other.db'}",
        )


def test_postgres_stores_share_one_lazy_pool_without_connecting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from cayu.storage import PostgresKnowledgeStore, PostgresSessionStore, PostgresTaskStore
    from cayu.storage.migrations import SchemaMode

    monkeypatch.setenv("CAYU_DATABASE_POOL_MAX", "3")
    monkeypatch.setenv("CAYU_DATABASE_URL", "postgresql://app@127.0.0.1:1/unreachable")
    stores = open_application_stores(
        configured_database_url(),
        sqlite_path=tmp_path / "cayu.db",
        knowledge_scope=_SCOPE,
    )

    assert stores.backend is SessionStoreBackend.POSTGRES
    assert isinstance(stores.session_store, PostgresSessionStore)
    assert isinstance(stores.task_store, PostgresTaskStore)
    assert isinstance(stores.knowledge_store, PostgresKnowledgeStore)
    pools = {
        id(store._pool)
        for store in (stores.session_store, stores.task_store, stores.knowledge_store)
    }
    assert len(pools) == 1
    assert stores.task_store._pool.max_size == 3
    assert stores.pool_max_size == 3
    assert stores.connection_budget == 4
    for store in (stores.session_store, stores.task_store, stores.knowledge_store):
        assert store._owns_pool is False
        assert store._schema_mode is SchemaMode.VALIDATE
    assert stores.task_store._task_admission_listener_conninfo == configured_database_url()
    assert stores.product_store is None
    assert not (tmp_path / "cayu.db").exists()
    asyncio.run(stores.close())


def test_postgres_product_store_shares_the_pool_without_extra_connections(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from cayu.storage import PostgresProductOperationStore
    from cayu.storage.migrations import SchemaMode

    monkeypatch.setenv("CAYU_DATABASE_POOL_MAX", "3")
    stores = open_application_stores(
        "postgresql://app@127.0.0.1:1/unreachable",
        sqlite_path=tmp_path / "cayu.db",
        product_operations=True,
    )
    assert isinstance(stores.product_store, PostgresProductOperationStore)
    assert stores.product_store._pool is stores.session_store._pool
    assert stores.product_store._owns_pool is False
    assert stores.product_store._schema_mode is SchemaMode.VALIDATE
    assert stores.connection_budget == 4
    assert "product_operations=True" in repr(stores)
    asyncio.run(stores.close())


def test_diagnostic_inspection_builds_read_only_store_owned_pools(tmp_path: Path) -> None:
    from cayu.storage._diagnostic_inspection import diagnostic_store_inspection

    with diagnostic_store_inspection():
        stores = open_application_stores(
            "postgresql://app@127.0.0.1:1/unreachable",
            sqlite_path=tmp_path / "cayu.db",
            knowledge_scope=_SCOPE,
        )
    for store in (stores.session_store, stores.task_store, stores.knowledge_store):
        assert store._owns_pool is True
        assert store._read_only is True
    asyncio.run(stores.close())

    with diagnostic_store_inspection():
        stores = open_application_stores(
            "postgresql://app@127.0.0.1:1/unreachable",
            sqlite_path=tmp_path / "cayu.db",
            product_operations=True,
            agent_snapshots=True,
            tool_authorization_grants=True,
        )
    for store in (
        stores.product_store,
        stores.agent_snapshot_store,
        stores.tool_authorization_grant_store,
    ):
        assert store is not None
        assert store._owns_pool is True  # ty: ignore[unresolved-attribute]
        assert store._read_only is True  # ty: ignore[unresolved-attribute]
    asyncio.run(stores.close())


def _named(url: str, application_name: str) -> str:
    """Tag a connection URL so pg_stat_activity attributes its connections."""

    return f"{url}?application_name={quote(application_name, safe='')}"


async def _connections_by_application(dsn: str, *names: str) -> dict[str, int]:
    import psycopg

    async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as observer:
        cursor = await observer.execute(
            "SELECT application_name, count(*) FROM pg_stat_activity "
            "WHERE application_name = ANY(%s) GROUP BY application_name",
            (list(names),),
        )
        rows = await cursor.fetchall()
    counts = dict.fromkeys(names, 0)
    counts.update({name: count for name, count in rows})
    return counts


async def _assert_disconnected(dsn: str, *names: str, timeout_s: float = 10) -> None:
    """Wait until the server counts no connection under these names.

    The server ends each backend a moment after the client closes its socket, so one
    count right after a close can still include it. A leaked connection never goes away.
    """

    deadline = asyncio.get_running_loop().time() + timeout_s
    while any((counts := await _connections_by_application(dsn, *names)).values()):
        assert asyncio.get_running_loop().time() < deadline, f"still connected: {counts}"
        await asyncio.sleep(0.05)


def test_postgres_application_product_store_uses_the_migrated_database(
    migrated_postgres_url: str,
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        token = uuid4().hex
        async with open_application_stores(
            migrated_postgres_url,
            sqlite_path=tmp_path / "unused.db",
            product_operations=True,
        ) as stores:
            assert stores.product_store is not None
            reservation = await stores.product_store.reserve(
                tenant_id="tenant-a",
                subject_id="alice",
                idempotency_key=f"key-{token}",
                request_fingerprint="fingerprint",
                public_id=f"op_{token}",
                work_id=f"work_{token}",
                session_id=f"session_{token}",
                task_id=f"task_{token}",
                request_text="work",
            )
            assert reservation.created
            assert (
                await stores.product_store.find_by_session_id(session_id=f"session_{token}")
                == reservation.operation
            )
        assert not (tmp_path / "unused.db").exists()

    asyncio.run(scenario())


def test_postgres_application_snapshot_store_captures_and_reads_under_required_postgres(
    migrated_postgres_url: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.core.test_agent_snapshot_merkle import _access, _snapshot
    from tests.core.test_agent_snapshots import _capture_request, _providers
    from tests.core.test_agent_snapshots import _snapshot as _captured_snapshot

    from cayu.snapshots import (
        AgentSnapshotCoordinator,
        AgentSnapshotPinRequest,
        AgentSnapshotRetentionClass,
    )

    monkeypatch.setenv("CAYU_REQUIRE_POSTGRES", "1")
    monkeypatch.setenv("CAYU_DATABASE_URL", migrated_postgres_url)
    snapshot = _snapshot(agent_id=f"agent-{uuid4().hex}")
    seed = _captured_snapshot(capture_request_id=f"capture-{uuid4().hex}")

    async def scenario() -> None:
        async with open_application_stores(
            configured_database_url(),
            sqlite_path=tmp_path / "unused.db",
            agent_snapshots=True,
        ) as stores:
            store = stores.agent_snapshot_store
            assert store is not None
            await store.put_snapshot(snapshot, snapshot.identity_binding)
            pin = await store.pin_snapshot(
                AgentSnapshotPinRequest(
                    operation_id=f"pin-{uuid4().hex}",
                    access=_access(snapshot),
                    owner="operator",
                    reason="seed",
                    retention_class=AgentSnapshotRetentionClass.CHAMPION,
                )
            )
            assert pin.snapshot == snapshot.ref
            captured = await AgentSnapshotCoordinator(_providers(seed), store=store).capture(
                _capture_request(seed)
            )
        reopened = open_agent_snapshot_store(
            configured_database_url(), sqlite_path=tmp_path / "unused.db"
        )
        try:
            assert await reopened.get_snapshot(_access(snapshot)) == snapshot
            assert await reopened.load_snapshot(captured.snapshot_root) == captured
            assert snapshot.snapshot_root in await reopened.retention_held_identifiers()
        finally:
            await reopened.close()
        assert not (tmp_path / "unused.db").exists()

    asyncio.run(scenario())


def test_shared_pool_task_admission_wakeups_arrive_through_listen(
    migrated_postgres_url: str,
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        consumer = open_application_stores(
            _named(migrated_postgres_url, "cayu-consumer"),
            sqlite_path=tmp_path / "unused.db",
        )
        producer = open_application_stores(
            _named(migrated_postgres_url, "cayu-producer"),
            sqlite_path=tmp_path / "unused.db",
            tasks=True,
        )
        wakeup = None
        try:
            assert consumer.task_store is not None and producer.task_store is not None
            wakeup = await consumer.task_store._task_admission_wakeup((TaskQuery(type="job"),))
            assert wakeup is not None
            first_attempt = consumer.task_store._task_admission_listener_first_attempt
            assert first_attempt is not None
            await asyncio.wait_for(first_attempt.wait(), timeout=10)
            listener = consumer.task_store._task_admission_listener_connection
            assert listener is not None
            listener_pid = listener.info.backend_pid
            assert listener_pid not in {
                connection.info.backend_pid for connection in consumer.task_store._pool._pool
            }

            hinted = asyncio.create_task(wakeup.wait(30.0, None))
            await asyncio.sleep(0)
            # Another process's store publishes; only LISTEN can deliver the hint.
            await producer.task_store.create_task(
                TaskCreate(task_id=f"remote-{uuid4().hex}", type="job")
            )
            assert await asyncio.wait_for(hinted, timeout=10) is False
            claimed = await consumer.task_store.claim_task("worker", TaskQuery(type="job"))
            assert claimed is not None
        finally:
            if wakeup is not None:
                wakeup.close()
            await consumer.close()
            await producer.close()

    asyncio.run(scenario())


def test_direct_database_url_carries_only_the_listen_connection(
    migrated_postgres_url: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pooled_name = f"cayu-pooled-{uuid4().hex[:8]}"
    direct_name = f"cayu-direct-{uuid4().hex[:8]}"
    monkeypatch.setenv(
        "CAYU_DATABASE_URL",
        _named(migrated_postgres_url, pooled_name),
    )
    monkeypatch.setenv(
        "CAYU_DATABASE_DIRECT_URL",
        _named(migrated_postgres_url, direct_name),
    )

    async def scenario() -> None:
        stores = open_application_stores(
            configured_database_url(),
            sqlite_path=tmp_path / "unused.db",
        )
        wakeup = None
        try:
            assert stores.task_store is not None
            await stores.session_store.list_sessions(SessionQuery())
            wakeup = await stores.task_store._task_admission_wakeup((TaskQuery(type="job"),))
            first_attempt = stores.task_store._task_admission_listener_first_attempt
            assert first_attempt is not None
            await asyncio.wait_for(first_attempt.wait(), timeout=10)
            assert stores.task_store._task_admission_listener_connection is not None

            counts = await _connections_by_application(
                migrated_postgres_url, pooled_name, direct_name
            )
            assert counts[direct_name] == 1
            assert 1 <= counts[pooled_name] <= 5
        finally:
            if wakeup is not None:
                wakeup.close()
            await stores.close()
        await _assert_disconnected(migrated_postgres_url, pooled_name, direct_name)

    asyncio.run(scenario())


def test_one_process_stays_within_the_pool_and_listener_budget(
    migrated_postgres_url: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    application_name = f"cayu-budget-{uuid4().hex[:8]}"
    monkeypatch.setenv("CAYU_DATABASE_POOL_MAX", "2")
    monkeypatch.setenv(
        "CAYU_DATABASE_URL",
        _named(migrated_postgres_url, application_name),
    )

    async def scenario() -> None:
        stores = open_application_stores(
            configured_database_url(),
            sqlite_path=tmp_path / "unused.db",
            knowledge_scope=_SCOPE,
        )
        assert stores.connection_budget == 3
        observed: list[int] = []
        stop = asyncio.Event()

        async def sample() -> None:
            while not stop.is_set():
                counts = await _connections_by_application(migrated_postgres_url, application_name)
                observed.append(counts[application_name])
                await asyncio.sleep(0.01)

        wakeup = None
        sampler = asyncio.create_task(sample())
        try:
            assert stores.task_store is not None and stores.knowledge_store is not None
            wakeup = await stores.task_store._task_admission_wakeup((TaskQuery(type="job"),))
            first_attempt = stores.task_store._task_admission_listener_first_attempt
            assert first_attempt is not None
            await asyncio.wait_for(first_attempt.wait(), timeout=10)
            prefix = uuid4().hex
            await asyncio.gather(
                *(
                    stores.task_store.create_task(TaskCreate(task_id=f"{prefix}-{index}", type="x"))
                    for index in range(24)
                ),
                *(stores.session_store.list_sessions(SessionQuery()) for _ in range(12)),
                *(stores.knowledge_store.search(KnowledgeQuery(text="budget")) for _ in range(12)),
                *(stores.task_store.list_tasks(TaskQuery(type="x")) for _ in range(12)),
            )
        finally:
            stop.set()
            await sampler
            if wakeup is not None:
                wakeup.close()
            await stores.close()
        assert observed
        assert max(observed) <= stores.connection_budget
        assert max(observed) >= 2

    asyncio.run(scenario())


_SCOPE_A = KnowledgeAccessScope.for_namespace("project:a")
_SCOPE_B = KnowledgeAccessScope.for_namespace("project:b")


async def _assert_scoped_knowledge_stores_keep_apart(stores: ApplicationStores):
    from cayu.storage import KnowledgeAccessDenied, KnowledgeEntry

    first = stores.knowledge_store_for(_SCOPE_A)
    second = stores.knowledge_store_for(_SCOPE_B)
    assert stores.knowledge_store is not None
    assert type(first) is type(second) is type(stores.knowledge_store)
    assert first.bound_access_scope() == _SCOPE_A
    assert second.bound_access_scope() == _SCOPE_B
    prefix = uuid4().hex
    await first.create_entry(KnowledgeEntry(id=f"{prefix}-a", namespace="project:a", text="alpha"))
    await second.create_entry(KnowledgeEntry(id=f"{prefix}-b", namespace="project:b", text="beta"))
    for store, own, foreign, foreign_scope in (
        (first, "a", "b", _SCOPE_B),
        (second, "b", "a", _SCOPE_A),
    ):
        with pytest.raises(KnowledgeAccessDenied, match="access_scope_override"):
            await store.search(KnowledgeQuery(text="alpha beta"), access_scope=foreign_scope)
        with pytest.raises(KnowledgeAccessDenied):
            await store.create_entry(
                KnowledgeEntry(id=f"{prefix}-x{own}", namespace=f"project:{foreign}", text="no")
            )
        assert await store.get_entry(f"{prefix}-{own}") is not None
        assert await store.get_entry(f"{prefix}-{foreign}") is None
    # The application's own store keeps its scope and sees neither namespace.
    assert stores.knowledge_store.bound_access_scope() == _SCOPE
    with pytest.raises(KnowledgeAccessDenied, match="access_scope_override"):
        await stores.knowledge_store.search(KnowledgeQuery(text="alpha"), access_scope=_SCOPE_A)
    for suffix in ("a", "b"):
        assert await stores.knowledge_store.get_entry(f"{prefix}-{suffix}") is None
    return first, second


def test_sqlite_scoped_knowledge_stores_enforce_their_own_scopes(tmp_path: Path) -> None:
    import sqlite3

    database = tmp_path / "cayu.db"

    async def scenario() -> None:
        stores = open_application_stores(None, sqlite_path=database, knowledge_scope=_SCOPE)
        with pytest.raises(TypeError, match="KnowledgeAccessScope"):
            stores.knowledge_store_for(None)  # ty: ignore[invalid-argument-type]
        first, second = await _assert_scoped_knowledge_stores_keep_apart(stores)
        assert first.path == second.path == database  # ty: ignore[unresolved-attribute]
        assert stores.connection_budget == 0
        await stores.close()
        for store in (first, second):
            with pytest.raises(sqlite3.ProgrammingError):
                await store.get_entry("any")
        with pytest.raises(RuntimeError, match="closed"):
            stores.knowledge_store_for(_SCOPE_A)

    asyncio.run(scenario())


def test_postgres_scoped_knowledge_stores_borrow_the_shared_pool(tmp_path: Path) -> None:
    from cayu.storage import PostgresKnowledgeStore
    from cayu.storage.migrations import SchemaMode

    stores = open_application_stores(
        "postgresql://app@127.0.0.1:1/unreachable",
        sqlite_path=tmp_path / "cayu.db",
        pool_max_size=3,
    )
    assert stores.knowledge_store is None
    scoped = [stores.knowledge_store_for(scope) for scope in (_SCOPE_A, _SCOPE_B)]
    for store in scoped:
        assert isinstance(store, PostgresKnowledgeStore)
        assert store._pool is stores.session_store._pool
        assert store._owns_pool is False
        assert store._schema_mode is SchemaMode.VALIDATE
    assert stores.connection_budget == 4
    assert not (tmp_path / "cayu.db").exists()
    asyncio.run(stores.close())


def test_diagnostic_inspection_builds_read_only_scoped_knowledge_stores(tmp_path: Path) -> None:
    from cayu.storage._diagnostic_inspection import diagnostic_store_inspection

    with diagnostic_store_inspection():
        stores = open_application_stores(
            "postgresql://app@127.0.0.1:1/unreachable",
            sqlite_path=tmp_path / "cayu.db",
        )
    store = stores.knowledge_store_for(_SCOPE_A)
    assert store._read_only is True  # ty: ignore[unresolved-attribute]
    assert store.bound_access_scope() == _SCOPE_A
    asyncio.run(stores.close())


def test_postgres_scoped_knowledge_stores_stay_within_the_connection_budget(
    migrated_postgres_url: str,
    tmp_path: Path,
) -> None:
    application_name = f"cayu-scoped-{uuid4().hex[:8]}"
    url = _named(migrated_postgres_url, application_name)

    async def scenario() -> None:
        stores = open_application_stores(
            url,
            sqlite_path=tmp_path / "unused.db",
            tasks=False,
            knowledge_scope=_SCOPE,
            pool_max_size=2,
        )
        assert stores.connection_budget == 2
        try:
            first, second = await _assert_scoped_knowledge_stores_keep_apart(stores)
            observed: list[int] = []
            stop = asyncio.Event()

            async def sample() -> None:
                while not stop.is_set():
                    counts = await _connections_by_application(
                        migrated_postgres_url, application_name
                    )
                    observed.append(counts[application_name])
                    await asyncio.sleep(0.01)

            sampler = asyncio.create_task(sample())
            try:
                await asyncio.gather(
                    *(
                        store.search(KnowledgeQuery(text="alpha"))
                        for store in (first, second, stores.knowledge_store)
                        if store is not None
                        for _ in range(12)
                    )
                )
            finally:
                stop.set()
                await sampler
            assert observed
            assert max(observed) <= stores.connection_budget
        finally:
            await stores.close()
        await _assert_disconnected(migrated_postgres_url, application_name)
        with pytest.raises(RuntimeError, match="closed"):
            stores.knowledge_store_for(_SCOPE_A)

    asyncio.run(scenario())


def test_a_failed_close_is_retried_for_only_the_parts_that_did_not_close() -> None:
    closes: list[str] = []

    class Part:
        def __init__(self, name: str, failures: int = 0) -> None:
            self.name = name
            self.failures = failures

        async def close(self) -> None:
            closes.append(self.name)
            if self.failures:
                self.failures -= 1
                raise RuntimeError(f"{self.name} did not close")

    stores = ApplicationStores(
        backend=SessionStoreBackend.SQLITE,
        session_store=Part("sessions", failures=1),  # ty: ignore[invalid-argument-type]
        task_store=Part("tasks"),  # ty: ignore[invalid-argument-type]
        knowledge_store=None,
    )

    async def scenario() -> None:
        with pytest.raises(RuntimeError, match="sessions did not close"):
            await stores.close()
        await stores.close()
        await stores.close()

    asyncio.run(scenario())
    assert closes == ["tasks", "sessions", "sessions"]


def test_a_concurrent_close_waits_for_and_reports_the_close_in_progress() -> None:
    release = asyncio.Event()

    class SlowFailingPart:
        async def close(self) -> None:
            await release.wait()
            raise RuntimeError("sessions did not close")

    stores = ApplicationStores(
        backend=SessionStoreBackend.SQLITE,
        session_store=SlowFailingPart(),  # ty: ignore[invalid-argument-type]
        task_store=None,
        knowledge_store=None,
    )

    async def scenario() -> None:
        first = asyncio.create_task(stores.close())
        second = asyncio.create_task(stores.close())
        await asyncio.sleep(0)
        assert not second.done()
        release.set()
        results = await asyncio.gather(first, second, return_exceptions=True)
        assert all(isinstance(result, RuntimeError) for result in results)

    asyncio.run(scenario())


def test_app_built_on_handed_over_stores_exposes_them_to_its_parts(tmp_path: Path) -> None:
    from cayu import CayuApp

    async def scenario() -> None:
        stores = open_application_stores(
            None, sqlite_path=tmp_path / "cayu.db", knowledge_scope=_SCOPE
        )
        app = CayuApp(
            session_store=stores.session_store,
            knowledge_store=stores.knowledge_store,
            enable_logging=False,
            owned_resources=iter((stores,)),
        )
        assert app.application_stores is stores
        scoped = app.application_stores.knowledge_store_for(_SCOPE_A)
        assert scoped.bound_access_scope() == _SCOPE_A
        assert stores.scoped_knowledge_stores == (scoped,)
        await app.aclose()
        with pytest.raises(RuntimeError, match="closed"):
            stores.knowledge_store_for(_SCOPE_B)

    asyncio.run(scenario())


def test_app_without_its_stores_handed_over_exposes_none(tmp_path: Path) -> None:
    from cayu import CayuApp

    async def scenario() -> None:
        stores = open_application_stores(None, sqlite_path=tmp_path / "cayu.db")
        other = open_application_stores(None, sqlite_path=tmp_path / "other.db")
        try:
            assert CayuApp(enable_logging=False).application_stores is None
            injected = CayuApp(session_store=stores.session_store, enable_logging=False)
            assert injected.application_stores is None
            # Owned stores the app does not run on are not the app's stores.
            foreign = CayuApp(
                session_store=stores.session_store,
                enable_logging=False,
                owned_resources=(other,),
            )
            assert foreign.application_stores is None
            await foreign.aclose()
        finally:
            await other.close()
            await stores.close()

    asyncio.run(scenario())
