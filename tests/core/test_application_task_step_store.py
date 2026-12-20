"""The task step store ``open_application_stores`` builds beside its task store."""

from __future__ import annotations

import asyncio
import gc
from pathlib import Path

import pytest

from cayu import CayuApp
from cayu.sessions import InMemorySessionStore
from cayu.storage.application import ApplicationStores, open_application_stores
from cayu.tasks import InMemoryTaskStepStore, InMemoryTaskStore, task_steps

_UNREACHABLE = "postgresql://app@127.0.0.1:1/unreachable"


@pytest.fixture(autouse=True)
def _clear_database_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "CAYU_DATABASE_URL",
        "CAYU_DATABASE_DIRECT_URL",
        "CAYU_DATABASE_POOL_MAX",
        "CAYU_REQUIRE_POSTGRES",
    ):
        monkeypatch.delenv(name, raising=False)


def _app(stores: ApplicationStores, **kwargs) -> CayuApp:
    return CayuApp(
        session_store=stores.session_store,
        task_store=stores.task_store,
        enable_logging=False,
        **kwargs,
    )


def _run_a_step_across_a_restart(open_stores) -> tuple[str, int]:
    """Save a step through one app, then run it again through a new one on the same database."""

    calls: list[str] = []

    def checkout() -> str:
        calls.append("checkout")
        return f"commit-{len(calls)}"

    async def one_process() -> str:
        async with open_stores() as stores:
            app = _app(stores)
            assert app.task_step_store is stores.task_step_store
            assert app.task_step_store is not None
            return await task_steps(app.task_step_store, "task-1").run("checkout", checkout)

    first = asyncio.run(one_process())
    assert asyncio.run(one_process()) == first
    return first, len(calls)


def test_sqlite_steps_are_kept_in_the_application_database(tmp_path: Path) -> None:
    from cayu.storage import SQLiteTaskStepStore

    database = tmp_path / "data" / "cayu.db"

    def open_stores() -> ApplicationStores:
        stores = open_application_stores(None, sqlite_path=database)
        assert isinstance(stores.task_step_store, SQLiteTaskStepStore)
        assert stores.task_step_store.path == database
        assert "task_steps=True" in repr(stores)
        return stores

    assert _run_a_step_across_a_restart(open_stores) == ("commit-1", 1)


def test_an_app_supplied_step_store_wins_and_other_task_stores_have_none(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with open_application_stores(None, sqlite_path=tmp_path / "cayu.db") as stores:
            own = InMemoryTaskStepStore()
            assert _app(stores, task_step_store=own).task_step_store is own
            # Task ids are unique within one task store, so an app on another
            # task store doesn't share these steps.
            other = CayuApp(
                session_store=stores.session_store,
                task_store=InMemoryTaskStore(),
                enable_logging=False,
            )
            assert other.task_step_store is None
        assert CayuApp(enable_logging=False).task_step_store is None
        with pytest.raises(TypeError, match="task_step_store must be a TaskStepStore"):
            CayuApp(
                enable_logging=False,
                task_step_store=object(),  # ty: ignore[invalid-argument-type]
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("options", [{"task_steps": False}, {"tasks": False}])
def test_the_step_store_can_be_left_out(tmp_path: Path, options: dict[str, bool]) -> None:
    async def scenario() -> None:
        async with open_application_stores(
            None, sqlite_path=tmp_path / "cayu.db", **options
        ) as stores:
            assert stores.task_step_store is None
            assert "task_steps=False" in repr(stores)
            assert _app(stores).task_step_store is None
        postgres = open_application_stores(
            _UNREACHABLE, sqlite_path=tmp_path / "cayu.db", **options
        )
        assert postgres.task_step_store is None
        await postgres.close()

    asyncio.run(scenario())


def test_task_steps_must_be_a_bool(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="task_steps must be a bool"):
        open_application_stores(
            None,
            sqlite_path=tmp_path / "cayu.db",
            task_steps="yes",  # ty: ignore[invalid-argument-type]
        )


def test_closing_the_stores_closes_the_step_store(tmp_path: Path) -> None:
    stores = open_application_stores(None, sqlite_path=tmp_path / "cayu.db")
    step_store = stores.task_step_store
    assert step_store is not None
    asyncio.run(stores.close())
    with pytest.raises(RuntimeError, match="closed"):
        asyncio.run(step_store.load_step("task-1", "checkout"))


def test_a_recorded_step_store_is_dropped_with_its_task_store() -> None:
    from cayu import _store_task_steps

    store = InMemoryTaskStore()
    key = id(store)
    step_store = InMemoryTaskStepStore()
    _store_task_steps.attach_task_store_step_store(store, step_store)
    assert _store_task_steps.resolve_task_step_store(None, store) is step_store
    assert key in _store_task_steps._TASK_STEP_STORES._records

    del store
    gc.collect()

    assert key not in _store_task_steps._TASK_STEP_STORES._records
    with pytest.raises(TypeError, match="must be a TaskStepStore"):
        _store_task_steps.attach_task_store_step_store(
            InMemorySessionStore(),
            object(),  # ty: ignore[invalid-argument-type]
        )


def test_diagnostic_inspection_builds_no_step_store(tmp_path: Path) -> None:
    from cayu.storage._diagnostic_inspection import diagnostic_store_inspection

    missing = tmp_path / "missing" / "cayu.db"
    with diagnostic_store_inspection() as inspection:
        stores = open_application_stores(None, sqlite_path=missing)
        assert stores.task_step_store is None
        asyncio.run(stores.close())
        postgres = open_application_stores(_UNREACHABLE, sqlite_path=missing)
        assert postgres.task_step_store is None
        asyncio.run(postgres.close())
    inspection.verify()
    assert not missing.exists()


def test_postgres_step_store_shares_the_pool_without_connecting(tmp_path: Path) -> None:
    from cayu.storage import PostgresTaskStepStore, PostgresTaskStore
    from cayu.storage.migrations import SchemaMode

    stores = open_application_stores(_UNREACHABLE, sqlite_path=tmp_path / "cayu.db")
    step_store, task_store = stores.task_step_store, stores.task_store
    assert isinstance(step_store, PostgresTaskStepStore)
    assert isinstance(task_store, PostgresTaskStore)
    assert step_store._pool is task_store._pool
    assert step_store._owns_pool is False
    assert step_store._schema_mode is SchemaMode.VALIDATE
    # The step store adds no connections: the pool plus the task listener.
    assert stores.connection_budget == (stores.pool_max_size or 0) + 1
    assert _app(stores).task_step_store is step_store
    assert not (tmp_path / "cayu.db").exists()
    asyncio.run(stores.close())


def test_postgres_steps_are_kept_in_the_application_database(
    migrated_postgres_url: str, tmp_path: Path
) -> None:
    def open_stores() -> ApplicationStores:
        return open_application_stores(migrated_postgres_url, sqlite_path=tmp_path / "cayu.db")

    assert _run_a_step_across_a_restart(open_stores) == ("commit-1", 1)
