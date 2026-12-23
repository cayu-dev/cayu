"""The task progress store ``open_application_stores`` builds beside its task store."""

from __future__ import annotations

import asyncio
import gc
from pathlib import Path
from typing import Any

import pytest

from cayu import CayuApp
from cayu.sessions import InMemorySessionStore
from cayu.storage.application import ApplicationStores, open_application_stores
from cayu.tasks import InMemoryTaskStore, TaskCreate, complete_managed_task, run_task_worker
from cayu.tasks.progress import InMemoryTaskProgressStore, TaskProgress, report_task_progress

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


def _report_across_a_restart(open_stores) -> None:
    """Report from a task handler, then read it through a new app on the same database."""

    async def report() -> None:
        async with open_stores() as stores:
            app = _app(stores)
            assert app.task_progress_store is stores.task_progress_store
            await app.create_task(TaskCreate(task_id="task-1", type="review"))

            async def handler(app, task, worker_id):
                await report_task_progress(app, total=3, done=1, counts={"approved": 1})
                await complete_managed_task(app.task_store, task, worker_id, {})

            await run_task_worker(app, stores.task_store, handler, worker_id="worker", max_tasks=1)

    async def read() -> TaskProgress | None:
        async with open_stores() as stores:
            store = _app(stores).task_progress_store
            assert store is not None
            return await store.load_progress("task-1")

    asyncio.run(report())
    progress = asyncio.run(read())
    assert progress is not None
    assert (progress.done, progress.total, progress.counts) == (1, 3, {"approved": 1})


def test_sqlite_progress_is_kept_in_the_application_database(tmp_path: Path) -> None:
    from cayu.storage.task_progress_sqlite import SQLiteTaskProgressStore

    database = tmp_path / "data" / "cayu.db"

    def open_stores() -> ApplicationStores:
        stores = open_application_stores(None, sqlite_path=database, task_progress=True)
        assert isinstance(stores.task_progress_store, SQLiteTaskProgressStore)
        assert stores.task_progress_store.path == database
        assert "task_progress=True" in repr(stores)
        return stores

    _report_across_a_restart(open_stores)


def test_an_app_supplied_progress_store_wins_and_other_task_stores_have_none(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        async with open_application_stores(
            None, sqlite_path=tmp_path / "cayu.db", task_progress=True
        ) as stores:
            own = InMemoryTaskProgressStore()
            assert _app(stores, task_progress_store=own).task_progress_store is own
            # Task ids are unique within one task store, so an app on another
            # task store doesn't share this progress.
            other = CayuApp(
                session_store=stores.session_store,
                task_store=InMemoryTaskStore(),
                enable_logging=False,
            )
            assert other.task_progress_store is None
        assert CayuApp(enable_logging=False).task_progress_store is None
        with pytest.raises(TypeError, match="task_progress_store must be a TaskProgressStore"):
            CayuApp(
                enable_logging=False,
                task_progress_store=object(),  # ty: ignore[invalid-argument-type]
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("options", [{}, {"task_progress": True, "tasks": False}])
def test_the_progress_store_can_be_left_out(tmp_path: Path, options: dict[str, Any]) -> None:
    async def scenario() -> None:
        async with open_application_stores(
            None, sqlite_path=tmp_path / "cayu.db", **options
        ) as stores:
            assert stores.task_progress_store is None
            assert "task_progress=False" in repr(stores)
            assert _app(stores).task_progress_store is None
        postgres = open_application_stores(
            _UNREACHABLE, sqlite_path=tmp_path / "cayu.db", **options
        )
        assert postgres.task_progress_store is None
        await postgres.close()

    asyncio.run(scenario())


def test_task_progress_must_be_a_bool(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="task_progress must be a bool"):
        open_application_stores(
            None,
            sqlite_path=tmp_path / "cayu.db",
            task_progress="yes",  # ty: ignore[invalid-argument-type]
        )


def test_closing_the_stores_closes_the_progress_store(tmp_path: Path) -> None:
    stores = open_application_stores(None, sqlite_path=tmp_path / "cayu.db", task_progress=True)
    progress_store = stores.task_progress_store
    assert progress_store is not None
    asyncio.run(stores.close())
    with pytest.raises(RuntimeError, match="closed"):
        asyncio.run(progress_store.load_progress("task-1"))


def test_a_recorded_progress_store_is_dropped_with_its_task_store() -> None:
    from cayu import _store_task_progress

    store = InMemoryTaskStore()
    key = id(store)
    progress_store = InMemoryTaskProgressStore()
    _store_task_progress.attach_task_store_progress_store(store, progress_store)
    assert _store_task_progress.resolve_task_progress_store(None, store) is progress_store
    assert key in _store_task_progress._TASK_PROGRESS_STORES._records

    del store
    gc.collect()

    assert key not in _store_task_progress._TASK_PROGRESS_STORES._records
    with pytest.raises(TypeError, match="must be a TaskProgressStore"):
        _store_task_progress.attach_task_store_progress_store(
            InMemorySessionStore(),
            object(),  # ty: ignore[invalid-argument-type]
        )


def test_diagnostic_inspection_builds_no_progress_store(tmp_path: Path) -> None:
    from cayu.storage._diagnostic_inspection import diagnostic_store_inspection

    missing = tmp_path / "missing" / "cayu.db"
    with diagnostic_store_inspection() as inspection:
        stores = open_application_stores(None, sqlite_path=missing, task_progress=True)
        assert stores.task_progress_store is None
        asyncio.run(stores.close())
        postgres = open_application_stores(_UNREACHABLE, sqlite_path=missing, task_progress=True)
        assert postgres.task_progress_store is None
        asyncio.run(postgres.close())
    inspection.verify()
    assert not missing.exists()


def test_postgres_progress_store_shares_the_pool_without_connecting(tmp_path: Path) -> None:
    from cayu.storage import PostgresTaskStore
    from cayu.storage.migrations import SchemaMode
    from cayu.storage.task_progress_postgres import PostgresTaskProgressStore

    stores = open_application_stores(
        _UNREACHABLE, sqlite_path=tmp_path / "cayu.db", task_progress=True
    )
    progress_store, task_store = stores.task_progress_store, stores.task_store
    assert isinstance(progress_store, PostgresTaskProgressStore)
    assert isinstance(task_store, PostgresTaskStore)
    assert progress_store._pool is task_store._pool
    assert progress_store._owns_pool is False
    assert progress_store._schema_mode is SchemaMode.VALIDATE
    # The progress store adds no connections: the pool plus the task listener.
    assert stores.connection_budget == (stores.pool_max_size or 0) + 1
    assert _app(stores).task_progress_store is progress_store
    assert not (tmp_path / "cayu.db").exists()
    asyncio.run(stores.close())


def test_postgres_progress_is_kept_in_the_application_database(
    migrated_postgres_url: str, tmp_path: Path
) -> None:
    def open_stores() -> ApplicationStores:
        return open_application_stores(
            migrated_postgres_url, sqlite_path=tmp_path / "cayu.db", task_progress=True
        )

    _report_across_a_restart(open_stores)
