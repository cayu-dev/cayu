"""The notice store ``open_application_stores`` builds beside its session store."""

from __future__ import annotations

import asyncio
import gc
from pathlib import Path

import pytest

from cayu import CayuApp
from cayu.notices import InMemoryNoticeStore
from cayu.sessions import InMemorySessionStore
from cayu.storage.application import ApplicationStores, open_application_stores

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
    return CayuApp(session_store=stores.session_store, enable_logging=False, **kwargs)


def _keep_a_notice_across_a_restart(open_stores) -> list[str]:
    """Raise a notice through one app, then read it through a new one on the same database."""

    async def before_restart() -> None:
        async with open_stores() as stores:
            app = _app(stores)
            assert app.notice_store is stores.notice_store
            await app.raise_notice("price-feed", "The price feed is failing")

    async def after_restart() -> list[str]:
        async with open_stores() as stores:
            store = _app(stores).notice_store
            assert store is not None
            return [notice.title for notice in await store.list_notices(limit=10)]

    asyncio.run(before_restart())
    return asyncio.run(after_restart())


def test_sqlite_notices_are_kept_in_the_application_database(tmp_path: Path) -> None:
    from cayu.storage.notices_sqlite import SQLiteNoticeStore

    database = tmp_path / "data" / "cayu.db"

    def open_stores() -> ApplicationStores:
        stores = open_application_stores(None, sqlite_path=database)
        assert isinstance(stores.notice_store, SQLiteNoticeStore)
        assert stores.notice_store.path == database
        assert "notices=True" in repr(stores)
        return stores

    assert _keep_a_notice_across_a_restart(open_stores) == ["The price feed is failing"]


def test_the_stores_raise_no_notice_themselves(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with open_application_stores(None, sqlite_path=tmp_path / "cayu.db") as stores:
            app = _app(stores)
            assert app.notice_store is not None
            assert await app.notice_store.count_notices() == 0

    asyncio.run(scenario())


def test_an_app_supplied_notice_store_wins_and_other_stores_keep_none(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with open_application_stores(None, sqlite_path=tmp_path / "cayu.db") as stores:
            own = InMemoryNoticeStore()
            assert _app(stores, notice_store=own).notice_store is own
        assert CayuApp(enable_logging=False).notice_store is None
        unrelated = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        assert unrelated.notice_store is None

    asyncio.run(scenario())


def test_the_notice_store_can_be_left_out(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with open_application_stores(
            None, sqlite_path=tmp_path / "cayu.db", notices=False
        ) as stores:
            assert stores.notice_store is None
            assert "notices=False" in repr(stores)
            assert _app(stores).notice_store is None

    asyncio.run(scenario())
    with pytest.raises(TypeError, match="notices must be a bool"):
        open_application_stores(
            None,
            sqlite_path=tmp_path / "cayu.db",
            notices="yes",  # ty: ignore[invalid-argument-type]
        )


def test_closing_the_stores_closes_the_notice_store(tmp_path: Path) -> None:
    stores = open_application_stores(None, sqlite_path=tmp_path / "cayu.db")
    notice_store = stores.notice_store
    assert notice_store is not None
    asyncio.run(stores.close())
    with pytest.raises(Exception, match="closed"):
        asyncio.run(notice_store.get_notice("after-close"))


def test_a_recorded_notice_store_is_dropped_with_its_session_store() -> None:
    from cayu import _store_notices

    store = InMemorySessionStore()
    key = id(store)
    notice_store = InMemoryNoticeStore()
    _store_notices.attach_session_store_notice_store(store, notice_store)
    assert _store_notices.resolve_notice_store(None, store) is notice_store
    assert key in _store_notices._NOTICE_STORES._records

    del store
    gc.collect()

    assert key not in _store_notices._NOTICE_STORES._records
    with pytest.raises(TypeError, match="must be a NoticeStore"):
        _store_notices.attach_session_store_notice_store(
            InMemorySessionStore(),
            object(),  # ty: ignore[invalid-argument-type]
        )


def test_diagnostic_inspection_builds_no_notice_store(tmp_path: Path) -> None:
    from cayu.storage._diagnostic_inspection import diagnostic_store_inspection

    missing = tmp_path / "missing" / "cayu.db"
    with diagnostic_store_inspection() as inspection:
        stores = open_application_stores(None, sqlite_path=missing)
        assert stores.notice_store is None
        asyncio.run(stores.close())
        postgres = open_application_stores(_UNREACHABLE, sqlite_path=missing)
        assert postgres.notice_store is None
        asyncio.run(postgres.close())
    inspection.verify()
    assert not missing.exists()


def test_postgres_notice_store_shares_the_pool_without_connecting(tmp_path: Path) -> None:
    from cayu.storage import PostgresSessionStore
    from cayu.storage.migrations import SchemaMode
    from cayu.storage.notices_postgres import PostgresNoticeStore

    stores = open_application_stores(_UNREACHABLE, sqlite_path=tmp_path / "cayu.db")
    notice_store = stores.notice_store
    session_store = stores.session_store
    assert isinstance(notice_store, PostgresNoticeStore)
    assert isinstance(session_store, PostgresSessionStore)
    assert notice_store._pool is session_store._pool
    assert notice_store._owns_pool is False
    assert notice_store._schema_mode is SchemaMode.VALIDATE
    # The notice store adds no connections: the pool plus the task listener.
    assert stores.connection_budget == (stores.pool_max_size or 0) + 1
    assert _app(stores).notice_store is notice_store
    assert not (tmp_path / "cayu.db").exists()
    asyncio.run(stores.close())


def test_postgres_notices_are_kept_in_the_application_database(
    migrated_postgres_url: str, tmp_path: Path
) -> None:
    from cayu.storage.notices_postgres import PostgresNoticeStore

    def open_stores() -> ApplicationStores:
        stores = open_application_stores(migrated_postgres_url, sqlite_path=tmp_path / "cayu.db")
        assert isinstance(stores.notice_store, PostgresNoticeStore)
        return stores

    assert _keep_a_notice_across_a_restart(open_stores) == ["The price feed is failing"]
    assert not (tmp_path / "cayu.db").exists()
