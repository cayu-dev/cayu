"""The work-context store ``open_application_stores`` builds beside its session store."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from cayu import CayuApp
from cayu.sessions import InMemorySessionStore
from cayu.storage import SQLiteAgentWorkContextStore
from cayu.storage.application import open_application_stores
from cayu.work_context import InMemoryAgentWorkContextStore


@pytest.fixture(autouse=True)
def _clear_database_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CAYU_DATABASE_URL", "CAYU_DATABASE_DIRECT_URL", "CAYU_REQUIRE_POSTGRES"):
        monkeypatch.delenv(name, raising=False)


def _app(session_store, **more) -> CayuApp:
    return CayuApp(session_store=session_store, enable_logging=False, **more)


def test_an_app_uses_the_store_in_its_database_or_its_own(tmp_path: Path) -> None:
    async def scenario() -> None:
        path = tmp_path / "cayu.db"
        async with open_application_stores(None, sqlite_path=path) as stores:
            built = stores.work_context_store
            assert isinstance(built, SQLiteAgentWorkContextStore) and built.path == path
            assert _app(stores.session_store).work_context_store is built
            own = InMemoryAgentWorkContextStore()
            assert _app(stores.session_store, work_context_store=own).work_context_store is own
        with pytest.raises(Exception, match="closed"):
            await built.read_recall_deliveries_with_entry("note")
        async with open_application_stores(None, sqlite_path=path, work_contexts=False) as stores:
            assert stores.work_context_store is None
            assert _app(stores.session_store).work_context_store is None
        assert _app(InMemorySessionStore()).work_context_store is None

    asyncio.run(scenario())
    with pytest.raises(TypeError, match="work_contexts must be a bool"):
        open_application_stores(
            None,
            sqlite_path=tmp_path / "cayu.db",
            work_contexts="yes",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(TypeError, match="work_context_store must be"):
        _app(InMemorySessionStore(), work_context_store=object())


def test_the_postgres_store_shares_the_applications_pool(migrated_postgres_url, tmp_path) -> None:
    async def scenario() -> None:
        async with open_application_stores(
            migrated_postgres_url, sqlite_path=tmp_path / "unused.db"
        ) as stores:
            store = _app(stores.session_store).work_context_store
            assert store is not None and store is stores.work_context_store
            assert await store.erase_recall_deliveries_with_entry("note") == []

    asyncio.run(scenario())
