"""The storage revision that keeps each check's own renewals apart from confirmations."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any, LiteralString, cast

import pytest

from cayu.knowledge.records import KnowledgeChunk, KnowledgeEntry
from cayu.storage import KnowledgeAccessScope, PostgresKnowledgeStore, SQLiteKnowledgeStore
from cayu.storage._knowledge_validity_schema import (
    KNOWLEDGE_CHECK_RENEWALS_REVISION,
    KNOWLEDGE_CONFIRMER_REVISION,
    POSTGRES_KNOWLEDGE_CHECK_RENEWALS_DDL,
    SQLITE_KNOWLEDGE_CHECK_RENEWALS_DDL,
)
from cayu.storage.migrations import LATEST_REVISION, SchemaMode, SchemaTooOld, revision

_SCOPE = KnowledgeAccessScope.privileged()
_CONFIRMED = datetime.now(UTC) - timedelta(days=1)


class _Backend:
    def __init__(self, name: str, tmp_path, request) -> None:
        self.name = name
        if name == "sqlite":
            self.path = tmp_path / "knowledge.sqlite"
        else:
            self.dsn = request.getfixturevalue("postgres_test_dsn")

    async def open(self, schema_mode: SchemaMode = SchemaMode.CREATE) -> Any:
        if self.name == "sqlite":
            return SQLiteKnowledgeStore(self.path, schema_mode=schema_mode, access_scope=_SCOPE)
        store = PostgresKnowledgeStore(
            self.dsn, min_size=1, max_size=2, schema_mode=schema_mode, access_scope=_SCOPE
        )
        try:
            await store.get_entry("warm-up")
        except BaseException:
            await store.close()
            raise
        return store

    async def execute(self, sql: str) -> None:
        if self.name == "sqlite":
            connection = sqlite3.connect(self.path)
            try:
                connection.executescript(sql)
                connection.commit()
            finally:
                connection.close()
            return
        import psycopg

        async with await psycopg.AsyncConnection.connect(self.dsn, autocommit=True) as conn:
            await conn.execute(cast("LiteralString", sql))

    async def fetch(self, sql: str) -> list[tuple]:
        if self.name == "sqlite":
            connection = sqlite3.connect(self.path)
            try:
                return connection.execute(sql).fetchall()
            finally:
                connection.close()
        import psycopg

        async with await psycopg.AsyncConnection.connect(self.dsn, autocommit=True) as conn:
            cur = await conn.execute(cast("LiteralString", sql))
            return await cur.fetchall()

    async def has_renewals_table(self) -> bool:
        if self.name == "sqlite":
            sql = (
                "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                "AND name = 'cayu_knowledge_check_renewals'"
            )
        else:
            sql = (
                "SELECT 1 FROM information_schema.tables WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_knowledge_check_renewals'"
            )
        return bool(await self.fetch(sql))

    async def renewals_ddl(self) -> None:
        if self.name == "sqlite":
            await self.execute(SQLITE_KNOWLEDGE_CHECK_RENEWALS_DDL)
        else:
            for statement in POSTGRES_KNOWLEDGE_CHECK_RENEWALS_DDL:
                await self.execute(statement)


@pytest.fixture(params=["sqlite", "postgres"])
def backend(request, tmp_path) -> _Backend:
    return _Backend(request.param, tmp_path, request)


def _entry() -> KnowledgeEntry:
    now = datetime.now(UTC) - timedelta(days=2)
    return KnowledgeEntry(
        id="returns-window",
        text="Returns are accepted within 30 days.",
        created_at=now,
        updated_at=now,
    )


async def _create_confirmed(backend: _Backend) -> None:
    store = await backend.open()
    try:
        entry = _entry()
        await store.create_entry(
            entry,
            [
                KnowledgeChunk(
                    id=f"{entry.id}:r1:0",
                    entry_id=entry.id,
                    entry_revision=1,
                    chunk_index=0,
                    text=entry.text,
                )
            ],
        )
        await store.confirm_entry(entry.id, expected_revision=1, confirmed_at=_CONFIRMED)
    finally:
        await store.close()


def test_the_revision_is_additive_after_the_confirmer_and_keeps_the_floor() -> None:
    assert KNOWLEDGE_CHECK_RENEWALS_REVISION == KNOWLEDGE_CONFIRMER_REVISION + 1
    assert LATEST_REVISION >= KNOWLEDGE_CHECK_RENEWALS_REVISION
    added = revision(KNOWLEDGE_CHECK_RENEWALS_REVISION)
    assert added.kind == "additive"
    assert added.compatible_from == revision(KNOWLEDGE_CONFIRMER_REVISION).compatible_from


def test_a_new_database_lands_at_the_revision_with_the_table(backend) -> None:
    async def scenario():
        await _create_confirmed(backend)
        rows = await backend.fetch("SELECT max(revision) FROM cayu_schema_migrations")
        return rows[0][0], await backend.has_renewals_table()

    latest, has_table = asyncio.run(scenario())
    assert latest == LATEST_REVISION
    assert has_table


def test_a_database_at_the_confirmer_revision_migrates_and_keeps_its_confirmation(
    backend,
) -> None:
    async def scenario():
        await _create_confirmed(backend)
        # Back to the revision before, as a release that shipped it left the database.
        await backend.execute("DROP TABLE cayu_knowledge_check_renewals")
        await backend.execute(
            "DELETE FROM cayu_schema_migrations "
            f"WHERE revision >= {KNOWLEDGE_CHECK_RENEWALS_REVISION}"
        )
        with pytest.raises(SchemaTooOld, match="requires >= "):
            await (await backend.open(SchemaMode.VALIDATE)).close()
        store = await backend.open(SchemaMode.MIGRATE)
        try:
            kept = await store.read_confirmation("returns-window")
            renewed = await store.record_check_renewals(
                "returns-window",
                expected_revision=1,
                renewed={"catalog-rows": datetime.now(UTC) - timedelta(seconds=1)},
            )
            renewals = await store.read_check_renewals("returns-window")
            after = await store.read_confirmation("returns-window")
        finally:
            await store.close()
        rows = await backend.fetch("SELECT max(revision) FROM cayu_schema_migrations")
        return kept, renewed, renewals, after, rows[0][0]

    kept, renewed, renewals, after, latest = asyncio.run(scenario())
    assert kept is not None and kept.confirmed_at == _CONFIRMED
    assert set(renewed) == {"catalog-rows"} and renewals == renewed
    # A renewal never touches the confirmation.
    assert after == kept
    assert latest == LATEST_REVISION


def test_a_database_at_the_revision_without_the_table_fails_clearly(backend) -> None:
    async def scenario():
        await _create_confirmed(backend)
        # As a development build left it: at the revision, but without the table.
        await backend.execute("DROP TABLE cayu_knowledge_check_renewals")
        for mode in (SchemaMode.CREATE, SchemaMode.VALIDATE, SchemaMode.MIGRATE):
            with pytest.raises(RuntimeError, match="cayu_knowledge_check_renewals"):
                await (await backend.open(mode)).close()
        # The fix the error names lets it open, with the confirmation kept.
        await backend.renewals_ddl()
        store = await backend.open()
        try:
            return await store.read_confirmation("returns-window")
        finally:
            await store.close()

    kept = asyncio.run(scenario())
    assert kept is not None and kept.confirmed_at == _CONFIRMED
