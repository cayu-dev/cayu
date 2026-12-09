"""The storage revision that records who confirmed knowledge keeps earlier confirmations."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any, LiteralString, cast

import pytest

from cayu.knowledge.records import (
    KnowledgeActorType,
    KnowledgeChunk,
    KnowledgeConfirmer,
    KnowledgeEntry,
)
from cayu.storage import KnowledgeAccessScope, PostgresKnowledgeStore, SQLiteKnowledgeStore
from cayu.storage._knowledge_validity_schema import KNOWLEDGE_CONFIRMER_REVISION
from cayu.storage.migrations import SchemaMode, SchemaTooOld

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

    async def execute(self, sql: str, params: tuple = ()) -> None:
        if self.name == "sqlite":
            connection = sqlite3.connect(self.path)
            try:
                connection.execute(sql, params)
                connection.commit()
            finally:
                connection.close()
            return
        import psycopg

        async with await psycopg.AsyncConnection.connect(self.dsn, autocommit=True) as conn:
            await conn.execute(cast("LiteralString", sql.replace("?", "%s")), params)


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


def test_confirmations_recorded_before_the_revision_name_no_one(backend) -> None:
    async def scenario():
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
        # Back to the revision before: no column for who confirmed, and the confirmation
        # recorded then.
        await backend.execute(
            "ALTER TABLE cayu_knowledge_confirmations DROP COLUMN confirmed_by_json"
        )
        await backend.execute(
            f"DELETE FROM cayu_schema_migrations WHERE revision >= {KNOWLEDGE_CONFIRMER_REVISION}"
        )
        with pytest.raises(SchemaTooOld, match="requires >= "):
            await (await backend.open()).close()
        store = await backend.open(SchemaMode.MIGRATE)
        try:
            kept = await store.read_confirmation("returns-window")
            person = KnowledgeConfirmer(type=KnowledgeActorType.USER, identity="local:reviewer")
            confirmed = await store.confirm_entry(
                "returns-window", expected_revision=1, confirmed_by=person
            )
            read = await store.read_confirmation("returns-window")
        finally:
            await store.close()
        return kept, confirmed, read, person

    kept, confirmed, read, person = asyncio.run(scenario())
    assert kept is not None and kept.confirmed_at == _CONFIRMED
    assert kept.confirmed_by is None
    assert confirmed.confirmed_by == person and read == confirmed
