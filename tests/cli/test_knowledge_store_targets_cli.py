"""`cayu knowledge` reads, flags, confirm and edit on a read-only SQLite copy and on Postgres."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import stat
from pathlib import Path

import pytest

from cayu.cli import main
from cayu.knowledge.flags import raise_knowledge_flag
from cayu.knowledge.records import KnowledgeEntry, KnowledgeRevisionRef
from cayu.knowledge.scopes import KnowledgeAccessScope

SCOPE = KnowledgeAccessScope.privileged()
REF = KnowledgeRevisionRef(entry_id="returns", revision=1)


async def _seed(knowledge, notices) -> None:
    try:
        await knowledge.create_entry(
            KnowledgeEntry(id="returns", title="Returns", text="Returns within 30 days.")
        )
        await raise_knowledge_flag(notices, REF, "unused", "Not used lately")
    finally:
        await notices.close()
        await knowledge.close()


def _json(capsys, *args: str) -> tuple[int, dict]:
    code = main(["knowledge", *args, "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_reads_open_a_read_only_sqlite_copy(tmp_path: Path, capsys) -> None:
    from cayu.storage import SQLiteKnowledgeStore
    from cayu.storage.notices_sqlite import SQLiteNoticeStore

    path = tmp_path / "copy.db"
    asyncio.run(_seed(SQLiteKnowledgeStore(path, access_scope=SCOPE), SQLiteNoticeStore(path)))
    # An offline copy: no write-ahead log, and a file nobody may write.
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA journal_mode=DELETE")
    connection.close()
    path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    tmp_path.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        if os.access(path, os.W_OK):
            pytest.skip("This user can write a read-only file, so nothing is checked.")
        target = ("--sqlite", str(path))
        code, listed = _json(capsys, "list", *target)
        assert code == 0, listed
        assert [entry["entry_id"] for entry in listed["entries"]] == ["returns"]
        code, shown = _json(capsys, "show", "returns", *target)
        assert code == 0, shown
        assert [flag["reason"] for flag in shown["open_flags"]] == ["unused"]
        code, flags = _json(capsys, "flags", "list", *target)
        assert code == 0, flags
        assert [flag["reason"] for flag in flags["flags"]] == ["unused"]
    finally:
        tmp_path.chmod(stat.S_IRWXU)
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)


def test_knowledge_commands_work_on_postgres(postgres_dsn: str, capsys) -> None:
    from urllib.parse import urlencode

    from psycopg.conninfo import conninfo_to_dict

    from cayu.storage import PostgresKnowledgeStore
    from cayu.storage.migrations import SchemaMode
    from cayu.storage.notices_postgres import PostgresNoticeStore

    asyncio.run(
        _seed(
            PostgresKnowledgeStore(postgres_dsn, schema_mode=SchemaMode.CREATE, access_scope=SCOPE),
            PostgresNoticeStore(postgres_dsn, schema_mode=SchemaMode.CREATE),
        )
    )
    target = ("--postgres", "postgresql:///?" + urlencode(conninfo_to_dict(postgres_dsn)))

    code, listed = _json(capsys, "list", *target)
    assert code == 0, listed
    assert [entry["entry_id"] for entry in listed["entries"]] == ["returns"]
    code, shown = _json(capsys, "show", "returns", *target)
    assert code == 0, shown
    assert [flag["reason"] for flag in shown["open_flags"]] == ["unused"]
    code, flags = _json(capsys, "flags", "list", *target)
    assert code == 0 and [flag["reason"] for flag in flags["flags"]] == ["unused"]

    code, confirmed = _json(capsys, "confirm", "returns", "--revision", "1", *target)
    assert code == 0, confirmed
    assert [flag["state"] for flag in confirmed["result"]["flags"]] == ["confirmed"]
    code, shown = _json(capsys, "show", "returns", *target)
    assert shown["entry"]["last_confirmed_at"] == confirmed["result"]["last_confirmed_at"]
    assert shown["open_flags"] == []

    code, edited = _json(
        capsys, "edit", "returns", "Returns within 60 days.", "--revision", "1", *target
    )
    assert code == 0, edited
    assert (edited["result"]["revision"], edited["result"]["replayed"]) == (2, False)
    code, stale = _json(capsys, "confirm", "returns", "--revision", "1", *target)
    assert code == 1 and stale["error"]["category"] == "conflict"


def test_listing_entries_opens_no_notice_store(tmp_path: Path, monkeypatch, capsys) -> None:
    from cayu.storage import SQLiteKnowledgeStore
    from cayu.storage.notices_sqlite import SQLiteNoticeStore

    path = tmp_path / "app.db"
    asyncio.run(_seed(SQLiteKnowledgeStore(path, access_scope=SCOPE), SQLiteNoticeStore(path)))

    def refuse(*args, **kwargs):
        raise AssertionError("a listing opened the notice store")

    monkeypatch.setattr(SQLiteNoticeStore, "__init__", refuse)
    code, listed = _json(capsys, "list", "--sqlite", str(path))
    assert code == 0, listed
    assert [entry["entry_id"] for entry in listed["entries"]] == ["returns"]
