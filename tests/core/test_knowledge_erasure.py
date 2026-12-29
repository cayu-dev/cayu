"""Erasing a knowledge entry for good: its rows, its flags, its bytes, and who did it."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from tests.core.test_knowledge_contradicting_evidence import with_store  # noqa: F401 - fixture
from tests.core.test_knowledge_store_shared_conformance import (
    knowledge_store_case,  # noqa: F401 - the memory, SQLite and PostgreSQL stores fixture
)

from cayu.knowledge.changes import KnowledgeChangeKind
from cayu.knowledge.erasure import erase_knowledge_entry
from cayu.knowledge.flags import list_knowledge_flags, raise_knowledge_flag
from cayu.knowledge.records import (
    KnowledgeChunk,
    KnowledgeEntry,
    KnowledgeRevisionConflict,
    KnowledgeRevisionRef,
)
from cayu.knowledge.scopes import KnowledgeAccessDenied, KnowledgeAccessScope
from cayu.notices import (
    NOTICE_STATUSES,
    InMemoryNoticeStore,
    NoticeConflict,
    NoticeQuestion,
    NoticeStore,
)
from cayu.storage import SQLiteKnowledgeStore
from cayu.storage._knowledge_erasure_schema import KNOWLEDGE_ERASURE_REVISION
from cayu.storage.migrations import SchemaMode, SchemaTooOld
from cayu.storage.notices_postgres import PostgresNoticeStore
from cayu.storage.notices_sqlite import SQLiteNoticeStore

_SCOPE = KnowledgeAccessScope.privileged()
_WORD = "zebraquartz"


def _note(entry_id: str = "note", text: str = f"The word is {_WORD}.", **fields: Any) -> Any:
    entry = KnowledgeEntry(id=entry_id, text=text, **fields)
    return entry, [KnowledgeChunk(id=f"{entry_id}-1", entry_id=entry_id, text=text, chunk_index=0)]


async def _flag(notices: NoticeStore, entry_id: str, reason: str, store_id: str | None) -> str:
    flag = await raise_knowledge_flag(
        notices,
        KnowledgeRevisionRef(entry_id=entry_id, revision=1),
        reason,
        "Look again",
        text=f"It says {_WORD}.",
        store_id=store_id,
    )
    return flag.notice.key


def test_the_entry_and_all_its_flags_go_and_who_did_it_stays(with_store) -> None:  # noqa: F811
    async def scenario(store: Any) -> None:
        notices = InMemoryNoticeStore()
        mine = await store.read_store_identity()
        await store.create_entry(*_note())
        await store.create_entry(*_note("other", "Harmless."))
        await _flag(notices, "note", "open", mine)
        await _flag(notices, "note", "unnamed", None)
        await notices.resolve_notice(await _flag(notices, "note", "settled", mine))
        kept = {
            await _flag(notices, "note", "elsewhere", "0" * 32),
            await _flag(notices, "other", "open", mine),
        }

        erased = await erase_knowledge_entry(
            store, "note", expected_revision=1, notices=notices, erased_by="ana", reason="Asked."
        )
        assert (erased.entry_erased, erased.flags_erased) == (True, 3)
        assert erased.old_copies_may_remain is store.leaves_erased_bytes
        assert await store.get_entry("note") is None
        left = await list_knowledge_flags(notices, statuses=NOTICE_STATUSES)
        assert {flag.notice.key for flag in left} == kept

        # The feed says that it went. Who and why take a read of their own.
        change = (await store.read_changes()).changes[-1]
        assert change.kind is KnowledgeChangeKind.HARD_DELETED
        assert "ana" not in change.model_dump_json()
        (removal,) = await store.read_removals("note")
        assert (removal.erased_by, removal.reason) == ("ana", "Asked.")
        assert removal.removed_at == change.committed_at and removal.entry_revision == 1

        # Again, with nothing left to do, and once more for a new entry under the same id.
        again = await erase_knowledge_entry(store, "note", expected_revision=1, notices=notices)
        assert (again.entry_erased, again.flags_erased) == (False, 0)
        await store.create_entry(*_note())
        await erase_knowledge_entry(store, "note", expected_revision=1, notices=None)
        assert [r.erased_by for r in await store.read_removals("note")] == ["ana", None]

    with_store(scenario)


def test_a_call_cut_short_after_the_entry_is_finished_by_another(with_store) -> None:  # noqa: F811
    class CutShort(InMemoryNoticeStore):
        works = False

        async def delete_notice(self, key: str) -> bool:
            if not self.works:
                raise ConnectionError("gone")
            return await super().delete_notice(key)

    async def scenario(store: Any) -> None:
        notices = CutShort()
        await store.create_entry(*_note())
        await _flag(notices, "note", "open", await store.read_store_identity())
        with pytest.raises(ConnectionError):
            await erase_knowledge_entry(
                store, "note", expected_revision=1, notices=notices, erased_by="ana"
            )
        notices.works = True
        done = await erase_knowledge_entry(
            store, "note", expected_revision=1, notices=notices, erased_by="ana"
        )
        assert (done.entry_erased, done.flags_erased) == (False, 1)
        assert [r.erased_by for r in await store.read_removals("note")] == ["ana"]

    with_store(scenario)


def test_nothing_goes_when_the_entry_changed_or_was_never_there(with_store) -> None:  # noqa: F811
    async def scenario(store: Any) -> None:
        notices = InMemoryNoticeStore()
        entry, chunks = _note()
        await store.create_entry(entry, chunks)
        await _flag(notices, "note", "open", None)
        await _flag(notices, "gone", "open", None)
        with pytest.raises(KnowledgeRevisionConflict):
            await erase_knowledge_entry(store, "note", expected_revision=2, notices=notices)
        with pytest.raises(KeyError):
            await erase_knowledge_entry(store, "gone", expected_revision=1, notices=notices)
        assert await store.get_entry("note") is not None
        assert len(await list_knowledge_flags(notices)) == 2
        for note in ({"erased_by": "ana"}, {"reason": "Asked."}):
            with pytest.raises(ValueError, match="hard=True"):
                await store.delete_entry("note", expected_revision=1, **note)
        with pytest.raises(ValueError, match="erased_by"):
            await store.delete_entry("note", expected_revision=1, hard=True, erased_by=" ")
        assert await store.read_removals("note") == []

    with_store(scenario)


def test_an_expired_entrys_flags_go_and_a_reader_sees_only_its_removals(
    with_store,  # noqa: F811
) -> None:
    async def scenario(store: Any) -> None:
        notices = InMemoryNoticeStore()
        past = datetime.now(UTC) - timedelta(days=1)
        await store.create_entry(*_note(namespace="a", expires_at=past), access_scope=_SCOPE)
        await _flag(notices, "note", "open", None)
        assert await store.prune_expired(access_scope=_SCOPE) == 1
        outside = KnowledgeAccessScope(allowed_namespaces=["b"], include_expired=True)
        assert await store.read_removals("note", access_scope=outside) == []
        with pytest.raises(KnowledgeAccessDenied):
            await erase_knowledge_entry(
                store, "note", expected_revision=1, notices=notices, access_scope=outside
            )
        with pytest.raises(KnowledgeRevisionConflict):
            await erase_knowledge_entry(
                store, "note", expected_revision=2, notices=notices, access_scope=_SCOPE
            )
        assert len(await list_knowledge_flags(notices)) == 1
        done = await erase_knowledge_entry(
            store, "note", expected_revision=1, notices=notices, access_scope=_SCOPE
        )
        assert (done.entry_erased, done.flags_erased) == (False, 1)
        (removal,) = await store.read_removals("note", access_scope=_SCOPE)
        assert removal.kind is KnowledgeChangeKind.EXPIRED

    with_store(scenario, None)


def _places(path: Path) -> int:
    """How often the word is in the database's file, once the log is copied into it."""

    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
    connection.close()
    return path.read_bytes().count(_WORD.encode())


def test_sqlite_overwrites_what_it_erases(tmp_path) -> None:
    async def scenario() -> None:
        path = tmp_path / "cayu.db"
        store = SQLiteKnowledgeStore(path, access_scope=_SCOPE)
        notices = SQLiteNoticeStore(path)
        # Some builds of SQLite overwrite by default.
        store._connection.execute("PRAGMA secure_delete = 0")
        # No merge of the index of its own, which would free pages with the text before the
        # erasure, and so few and short entries that no page is split.
        store._connection.execute(
            "INSERT INTO cayu_knowledge_chunks_fts(cayu_knowledge_chunks_fts, rank) "
            "VALUES ('automerge', 0)"
        )
        store._connection.commit()
        await store.create_entry(*_note("before", "Harmless."))
        await store.create_entry(*_note(title=f"About {_WORD}", metadata={"copied": _WORD}))
        await store.create_entry(*_note("after", "Harmless."))
        flag = await _flag(notices, "note", "open", await store.read_store_identity())
        await notices.resolve_notice(flag)
        await notices.raise_notice(flag, "Look again", text="Harmless.")
        assert _WORD in (await notices.list_earlier_notices(flag, limit=1))[0].text
        assert _places(path) > 0
        result = await erase_knowledge_entry(store, "note", expected_revision=1, notices=notices)
        assert result.flags_erased == 1 and result.old_copies_may_remain
        assert _places(path) == 0
        # Only for the erasure: other deletes cost what they did.
        assert store._connection.execute("PRAGMA secure_delete").fetchone()[0] == 0
        # An index in the newer format can't be read by an SQLite from before 3.42.
        assert (
            store._connection.execute(
                "SELECT v FROM cayu_knowledge_chunks_fts_config WHERE k = 'version'"
            ).fetchone()[0]
            == 4
        )
        await store.close()
        await notices.close()

    asyncio.run(scenario())


def test_the_last_of_several_erasures_merges_the_index_for_all(tmp_path) -> None:
    async def scenario() -> None:
        path = tmp_path / "cayu.db"
        store = SQLiteKnowledgeStore(path, access_scope=_SCOPE)
        merges: list[str] = []
        store._connection.set_trace_callback(
            lambda sql: merges.append(sql) if "'optimize'" in sql else None
        )
        for number in range(3):
            await store.create_entry(*_note(f"note-{number}"))
        for number in range(3):
            await erase_knowledge_entry(
                store,
                f"note-{number}",
                expected_revision=1,
                notices=None,
                merge_index=number == 2,
            )
        assert len(merges) == 1
        assert _places(path) == 0
        await store.close()

    asyncio.run(scenario())


def test_a_sqlite_store_from_before_it_is_migrated(tmp_path) -> None:
    path = tmp_path / "cayu.db"

    async def opened(mode: SchemaMode) -> None:
        store = SQLiteKnowledgeStore(path, access_scope=_SCOPE, schema_mode=mode)
        await store.read_removals("note")
        await store.close()

    asyncio.run(opened(SchemaMode.CREATE))
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TABLE cayu_knowledge_erasures")
        connection.execute(
            "DELETE FROM cayu_schema_migrations WHERE revision >= ?", (KNOWLEDGE_ERASURE_REVISION,)
        )
    connection.close()
    with pytest.raises(SchemaTooOld):
        asyncio.run(opened(SchemaMode.VALIDATE))
    asyncio.run(opened(SchemaMode.MIGRATE))


async def _a_notice_is_deleted(store: NoticeStore) -> None:
    key = "deleted-for-good"
    try:
        await store.raise_notice(key, "Look", text=_WORD)
        await store.raise_notice("kept-notice", "Look")
        await store.acknowledge_notice(key, 1, by="ana")
        await store.raise_notice(key, "Look", text=_WORD, reopen=1)
        assert await store.delete_notice(key)
        assert await store.get_notice(key) is None
        assert await store.list_earlier_notices(key, limit=9) == []
        assert not await store.delete_notice(key)
        assert await store.get_notice("kept-notice") is not None
        # An acknowledgement or answer still on its way finds nothing, and never a later notice.
        for late in (store.acknowledge_notice(key, 2), store.answer_notice(key, 2, "Yes")):
            with pytest.raises(NoticeConflict):
                await late
        assert await store.resolve_notice(key) is None
        assert (await store.get_notice("kept-notice")).occurrence == 1
        again = await store.raise_notice(key, "Pay?", question=NoticeQuestion())
        assert again.occurrence == 3
        with pytest.raises(NoticeConflict):
            await store.answer_notice(key, 2, "Yes")
        assert (await store.answer_notice(key, 3, "Yes")).answer.text == "Yes"
        await store.raise_notice(key, "Look", reopen=3)
        assert [
            (n.occurrence, n.title) for n in await store.list_earlier_notices(key, limit=9)
        ] == [(3, "Pay?")]
        with pytest.raises(ValueError):
            await store.delete_notice(" ")
    finally:
        for left in (key, "kept-notice"):
            await store.delete_notice(left)
        await store.close()


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_deleted_notice_leaves_nothing(backend: str, tmp_path) -> None:
    store = InMemoryNoticeStore() if backend == "memory" else SQLiteNoticeStore(tmp_path / "n.db")
    asyncio.run(_a_notice_is_deleted(store))


def test_a_deleted_notices_edited_text_is_not_in_the_file(tmp_path) -> None:
    async def scenario() -> None:
        path = tmp_path / "notices.db"
        store = SQLiteNoticeStore(path)
        await store.raise_notice("note", "Look", text=f"{_WORD} " * 20)
        await store.raise_notice("note", "Look", text="Harmless.")
        await store.delete_notice("note")
        assert _places(path) == 0
        await store.close()

    asyncio.run(scenario())


@pytest.mark.postgres
def test_a_deleted_notice_leaves_nothing_in_postgres(postgres_dsn) -> None:
    asyncio.run(
        _a_notice_is_deleted(PostgresNoticeStore(postgres_dsn, schema_mode=SchemaMode.CREATE))
    )


@pytest.mark.postgres
def test_a_notice_being_changed_is_deleted_after_the_change(postgres_dsn) -> None:
    import psycopg

    async def scenario() -> None:
        store = PostgresNoticeStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        key = "changed-while-deleted"
        await store.raise_notice(key, "Look")
        async with await psycopg.AsyncConnection.connect(postgres_dsn) as change:
            # What a change holds between reading the notice and writing it back.
            await change.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (f"cayu_notices:{key}",),
            )
            deletion = asyncio.create_task(store.delete_notice(key))
            async with (
                asyncio.timeout(60),
                await psycopg.AsyncConnection.connect(postgres_dsn, autocommit=True) as watcher,
            ):
                while True:
                    waiting = await watcher.execute(
                        "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' "
                        "AND NOT granted AND database = "
                        "(SELECT oid FROM pg_database WHERE datname = current_database())"
                    )
                    row = await waiting.fetchone()
                    assert not deletion.done()
                    if row is not None and row[0]:
                        break
                    await asyncio.sleep(0.01)
            assert await store.get_notice(key) is not None
            await change.commit()
        assert await deletion
        assert await store.get_notice(key) is None
        await store.close()

    asyncio.run(scenario())
