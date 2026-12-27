"""Every notice under a key prefix is erased, whatever its status, and no other."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest

import cayu.notices as notices_module
from cayu.notices import InMemoryNoticeStore, NoticeConflict, NoticeQuestion, NoticeStore
from cayu.storage.migrations import SchemaMode
from cayu.storage.notices_postgres import PostgresNoticeStore
from cayu.storage.notices_sqlite import SQLiteNoticeStore

_WORD = "marzipan-harbour"
_OTHERS = ("customer-", "customer-70:a", "customer-8:a", "Customer-7:a", "a customer-7:a")


async def _raise_under_the_prefix(store: NoticeStore) -> int:
    """One in each state a notice can have, one with an earlier occurrence."""

    asked = NoticeQuestion()
    for name in ("open", "seen", "settled", "again", "ünïcode/%_\U0010ffff"):
        await store.raise_notice(f"customer-7:{name}", "Look", text=_WORD)
    await store.raise_notice("customer-7:asked", "Pay?", text=_WORD, question=asked)
    await store.raise_notice("customer-7:answered", "Pay?", text=_WORD, question=asked)
    await store.acknowledge_notice("customer-7:seen", 1, by="ana", reason=_WORD)
    await store.answer_notice("customer-7:answered", 1, _WORD)
    await store.resolve_notice("customer-7:settled")
    await store.acknowledge_notice("customer-7:again", 1)
    await store.raise_notice("customer-7:again", "Look", text=_WORD, reopen=1)
    return 7


async def _a_prefix_is_erased(store: NoticeStore) -> None:
    try:
        for key in _OTHERS:
            await store.raise_notice(key, "Stays")
        raised = await _raise_under_the_prefix(store)
        assert await store.delete_notices_with_prefix("customer-7:") == raised
        assert await store.delete_notices_with_prefix("customer-7:") == 0
        assert await store.list_earlier_notices("customer-7:again", limit=9) == []
        with pytest.raises(NoticeConflict):
            await store.answer_notice("customer-7:asked", 1, "Yes")
        left = await store.list_notices(limit=99, statuses=notices_module.NOTICE_STATUSES)
        assert {notice.key for notice in left} == set(_OTHERS)
        for refused in ("", " ", "\n"):
            with pytest.raises(ValueError, match="must not be empty"):
                await store.delete_notices_with_prefix(refused)
        with pytest.raises(TypeError):
            await store.delete_notices_with_prefix(None)  # type: ignore[arg-type]
        assert len(await store.list_notices(limit=99)) == len(_OTHERS)
        # The key that is the prefix itself starts with it too.
        await store.raise_notice("customer-8:", "Goes")
        assert await store.delete_notices_with_prefix("customer-8:") == 2
    finally:
        for key in _OTHERS:
            await store.delete_notice(key)
        await store.close()


@pytest.mark.parametrize("page", [1, 3, 200])
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_only_the_notices_under_the_prefix_go(
    backend: str, page: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(notices_module, "_ERASURE_PAGE", page)
    store = InMemoryNoticeStore() if backend == "memory" else SQLiteNoticeStore(tmp_path / "n.db")
    asyncio.run(_a_prefix_is_erased(store))


@pytest.mark.postgres
def test_only_the_notices_under_the_prefix_go_in_postgres(postgres_dsn: str) -> None:
    store = PostgresNoticeStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
    asyncio.run(_a_prefix_is_erased(store))


def test_a_call_cut_short_is_finished_by_another() -> None:
    class CutShort(InMemoryNoticeStore):
        left = 3

        async def delete_notice(self, key: str) -> bool:
            if not self.left:
                raise ConnectionError("gone")
            self.left -= 1
            return await super().delete_notice(key)

    async def scenario() -> None:
        store = CutShort()
        raised = await _raise_under_the_prefix(store)
        with pytest.raises(ConnectionError):
            await store.delete_notices_with_prefix("customer-7:")
        store.left = 99
        # The first call erased two: its first deletion looked for the prefix itself.
        assert await store.delete_notices_with_prefix("customer-7:") == raised - 2

    asyncio.run(scenario())


async def _only_the_names_own_keys_go(store: NoticeStore, names: tuple[str, ...]) -> None:
    """``names`` in turn: each prefix finds and erases its own notices and no others."""

    keys = [f"{name}{rest}" for name in names for rest in (":invoice", "\u3042", "z")]
    for key in keys:
        await store.raise_notice(key, "Look")
    for name in names:
        own = {key for key in keys if key.startswith(name)}
        for limit in (1, 99):
            found, after = [], None
            while page := await store.list_notices_with_prefixes([name], limit=limit, after=after):
                found += [notice.key for notice in page]
                after = page[-1].key
            assert sorted(found) == sorted(own), (name, limit)
        assert await store.delete_notices_with_prefix(name) == len(own)
        keys = [key for key in keys if key not in own]
        assert {n.key for n in await store.list_notices(limit=99)} == set(keys)
    assert keys == []


@pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16le", "UTF-16be"])
def test_a_sqlite_files_encoding_decides_nothing(encoding: str, tmp_path: Path) -> None:
    async def scenario() -> None:
        path = tmp_path / "n.db"
        connection = sqlite3.connect(path)
        connection.execute(f"PRAGMA encoding = '{encoding}'")
        connection.execute("CREATE TABLE something (id INTEGER)")
        connection.commit()
        assert connection.execute("PRAGMA encoding").fetchone()[0] == encoding
        connection.close()
        store = SQLiteNoticeStore(path)
        # In UTF-16le, U+0141 sorts between A and B, and U+0100, the end of U+00FF's range,
        # before it. In UTF-16be, U+10000 sorts between U+D7FF and U+E000, the end of its range.
        await _only_the_names_own_keys_go(
            store,
            ("a:A", "a:\u0141", "a:B", "a:\u00ff", "a:\u0100", "a:\ud7ff", "a:\U00010000"),
        )
        await store.close()

    asyncio.run(scenario())


def test_no_text_of_them_is_left_in_the_sqlite_file(tmp_path: Path) -> None:
    async def scenario() -> None:
        path = tmp_path / "n.db"
        store = SQLiteNoticeStore(path)
        await _raise_under_the_prefix(store)
        await store.delete_notices_with_prefix("customer-7:")
        await store.close()
        for file in tmp_path.iterdir():
            assert _WORD.encode() not in file.read_bytes(), file.name

    asyncio.run(scenario())
