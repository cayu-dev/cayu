"""`cayu inbox delete-notices PREFIX`, on a local store and on a running agent."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest
from tests.cli.test_knowledge_delete_cli import _Terminal
from tests.cli.test_knowledge_flags_cli import _serve
from tests.core.test_notice_prefix_deletion import _WORD, _raise_under_the_prefix

from cayu.cli import main
from cayu.notices import InMemoryNoticeStore, NoticeStore
from cayu.storage import SQLiteKnowledgeStore
from cayu.storage.notices_sqlite import SQLiteNoticeStore

_TEXT = "Ana Ruiz asked for a refund."


async def _raise(notices: NoticeStore, *keys: str) -> None:
    for key in keys:
        await notices.raise_notice(key, "A refund", text=_TEXT)


@pytest.fixture
def database(tmp_path: Path) -> Path:
    path = tmp_path / "app.db"

    async def seed() -> None:
        # Opened first, as the command does, so that its tables exist too.
        await SQLiteKnowledgeStore(path).close()
        notices = SQLiteNoticeStore(path)
        try:
            await _raise(notices, "customer-7:a", "customer-7:b", "customer-70:a")
            await notices.resolve_notice("customer-7:b")
        finally:
            await notices.close()

    asyncio.run(seed())
    return path


def _keys(path: Path) -> list[str]:
    async def read() -> list[str]:
        notices = SQLiteNoticeStore(path)
        try:
            listed = await notices.list_notices(statuses=("open", "resolved"), limit=9)
            return [one.key for one in listed]
        finally:
            await notices.close()

    return asyncio.run(read())


def _delete(capsys, *args: str) -> tuple[int, str, str]:
    code = main(["inbox", "delete-notices", *args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_it_shows_the_notices_and_asks_for_the_prefix(database, capsys, monkeypatch) -> None:
    target = ("customer-7:", "--sqlite", str(database))
    code, out, _ = _delete(capsys, *target, "--dry-run")
    assert code == 0 and "2 notice(s)" in out and "(1 open, 1 resolved)" in out
    assert "customer-7:a  open" in out and "customer-70" not in out and _TEXT not in out
    code, _, err = _delete(capsys, *target)
    assert code == 1 and "no terminal" in err
    # The space counts: keys that name a customer and then a space start with one.
    for typed in ("customer-7\n", "customer-7: \n"):
        monkeypatch.setattr("sys.stdin", _Terminal(typed))
        code, _, err = _delete(capsys, *target)
        assert code == 1 and "That isn't the prefix; nothing was erased." in err
    assert len(_keys(database)) == 3
    monkeypatch.setattr("sys.stdin", _Terminal("customer-7:\n"))
    code, out, err = _delete(capsys, *target)
    assert code == 0 and "customer-7:b  resolved" in err
    assert "2 notice(s) whose key starts with customer-7: are erased from the store. Old" in out
    assert "--vacuum" in out and _keys(database) == ["customer-70:a"]


def test_running_it_again_erases_nothing_more_and_can_rewrite_the_file(database, capsys) -> None:
    target = ("customer-7:", "--sqlite", str(database), "--json")
    code, out, _ = _delete(capsys, *target, "--yes")
    result = json.loads(out)["result"]
    assert (code, result["notices_erased"], result["old_copies_may_remain"]) == (0, 2, True)
    # Without a question: nothing is left to erase.
    code, out, err = _delete(capsys, *target, "--vacuum")
    result = json.loads(out)["result"]
    assert (code, err) == (0, "")
    assert (result["notices_erased"], result["old_copies_may_remain"]) == (0, False)


def test_what_is_shown_is_what_goes_in_every_state_a_notice_can_have(database, capsys) -> None:
    """Open, acknowledged, asked, answered, settled and raised again after it was settled."""

    async def seed() -> int:
        notices = SQLiteNoticeStore(database)
        try:
            return await _raise_under_the_prefix(notices)
        finally:
            await notices.close()

    raised = asyncio.run(seed())
    # The database has two of its own under the prefix.
    target = ("customer-7:", "--sqlite", str(database), "--json")
    shown = json.loads(_delete(capsys, *target, "--dry-run")[1])["preview"]["notices"]
    code, out, _ = _delete(capsys, *target, "--yes", "--vacuum")
    result = json.loads(out)["result"]
    assert code == 0 and len(shown) == result["notices_erased"] == raised + 2
    assert {"open", "acknowledged", "resolved"} <= {one["status"] for one in shown}
    assert 2 in {one["occurrence"] for one in shown}
    assert _keys(database) == ["customer-70:a"] and result["old_copies_may_remain"] is False
    for path in (database, Path(f"{database}-wal")):
        assert not path.exists() or _WORD.encode() not in path.read_bytes()


def test_a_deletion_cut_short_says_that_old_copies_can_remain(
    database, capsys, monkeypatch
) -> None:
    from cayu.cli import storage

    target = ("customer-7:", "--sqlite", str(database), "--yes", "--vacuum")
    monkeypatch.setattr(storage, "vacuum_sqlite_database", lambda path: pytest.fail("too early"))
    for gone in (0, 1):

        async def locked(self, prefix: str, gone: int = gone) -> int:
            if gone:
                await self.delete_notice("customer-7:a")
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(SQLiteNoticeStore, "delete_notices_with_prefix", locked)
        code, out, _ = _delete(capsys, *target, "--json")
        said = json.loads(out)
        assert code == 1
        if not gone:
            assert said["error"] == {"message": "database is locked"}
    result = said["result"]
    assert (result["notices_erased"], result["old_copies_may_remain"]) == (1, True)
    assert result["unfinished"] == "database is locked" and "vacuum" not in result


def test_an_empty_prefix_is_refused(database, capsys) -> None:
    for prefix in ("", " "):
        code, _, err = _delete(capsys, prefix, "--sqlite", str(database), "--yes")
        assert code == 1 and "would erase every notice" in err
    assert len(_keys(database)) == 3


def test_it_erases_on_a_running_agent(capsys, monkeypatch) -> None:
    monkeypatch.setattr("cayu._notice_erasure_view.NOTICES_PAGE", 1)
    notices = InMemoryNoticeStore()
    with _serve(monkeypatch, notices):
        asyncio.run(_raise(notices, "customer-7:a", "customer-7:b", "customer-70:a"))
        code, out, _ = _delete(capsys, "customer-7:", "--dry-run", "--json")
        listed = json.loads(out)["preview"]["notices"]
        assert code == 0 and [one["key"] for one in listed] == ["customer-7:a", "customer-7:b"]
        code, out, _ = _delete(capsys, "customer-7:", "--yes")
        # Nothing here writes files, so it is plainly erased.
        assert (code, out) == (
            0,
            "2 notice(s) whose key starts with customer-7: are erased from the store.\n",
        )
        assert asyncio.run(notices.get_notice("customer-70:a")) is not None
        code, _, err = _delete(capsys, " ", "--yes")
        assert code == 1 and "would erase every notice" in err


def test_an_older_agent_never_sends_the_erasure_to_another(capsys, monkeypatch) -> None:
    """The agent mounted at /ours has no such route, and the one at the origin has it."""

    import httpx

    from cayu.cli import _control_plane_actions
    from cayu.cli._cloud_agent_api import CayuApi

    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        if request.url.path == "/ours/api/app":
            return httpx.Response(200, json={"name": "ours"})
        if request.url.path.startswith("/ours/"):
            return httpx.Response(404, json={"detail": "Not Found"})
        return httpx.Response(200, json={"notices": []})

    with httpx.Client(transport=httpx.MockTransport(answer)) as client:
        monkeypatch.setattr(
            _control_plane_actions,
            "open_action_api",
            lambda args: CayuApi("http://testserver/ours", http=client),
        )
        code, _, err = _delete(capsys, "customer-7:", "--yes")
    assert code == 1 and "can't erase notices; deploy it with a newer Cayu" in err
    assert asked and all(path.startswith("/ours/api/") for path in asked), asked


def test_the_output_is_never_a_file_of_a_database(database, capsys) -> None:
    output = Path(f"{database}-wal")
    before = output.read_bytes() if output.exists() else None
    target = ("customer-7:", "--sqlite", str(database), "--yes")
    code, _, err = _delete(capsys, *target, "--output", str(output))
    assert code == 1 and "choose another file; nothing was erased." in err
    assert (output.read_bytes() if output.exists() else None) == before
    assert "customer-7:a" in _keys(database)
