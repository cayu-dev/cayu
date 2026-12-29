"""`cayu knowledge delete ENTRY_ID --hard`, on a local store and on a running agent."""

from __future__ import annotations

import asyncio
import io
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from tests.cli.test_knowledge_flags_cli import (
    SCOPE,
    _ref,
    _serve,
    database,  # noqa: F401 - a local store with three flagged entries, one archived
)
from tests.core.knowledge_maintenance_conformance import (
    maintenance_decision,
    maintenance_entry,
    maintenance_proposal,
)
from tests.core.test_knowledge_lookup_totals import _create
from tests.core.test_recall_delivery_erasure import _stage

from cayu._validation import MAX_SESSION_ID_BYTES
from cayu.cli import main
from cayu.events import Event, EventType
from cayu.knowledge.flags import raise_knowledge_flag
from cayu.knowledge.maintenance_contracts import KnowledgeMaintenanceDecisionKind
from cayu.knowledge.records import KnowledgeEntry, KnowledgeStatus
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.notices import InMemoryNoticeStore
from cayu.storage import SQLiteAgentWorkContextStore, SQLiteKnowledgeStore, SQLiteSessionStore
from cayu.storage.knowledge_review import KnowledgeReviewWorkflow
from cayu.storage.notices_sqlite import SQLiteNoticeStore

_TEXT = "Returns within 30 days."


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def _delete(capsys, *args: str) -> tuple[int, str, str]:
    code = main(["knowledge", "delete", *args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _entry(path: Path, entry_id: str):
    async def read():
        store = SQLiteKnowledgeStore(path, access_scope=SCOPE)
        try:
            return await store.get_entry(entry_id), await store.read_removals(entry_id)
        finally:
            await store.close()

    return asyncio.run(read())


def test_it_shows_what_goes_and_asks_for_the_id(database, capsys, monkeypatch) -> None:  # noqa: F811
    async def look_up() -> None:
        store = SQLiteSessionStore(database)
        try:
            await _create(store, "reader")
            await store.append_events(
                "reader",
                [
                    Event(
                        type=EventType.KNOWLEDGE_LOOKUP,
                        session_id="reader",
                        payload={"namespace": "support", "entry_ids": ["winter-sale"]},
                    )
                ],
            )
        finally:
            await store.close()

    asyncio.run(look_up())
    target = ("winter-sale", "--hard", "--sqlite", str(database))

    code, out, err = _delete(capsys, *target, "--dry-run")
    assert (code, err) == (0, "")
    assert "winter-sale (Winter sale), archived, revision 2" in out
    assert "1 flag(s) about it" in out and "    reader\n" in out
    assert "may propose it again" in out

    # Nobody to ask, and an answer that isn't the id: nothing goes.
    monkeypatch.setattr("sys.stdin", io.StringIO("winter-sale\n"))
    code, out, err = _delete(capsys, *target)
    assert (code, out) == (1, "") and "--dry-run" in err and "--yes" in err
    monkeypatch.setattr("sys.stdin", _Terminal("yes\n"))
    assert _delete(capsys, *target)[0] == 1
    code, out, err = _delete(capsys, *target, "--revision", "1", "--yes")
    assert code == 1 and "revision 2, not 1" in err
    code, out, err = _delete(capsys, *target, "--sha256", "0" * 64, "--yes")
    assert code == 1 and "another was created under its id" in err
    assert _entry(database, "winter-sale")[0] is not None

    monkeypatch.setattr("sys.stdin", _Terminal("winter-sale\n"))
    code, out, err = _delete(capsys, *target, "--reason", "They asked")
    assert code == 0 and "Erased for good" in err
    assert "erased from the store. Old copies may still be in the database's file" in out
    entry, removals = _entry(database, "winter-sale")
    assert entry is None and removals[-1].reason == "They asked"
    assert removals[-1].erased_by.startswith("local:")


def test_running_it_again_finishes_the_flags(database, capsys) -> None:  # noqa: F811
    target = ("returns", "--hard", "--sqlite", str(database), "--yes", "--json")

    async def only_the_entry() -> None:
        store = SQLiteKnowledgeStore(database, access_scope=SCOPE)
        try:
            await store.delete_entry("returns", expected_revision=1, hard=True)
        finally:
            await store.close()

    asyncio.run(only_the_entry())
    code, out, err = _delete(capsys, *target)
    assert code == 0 and "already erased. What is left goes: 1 flag(s)" in err
    result = json.loads(out)["result"]
    assert (result["entry_erased"], result["flags_erased"]) == (False, 1)
    assert result["old_copies_may_remain"] is True
    code, out, err = _delete(capsys, *target)
    assert (code, err) == (0, "") and json.loads(out)["result"]["flags_erased"] == 0

    async def flags() -> int:
        notices = SQLiteNoticeStore(database)
        try:
            return len(await notices.list_notices(statuses=("open", "resolved"), limit=9))
        finally:
            await notices.close()

    assert asyncio.run(flags()) == 2


def test_what_a_pruned_entry_left_is_erased(database, capsys) -> None:  # noqa: F811
    """The receipt of keeping it repeats the whole entry, and outlives a prune."""

    expiry = datetime.now(UTC) + timedelta(days=1)

    async def prune() -> None:
        store = SQLiteKnowledgeStore(database, access_scope=SCOPE)
        try:
            await store.create_entry(
                KnowledgeEntry(
                    id="offer", text="Half off.", status=KnowledgeStatus.PENDING, expires_at=expiry
                )
            )
            await KnowledgeReviewWorkflow(store, access_scope=SCOPE).approve(
                "offer", operation_id="keep", reviewer_identity="ana", reviewer_version="1"
            )
            assert await store.prune_expired(now=expiry) == 1
        finally:
            await store.close()

    asyncio.run(prune())
    target = ("offer", "--hard", "--sqlite", str(database))
    code, out, _ = _delete(capsys, *target, "--dry-run")
    assert code == 0 and "offer was pruned when it expired" in out
    assert "1 activation receipt(s), which repeat it" in out
    # What the prune left isn't erased unasked, also when only --vacuum was meant.
    code, _, err = _delete(capsys, *target, "--vacuum")
    assert code == 1 and "no terminal to ask on; nothing was erased" in err
    code, out, _ = _delete(capsys, *target, "--yes")
    assert code == 0
    assert "already gone; 0 flag(s) and 1 activation receipt(s) are erased now." in out
    code, out, err = _delete(capsys, *target, "--yes")
    assert (code, err) == (0, "") and "nothing was left" in out


def test_the_output_is_never_the_database(database, capsys) -> None:  # noqa: F811
    before = database.read_bytes()
    target = ("returns", "--hard", "--sqlite", str(database), "--dry-run")
    code, _, err = _delete(capsys, *target, "--output", str(database))
    assert code == 1 and "output must not refer to an input file" in err
    assert database.read_bytes() == before


def test_a_proposal_that_outlived_the_entry_is_not_nothing(database, capsys) -> None:  # noqa: F811
    expiry = datetime.now(UTC) + timedelta(days=1)
    proposal = maintenance_proposal("left")
    entry_id = proposal.replacement.entry_id
    scope = KnowledgeAccessScope.privileged()

    async def prune() -> None:
        store = SQLiteKnowledgeStore(database, access_scope=scope)
        try:
            await store.create_entry(
                maintenance_entry(entry_id, status=KnowledgeStatus.PENDING).model_copy(
                    update={"expires_at": expiry}
                )
            )
            await store.create_entry(
                maintenance_entry(proposal.sources[0].entry_id, status=KnowledgeStatus.ACTIVE)
            )
            await store.apply_maintenance_decision(
                proposal,
                maintenance_decision(
                    proposal, operation_id="left", kind=KnowledgeMaintenanceDecisionKind.REJECT
                ),
            )
            await store.prune_expired(now=expiry)
        finally:
            await store.close()

    asyncio.run(prune())
    target = (entry_id, "--hard", "--sqlite", str(database), "--yes")
    code, out, err = _delete(capsys, *target)
    assert code == 0 and f"maintenance proposal {proposal.id}, which repeats it" in err
    assert (
        f"may hold the same text; erase each the same way:\n    {proposal.sources[0].entry_id}"
        in err
    )
    assert "already gone; 0 flag(s) and 1 maintenance proposal(s) are erased now." in out
    code, out, err = _delete(capsys, *target, "--json")
    assert (code, err) == (0, "")
    (kept,) = json.loads(out)["result"]["proposals"]
    assert kept["proposal_id"] == proposal.id


def _leave_a_copy(path: Path) -> None:
    """Free pages that hold the entry's text, as edits from before leave them."""

    connection = sqlite3.connect(path)
    connection.execute("PRAGMA secure_delete = 0")
    connection.execute("CREATE TABLE left_behind (text TEXT)")
    connection.execute("INSERT INTO left_behind VALUES (?)", (f"{_TEXT} " * 400,))
    connection.commit()
    connection.execute("DROP TABLE left_behind")
    connection.commit()
    connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    connection.close()


def test_vacuum_leaves_no_old_copy_in_the_file(database, capsys) -> None:  # noqa: F811
    target = ("returns", "--hard", "--sqlite", str(database), "--yes")
    _leave_a_copy(database)
    assert _delete(capsys, *target)[0] == 0
    assert _TEXT.encode() in database.read_bytes()
    # After the erasure too, without a question: nothing more is erased.
    code, out, err = _delete(capsys, *target[:-1], "--vacuum", "--json")
    result = json.loads(out)["result"]
    assert (code, err, result["old_copies_may_remain"]) == (0, "", False)
    for path in (database, Path(f"{database}-wal")):
        assert not path.exists() or _TEXT.encode() not in path.read_bytes()


def test_vacuum_alone_erases_nothing(database, capsys, monkeypatch) -> None:  # noqa: F811
    """What an erasure only marked in the search index goes; an entry created under the same id
    after the preview stays."""

    from cayu.cli import _knowledge_erasure as erasure

    async def in_store(does) -> None:
        store = SQLiteKnowledgeStore(database, access_scope=SCOPE)
        try:
            await does(store)
        finally:
            await store.close()

    def indexed(word: bytes) -> bool:
        connection = sqlite3.connect(database)
        try:
            blocks = connection.execute("SELECT block FROM cayu_knowledge_chunks_fts_data")
            return any(word in block for (block,) in blocks)
        finally:
            connection.close()

    def note(text: str) -> KnowledgeEntry:
        return KnowledgeEntry(id="note", namespace="support", text=text)

    async def erase_without_merging(store) -> None:
        await store.create_entry(note("quetzalcoatlus"))
        await store.delete_entry("note", expected_revision=1, hard=True, merge_index=False)

    asyncio.run(in_store(erase_without_merging))
    assert indexed(b"quetzalcoatlus")
    read = erasure._LocalStore.preview

    def preview(self, entry_id: str):
        view = read(self, entry_id)
        asyncio.run(in_store(lambda store: store.create_entry(note("Made anew."))))
        return view

    monkeypatch.setattr(erasure._LocalStore, "preview", preview)
    target = ("note", "--hard", "--sqlite", str(database), "--vacuum")
    code, out, err = _delete(capsys, *target)
    assert (code, err) == (0, "") and "nothing was left" in out
    assert _entry(database, "note")[0].text == "Made anew."
    assert not indexed(b"quetzalcoatlus")


def test_vacuum_says_when_old_copies_can_remain(database, capsys, monkeypatch) -> None:  # noqa: F811
    from cayu.cli import storage

    def locked(path: Path) -> dict[str, object]:
        raise sqlite3.OperationalError("database is locked")

    target = ("returns", "--hard", "--sqlite", str(database), "--yes", "--vacuum")
    monkeypatch.setattr(storage, "vacuum_sqlite_database", locked)
    code, out, _ = _delete(capsys, *target)
    assert code == 1 and "are erased from the store. Old copies may still be" in out
    assert "database is locked" in out
    monkeypatch.setattr(storage, "vacuum_sqlite_database", lambda path: {"note": "a reader"})
    code, out, _ = _delete(capsys, *target, "--json")
    assert code == 1 and json.loads(out)["result"]["old_copies_may_remain"] is True


def test_vacuum_says_when_the_search_index_is_locked(database, capsys, monkeypatch) -> None:  # noqa: F811
    """The entry is erased already, and another program writes while the index is merged."""

    from cayu.cli import storage

    target = ("returns", "--hard", "--sqlite", str(database))
    assert _delete(capsys, *target, "--yes")[0] == 0

    async def locked(self) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(SQLiteKnowledgeStore, "merge_index", locked)
    # The file isn't rewritten with an index that still holds the text.
    monkeypatch.setattr(storage, "vacuum_sqlite_database", lambda path: pytest.fail("rewritten"))
    code, out, err = _delete(capsys, *target, "--vacuum", "--json")
    result = json.loads(out)["result"]
    assert (code, err, result["old_copies_may_remain"]) == (1, "", True)
    assert result["vacuum"] == {"path": str(database), "error": "database is locked"}


@pytest.mark.parametrize("vacuum", [(), ("--vacuum",)])
def test_an_erasure_cut_short_says_that_old_copies_can_remain(
    database,  # noqa: F811
    capsys,
    monkeypatch,
    vacuum,
) -> None:
    from cayu.cli import storage
    from cayu.knowledge.flags import StoreFlags

    target = ("returns", "--hard", "--sqlite", str(database), "--yes", *vacuum)

    async def locked(self, entry_id: str) -> int:
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patched:
        patched.setattr(StoreFlags, "erase", locked)
        patched.setattr(storage, "vacuum_sqlite_database", lambda path: pytest.fail("too early"))
        code, out, _ = _delete(capsys, *target, "--json")
    result = json.loads(out)["result"]
    assert code == 1 and _entry(database, "returns")[0] is None
    assert (result["entry_erased"], result["flags_erased"]) == (True, 0)
    assert result["deliveries_erased"] == 0
    assert (result["old_copies_may_remain"], result["unfinished"]) == (True, "database is locked")
    # The same command finishes it.
    code, out, _ = _delete(capsys, *target)
    assert code == 0 and "was already gone; 1 flag(s) are erased now" in out


def test_an_erasure_that_never_began_is_an_error(database, capsys, monkeypatch) -> None:  # noqa: F811
    async def locked(self, entry_id: str, **options) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(SQLiteKnowledgeStore, "delete_entry", locked)
    target = ("returns", "--hard", "--sqlite", str(database), "--yes", "--vacuum", "--json")
    code, out, _ = _delete(capsys, *target)
    assert code == 1 and json.loads(out)["error"] == {"message": "database is locked"}
    assert _entry(database, "returns")[0] is not None


def test_vacuum_is_for_a_local_sqlite_file(capsys) -> None:
    for where in (("--application", "a"), ("--postgres", "postgresql://localhost/none")):
        code, _, err = _delete(capsys, "returns", "--hard", "--yes", "--vacuum", *where)
        assert code == 1 and "needs --sqlite" in err


def test_it_needs_hard_and_an_entry_that_exists(database, capsys) -> None:  # noqa: F811
    with pytest.raises(SystemExit):
        main(["knowledge", "delete", "returns", "--sqlite", str(database), "--yes"])
    capsys.readouterr()
    code, _, err = _delete(capsys, "missing", "--hard", "--sqlite", str(database), "--yes")
    assert code == 1 and "not found" in err
    code, _, err = _delete(
        capsys, "returns", "--hard", "--sqlite", str(database), "--application", "a", "--yes"
    )
    assert code == 1 and "can't be combined" in err


def test_it_erases_on_a_running_agent(capsys, monkeypatch) -> None:
    notices = InMemoryNoticeStore()
    # A page per session, and the ids that name the next page are as long as ids can be.
    monkeypatch.setattr("cayu.knowledge._erasure_view.SESSIONS_PAGE", 1)
    readers = [letter * MAX_SESSION_ID_BYTES for letter in "abc"]
    with _serve(monkeypatch, notices) as app:

        async def seed() -> None:
            for session_id in readers:
                await _create(app.session_store, session_id)
                shown = Event(
                    type=EventType.KNOWLEDGE_LOOKUP,
                    session_id=session_id,
                    payload={"entry_ids": ["returns"], "shown_ids": ["returns"]},
                )
                await app.session_store.append_events(session_id, [shown])
            await app.knowledge_store.create_entry(
                KnowledgeEntry(id="returns", namespace="support", text="Returns within 30 days.")
            )
            await app.knowledge_store.create_entry(
                KnowledgeEntry(id="team/fees", namespace="support", text="Fees are waived.")
            )
            await raise_knowledge_flag(notices, _ref("returns"), "old", "Look")

        asyncio.run(seed())
        code, out, _ = _delete(capsys, "returns", "--hard", "--dry-run", "--json")
        assert code == 0
        preview = json.loads(out)["preview"]
        assert preview["removes"]["flags"] == 1
        assert preview["leaves"]["reader_sessions"] == readers
        code, out, _ = _delete(capsys, "returns", "--hard", "--yes")
        # Nothing here writes files, so it is plainly erased.
        assert (code, out) == (
            0,
            "Knowledge entry returns and 1 flag(s) are erased from the store.\n",
        )
        assert asyncio.run(app.knowledge_store.read_removals("returns"))[-1].erased_by
        code, out, _ = _delete(capsys, "team/fees", "--hard", "--yes")
        assert code == 0 and "Knowledge entry team/fees" in out
        code, _, err = _delete(capsys, "gone", "--hard", "--yes")
        assert code == 1 and "Knowledge entry not found." in err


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
        return httpx.Response(200, json={"revision": 1})

    with httpx.Client(transport=httpx.MockTransport(answer)) as client:
        monkeypatch.setattr(
            _control_plane_actions,
            "open_action_api",
            lambda args: CayuApi("http://testserver/ours", http=client),
        )
        code, _, err = _delete(capsys, "returns", "--hard", "--yes")
    assert code == 1 and "can't erase knowledge; deploy it with a newer Cayu" in err
    assert asked and all(path.startswith("/ours/api/") for path in asked), asked


def test_it_erases_the_recall_staged_with_it(database, capsys) -> None:  # noqa: F811
    async def stage() -> None:
        store = SQLiteAgentWorkContextStore(database)
        try:
            await _stage(store, "both", "returns", "other")
            await _stage(store, "one", "returns")
        finally:
            await store.close()

    asyncio.run(stage())
    target = ("returns", "--hard", "--sqlite", str(database))
    code, out, _ = _delete(capsys, *target, "--dry-run")
    assert code == 0 and "Recall deliveries staged" not in out
    assert (
        "2 unacknowledged recall delivery(s) staged with it, 1 of them with other entries too "
        "(a worker that claimed one may already hold a copy)"
    ) in out
    code, out, _ = _delete(capsys, *target, "--yes")
    assert code == 0 and "2 recall delivery(s) are erased from the store" in out

    # Staged since, from recall that was read before.
    async def late() -> None:
        store = SQLiteAgentWorkContextStore(database)
        try:
            await _stage(store, "late", "returns")
        finally:
            await store.close()

    asyncio.run(late())
    code, out, _ = _delete(capsys, *target, "--yes", "--json")
    result = json.loads(out)["result"]
    assert (code, result["entry_erased"], result["deliveries_erased"]) == (0, False, 1)
    code, out, err = _delete(capsys, *target, "--yes")
    assert (code, err) == (0, "") and "nothing was left" in out


@pytest.mark.parametrize("suffix", ["", "-wal"])
def test_the_output_is_never_another_database_or_a_file_of_one(database, capsys, suffix) -> None:  # noqa: F811
    other = database.with_name("other.db")
    other.write_bytes(database.read_bytes())
    output = Path(f"{other if not suffix else database}{suffix}")
    before = output.read_bytes() if output.exists() else None
    target = ("returns", "--hard", "--sqlite", str(database), "--yes")
    code, _, err = _delete(capsys, *target, "--output", str(output))
    assert code == 1 and "choose another file; nothing was erased." in err
    assert (output.read_bytes() if output.exists() else None) == before
    assert _entry(database, "returns") is not None
