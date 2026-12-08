"""`cayu knowledge flags`, `confirm` and `edit`, on a local store and on a running agent."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from cayu.cli import main
from cayu.knowledge.flags import raise_knowledge_flag
from cayu.knowledge.records import KnowledgeEntry, KnowledgeRevisionRef, KnowledgeStatus
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.storage import SQLiteKnowledgeStore
from cayu.storage.notices_sqlite import SQLiteNoticeStore

SCOPE = KnowledgeAccessScope.privileged()


def _ref(entry_id: str, revision: int = 1) -> KnowledgeRevisionRef:
    return KnowledgeRevisionRef(entry_id=entry_id, revision=revision)


@pytest.fixture
def database(tmp_path: Path) -> Path:
    path = tmp_path / "app.db"

    async def seed() -> None:
        store = SQLiteKnowledgeStore(path, access_scope=SCOPE)
        notices = SQLiteNoticeStore(path)
        try:
            for entry_id, namespace, title, text in (
                ("returns", "support", "Returns policy", "Returns within 30 days."),
                ("winter-sale", "support", "Winter sale", "Winter sale ends January 31."),
                ("catalog", "catalog", None, "Item 4411 ships in blue."),
            ):
                await store.create_entry(
                    KnowledgeEntry(id=entry_id, namespace=namespace, title=title, text=text)
                )
            await raise_knowledge_flag(
                notices, _ref("returns"), "sku_discontinued", "Names a retired product"
            )
            await raise_knowledge_flag(
                notices, _ref("winter-sale"), "expired", "Sale has ended", text="It ended."
            )
            await raise_knowledge_flag(notices, _ref("catalog"), "unused", "Not used lately")
            await store.transition_entry_status(
                "winter-sale",
                expected_revision=1,
                access_scope=SCOPE,
                from_status=KnowledgeStatus.ACTIVE,
                to_status=KnowledgeStatus.ARCHIVED,
            )
        finally:
            await notices.close()
            await store.close()

    asyncio.run(seed())
    return path


def _json(capsys, *args: str) -> tuple[int, dict]:
    code = main(["knowledge", *args, "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_flags_list_summary_and_show_read_a_local_store(database: Path, capsys) -> None:
    target = ("--sqlite", str(database))
    code, listed = _json(capsys, "flags", "list", *target)
    assert code == 0
    assert listed["source"] == {"kind": "sqlite", "path": str(database)}
    # The archived entry's flag reads as settled although its notice is still open.
    assert [(row["entry_id"], row["state"]) for row in listed["flags"]] == [
        ("returns", "open"),
        ("catalog", "open"),
    ]
    code, narrowed = _json(capsys, "flags", "list", "--namespace", "catalog", *target)
    assert [row["entry_id"] for row in narrowed["flags"]] == ["catalog"]
    code, by_reason = _json(capsys, "flags", "list", "--reason-code", "expired", *target)
    assert by_reason["flags"] == []
    code, settled = _json(capsys, "flags", "list", "--include-settled", *target)
    assert {(row["entry_id"], row["state"]) for row in settled["flags"]} >= {
        ("winter-sale", "archived")
    }

    code, summary = _json(capsys, "flags", "summary", *target)
    assert code == 0
    assert (summary["open"], summary["confirmed"], summary["settled_unresolved"]) == (2, 0, 1)
    assert summary["oldest_open_raised_at"] == listed["flags"][0]["raised_at"]
    assert summary["complete"] is True

    code, shown = _json(capsys, "flags", "show", "winter-sale", *target)
    assert code == 0
    assert shown["current_revision"] == 2
    (flag,) = shown["flags"]
    assert (flag["state"], flag["text"]) == ("archived", "It ended.")
    views = {view["revision"]: view for view in shown["revisions"]}
    assert views[1]["text"] == "Winter sale ends January 31."
    assert views[2]["status"] == "archived"

    assert main(["knowledge", "flags", "show", "winter-sale", *target]) == 0
    out = capsys.readouterr().out
    assert "This flag is about revision 1; the entry is now at revision 2" in out
    assert "Winter sale ends January 31." in out

    assert main(["knowledge", "flags", "list", *target]) == 0
    assert "sku_discontinued" in capsys.readouterr().out
    code, missing = _json(capsys, "flags", "show", "absent", *target)
    assert code == 1
    assert "not found" in missing["error"]["message"]


@pytest.fixture
def agent(monkeypatch):
    """A running agent with a notice store, which the CLI reaches over its API."""

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from cayu import CayuApp
    from cayu.cli import _control_plane_actions, _knowledge_flags
    from cayu.cli._cloud_agent_api import CayuApi
    from cayu.notices import InMemoryNoticeStore
    from cayu.server import ServerConfig, create_server
    from cayu.storage.memory import InMemoryKnowledgeStore

    notices = InMemoryNoticeStore()
    app = CayuApp(
        knowledge_store=InMemoryKnowledgeStore(access_scope=SCOPE),
        knowledge_access_scope=SCOPE,
        notice_store=notices,
        enable_logging=False,
    )
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        monkeypatch.setattr(
            _control_plane_actions,
            "open_action_api",
            lambda args: CayuApi("http://testserver", http=client),
        )

        async def open_reader(target):
            return _knowledge_flags._ApiFlagReader(
                CayuApi("http://testserver", http=client), source={"kind": "server"}
            )

        monkeypatch.setattr(_knowledge_flags, "_open_reader", open_reader)
        yield notices


def test_confirm_and_edit_settle_flags_on_a_running_agent(agent, capsys) -> None:
    code, added = _json(capsys, "add", "Returns within 30 days.", "--title", "Returns")
    assert code == 0
    entry = added["result"]["entry_id"]
    asyncio.run(raise_knowledge_flag(agent, _ref(entry), "sku_discontinued", "Retired product"))
    asyncio.run(raise_knowledge_flag(agent, _ref(entry), "unused", "Not used lately"))
    server = ("--server-url", "http://localhost")

    code, confirmed = _json(
        capsys, "confirm", entry, "--reason-code", "unused", "--reason", "Still asked weekly."
    )
    assert code == 0
    (flag,) = confirmed["result"]["flags"]
    assert (flag["reason"], flag["state"]) == ("unused", "confirmed")
    assert flag["confirmed_reason"] == "Still asked weekly."
    code, listed = _json(capsys, "flags", "list", *server)
    assert [row["reason"] for row in listed["flags"]] == ["sku_discontinued"]
    code, summary = _json(capsys, "flags", "summary", *server)
    assert (summary["open"], summary["confirmed"]) == (1, 1)

    code, stale = _json(capsys, "edit", entry, "Returns within 60 days.", "--revision", "2")
    assert code == 1
    assert "HTTP 409" in stale["error"]["message"]
    code, edited = _json(capsys, "edit", entry, "Returns within 60 days.", "--revision", "1")
    assert code == 0
    assert (edited["result"]["revision"], edited["result"]["replayed"]) == (2, False)
    code, again = _json(capsys, "edit", entry, "Returns within 60 days.", "--revision", "1")
    assert code == 0 and again["result"]["replayed"] is True

    code, listed = _json(capsys, "flags", "list", *server)
    assert listed["flags"] == []
    code, shown = _json(capsys, "flags", "show", entry, *server)
    assert {row["state"] for row in shown["flags"]} == {"edited"}
    assert [view["text"] for view in shown["revisions"]] == [
        "Returns within 30 days.",
        "Returns within 60 days.",
    ]
    code, refused = _json(capsys, "confirm", entry)
    assert code == 1
    assert "HTTP 404" in refused["error"]["message"]


def test_flag_commands_say_when_the_agent_keeps_no_flags(monkeypatch, capsys) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from cayu import CayuApp
    from cayu.cli import _knowledge_flags
    from cayu.cli._cloud_agent_api import CayuApi
    from cayu.server import ServerConfig, create_server
    from cayu.storage.memory import InMemoryKnowledgeStore

    app = CayuApp(
        knowledge_store=InMemoryKnowledgeStore(access_scope=SCOPE),
        knowledge_access_scope=SCOPE,
        enable_logging=False,
    )
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:

        async def open_reader(target):
            # A fresh client each time, as each command opens one.
            return _knowledge_flags._ApiFlagReader(
                CayuApi("http://testserver", http=client), source={"kind": "server"}
            )

        monkeypatch.setattr(_knowledge_flags, "_open_reader", open_reader)
        for command in (["flags", "list"], ["flags", "summary"], ["flags", "show", "returns"]):
            code, out = _json(capsys, *command, "--server-url", "http://localhost")
            assert code == 1, command
            assert "keeps no knowledge flags" in out["error"]["message"], (command, out)


def test_edit_refuses_an_output_that_is_its_input_and_keeps_the_input(tmp_path, capsys) -> None:
    text = tmp_path / "entry.md"
    text.write_text("Returns within 60 days.\n", encoding="utf-8")
    code = main(
        [
            "knowledge",
            "edit",
            "returns",
            "--revision",
            "1",
            "--file",
            str(text),
            "--output",
            str(text),
            "--json",
        ]
    )
    assert code == 1
    assert "output must not refer to an input file" in capsys.readouterr().err
    assert text.read_text(encoding="utf-8") == "Returns within 60 days.\n"
