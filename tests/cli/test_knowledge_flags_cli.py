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
    from cayu.cli import knowledge as knowledge_cli
    from cayu.cli._cloud_agent_api import CayuApi
    from cayu.cli._knowledge_readers import ApiKnowledgeReader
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

        # A local store is still read locally.
        open_flag_reader = _knowledge_flags._open_reader
        open_entry_reader = knowledge_cli.open_knowledge_reader

        async def open_reader(target):
            if target.store is not None:
                return await open_flag_reader(target)
            return _knowledge_flags._ApiFlagReader(
                CayuApi("http://testserver", http=client), source={"kind": "server"}
            )

        def open_knowledge_reader(target):
            if target.store is not None:
                return open_entry_reader(target)
            return ApiKnowledgeReader(
                CayuApi("http://testserver", http=client), source={"kind": "server"}
            )

        monkeypatch.setattr(_knowledge_flags, "_open_reader", open_reader)
        monkeypatch.setattr(knowledge_cli, "open_knowledge_reader", open_knowledge_reader)
        yield notices


def _settle(capsys, entry: str, *target: str) -> list[tuple]:
    """Confirm, show, edit and confirm again; what each step answered, for comparing."""

    steps: list[tuple] = []
    code, confirmed = _json(
        capsys,
        "confirm",
        entry,
        "--revision",
        "1",
        "--reason-code",
        "unused",
        "--reason",
        "Still asked weekly.",
        *target,
    )
    assert code == 0, confirmed
    result = confirmed["result"]
    (flag,) = result["flags"]
    assert flag["confirmed_reason"] == "Still asked weekly."
    assert flag["confirmed_by"] == result["confirmed_by"]
    steps.append(("confirm", result["revision"], result["replayed"], flag["reason"], flag["state"]))

    code, shown = _json(capsys, "show", entry, *target)
    assert code == 0
    assert shown["entry"]["last_confirmed_at"] == result["last_confirmed_at"]
    # The confirmation names the person who made it, locally and through the agent alike.
    assert shown["entry"]["last_confirmed_by"] == {
        "type": "user",
        "identity": result["confirmed_by"],
        "checks": [],
    }
    steps.append(("show", [(row["reason"], row["state"]) for row in shown["open_flags"]]))

    code, _ = _json(capsys, "edit", entry, "Returns within 60 days.", "--revision", "2", *target)
    steps.append(("stale edit", code))
    for attempt in ("edit", "edit again"):
        code, edited = _json(
            capsys, "edit", entry, "Returns within 60 days.", "--revision", "1", *target
        )
        assert code == 0, edited
        steps.append((attempt, edited["result"]["revision"], edited["result"]["replayed"]))

    code, _ = _json(capsys, "confirm", entry, "--revision", "1", *target)
    steps.append(("confirm the replaced revision", code))
    code, current = _json(capsys, "confirm", entry, "--revision", "2", *target)
    assert code == 0, current
    steps.append(("confirm unflagged", current["result"]["flags"], current["result"]["replayed"]))
    code, shown = _json(capsys, "show", entry, *target)
    assert shown["entry"]["last_confirmed_at"] == current["result"]["last_confirmed_at"]
    steps.append(("show", shown["open_flags"]))
    code, listed = _json(capsys, "flags", "show", entry, *target)
    steps.append(("flags", sorted((row["reason"], row["state"]) for row in listed["flags"])))
    return steps


def test_confirm_and_edit_answer_alike_on_a_local_store_and_a_running_agent(
    tmp_path: Path, agent, capsys
) -> None:
    database = tmp_path / "local.db"

    async def seed() -> None:
        store = SQLiteKnowledgeStore(database, access_scope=SCOPE)
        notices = SQLiteNoticeStore(database)
        try:
            await store.create_entry(
                KnowledgeEntry(id="returns", title="Returns", text="Returns within 30 days.")
            )
            await raise_knowledge_flag(notices, _ref("returns"), "sku_discontinued", "Retired")
            await raise_knowledge_flag(notices, _ref("returns"), "unused", "Not used lately")
        finally:
            await notices.close()
            await store.close()

    asyncio.run(seed())
    local = _settle(capsys, "returns", "--sqlite", str(database))

    code, added = _json(capsys, "add", "Returns within 30 days.", "--title", "Returns")
    assert code == 0
    entry = added["result"]["entry_id"]
    asyncio.run(raise_knowledge_flag(agent, _ref(entry), "sku_discontinued", "Retired"))
    asyncio.run(raise_knowledge_flag(agent, _ref(entry), "unused", "Not used lately"))
    served = _settle(capsys, entry, "--server-url", "http://localhost")

    assert local == served
    assert local == [
        ("confirm", 1, False, "unused", "confirmed"),
        ("show", [("sku_discontinued", "open")]),
        ("stale edit", 1),
        ("edit", 2, False),
        ("edit again", 2, True),
        ("confirm the replaced revision", 1),
        ("confirm unflagged", [], False),
        ("show", []),
        ("flags", [("sku_discontinued", "edited"), ("unused", "edited")]),
    ]


def test_a_local_confirmation_is_recorded_as_the_person_running_it(
    database: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr("getpass.getuser", lambda: "ada")
    target = ("--sqlite", str(database))
    code, confirmed = _json(capsys, "confirm", "returns", "--revision", "1", *target)
    assert code == 0, confirmed
    assert confirmed["result"]["confirmed_by"] == "local:ada"
    assert confirmed["result"]["flags"][0]["confirmed_by"] == "local:ada"
    code, refused = _json(capsys, "confirm", "winter-sale", "--revision", "2", *target)
    assert code == 1 and refused["error"]["category"] == "conflict"
    code, missing = _json(capsys, "confirm", "absent", "--revision", "1", *target)
    assert code == 1 and missing["error"]["category"] == "not_found"
    both = ("--server-url", "http://localhost")
    code, mixed = _json(capsys, "confirm", "returns", "--revision", "1", *target, *both)
    assert code == 1 and "can't be combined" in mixed["error"]["message"]

    assert main(["knowledge", "show", "catalog", *target]) == 0
    out = capsys.readouterr().out
    assert "open_flags" in out and "unused" in out
    # Never confirmed: no one is named.
    assert "last_confirmed_by" not in out
    assert main(["knowledge", "show", "returns", *target]) == 0
    shown = capsys.readouterr().out
    assert "last_confirmed_by" in shown and "local:ada (user)" in shown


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


def test_flags_show_leads_from_a_flag_to_the_correction_a_check_proposed(
    database: Path, capsys
) -> None:
    from datetime import UTC, datetime

    from cayu.knowledge.checks import KnowledgeCorrection, scoped_knowledge_reader
    from cayu.knowledge.corrections import knowledge_correction_id, propose_knowledge_correction
    from cayu.knowledge.maintenance import KnowledgeContradictionEvidence

    async def propose() -> None:
        store = SQLiteKnowledgeStore(database, access_scope=SCOPE)
        try:
            entry = await store.get_entry("returns", access_scope=SCOPE)
            assert await propose_knowledge_correction(
                scoped_knowledge_reader(store, SCOPE),
                entry,
                KnowledgeCorrection(text="Returns within 60 days."),
                reason="sku_discontinued",
                check_id="catalog-rows",
                evidence=KnowledgeContradictionEvidence(
                    source="product-catalog", summary="The returns row now says 60 days."
                ),
                at=datetime.now(UTC),
            )
        finally:
            await store.close()

    asyncio.run(propose())
    proposal = knowledge_correction_id(_ref("returns"), "sku_discontinued")
    target = ("--sqlite", str(database))
    code, shown = _json(capsys, "flags", "show", "returns", *target)
    assert code == 0
    assert [row["correction"] for row in shown["flags"]] == [
        {"entry_id": proposal, "state": "pending"}
    ]
    assert main(["knowledge", "flags", "show", "returns", *target]) == 0
    out = capsys.readouterr().out
    assert f"A check proposed a correction, {proposal}, which waits for review" in out
    assert f"cayu knowledge show {proposal}" in out
    assert main(["knowledge", "show", proposal, *target]) == 0
    out = capsys.readouterr().out
    assert "corrects" in out and "returns revision 1" in out
    assert "The returns row now says 60 days." in out
    assert "Returns within 60 days." in out


@pytest.mark.parametrize(
    "statuses",
    [
        (KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING),
        (KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING, KnowledgeStatus.ARCHIVED),
    ],
)
def test_keep_and_drop_of_a_proposed_correction_against_a_running_agent(
    monkeypatch, capsys, statuses
) -> None:
    from datetime import UTC, datetime

    from fastapi.testclient import TestClient

    from cayu import CayuApp
    from cayu.cli import _control_plane_actions
    from cayu.cli._cloud_agent_api import CayuApi
    from cayu.knowledge.checks import KnowledgeCorrection, scoped_knowledge_reader
    from cayu.knowledge.corrections import knowledge_correction_id, propose_knowledge_correction
    from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
    from cayu.server import ServerConfig, create_server
    from cayu.storage.memory import InMemoryKnowledgeStore

    store = InMemoryKnowledgeStore()

    async def seed() -> None:
        for entry_id in ("returns", "refunds"):
            await store.create_entry(
                KnowledgeEntry(id=entry_id, text=f"{entry_id}: 30 days."), access_scope=SCOPE
            )
            entry = await store.get_entry(entry_id, access_scope=SCOPE)
            await propose_knowledge_correction(
                scoped_knowledge_reader(store, SCOPE),
                entry,
                KnowledgeCorrection(text=f"{entry_id}: 60 days."),
                reason="policy_changed",
                check_id="policy-pages",
                evidence=KnowledgeContradictionEvidence(source="policy", summary="Now 60."),
                at=datetime.now(UTC),
            )

    asyncio.run(seed())
    scope = KnowledgeAccessScope(allow_all_namespaces=True, allowed_statuses=list(statuses))
    app = CayuApp(knowledge_store=store, knowledge_access_scope=scope, enable_logging=False)
    kept = knowledge_correction_id(_ref("returns"), "policy_changed")
    dropped = knowledge_correction_id(_ref("refunds"), "policy_changed")
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        monkeypatch.setattr(
            _control_plane_actions,
            "open_action_api",
            lambda args: CayuApi("http://testserver", http=client),
        )
        target = ("--server-url", "http://localhost")
        for _ in range(2):  # the first keep, then its replay under the same operation id
            code, answer = _json(capsys, "keep", kept, "--operation-id", "keep-1", *target)
            assert code == 0, answer
            result = answer["result"]
            assert (result["entry_id"], result["revision"], result["status"]) == (
                "returns",
                2,
                "active",
            )
            assert result["kept_correction"] == kept
        for _ in range(2):
            code, answer = _json(capsys, "drop", dropped, "--operation-id", "drop-1", *target)
            assert code == 0, answer
            assert (answer["result"]["entry_id"], answer["result"]["status"]) == (
                dropped,
                "archived",
            )
    current = asyncio.run(store.get_entry("returns", access_scope=SCOPE))
    assert (current.revision, current.text) == (2, "returns: 60 days.")
    assert asyncio.run(store.get_entry("refunds", access_scope=SCOPE)).revision == 1
