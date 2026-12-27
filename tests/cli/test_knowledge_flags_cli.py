"""`cayu knowledge flags`, `confirm` and `edit`, on a local store and on a running agent."""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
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
    from cayu.notices import InMemoryNoticeStore

    notices = InMemoryNoticeStore()
    with _serve(monkeypatch, notices):
        yield notices


@contextmanager
def _serve(monkeypatch, notices, **app_options):
    """Serve an agent with these options; the CLI reaches it over its API."""

    from fastapi.testclient import TestClient

    from cayu import CayuApp
    from cayu.cli import _control_plane_actions, _knowledge_flags
    from cayu.cli import knowledge as knowledge_cli
    from cayu.cli._cloud_agent_api import CayuApi
    from cayu.cli._knowledge_readers import ApiKnowledgeReader
    from cayu.server import ServerConfig, create_server
    from cayu.storage.memory import InMemoryKnowledgeStore

    app = CayuApp(
        knowledge_store=InMemoryKnowledgeStore(access_scope=SCOPE),
        knowledge_access_scope=SCOPE,
        notice_store=notices,
        enable_logging=False,
        **app_options,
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
        yield app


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


@pytest.mark.parametrize("archived", [False, True])
def test_keep_of_a_proposed_retirement_against_a_running_agent(
    monkeypatch, capsys, archived
) -> None:
    from fastapi.testclient import TestClient
    from tests.core.test_knowledge_change_tools import _call, _tools
    from tests.core.test_knowledge_flag_tool import (
        _OLD,
        _SEARCH,
        NAMESPACE,
        WINDOW,
        Script,
        _session,
    )
    from tests.core.test_knowledge_flag_tool import _app as agent_app

    from cayu import CayuApp
    from cayu.cli import _control_plane_actions
    from cayu.cli._cloud_agent_api import CayuApi
    from cayu.knowledge.corrections import knowledge_correction_id
    from cayu.notices import InMemoryNoticeStore
    from cayu.server import ServerConfig, create_server
    from cayu.storage.memory import InMemoryKnowledgeStore

    store = InMemoryKnowledgeStore()

    async def seed() -> None:
        await store.create_entry(
            KnowledgeEntry(id=WINDOW.entry_id, namespace=NAMESPACE, text=_OLD), access_scope=SCOPE
        )
        script = Script()
        app = agent_app(store, InMemoryNoticeStore(), script, _tools()["retire"])
        try:
            _, made = await _session(app, script, "told", [_SEARCH, _call("retire")])
            assert made.structured["outcome"] == "proposed"
        finally:
            await app.aclose()

    asyncio.run(seed())
    statuses = [KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING]
    scope = KnowledgeAccessScope(
        allow_all_namespaces=True,
        allowed_statuses=[*statuses, KnowledgeStatus.ARCHIVED] if archived else statuses,
    )
    app = CayuApp(knowledge_store=store, knowledge_access_scope=scope, enable_logging=False)
    proposal = knowledge_correction_id(WINDOW, "retire")
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        monkeypatch.setattr(
            _control_plane_actions,
            "open_action_api",
            lambda args: CayuApi("http://testserver", http=client),
        )
        target = ("--server-url", "http://localhost")
        for _ in range(2):  # the keep, then its replay under the same operation id
            code, answer = _json(capsys, "keep", proposal, "--operation-id", "keep-1", *target)
            assert code == 0, answer
            result = answer["result"]
            assert (result["entry_id"], result["revision"], result["status"]) == (
                WINDOW.entry_id,
                2,
                "archived",
            )
            assert result["kept_correction"] == proposal


def _edit(capsys, entry: str, revision: int, *args: str) -> tuple[int, dict]:
    # The text, when given, comes right after the entry id: argparse before Python 3.12.7
    # refuses an optional positional given after options.
    return _json(capsys, "edit", entry, *args, "--revision", str(revision))


def test_edit_changes_kind_and_metadata_alike_on_a_local_store_and_a_running_agent(
    database: Path, agent, capsys
) -> None:
    def steps(entry: str, *target: str) -> list[tuple]:
        answered: list[tuple] = []
        change = ("--kind", "price_list", "--metadata", "recheck=never", *target)
        # The open flag on revision 1 first: an edit that keeps the text would settle it.
        code, refused = _edit(capsys, entry, 1, *change)
        answered.append(("flagged", code, "has an open flag" in refused["error"]["message"]))
        code, _ = _json(capsys, "confirm", entry, "--revision", "1", *target)
        assert code == 0
        for attempt in ("edit", "edit again"):
            code, edited = _edit(capsys, entry, 1, *change)
            assert code == 0, edited
            result = edited["result"]
            answered.append(
                (
                    attempt,
                    result["revision"],
                    result["replayed"],
                    result["kind"],
                    result["metadata"],
                )
            )
        code, shown = _json(capsys, "show", entry, *target)
        metadata = shown["entry"]["metadata"]
        answered.append(("show", shown["entry"]["kind"], metadata.get("recheck")))
        code, removed = _edit(capsys, entry, 2, "--remove-metadata", "recheck", *target)
        assert code == 0, removed
        answered.append(
            ("remove", removed["result"]["metadata"], removed["result"]["removed_metadata"])
        )
        for refused_args in (
            ("--metadata", "cayu:revision_edit=x"),
            ("--remove-metadata", "session_id"),
            ("--kind", "faq", "--title", "Stale"),
        ):
            revision = 1 if "--title" in refused_args else 3
            code, refused = _edit(capsys, entry, revision, *refused_args, *target)
            answered.append(("refused", code, "message" in refused["error"]))
        code, _ = _edit(capsys, entry, 3, "--metadata", "a=b", *target)
        assert code == 0
        # An edit the entry already has succeeds unchanged, and says which parts it has.
        for unchanged in (
            ("--kind", "price_list"),
            ("--remove-metadata", "absent"),
            ("Returns within 30 days.",),
            ("Returns within 30 days.", "--kind", "price_list", "--metadata", "a=b"),
            ("--title", "Returns policy", "--remove-metadata", "absent"),
        ):
            code = main(["knowledge", "edit", entry, *unchanged, "--revision", "4", *target])
            out, err = capsys.readouterr()
            result = json.loads(out)["result"]
            note = err.replace(entry, "ENTRY")
            answered.append(("unchanged", code, result["changed"], result["revision"], note))
        code, shown = _json(capsys, "show", entry, *target)
        answered.append(("still", shown["entry"]["revision"]))
        return answered

    local = steps("returns", "--sqlite", str(database))
    code, added = _json(capsys, "add", "Returns within 30 days.", "--title", "Returns policy")
    assert code == 0
    asyncio.run(
        raise_knowledge_flag(
            agent, _ref(added["result"]["entry_id"]), "sku_discontinued", "Names a retired product"
        )
    )
    served = steps(added["result"]["entry_id"], "--server-url", "http://localhost")

    assert local == served
    assert local == [
        ("flagged", 1, True),
        ("edit", 2, False, "price_list", {"recheck": "never"}),
        ("edit again", 2, True, "price_list", {"recheck": "never"}),
        ("show", "price_list", "never"),
        ("remove", {}, ["recheck"]),
        ("refused", 1, True),
        ("refused", 1, True),
        ("refused", 1, True),
        *[
            (
                "unchanged",
                0,
                False,
                4,
                f"No change: entry ENTRY already has this {parts}. No new revision was made.\n",
            )
            for parts in (
                "kind",
                "metadata",
                "text",
                "text, kind and metadata",
                "title and metadata",
            )
        ],
        ("still", 4),
    ]


def test_a_sensitive_looking_metadata_key_is_set_and_removed_alike_everywhere(
    database: Path, agent, capsys
) -> None:
    def steps(entry: str, *target: str) -> list[tuple]:
        answered: list[tuple] = []
        for revision, change in (
            (1, ("--metadata", "token=not-a-real-value")),
            (1, ("--metadata", "token=not-a-real-value")),
            (2, ("--remove-metadata", "token")),
            (2, ("--remove-metadata", "token")),
        ):
            code, edited = _edit(capsys, entry, revision, *change, *target)
            assert code == 0, edited
            result = edited["result"]
            answered.append(
                (
                    result["revision"],
                    result["replayed"],
                    sorted(result["metadata"]),
                    result["removed_metadata"],
                )
            )
        return answered

    # Settle the fixture's open flag, which an edit that keeps the text would refuse.
    assert _json(capsys, "confirm", "returns", "--revision", "1", "--sqlite", str(database))[0] == 0
    local = steps("returns", "--sqlite", str(database))
    code, added = _json(capsys, "add", "Returns within 30 days.")
    assert code == 0
    served = steps(added["result"]["entry_id"], "--server-url", "http://localhost")

    assert (
        local
        == served
        == [
            (2, False, ["token"], []),
            (2, True, ["token"], []),
            (3, False, [], ["token"]),
            (3, True, [], ["token"]),
        ]
    )


def test_edit_needs_something_to_change_and_one_answer_per_key(capsys) -> None:
    for args, said in (
        ((), "Give what to change"),
        (("--metadata", "a=1", "--metadata", "a=2"), "names 'a' twice"),
        (("--metadata", "a=1", "--remove-metadata", "a"), "both name 'a'"),
    ):
        code, out = _edit(capsys, "returns", 1, *args, "--server-url", "http://localhost")
        assert code == 1
        assert said in out["error"]["message"], out


def test_show_through_an_agent_says_which_checks_apply_and_whether_it_is_exempt(
    database: Path, monkeypatch, capsys
) -> None:
    pytest.importorskip("fastapi")
    from cayu.knowledge.checks import KnowledgeCheck, KnowledgeChecks, KnowledgeCheckVerdict
    from cayu.notices import InMemoryNoticeStore

    async def still_correct(subject):
        return KnowledgeCheckVerdict.still_correct()

    checks = KnowledgeChecks(
        [
            KnowledgeCheck(
                id="catalog",
                title="Product still listed",
                reasons=frozenset({"sku_discontinued"}),
                run=still_correct,
                without_basis=True,
                # Kept off at use, as the guide says one check alone is.
                applies=lambda subject: subject.trigger != "at_use",
            ),
            KnowledgeCheck(
                id="faq_only",
                reasons=frozenset({"faq_stale"}),
                run=still_correct,
                entry_kinds=frozenset({"faq"}),
            ),
        ],
        exempt=lambda entry: entry.metadata.get("recheck") == "never",
        exempt_at_use=lambda entry: entry.kind == "price_list",
    )
    server = ("--server-url", "http://localhost")
    with _serve(monkeypatch, InMemoryNoticeStore(), knowledge_checks=checks):
        code, added = _json(capsys, "add", "Returns within 30 days.")
        assert code == 0
        entry = added["result"]["entry_id"]

        def standing() -> tuple:
            code, shown = _json(capsys, "show", entry, *server)
            assert code == 0, shown
            found = shown["checks"]
            assert "checks" not in shown["entry"]
            return (
                found["exempt"],
                found["exempt_at_use"],
                [(check["id"], check["triggers"]) for check in found["applying"]],
            )

        catalog = ("catalog", ["scheduled", "on_change"])
        assert standing() == (False, False, [catalog])
        assert _edit(capsys, entry, 1, "--kind", "price_list", *server)[0] == 0
        assert standing() == (False, True, [catalog])
        assert _edit(capsys, entry, 2, "--metadata", "recheck=never", *server)[0] == 0
        assert standing() == (True, False, [catalog])

        assert main(["knowledge", "show", entry, *server]) == 0
        out = capsys.readouterr().out
        assert "exempt: no registered check runs on it" in out
        assert "catalog Product still listed (scheduled, on_change)" in out

    # A local store has no application to ask, and says so.
    code, shown = _json(capsys, "show", "returns", "--sqlite", str(database))
    assert code == 0
    assert shown["checks"]["available"] is False
    assert "no running application" in shown["checks"]["reason"]
    assert main(["knowledge", "show", "returns", "--sqlite", str(database)]) == 0
    assert "no running application" in capsys.readouterr().out


@pytest.mark.parametrize(
    "change",
    [("--kind", "faq"), ("New text.", "--metadata", "a=b"), ("--title", "Returns")],
)
def test_an_older_agent_refusing_an_edit_it_cannot_make_says_it_may_be_older(
    monkeypatch, capsys, change
) -> None:
    pytest.importorskip("fastapi")
    from pydantic import Field, StrictInt, StrictStr

    from cayu.notices import InMemoryNoticeStore
    from cayu.server import _knowledge_flags as server_flags
    from cayu.server.contracts import ApiBaseModel

    class ReviseKnowledgeRequest(ApiBaseModel):
        """The request model before kind and metadata edits: text required, no extras."""

        text: StrictStr = Field(min_length=1)
        expected_revision: StrictInt = Field(ge=1)
        title: StrictStr | None = None

    monkeypatch.setattr(server_flags, "ReviseKnowledgeRequest", ReviseKnowledgeRequest)
    with _serve(monkeypatch, InMemoryNoticeStore()) as app:
        code, added = _json(capsys, "add", "Returns within 30 days.")
        assert code == 0
        entry = added["result"]["entry_id"]
        code, out = _edit(capsys, entry, 1, *change, "--server-url", "http://localhost")
        assert code == 1
        error = out["error"]
        assert (error["category"], error["status_code"]) == ("request_rejected", 422)
        # The server's own refusal, then what it may mean.
        assert error["detail"].startswith("Invalid control-plane request.")
        assert "may run a Cayu whose `cayu knowledge edit` needs new text" in error["message"]
        current = asyncio.run(app.knowledge_store.get_entry(entry, access_scope=SCOPE))
        assert current is not None and current.revision == 1


_DATE_AND_BASIS = (
    ("--valid-until", "2099-01-01T00:00:00Z"),
    ("--remove-valid-until",),
    ("New text.", "--basis", "file", "a.md"),
)


@pytest.mark.parametrize("change", _DATE_AND_BASIS, ids=["date", "no-date", "basis"])
def test_an_agent_without_date_edits_is_said_to_be_older(monkeypatch, capsys, change) -> None:
    pytest.importorskip("fastapi")
    from pydantic import create_model

    from cayu.notices import InMemoryNoticeStore
    from cayu.server import _knowledge_flags as server_flags
    from cayu.server.contracts import ApiBaseModel

    current = server_flags.ReviseKnowledgeRequest
    older = create_model(
        "ReviseKnowledgeRequest",
        __base__=ApiBaseModel,
        **{
            name: (field.annotation, field)
            for name, field in current.model_fields.items()
            if name not in {"basis", "valid_until", "remove_valid_until"}
        },
    )
    monkeypatch.setattr(server_flags, "ReviseKnowledgeRequest", older)
    with _serve(monkeypatch, InMemoryNoticeStore()):
        entry = _json(capsys, "add", "Returns within 30 days.")[1]["result"]["entry_id"]
        code, out = _edit(capsys, entry, 1, *change, "--server-url", "http://localhost")
        assert code == 1
        assert out["error"]["status_code"] == 422
        assert "can't change the basis or the valid-until date" in out["error"]["message"]


@pytest.mark.parametrize("change", _DATE_AND_BASIS, ids=["date", "no-date", "basis"])
@pytest.mark.parametrize("dropped", ["left out", "another"])
def test_a_receipt_without_the_date_or_basis_sent_is_not_taken_for_the_edit(
    monkeypatch, capsys, change, dropped
) -> None:
    from cayu.cli import _control_plane_actions

    class Api:
        description = "The agent"

        def mutate(self, path, body, *, resource):
            receipt = {
                "entry_id": "returns",
                "revision": 2,
                "previous_revision": 1,
                "replayed": False,
                "changed": True,
            }
            if dropped == "another":
                receipt |= {"valid_until": "2020-01-01T00:00:00+00:00", "basis": []}
            return receipt

        def close(self) -> None: ...

    monkeypatch.setattr(_control_plane_actions, "open_action_api", lambda args: Api())
    code, out = _edit(capsys, "returns", 1, *change)
    assert code == 1
    assert "outcome is unknown" in out["error"]["message"]


@pytest.mark.parametrize(
    ("answered", "taken"),
    [
        ("2099-01-01T00:00:00Z", True),
        ("2099-01-01T00:00:00+00:00", True),
        ("2099-01-01T05:00:00+05:00", True),
        ("2099-01-01T00:00:00+05:00", False),
        ("2099-01-01T00:00:00", False),
        (None, False),
    ],
)
def test_the_date_in_a_receipt_is_compared_as_an_instant(
    monkeypatch, capsys, answered, taken
) -> None:
    from cayu.cli import _control_plane_actions

    class Api:
        description = "The agent"

        def mutate(self, path, body, *, resource):
            return {
                "entry_id": "returns",
                "revision": 2,
                "previous_revision": 1,
                "replayed": False,
                "changed": True,
                "valid_until": answered,
            }

        def ensure_safe_output(self, value) -> None: ...

        def close(self) -> None: ...

    monkeypatch.setattr(_control_plane_actions, "open_action_api", lambda args: Api())
    code, out = _edit(capsys, "returns", 1, "--valid-until", "2099-01-01T00:00:00Z")
    assert code == (0 if taken else 1), out
    if not taken:
        assert "outcome is unknown" in out["error"]["message"]


def test_too_many_sources_are_refused_before_anything_is_sent(monkeypatch, capsys) -> None:
    from cayu.cli import _control_plane_actions

    def reached(args):
        raise AssertionError("The command reached for the agent.")

    monkeypatch.setattr(_control_plane_actions, "open_action_api", reached)
    sources = [part for n in range(65) for part in ("--basis", "file", f"{n}.md")]
    code, out = _edit(capsys, "returns", 1, *sources)
    assert code == 1
    assert out["error"]["message"] == "--basis can be given at most 64 times, not 65."


def test_a_local_edit_resolves_the_question_on_the_revision_it_leaves(
    database: Path, capsys
) -> None:
    from cayu.knowledge.checks import RECHECK_CANNOT_TELL_REASON
    from cayu.knowledge.flags import knowledge_flag_key

    async def statuses(ask: bool) -> list[str]:
        notices = SQLiteNoticeStore(database)
        try:
            if ask:
                await raise_knowledge_flag(
                    notices, _ref("returns"), RECHECK_CANNOT_TELL_REASON, "?"
                )
            reasons = (RECHECK_CANNOT_TELL_REASON, "sku_discontinued")
            keys = [knowledge_flag_key(_ref("returns"), reason) for reason in reasons]
            return [(await notices.get_notice(key)).status for key in keys]
        finally:
            await notices.close()

    assert asyncio.run(statuses(True)) == ["open", "open"]
    target = ("--revision", "1", "--sqlite", str(database))
    code, edited = _json(capsys, "edit", "returns", "Returns within 60 days.", *target)
    assert code == 0, edited
    # Resolved in the store, which a worker's reconcile reads; the other reason's stays.
    assert asyncio.run(statuses(False)) == ["resolved", "open"]


def test_a_file_that_adds_only_a_final_newline_is_no_new_text(
    tmp_path: Path, database: Path, agent, capsys
) -> None:
    text = tmp_path / "entry.md"
    text.write_bytes(b"Returns within 30 days.\r\n")

    def steps(entry: str, *target: str) -> list[tuple]:
        given = ("--file", str(text), *target)
        code, alone = _edit(capsys, entry, 1, *given)
        answered = [("alone", code, alone["result"]["changed"], alone["result"]["revision"])]
        code, refused = _edit(capsys, entry, 1, *given, "--title", "Returns")
        answered.append(("flagged", code, "has an open flag" in refused["error"]["message"]))
        code, _ = _json(capsys, "confirm", entry, "--revision", "1", *target)
        assert code == 0
        code, titled = _edit(capsys, entry, 1, *given, "--title", "Returns")
        answered.append(("titled", code, titled["result"]["revision"]))
        code, shown = _json(capsys, "show", entry, *target)
        answered.append(("show", shown["entry"]["text"], shown["entry"]["last_confirmed_by"]))
        return answered

    local = steps("returns", "--sqlite", str(database))
    code, added = _json(capsys, "add", "Returns within 30 days.", "--title", "Returns policy")
    assert code == 0
    entry = added["result"]["entry_id"]
    asyncio.run(raise_knowledge_flag(agent, _ref(entry), "sku_discontinued", "Retired"))
    served = steps(entry, "--server-url", "http://localhost")
    assert local == served
    assert local == [
        ("alone", 0, False, 1),
        ("flagged", 1, True),
        ("titled", 0, 2),
        ("show", "Returns within 30 days.", None),
    ]
