"""Knowledge outcomes over HTTP and the CLI: report rejected work, then list it."""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")
from fastapi.testclient import TestClient

from cayu import CayuApp, Event, EventType, Message, RunRequest
from cayu.cli import main
from cayu.notices import InMemoryNoticeStore
from cayu.server import ServerConfig, create_server
from cayu.sessions.records import SessionIdentity
from cayu.storage.memory import InMemoryKnowledgeStore, KnowledgeAccessScope
from cayu.storage.sqlite import SQLiteSessionStore

_SCOPE = KnowledgeAccessScope.privileged()


def _app(sessions=None) -> CayuApp:
    return CayuApp(
        session_store=sessions,
        knowledge_store=InMemoryKnowledgeStore(access_scope=_SCOPE),
        knowledge_access_scope=_SCOPE,
        notice_store=InMemoryNoticeStore(),
        enable_logging=False,
    )


async def _session(store, session_id: str) -> None:
    await store.create(
        RunRequest(
            session_id=session_id, agent_name="pricing", messages=[Message.text("user", "hi")]
        ),
        identity=SessionIdentity(provider_name="scripted", model="model"),
    )


def test_an_outcome_is_reported_and_listed_on_its_entry(tmp_path) -> None:
    path = tmp_path / "cayu.sqlite"

    async def create() -> None:
        store = SQLiteSessionStore(path)
        await _session(store, "order-1")
        await store.close()

    asyncio.run(create())
    app = _app(SQLiteSessionStore(path))
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        added = client.post(
            "/api/knowledge", json={"text": "Offer a 10% discount.", "title": "Discount"}
        )
        assert added.status_code == 200, added.text
        entry = added.json()["entry_id"]
        body = {
            "session_id": "order-1",
            "key": "order-1",
            "kind": "overridden",
            "refs": [{"entry_id": entry, "revision": 1}],
            "evidence": "The reviewer removed the discount.",
        }
        reported = client.post("/api/knowledge/outcomes", json=body)
        assert reported.status_code == 200, reported.text
        assert reported.json()["outcome"]["refs"] == [{"entry_id": entry, "revision": 1}]

        missing = client.post("/api/knowledge/outcomes", json={**body, "session_id": "nope"})
        assert missing.status_code == 404
        bad = client.post("/api/knowledge/outcomes", json={**body, "kind": "Not A Code"})
        assert bad.status_code == 422
        for entry_id in ("", " ", "a\x00b"):
            ref = {"entry_id": entry_id, "revision": 1}
            invalid = client.post("/api/knowledge/outcomes", json={**body, "refs": [ref]})
            assert invalid.status_code == 422, (entry_id, invalid.text)

        listed = client.get(f"/api/knowledge/{entry}/outcomes").json()
        assert [(o["key"], o["kind"], o["evidence"]) for o in listed["outcomes"]] == [
            ("order-1", "overridden", "The reviewer removed the discount.")
        ]
        assert (
            client.get(f"/api/knowledge/{entry}/outcomes", params={"revision": 2}).json()[
                "outcomes"
            ]
            == []
        )
        assert client.get("/api/knowledge/unknown/outcomes").status_code == 404
    asyncio.run(app.aclose())


def test_the_cli_lists_an_entry_outcomes_from_a_local_store(tmp_path, capsys) -> None:
    path = tmp_path / "cayu.sqlite"
    store = SQLiteSessionStore(path)
    app = _app(store)

    async def report() -> None:
        from cayu.knowledge.outcomes import report_knowledge_outcome
        from cayu.knowledge.records import KnowledgeRevisionRef

        await _session(store, "order-2")
        await report_knowledge_outcome(
            app,
            session_id="order-2",
            key="order-2",
            refs=[KnowledgeRevisionRef(entry_id="discount", revision=3)],
            evidence="Lowered to 5%.",
        )
        await app.aclose()

    asyncio.run(report())
    assert main(["knowledge", "outcomes", "list", "discount", "--sqlite", str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    [outcome] = payload["outcomes"]
    assert (outcome["key"], outcome["kind"], outcome["session_id"]) == (
        "order-2",
        "rejected",
        "order-2",
    )
    assert main(["knowledge", "outcomes", "list", "discount", "--sqlite", str(path)]) == 0
    assert "Lowered to 5%." in capsys.readouterr().out
    assert (
        main(
            ["knowledge", "outcomes", "list", "discount", "--revision", "2", "--sqlite", str(path)]
        )
        == 0
    )
    assert "No outcomes" in capsys.readouterr().out


def test_the_cli_reports_an_outcome_and_writes_the_receipt_to_output(
    tmp_path, monkeypatch, capsys
) -> None:
    from cayu.cli import _control_plane_actions
    from cayu.cli._cloud_agent_api import CayuApi

    path = tmp_path / "cayu.sqlite"

    async def create() -> None:
        store = SQLiteSessionStore(path)
        await _session(store, "order-3")
        # The session listed one revision and read another.
        for shown_as, revision in (("listed", 1), ("text", 2)):
            payload = {
                "entry_ids": [],
                "shown_ids": ["discount"],
                "shown_revisions": [revision],
                "shown_as": [shown_as],
            }
            await store.append_event(
                "order-3",
                Event(type=EventType.KNOWLEDGE_LOOKUP, session_id="order-3", payload=payload),
            )
        await store.close()

    asyncio.run(create())
    app = _app(SQLiteSessionStore(path))
    receipt = tmp_path / "receipt.json"
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        monkeypatch.setattr(
            _control_plane_actions,
            "open_action_api",
            lambda args: CayuApi("http://testserver", http=client),
        )
        argv = ["knowledge", "outcomes", "report", "--session", "order-3", "--key", "order-3"]
        code = main([*argv, "--entry", "discount@2", "--output", str(receipt)])
        assert code == 0
        assert capsys.readouterr().out == ""
        outcome = json.loads(receipt.read_text())["outcome"]
        assert outcome["refs"] == [{"entry_id": "discount", "revision": 2}]

        # Without --entry it counts what the session read; --shown adds what it listed.
        assert main([*argv, "--key", "read"]) == 0
        read = json.loads(capsys.readouterr().out)["outcome"]
        assert read["refs"] == [{"entry_id": "discount", "revision": 2}]
        assert main([*argv, "--key", "all", "--shown", "listed", "--shown", "text"]) == 0
        everything = json.loads(capsys.readouterr().out)["outcome"]
        assert everything["refs"] == [
            {"entry_id": "discount", "revision": 1},
            {"entry_id": "discount", "revision": 2},
        ]
        assert main([*argv, "--entry", "discount@2", "--shown", "listed"]) == 1
        assert "refs or shown" in capsys.readouterr().err
    asyncio.run(app.aclose())
