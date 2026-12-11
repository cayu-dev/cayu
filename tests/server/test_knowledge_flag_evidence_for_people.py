"""People see a flag's evidence through the server, the inbox and the CLI whatever
audience it was recorded for: only a model at use is shown less."""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")
from fastapi.testclient import TestClient

from cayu import CayuApp
from cayu.cli import main
from cayu.knowledge.flags import knowledge_evidence_audience, raise_knowledge_flag
from cayu.knowledge.records import KnowledgeEntry, KnowledgeRevisionRef
from cayu.server import ServerConfig, create_server
from cayu.storage import SQLiteKnowledgeStore
from cayu.storage.memory import InMemoryKnowledgeStore, KnowledgeAccessScope
from cayu.storage.notices_sqlite import SQLiteNoticeStore

SUPPORT = KnowledgeAccessScope.for_namespace("support")
# Recorded for readers of another namespace only: a model reading "support" isn't shown it.
AUDIENCE = knowledge_evidence_audience([KnowledgeAccessScope.for_namespace("elsewhere")])
EVIDENCE = "Contradicted by rechecker: the other note says otherwise."


def test_the_flag_routes_and_the_inbox_show_the_evidence_as_before() -> None:
    from cayu.notices import InMemoryNoticeStore

    notices = InMemoryNoticeStore()
    store = InMemoryKnowledgeStore(access_scope=SUPPORT)
    app = CayuApp(
        knowledge_store=store,
        knowledge_access_scope=SUPPORT,
        notice_store=notices,
        enable_logging=False,
    )
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        added = client.post("/api/knowledge", json={"text": "Returns within 30 days."})
        entry_id = added.json()["entry_id"]
        ref = KnowledgeRevisionRef(entry_id=entry_id, revision=1)
        asyncio.run(
            raise_knowledge_flag(
                notices, ref, "function_changed", "Out of date", text=EVIDENCE, audience=AUDIENCE
            )
        )
        [row] = client.get("/api/knowledge/flags").json()["flags"]
        [detail] = client.get(f"/api/knowledge/{entry_id}/flags").json()["flags"]
        [item] = [
            item for item in client.get("/api/inbox").json()["items"] if item["kind"] == "notice"
        ]
    assert row["text"] == detail["text"] == item["detail"] == EVIDENCE
    assert row["evidence"] is not None


def test_the_local_cli_shows_the_evidence_as_before(tmp_path, capsys) -> None:
    path = tmp_path / "app.db"

    async def seed() -> None:
        store = SQLiteKnowledgeStore(path, access_scope=KnowledgeAccessScope.privileged())
        notices = SQLiteNoticeStore(path)
        try:
            await store.create_entry(KnowledgeEntry(id="returns", namespace="support", text="R."))
            await raise_knowledge_flag(
                notices,
                KnowledgeRevisionRef(entry_id="returns", revision=1),
                "function_changed",
                "Out of date",
                text=EVIDENCE,
                audience=AUDIENCE,
            )
        finally:
            await notices.close()
            await store.close()

    asyncio.run(seed())
    assert main(["knowledge", "flags", "list", "--sqlite", str(path), "--json"]) == 0
    [row] = json.loads(capsys.readouterr().out)["flags"]
    assert row["text"] == EVIDENCE
