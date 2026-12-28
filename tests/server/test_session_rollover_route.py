"""`POST /sessions/{session_id}/rollover` starts a linked successor of a completed session."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient
from tests.core.test_session_rollover import _answer, _app, _compacted_source

from cayu import CayuApp
from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineExceeded
from cayu.evals import ScriptedModelProvider
from cayu.server import ServerConfig, create_server
from cayu.server.auth import BasicAuth
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.records import SessionStatus
from cayu.storage import SQLiteSessionStore

_AUTH = ("operator", "s3cret-password")


def seed_compacted_source(database: Path) -> None:
    """Run the daily-check session until it holds a summary, in its own app."""

    async def seed() -> None:
        provider = ScriptedModelProvider(
            [_answer("monday ok"), _answer("tuesday ok"), _answer("wednesday ok")], name="fake"
        )
        app = _app(provider, session_store=SQLiteSessionStore(database))
        try:
            await _compacted_source(app)
        finally:
            await app.aclose()

    asyncio.run(seed())


def rollover_server(database: Path):
    return create_server(
        _app(ScriptedModelProvider([], name="fake"), session_store=SQLiteSessionStore(database)),
        config=ServerConfig.protected(BasicAuth(username=_AUTH[0], password=_AUTH[1])),
    )


def _store_call(database: Path, read):
    async def run():
        store = SQLiteSessionStore(database)
        try:
            return await read(store)
        finally:
            await store.close()

    return asyncio.run(run())


def test_rollover_route_starts_one_linked_successor(tmp_path: Path) -> None:
    database = tmp_path / "cayu.db"
    seed_compacted_source(database)
    with TestClient(rollover_server(database)) as client:
        first = client.post(
            "/api/sessions/daily-check/rollover",
            json={"successor_session_id": "daily-check-2"},
            auth=_AUTH,
        )
        assert first.status_code == 200, first.text
        result = first.json()
        assert (result["source_session_id"], result["successor_session_id"]) == (
            "daily-check",
            "daily-check-2",
        )
        assert result["transcript_cursor"] == 1

        # A retry is answered with the same successor; a generated id is stable too.
        again = client.post(
            "/api/sessions/daily-check/rollover",
            json={"successor_session_id": "daily-check-2"},
            auth=_AUTH,
        )
        assert again.status_code == 200, again.text
        assert again.json() == result
        generated = client.post("/api/sessions/daily-check/rollover", json={}, auth=_AUTH)
        assert generated.status_code == 200, generated.text
        repeated = client.post("/api/sessions/daily-check/rollover", json={}, auth=_AUTH)
        assert repeated.json() == generated.json()

        missing = client.post("/api/sessions/missing/rollover", json={}, auth=_AUTH)
        assert missing.status_code == 404, missing.text
        assert client.post("/api/sessions/daily-check/rollover", json={}).status_code == 401

    async def read(store):
        successor = await store.load("daily-check-2")
        events = await store.query_events(EventQuery(session_id="daily-check-2"))
        children = [
            session.id
            for session in (await store.list_sessions()).sessions
            if session.parent_session_id == "daily-check"
        ]
        checkpoint = await store.load_checkpoint("daily-check-2")
        return successor, events, children, checkpoint

    successor, events, children, checkpoint = _store_call(database, read)
    assert successor.parent_session_id == "daily-check"
    assert successor.agent_name == "agent"
    assert events[0].event.payload["source_session_id"] == "daily-check"
    assert [
        record.event.payload.get("reason")
        for record in events
        if record.event.type == "session.checkpointed"
    ] == ["session_rollover"]
    assert "summary of: check monday" in checkpoint["context_compaction"]["summary"]
    assert sorted(children) == sorted(["daily-check-2", generated.json()["successor_session_id"]])


def test_rollover_route_refuses_a_running_session(tmp_path: Path) -> None:
    database = tmp_path / "cayu.db"
    seed_compacted_source(database)
    _store_call(database, lambda store: store.update_status("daily-check", SessionStatus.RUNNING))
    with TestClient(rollover_server(database)) as client:
        refused = client.post("/api/sessions/daily-check/rollover", json={}, auth=_AUTH)
        assert refused.status_code == 409, refused.text
        assert "interrupted session can be rolled over" in refused.json()["detail"]
        assert "running" in refused.json()["detail"]

    async def read(store):
        return [session.id for session in (await store.list_sessions()).sessions]

    assert _store_call(database, read) == ["daily-check"]


def test_rollover_route_starts_from_the_callers_seed_and_refuses_another(tmp_path: Path) -> None:
    database = tmp_path / "cayu.db"
    seed_compacted_source(database)
    path = "/api/sessions/daily-check/rollover"
    body = {
        "successor_session_id": "daily-check-2",
        "seed": "Monday is checked. Next: Tuesday.",
        "metadata": {"job": "checks"},
    }
    with TestClient(rollover_server(database)) as client:
        first = client.post(path, json=body, auth=_AUTH)
        assert first.status_code == 200, first.text
        assert first.json()["seed_source"] == "application"
        assert first.json()["summarized_through"] is None
        assert client.post(path, json=body, auth=_AUTH).json() == first.json()

        other = client.post(path, json={**body, "seed": "Another text."}, auth=_AUTH)
        assert other.status_code == 409, other.text
        assert "daily-check-2 already exists" in other.json()["detail"]
        assert "Another text." not in other.text
        blank = client.post(path, json={"seed": " "}, auth=_AUTH)
        assert blank.status_code == 409, blank.text

    successor = _store_call(database, lambda store: store.load("daily-check-2"))
    assert successor.metadata["job"] == "checks"


def test_rollover_route_refuses_a_source_past_its_deadline(tmp_path: Path, monkeypatch) -> None:
    async def expired(self, *_args, **_kwargs):
        raise ExecutionDeadlineExceeded(ExecutionDeadline.after(1), "session rollover")

    monkeypatch.setattr(CayuApp, "roll_over_session", expired)
    database = tmp_path / "cayu.db"
    seed_compacted_source(database)
    with TestClient(rollover_server(database)) as client:
        refused = client.post("/api/sessions/daily-check/rollover", json={}, auth=_AUTH)
        assert refused.status_code == 409, refused.text
        assert "deadline" in refused.json()["detail"]
