from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from fastapi.testclient import TestClient
from tests.cli.test_session_cli_cloud import _FakeCloud
from tests.core.test_session_rollover import _answer, _app, _compacted_source
from tests.server.test_session_rollover_route import (
    _store_call,
    rollover_server,
    seed_compacted_source,
)

from cayu.cli import main
from cayu.evals import ScriptedModelProvider
from cayu.sessions.records import SessionStatus
from cayu.storage import SQLiteSessionStore

_DATABASE_ENV = "CAYU_TEST_SESSION_ROLLOVER_DB"


def build_app():
    """The project factory `--target` names; it opens the test's store."""

    return _app(
        ScriptedModelProvider([], name="fake"),
        session_store=SQLiteSessionStore(os.environ[_DATABASE_ENV]),
    )


def test_rollover_in_the_project_application(tmp_path: Path, monkeypatch, capsys) -> None:
    database = tmp_path / "rollover.db"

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
    monkeypatch.setenv(_DATABASE_ENV, str(database))
    argv = ["session", "rollover", "daily-check", "--target", f"{__name__}:build_app"]

    assert main([*argv, "--successor-id", "daily-check-2", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["where"] == "local"
    assert payload["source_session_id"] == "daily-check"
    assert payload["successor_session_id"] == "daily-check-2"
    assert payload["transcript_cursor"] == 1
    # Turn-based selection sets no size bound, and the result says so.
    assert payload["context_bound_tokens"] is None
    assert payload["compacted_source"] is False

    assert main([*argv, "--successor-id", "daily-check-2", "--table"]) == 0
    table = capsys.readouterr().out
    assert "over into daily-check-2" in table
    assert "Its policy sets no size bound." in table

    seed = tmp_path / "handover.txt"
    seed.write_text("Monday is checked. Next: Tuesday.", encoding="utf-8")
    own = [*argv, "--successor-id", "daily-check-3", "--seed-file", str(seed)]
    assert main([*own, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["seed_source"] == "application"
    assert main([*own, "--table"]) == 0
    assert "its seed is " in capsys.readouterr().out
    seed.write_text("Another text.", encoding="utf-8")
    assert main([*own, "--json"]) == 1
    assert "daily-check-3 already exists" in json.loads(capsys.readouterr().out)["error"]["message"]
    seed.write_bytes(b"\xff\xfe\xfa")
    assert main([*own, "--json"]) == 1
    assert "UTF-8" in json.loads(capsys.readouterr().out)["error"]["message"]

    missing = ["session", "rollover", "no-such-session", "--target", f"{__name__}:build_app"]
    assert main([*missing, "--json"]) == 1
    refused = json.loads(capsys.readouterr().out)["error"]
    assert refused["code"] == "SESSION_ROLLOVER_FAILED"
    assert "not found" in refused["message"]


def test_rollover_on_a_cloud_agent(tmp_path: Path, monkeypatch, capsys) -> None:
    database = tmp_path / "cayu.db"
    seed_compacted_source(database)
    monkeypatch.setattr("cayu.cli.cloud.cloud_client", lambda **_: _FakeCloud())
    with TestClient(rollover_server(database), base_url="http://127.0.0.1") as client:
        monkeypatch.setattr(client, "close", lambda: None)
        monkeypatch.setattr("cayu.cli._cloud_agent_api.httpx.Client", lambda **_: client)
        argv = ["session", "rollover", "daily-check", "--application", "bug-hunter-agent"]

        assert main([*argv, "--successor-id", "daily-check-2", "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["where"] == "cloud"
        assert payload["source_session_id"] == "daily-check"
        assert payload["successor_session_id"] == "daily-check-2"
        assert payload["transcript_cursor"] == 1

        # Running it again returns the same successor.
        assert main([*argv, "--successor-id", "daily-check-2", "--table"]) == 0
        assert "over into daily-check-2" in capsys.readouterr().out

        seed = tmp_path / "handover.txt"
        seed.write_text("Monday is checked.", encoding="utf-8")
        own = [*argv, "--successor-id", "daily-check-3", "--seed-file", str(seed), "--json"]
        assert main(own) == 0
        assert json.loads(capsys.readouterr().out)["seed_source"] == "application"

        missing = ["session", "rollover", "no-such-session", "--application", "bug-hunter-agent"]
        assert main([*missing, "--json"]) == 1
        refused = json.loads(capsys.readouterr().out)["error"]
        assert refused["code"] == "SESSION_ROLLOVER_FAILED"
        assert "not found" in refused["message"].lower()

    _store_call(database, lambda store: store.update_status("daily-check", SessionStatus.RUNNING))
    with TestClient(rollover_server(database), base_url="http://127.0.0.1") as client:
        monkeypatch.setattr(client, "close", lambda: None)
        monkeypatch.setattr("cayu.cli._cloud_agent_api.httpx.Client", lambda **_: client)
        # The Agent's refusal is passed through.
        assert main([*argv, "--json"]) == 1
        refused = json.loads(capsys.readouterr().out)["error"]
        assert "interrupted session can be rolled over" in refused["message"]

    # --context selects a Cloud, so it needs --application.
    local = ["session", "rollover", "daily-check", "--context", "c.json", "--json"]
    assert main(local) == 1
    assert "--application" in json.loads(capsys.readouterr().out)["error"]["message"]
