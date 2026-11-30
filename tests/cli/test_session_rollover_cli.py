from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from tests.core.test_session_rollover import _answer, _app, _compacted_source

from cayu.cli import main
from cayu.evals import ScriptedModelProvider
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

    missing = ["session", "rollover", "no-such-session", "--target", f"{__name__}:build_app"]
    assert main([*missing, "--json"]) == 1
    refused = json.loads(capsys.readouterr().out)["error"]
    assert refused["code"] == "SESSION_ROLLOVER_FAILED"
    assert "not found" in refused["message"]
