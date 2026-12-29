"""``cayu storage check-trace`` compares a store's trace events with its sessions' events."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from typing import TYPE_CHECKING

import pytest

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.cli import main
from cayu.cli import storage as storage_cli
from cayu.cli._storage_projection_checks import CHECK_EXIT_MISMATCH
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelRequest, ModelStreamEvent
from cayu.runtime.public_authority import (
    PUBLIC_AUTHORITY_ALIAS_ACTIVE_KEY_ID_ENV,
    PUBLIC_AUTHORITY_ALIAS_KEYS_ENV,
)
from cayu.storage import SQLiteSessionStore

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _isolated_target_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "CAYU_DATABASE_URL",
        storage_cli.DIRECT_DATABASE_URL_ENV,
        PUBLIC_AUTHORITY_ALIAS_ACTIVE_KEY_ID_ENV,
        PUBLIC_AUTHORITY_ALIAS_KEYS_ENV,
    ):
        monkeypatch.delenv(name, raising=False)


def _respond(request: ModelRequest) -> list[ModelStreamEvent]:
    del request
    return [
        ModelStreamEvent.text_delta("Done."),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]


@pytest.fixture
def database(tmp_path: Path) -> Path:
    """A store that holds one finished session, ``checked``."""

    path = tmp_path / "app.db"

    async def run() -> None:
        store = SQLiteSessionStore(path)
        try:
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(ScriptedModelProvider(name="scripted", response_factory=_respond))
            app.register_agent(AgentSpec(name="writer", model="scripted-model"))
            request = RunRequest(
                agent_name="writer",
                session_id="checked",
                messages=[Message.text("user", "Write a line.")],
            )
            async for _event in app.run(request):
                pass
            await app.aclose()
        finally:
            await store.close()

    asyncio.run(run())
    return path


def test_the_answer_goes_to_the_output_file(
    database: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    command = ["storage", "check-trace", "--sqlite", str(database)]
    report = tmp_path / "out.json"

    assert main([*command, "checked", "--json"]) == 0
    printed = capsys.readouterr().out
    assert main([*command, "checked", "--json", "--output", str(report)]) == 0
    assert capsys.readouterr().out == ""
    assert report.read_text(encoding="utf-8") == printed
    assert json.loads(printed)["sessions"][0]["matches"] is True

    assert main([*command, "checked", "--table", "--output", str(report)]) == 0
    assert capsys.readouterr().out == ""
    assert report.read_text(encoding="utf-8").endswith("events match\n")

    # The exit code and the line on stderr stay as they are without a file.
    assert main([*command, "absent", "--json", "--output", str(report)]) == 1
    missing = capsys.readouterr()
    assert missing.out == "" and "a session was not found" in missing.err
    assert json.loads(report.read_text(encoding="utf-8"))["sessions"][0]["found"] is False

    with sqlite3.connect(database) as connection:
        connection.execute("DELETE FROM cayu_trace_events WHERE session_id = 'checked'")
    connection.close()
    assert main([*command, "checked", "--json", "--output", str(report)]) == CHECK_EXIT_MISMATCH
    assert capsys.readouterr().out == ""
    assert json.loads(report.read_text(encoding="utf-8"))["sessions"][0]["matches"] is False


def test_a_file_that_cannot_be_written_costs_no_check(
    database: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def opened(*args: object, **kwargs: object) -> None:
        raise AssertionError("the store was opened")

    monkeypatch.setattr(storage_cli, "_session_store", opened)
    before = database.read_bytes()
    for output in (tmp_path / "missing" / "out.json", database):
        command = ["storage", "check-trace", "--sqlite", str(database), "checked", "--table"]
        assert main([*command, "--output", str(output)]) == 1
        refused = capsys.readouterr()
        assert refused.out == "" and "error: " in refused.err
    assert database.read_bytes() == before
