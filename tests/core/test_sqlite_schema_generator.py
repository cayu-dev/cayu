"""Tests for generating and checking the packaged SQLite schema snapshot."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from scripts import generate_sqlite_schema

from cayu.storage import _sqlite_schema_history as sqlite_schema_history
from cayu.storage import migrations as schema


def test_generate_sqlite_schema_check_passes_for_checked_in_snapshot(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = generate_sqlite_schema.main(["--check"])
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    assert f"revision {schema.LATEST_REVISION}" in captured.out


def test_generate_sqlite_schema_check_fails_for_modified_snapshot(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    modified = tmp_path / "sqlite_schema.json"
    payload = json.loads(generate_sqlite_schema.DEFAULT_OUTPUT.read_text(encoding="utf-8"))
    payload["revision"] = payload["revision"] - 1
    modified.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    rc = generate_sqlite_schema.main(["--check", "--output", str(modified)])
    captured = capsys.readouterr()
    assert rc == 1
    assert "stale" in captured.err


def test_generate_sqlite_schema_rejects_unlisted_nondeterministic_table_rows(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    existing_sql = sqlite_schema_history._MIGRATION_STEPS.get(schema.LATEST_REVISION, "")
    injected_sql = (
        f"{existing_sql}\n"
        "CREATE TABLE cayu_unlisted_random_seed (\n"
        "    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),\n"
        "    token TEXT NOT NULL\n"
        ");\n"
        "INSERT INTO cayu_unlisted_random_seed (singleton, token)\n"
        "VALUES (1, lower(hex(randomblob(16))));\n"
    )
    monkeypatch.setitem(
        sqlite_schema_history._MIGRATION_STEPS,
        schema.LATEST_REVISION,
        injected_sql,
    )

    with pytest.raises(RuntimeError, match="cayu_unlisted_random_seed"):
        generate_sqlite_schema.build_schema_snapshot()

    rc = generate_sqlite_schema.main(["--check"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "cayu_unlisted_random_seed" in captured.err
