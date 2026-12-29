"""CLI tests for `cayu kept-runs` and `cayu session delete` keep_in guidance."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

if os.name != "posix":
    pytest.skip("keep_in is POSIX only", allow_module_level=True)

from cayu import Event, EventType, Message, RunRequest, SessionStatus
from cayu.cli import main
from cayu.deadlines import ExecutionDeadline
from cayu.external_agents import _keeper
from cayu.external_agents._kept import _host
from cayu.sessions.records import SessionIdentity
from cayu.sessions.store import SessionStore
from cayu.storage import PostgresSessionStore, SQLiteSessionStore
from cayu.storage.migrations import SchemaMode


def _make_kept_dir(
    keep_in: Path,
    session_id: str,
    *,
    instance_id: str = "inst-cli-1",
    with_state: str | None = None,
    nonce: str = "b" * 64,
    secret_prompt: str | None = None,
) -> tuple[Path, Path | None]:
    keep_in.mkdir(mode=0o700, parents=True, exist_ok=True)
    run_dir = keep_in / session_id
    run_dir.mkdir(mode=0o700)
    state_dir: Path | None = None
    if with_state is not None:
        state_dir = keep_in / with_state
        state_dir.mkdir(mode=0o700)
    expiry = datetime.now(UTC) + timedelta(minutes=10)
    deadline = ExecutionDeadline(expires_at=expiry)
    payload: dict[str, Any] = {
        "cli": sys.executable,
        "protocol": _keeper.PROTOCOL,
        "nonce": nonce,
        "host": _host(),
        "instance_id": instance_id,
        "expires_at": expiry.timestamp(),
        "deadline": deadline.model_dump(mode="json"),
        "budget_limits": [],
        "checks": {},
        "directories": [str(run_dir), *([] if state_dir is None else [str(state_dir)])],
    }
    (run_dir / "run.json").write_text(json.dumps(payload), encoding="utf-8")
    if secret_prompt is not None:
        said = json.dumps(
            {"type": "user", "message": {"role": "user", "content": secret_prompt}}
        ).encode()
        (run_dir / "log").write_bytes(
            _keeper.HEADER + _keeper.FRAME.pack(_keeper.SAID, len(said)) + said
        )
    return run_dir, state_dir


async def _seed_session(
    store: SessionStore,
    session_id: str,
    *,
    status: SessionStatus,
    labels: dict[str, str] | None = None,
) -> str:
    session = await store.create(
        RunRequest(
            agent_name="vendor",
            session_id=session_id,
            labels=labels or {},
            messages=[Message.text("user", "hi")],
        ),
        identity=SessionIdentity(
            provider_name="anthropic",
            model="test-model",
            runtime_name="external_agent",
        ),
    )
    if status is SessionStatus.COMPLETED:
        await store.append_event(
            session.id,
            Event(type=EventType.SESSION_COMPLETED, session_id=session.id, payload={}),
        )
    if status is not SessionStatus.PENDING:
        await store.update_status(session.id, status)
    return session.instance_id


def test_kept_runs_cli_list_and_drop_sqlite_table_and_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CAYU_NO_VERSION_CHECK", "1")
    db_path = tmp_path / "sessions.db"
    keep_in = tmp_path / "keep"

    async def seed() -> tuple[str, str]:
        store = SQLiteSessionStore(db_path)
        try:
            running_inst = await _seed_session(store, "sess-cli-open", status=SessionStatus.RUNNING)
            done_inst = await _seed_session(store, "sess-cli-done", status=SessionStatus.COMPLETED)
            return running_inst, done_inst
        finally:
            await store.close()

    running_inst, done_inst = asyncio.run(seed())
    secret_nonce = "c" * 64
    secret_prompt = "prompt-secret-marker-cli"
    _make_kept_dir(
        keep_in,
        "sess-cli-open",
        instance_id=running_inst,
        nonce=secret_nonce,
        secret_prompt=secret_prompt,
    )
    _make_kept_dir(
        keep_in,
        "sess-cli-done",
        instance_id=done_inst,
        with_state="state-cli-done",
        nonce=secret_nonce,
        secret_prompt=secret_prompt,
    )

    # Table output by default.
    assert main(["kept-runs", "list", str(keep_in), "--sqlite", str(db_path)]) == 0
    captured = capsys.readouterr()
    assert "session_id" in captured.out
    assert "sess-cli-open" in captured.out
    assert "sess-cli-done" in captured.out
    assert secret_nonce not in captured.out
    assert secret_prompt not in captured.out

    # JSON output.
    assert main(["kept-runs", "list", str(keep_in), "--sqlite", str(db_path), "--json"]) == 0
    captured = capsys.readouterr()
    assert secret_nonce not in captured.out
    assert secret_prompt not in captured.out
    payload = json.loads(captured.out)
    assert payload["schema_version"] == "1"
    assert payload["checked_session_store"] is True
    by_id = {item["session_id"]: item for item in payload["runs"]}
    assert by_id["sess-cli-open"]["can_drop"] is False
    assert by_id["sess-cli-done"]["can_drop"] is True

    # Drop open session is refused with exit 1 and JSON error on stderr.
    assert (
        main(
            ["kept-runs", "drop", str(keep_in), "sess-cli-open", "--sqlite", str(db_path), "--json"]
        )
        == 1
    )
    captured = capsys.readouterr()
    err = json.loads(captured.err)
    assert err["error"]["code"] == "KEPT_RUNS_DROP_FAILED"
    assert "rejoin_external_agent_run" in err["error"]["message"]
    assert (keep_in / "sess-cli-open").is_dir()

    # Drop completed session succeeds and removes companion state dir.
    assert (
        main(
            ["kept-runs", "drop", str(keep_in), "sess-cli-done", "--sqlite", str(db_path), "--json"]
        )
        == 0
    )
    captured = capsys.readouterr()
    dropped_payload = json.loads(captured.out)
    assert dropped_payload["dropped"] is True
    assert not (keep_in / "sess-cli-done").exists()
    assert not (keep_in / "state-cli-done").exists()

    # Repeating drop reports dropped=False cleanly.
    assert (
        main(
            ["kept-runs", "drop", str(keep_in), "sess-cli-done", "--sqlite", str(db_path), "--json"]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert json.loads(captured.out)["dropped"] is False


def test_kept_runs_cli_no_store_and_project_discovery(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CAYU_NO_VERSION_CHECK", "1")
    monkeypatch.delenv("CAYU_DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)

    keep_in = tmp_path / "keep"
    _make_kept_dir(keep_in, "sess-orphan-cli", with_state="state-orphan-cli")

    # Without store config or --no-store: fails with guidance mentioning --no-store.
    assert main(["kept-runs", "list", str(keep_in)]) == 1
    captured = capsys.readouterr()
    assert "--no-store" in captured.err

    # With --no-store: lists and drops cleanly.
    assert main(["kept-runs", "list", str(keep_in), "--no-store", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["checked_session_store"] is False
    assert listed["runs"][0]["session_exists"] is None

    assert main(["kept-runs", "drop", str(keep_in), "sess-orphan-cli", "--no-store"]) == 0
    assert "Dropped kept run sess-orphan-cli." in capsys.readouterr().out
    assert not (keep_in / "sess-orphan-cli").exists()
    assert not (keep_in / "state-orphan-cli").exists()

    # Empty listing prints readable message.
    assert main(["kept-runs", "list", str(keep_in), "--no-store"]) == 0
    assert "No kept runs found." in capsys.readouterr().out

    # Project-configured SQLite session store discovery.
    project = tmp_path / "proj"
    project.mkdir()
    db_path = project / "sessions.db"
    store = SQLiteSessionStore(db_path)
    asyncio.run(store.close())
    (project / "pyproject.toml").write_text(
        '[tool.cayu.session_store]\nbackend = "sqlite"\npath = "sessions.db"\n',
        encoding="utf-8",
    )
    _make_kept_dir(keep_in, "sess-proj-discovered")
    monkeypatch.chdir(project)
    assert main(["kept-runs", "list", str(keep_in), "--json"]) == 0
    proj_payload = json.loads(capsys.readouterr().out)
    assert proj_payload["checked_session_store"] is True
    assert proj_payload["runs"][0]["session_exists"] is False
    assert proj_payload["runs"][0]["can_drop"] is True


def test_kept_runs_cli_postgres_parity(
    postgres_dsn: str,
    migrated_postgres_url: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CAYU_NO_VERSION_CHECK", "1")
    keep_in = tmp_path / "keep"

    async def seed() -> str:
        store = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            return await _seed_session(store, "sess-pg-done", status=SessionStatus.COMPLETED)
        finally:
            await store.close()

    done_inst = asyncio.run(seed())
    _make_kept_dir(keep_in, "sess-pg-done", instance_id=done_inst, with_state="state-pg-done")

    assert (
        main(["kept-runs", "list", str(keep_in), "--postgres", migrated_postgres_url, "--json"])
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["checked_session_store"] is True
    assert payload["runs"][0]["session_status"] == "completed"
    assert payload["runs"][0]["can_drop"] is True

    assert (
        main(
            [
                "kept-runs",
                "drop",
                str(keep_in),
                "sess-pg-done",
                "--postgres",
                migrated_postgres_url,
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["dropped"] is True
    assert not (keep_in / "sess-pg-done").exists()
    assert not (keep_in / "state-pg-done").exists()


def test_session_delete_help_and_external_agent_note(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CAYU_NO_VERSION_CHECK", "1")
    with pytest.raises(SystemExit) as exc_info:
        main(["session", "delete", "--help"])
    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "keep_in" in help_text
    assert "cayu kept-runs" in help_text

    # Local `cayu session delete --table` prints a note when an external_agent session is deleted.
    project = tmp_path / "ext_proj"
    project.mkdir()
    db_path = project / "sessions.db"

    async def seed() -> None:
        store = SQLiteSessionStore(db_path)
        try:
            await _seed_session(
                store,
                "sess-ext-cli-del",
                status=SessionStatus.COMPLETED,
                labels={"batch": "cleanup"},
            )
        finally:
            await store.close()

    asyncio.run(seed())
    (project / "app.py").write_text(
        "from pathlib import Path\n"
        "from cayu import CayuApp\n"
        "from cayu.storage import SQLiteSessionStore\n"
        "def build_app():\n"
        "    return CayuApp(session_store=SQLiteSessionStore(Path(__file__).with_name('sessions.db')))\n",
        encoding="utf-8",
    )
    (project / "pyproject.toml").write_text(
        '[tool.cayu]\nfactory = "app:build_app"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(project)
    # Verify no extra list_sessions pre-scan happens during local `cayu session delete`.
    list_calls = 0
    original_list_sessions = SQLiteSessionStore.list_sessions

    async def counting_list_sessions(self: SQLiteSessionStore, *a: Any, **kw: Any) -> Any:
        nonlocal list_calls
        list_calls += 1
        return await original_list_sessions(self, *a, **kw)

    monkeypatch.setattr(SQLiteSessionStore, "list_sessions", counting_list_sessions)
    assert main(["session", "delete", "--label", "batch=cleanup", "--table"]) == 0
    out = capsys.readouterr().out
    assert "Deleted 1 sessions" in out
    assert "keep_in" in out
    assert "cayu kept-runs" in out
    assert list_calls == 1

    # Private attribute stays out of serialized output and JSON Schema.
    from cayu.sessions.bulk_deletion import SessionBulkDeletion

    assert "_deleted_external_agent" not in SessionBulkDeletion.model_json_schema()["properties"]
    assert "_deleted_external_agent" not in SessionBulkDeletion().model_dump(mode="json")


def test_kept_runs_cli_scrubs_credentials_from_malformed_postgres_url(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CAYU_NO_VERSION_CHECK", "1")
    keep_in = tmp_path / "keep"
    keep_in.mkdir(mode=0o700)
    secret_pw = "malformed-dsn-secret-value"
    bad_url = f"http://dbuser:{secret_pw}@example.invalid/db"

    assert main(["kept-runs", "list", str(keep_in), "--postgres", bad_url]) == 1
    captured = capsys.readouterr()
    assert secret_pw not in captured.out
    assert secret_pw not in captured.err

    assert main(["kept-runs", "list", str(keep_in), "--postgres", bad_url, "--json"]) == 1
    captured = capsys.readouterr()
    assert secret_pw not in captured.out
    assert secret_pw not in captured.err
    assert json.loads(captured.err)["error"]["code"] == "KEPT_RUNS_LIST_FAILED"


def test_kept_runs_cli_ignores_unrelated_dirs_and_checks_unsettled_tasks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from cayu.sessions.invocation import SessionInvocationBinding, session_invocation_from_task
    from cayu.storage import SQLiteTaskStore
    from cayu.tasks import TaskCreate

    monkeypatch.setenv("CAYU_NO_VERSION_CHECK", "1")
    db_path = tmp_path / "shared.db"
    keep_in = tmp_path / "keep"
    keep_in.mkdir(mode=0o700)

    backups = keep_in / "backups"
    backups.mkdir(mode=0o700)
    (backups / "important.txt").write_text("safe", encoding="utf-8")

    async def seed() -> str:
        session_store = SQLiteSessionStore(db_path)
        task_store = SQLiteTaskStore(db_path)
        try:
            inst = await _seed_session(
                session_store, "sess-cli-unsettled-task", status=SessionStatus.COMPLETED
            )
            await task_store.create_task(TaskCreate(type="cli-run", input={}))
            claimed = await task_store.claim_task(worker_id="cli-worker", lease_seconds=60)
            assert claimed is not None
            await task_store.attach_task(
                claimed.id,
                session_id="sess-cli-unsettled-task",
                session_invocation=SessionInvocationBinding(
                    id="sess-cli-unsettled-task",
                    session_instance_id=inst,
                    invocation=session_invocation_from_task(
                        claimed.invocation, session_id="sess-cli-unsettled-task"
                    ),
                ),
                worker_id="cli-worker",
                claim_generation=claimed.claim_generation,
            )
            return inst
        finally:
            await task_store.close()
            await session_store.close()

    inst = asyncio.run(seed())
    _make_kept_dir(keep_in, "sess-cli-unsettled-task", instance_id=inst)

    assert main(["kept-runs", "list", str(keep_in), "--sqlite", str(db_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [item["session_id"] for item in payload["runs"]] == ["sess-cli-unsettled-task"]
    assert payload["runs"][0]["can_drop"] is False
    assert "continue_kept_runs" in payload["runs"][0]["drop_refusal"]

    # Drop refused for unsettled worker task.
    assert (
        main(
            [
                "kept-runs",
                "drop",
                str(keep_in),
                "sess-cli-unsettled-task",
                "--sqlite",
                str(db_path),
                "--json",
            ]
        )
        == 1
    )
    assert "continue_kept_runs" in json.loads(capsys.readouterr().err)["error"]["message"]
    assert (keep_in / "sess-cli-unsettled-task").is_dir()

    # Drop refused for unrelated backups directory without creating a controller file.
    assert (
        main(["kept-runs", "drop", str(keep_in), "backups", "--sqlite", str(db_path), "--json"])
        == 1
    )
    assert (
        "does not appear to be a kept run"
        in json.loads(capsys.readouterr().err)["error"]["message"]
    )
    assert (backups / "important.txt").read_text(encoding="utf-8") == "safe"
    assert not (backups / "controller").exists()
