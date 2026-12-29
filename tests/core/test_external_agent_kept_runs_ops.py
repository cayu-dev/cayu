"""List and drop kept coding CLI run directories."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

if os.name != "posix":
    pytest.skip("keep_in is POSIX only", allow_module_level=True)

from cayu import CayuApp, Event, EventType, Message, RunRequest, SessionStatus
from cayu.deadlines import ExecutionDeadline
from cayu.external_agents import (
    ExternalAgentError,
    KeptRunInfo,
    _keeper,
    drop_kept_run,
    list_kept_runs,
)
from cayu.external_agents._kept import RunClaim, RunHeld, _host, kept_run_wait
from cayu.sessions._process_liveness import ProcessIdentity
from cayu.sessions.invocation import SessionInvocationBinding, session_invocation_from_task
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionIdentity
from cayu.sessions.store import SessionStore
from cayu.storage import (
    PostgresSessionStore,
    PostgresTaskStore,
    SQLiteSessionStore,
    SQLiteTaskStore,
)
from cayu.storage.migrations import SchemaMode
from cayu.tasks import InMemoryTaskStore, TaskCreate
from cayu.tasks.handoff import interrupted_task_handoff_request
from cayu.tasks.store import TaskStore

_TEST_NONCE = "a" * 64


def _make_kept_dir(
    keep_in: Path,
    session_id: str,
    *,
    instance_id: str = "inst-kept-1",
    host: str | None = None,
    expires_at: datetime | None = None,
    created_at: float | None = None,
    with_state: str | None = None,
    directories_override: list[str] | None = None,
    nonce: str = _TEST_NONCE,
    write_end_frame: bool = False,
    log_secret_text: str | None = None,
) -> tuple[Path, Path | None]:
    keep_in.mkdir(mode=0o700, parents=True, exist_ok=True)
    run_dir = keep_in / session_id
    run_dir.mkdir(mode=0o700)
    state_dir: Path | None = None
    if with_state is not None:
        state_dir = keep_in / with_state
        state_dir.mkdir(mode=0o700)
        (state_dir / "marker.txt").write_text("state", encoding="utf-8")
    expiry = expires_at or (datetime.now(UTC) + timedelta(minutes=10))
    deadline = ExecutionDeadline(expires_at=expiry)
    dirs = (
        directories_override
        if directories_override is not None
        else [str(run_dir), *([] if state_dir is None else [str(state_dir)])]
    )
    payload: dict[str, Any] = {
        "cli": sys.executable,
        "blocked": [],
        "protocol": _keeper.PROTOCOL,
        "nonce": nonce,
        "host": _host() if host is None else host,
        "instance_id": instance_id,
        "expires_at": expiry.timestamp(),
        "deadline": deadline.model_dump(mode="json"),
        "budget_limits": [],
        "checks": {},
        "directories": dirs,
    }
    if created_at is not None:
        payload["created_at"] = created_at
    (run_dir / "run.json").write_text(json.dumps(payload), encoding="utf-8")

    if log_secret_text is not None or write_end_frame:
        chunks = [_keeper.HEADER]
        if log_secret_text is not None:
            said = json.dumps(
                {"type": "user", "message": {"role": "user", "content": log_secret_text}}
            ).encode()
            chunks.append(_keeper.FRAME.pack(_keeper.SAID, len(said)) + said)
            heard = json.dumps({"type": "result", "result": f"tool:{log_secret_text}"}).encode()
            chunks.append(_keeper.FRAME.pack(_keeper.HEARD, len(heard)) + heard + b"\n")
        if write_end_frame:
            chunks.append(_keeper.FRAME.pack(_keeper.END, 1) + b"0")
        (run_dir / "log").write_bytes(b"".join(chunks))

    return run_dir, state_dir


_TERMINAL_EVENTS = {
    SessionStatus.COMPLETED: EventType.SESSION_COMPLETED,
    SessionStatus.FAILED: EventType.SESSION_FAILED,
    SessionStatus.INTERRUPTED: EventType.SESSION_INTERRUPTED,
}


async def _create_session(
    store: SessionStore,
    session_id: str,
    *,
    status: SessionStatus,
    runtime_name: str = "external_agent",
    record_terminal_event: bool = True,
) -> str:
    session = await store.create(
        RunRequest(
            agent_name="vendor",
            session_id=session_id,
            messages=[Message.text("user", "hello")],
        ),
        identity=SessionIdentity(
            provider_name="anthropic",
            model="test-model",
            runtime_name=runtime_name,
        ),
    )
    if record_terminal_event and status in _TERMINAL_EVENTS:
        await store.append_event(
            session.id,
            Event(type=_TERMINAL_EVENTS[status], session_id=session.id, payload={}),
        )
    if status is not SessionStatus.PENDING:
        await store.update_status(session.id, status)
    return session.instance_id


async def _open_store(backend: str, tmp_path: Path, postgres_dsn: str | None) -> SessionStore:
    if backend == "memory":
        return InMemorySessionStore()
    if backend == "sqlite":
        return SQLiteSessionStore(tmp_path / "sessions.db")
    assert postgres_dsn is not None
    store = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
    await store.ensure_schema()
    return store


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_list_and_drop_store_parity(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    postgres_dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None
    keep_in = tmp_path / "keep"

    async def scenario() -> None:
        store = await _open_store(backend, tmp_path, postgres_dsn)
        try:
            running_inst = await _create_session(
                store, f"sess-run-{backend}", status=SessionStatus.RUNNING
            )
            completed_inst = await _create_session(
                store, f"sess-done-{backend}", status=SessionStatus.COMPLETED
            )
            failed_inst = await _create_session(
                store, f"sess-fail-{backend}", status=SessionStatus.FAILED
            )
            interrupted_inst = await _create_session(
                store, f"sess-int-{backend}", status=SessionStatus.INTERRUPTED
            )
            reused_new_inst = await _create_session(
                store, f"sess-reused-{backend}", status=SessionStatus.RUNNING
            )

            _make_kept_dir(
                keep_in,
                f"sess-run-{backend}",
                instance_id=running_inst,
                with_state="state-run",
            )
            _make_kept_dir(
                keep_in,
                f"sess-done-{backend}",
                instance_id=completed_inst,
                with_state="state-done",
                write_end_frame=True,
            )
            _make_kept_dir(
                keep_in,
                f"sess-fail-{backend}",
                instance_id=failed_inst,
                with_state="state-fail",
            )
            _make_kept_dir(
                keep_in,
                f"sess-int-{backend}",
                instance_id=interrupted_inst,
            )
            _make_kept_dir(
                keep_in,
                f"sess-reused-{backend}",
                instance_id=f"{reused_new_inst}-old",
                with_state="state-reused",
            )
            _make_kept_dir(
                keep_in,
                f"sess-deleted-{backend}",
                instance_id="inst-gone",
                with_state="state-deleted",
                expires_at=datetime.now(UTC) - timedelta(minutes=5),
            )

            listed = await list_kept_runs(keep_in, session_store=store)
            by_id = {item.session_id: item for item in listed}
            assert set(by_id) == {
                f"sess-run-{backend}",
                f"sess-done-{backend}",
                f"sess-fail-{backend}",
                f"sess-int-{backend}",
                f"sess-reused-{backend}",
                f"sess-deleted-{backend}",
            }

            run_info = by_id[f"sess-run-{backend}"]
            assert isinstance(run_info, KeptRunInfo)
            assert run_info.same_host is True
            assert run_info.cli_running is False
            assert run_info.session_exists is True
            assert run_info.session_status is SessionStatus.RUNNING
            assert run_info.session_matches_instance is True
            assert run_info.can_drop is False
            assert run_info.drop_refusal is not None
            assert "rejoin_external_agent_run" in run_info.drop_refusal

            deleted_info = by_id[f"sess-deleted-{backend}"]
            assert deleted_info.session_exists is False
            assert deleted_info.session_status is None
            assert deleted_info.deadline_passed is True
            assert deleted_info.state_directory == (keep_in / "state-deleted").resolve()
            assert deleted_info.can_drop is True
            assert deleted_info.drop_refusal is None

            reused_info = by_id[f"sess-reused-{backend}"]
            assert reused_info.session_exists is True
            assert reused_info.session_status is SessionStatus.RUNNING
            assert reused_info.session_matches_instance is False
            assert reused_info.can_drop is True

            with pytest.raises(ValueError, match="rejoin_external_agent_run"):
                await drop_kept_run(keep_in, f"sess-run-{backend}", session_store=store)
            assert (keep_in / f"sess-run-{backend}").is_dir()
            assert (keep_in / "state-run").is_dir()

            for sid, state_name in (
                (f"sess-done-{backend}", "state-done"),
                (f"sess-fail-{backend}", "state-fail"),
                (f"sess-int-{backend}", None),
                (f"sess-reused-{backend}", "state-reused"),
                (f"sess-deleted-{backend}", "state-deleted"),
            ):
                assert await drop_kept_run(keep_in, sid, session_store=store) is True
                assert not (keep_in / sid).exists()
                if state_name is not None:
                    assert not (keep_in / state_name).exists()
                assert await drop_kept_run(keep_in, sid, session_store=store) is False

            # Dropping the reused-ID run directory must not touch the new session record.
            reused_session = await store.load(f"sess-reused-{backend}")
            assert reused_session is not None
            assert reused_session.instance_id == reused_new_inst
            assert reused_session.status is SessionStatus.RUNNING
        finally:
            close = getattr(store, "close", None)
            if close is not None:
                await close()

    asyncio.run(scenario())


def test_list_never_flocks_controller_and_refuses_active_controller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keep_in = tmp_path / "keep"
    run_dir, state_dir = _make_kept_dir(keep_in, "sess-held", with_state="state-held")
    assert state_dir is not None
    store = InMemorySessionStore()

    # Hold RunClaim in a real child process so controller has a live holder & flock.
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import pathlib, sys\n"
                "from cayu.external_agents._kept import RunClaim\n"
                "claim = RunClaim(pathlib.Path(sys.argv[1]))\n"
                "print('ready', flush=True)\n"
                "sys.stdin.readline()\n"
                "claim.release()\n"
            ),
            str(run_dir),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "ready"

        # Spy on fcntl.flock to prove list_kept_runs never locks the controller file.
        controller_inode = (run_dir / "controller").stat().st_ino
        original_flock = fcntl.flock
        locked_inodes: list[int] = []

        def spy_flock(fd: int, op: int) -> None:
            locked_inodes.append(os.fstat(fd).st_ino)
            original_flock(fd, op)

        monkeypatch.setattr(fcntl, "flock", spy_flock)
        listed = asyncio.run(list_kept_runs(keep_in, session_store=store))
        assert controller_inode not in locked_inodes
        assert len(listed) == 1
        info = listed[0]
        assert info.controller_pid == holder.pid
        assert info.controller_alive is True
        assert info.can_drop is False
        assert info.drop_refusal is not None and "controller" in info.drop_refusal

        monkeypatch.setattr(fcntl, "flock", original_flock)
        with pytest.raises(RunHeld):
            asyncio.run(drop_kept_run(keep_in, "sess-held", session_store=store))
        assert run_dir.is_dir()
        assert state_dir.is_dir()
    finally:
        assert holder.stdin is not None
        holder.stdin.write("\n")
        holder.stdin.flush()
        holder.wait(timeout=10)

    # Clean release truncated controller so listing immediately sees no live controller.
    after_release = asyncio.run(list_kept_runs(keep_in, session_store=store))
    assert after_release[0].controller_alive is False
    assert after_release[0].controller_pid is None
    assert after_release[0].can_drop is True

    # Concurrent list_kept_runs never causes RunClaim to spuriously fail with RunHeld.
    stop_flag = threading.Event()
    list_errors: list[BaseException] = []

    def reader_loop() -> None:
        try:
            while not stop_flag.is_set():
                asyncio.run(list_kept_runs(keep_in, session_store=store))
        except BaseException as exc:
            list_errors.append(exc)

    reader = threading.Thread(target=reader_loop)
    reader.start()
    try:
        for _ in range(40):
            claim = RunClaim(run_dir)
            claim.release()
    finally:
        stop_flag.set()
        reader.join(timeout=10)
    assert not list_errors


def test_crashed_controller_is_reported_dead_and_droppable(tmp_path: Path) -> None:
    keep_in = tmp_path / "keep"
    run_dir, _ = _make_kept_dir(keep_in, "sess-crashed-ctrl")
    store = InMemorySessionStore()

    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import pathlib, sys, time\n"
                "from cayu.external_agents._kept import RunClaim\n"
                "RunClaim(pathlib.Path(sys.argv[1]))\n"
                "print('ready', flush=True)\n"
                "time.sleep(60)\n"
            ),
            str(run_dir),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert holder.stdout is not None
    assert holder.stdout.readline().strip() == "ready"
    dead_pid = holder.pid
    holder.send_signal(signal.SIGKILL)
    holder.wait(timeout=10)

    listed = asyncio.run(list_kept_runs(keep_in, session_store=store))
    assert len(listed) == 1
    assert listed[0].controller_pid == dead_pid
    assert listed[0].controller_alive is False
    assert listed[0].can_drop is True
    assert asyncio.run(drop_kept_run(keep_in, "sess-crashed-ctrl", session_store=store)) is True
    assert not run_dir.exists()


def test_live_keeper_without_controller_refuses_drop_and_hides_secrets(tmp_path: Path) -> None:
    keep_in = tmp_path / "keep"
    work = tmp_path / "work"
    work.mkdir()
    cli_script = tmp_path / "fake_cli.py"
    cli_script.write_text(
        "import json, sys, time\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if msg.get('type') == 'user':\n"
        "        print(json.dumps({'type': 'assistant', 'text': 'secret-tool-output-99'}), flush=True)\n"
        "    time.sleep(60)\n",
        encoding="utf-8",
    )
    secret_prompt = "secret-prompt-token-xyz-99"
    secret_nonce = "9" * 64
    run_dir, state_dir = _make_kept_dir(
        keep_in,
        "sess-live-keeper",
        with_state="state-live",
        nonce=secret_nonce,
    )
    assert state_dir is not None
    # Start a real keeper with no active controller claim.
    stand_in = subprocess.Popen(
        [sys.executable, "-I", _keeper.__file__, str(run_dir), "start", "0", str(cli_script)],
        cwd=work,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert stand_in.stdin is not None
        stand_in.stdin.write(
            (json.dumps({"type": "user", "message": {"content": secret_prompt}}) + "\n").encode()
        )
        stand_in.stdin.flush()
        # Wait until the keeper has created control socket and logged the prompt.
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if (
                (run_dir / "control").exists()
                and (run_dir / "log").exists()
                and secret_prompt.encode() in (run_dir / "log").read_bytes()
            ):
                break
            time.sleep(0.02)
        assert (run_dir / "control").exists()
        assert secret_prompt.encode() in (run_dir / "log").read_bytes()
        # Kill the stand-in: keeper and CLI continue without any controller.
        stand_in.kill()
        stand_in.wait(timeout=10)

        store = InMemorySessionStore()
        listed = asyncio.run(list_kept_runs(keep_in, session_store=store))
        assert len(listed) == 1
        info = listed[0]
        assert info.same_host is True
        assert info.controller_alive is False
        assert info.cli_running is True
        assert info.can_drop is False
        assert info.drop_refusal is not None and "keeper" in info.drop_refusal
        # Never leak prompt, tool output, or nonce in KeptRunInfo.
        rendered = repr(info)
        assert secret_prompt not in rendered
        assert "secret-tool-output-99" not in rendered
        assert secret_nonce not in rendered

        # Refuses drop both with store and with allow_without_session_store=True!
        with pytest.raises(ValueError, match="keeper or guard is still running"):
            asyncio.run(drop_kept_run(keep_in, "sess-live-keeper", session_store=store))
        with pytest.raises(ValueError, match="keeper or guard is still running"):
            asyncio.run(
                drop_kept_run(
                    keep_in,
                    "sess-live-keeper",
                    session_store=None,
                    allow_without_session_store=True,
                )
            )
        assert run_dir.is_dir()
        assert state_dir.is_dir()
    finally:
        # Stop the real keeper cleanly before teardown.
        subprocess.run(
            [sys.executable, "-I", _keeper.__file__, str(run_dir), "stop", "0"],
            check=False,
            timeout=15,
        )
        if stand_in.poll() is None:
            stand_in.kill()
            stand_in.wait(timeout=10)

    # Once stopped, listing shows cli_running=False and drop succeeds.
    store = InMemorySessionStore()
    after_stop = asyncio.run(list_kept_runs(keep_in, session_store=store))
    assert after_stop[0].cli_running is False
    assert after_stop[0].can_drop is True
    assert asyncio.run(drop_kept_run(keep_in, "sess-live-keeper", session_store=store)) is True
    assert not run_dir.exists()
    assert not state_dir.exists()


def test_lock_held_without_control_socket_detected_and_refused(tmp_path: Path) -> None:
    keep_in = tmp_path / "keep"
    run_dir, _ = _make_kept_dir(keep_in, "sess-dying-guard", log_secret_text="hello")
    store = InMemorySessionStore()

    guard = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import fcntl, os, sys\n"
                "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o600)\n"
                "fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
                "print('locked', flush=True)\n"
                "sys.stdin.readline()\n"
            ),
            str(run_dir / "lock"),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert guard.stdout is not None
        assert guard.stdout.readline().strip() == "locked"
        listed = asyncio.run(list_kept_runs(keep_in, session_store=store))
        assert listed[0].cli_running is True
        assert listed[0].can_drop is False
        with pytest.raises(ValueError, match="keeper or guard is still running"):
            asyncio.run(drop_kept_run(keep_in, "sess-dying-guard", session_store=store))
    finally:
        assert guard.stdin is not None
        guard.stdin.write("\n")
        guard.stdin.flush()
        guard.wait(timeout=10)


def test_rebooted_host_and_no_store_opt_in(tmp_path: Path) -> None:
    keep_in = tmp_path / "keep"
    run_dir, state_dir = _make_kept_dir(
        keep_in,
        "sess-old-boot",
        host="different-boot-id",
        with_state="state-old-boot",
    )
    assert state_dir is not None
    (run_dir / "controller").write_text(
        ProcessIdentity(
            host_boot_id="different-boot-id", pid=424242, start_id="1"
        ).model_dump_json(),
        encoding="utf-8",
    )

    # Without a session store: list reports unknown session/host/cli and can_drop=False.
    listed_no_store = asyncio.run(list_kept_runs(keep_in))
    assert len(listed_no_store) == 1
    info = listed_no_store[0]
    assert info.same_host is False
    assert info.cli_running is None
    assert info.controller_pid == 424242
    assert info.controller_alive is None
    assert info.session_exists is None
    assert info.can_drop is False
    assert info.drop_refusal is not None and "allow_without_session_store" in info.drop_refusal

    # Refuses drop without store unless explicitly opted in.
    with pytest.raises(ValueError, match="allow_without_session_store"):
        asyncio.run(drop_kept_run(keep_in, "sess-old-boot"))
    assert run_dir.is_dir()

    # With explicit opt-in and free locks, drop succeeds cleanly.
    assert (
        asyncio.run(
            drop_kept_run(
                keep_in,
                "sess-old-boot",
                session_store=None,
                allow_without_session_store=True,
            )
        )
        is True
    )
    assert not run_dir.exists()
    assert not state_dir.exists()


def test_remounted_volume_path_traversal_and_symlink_safety(tmp_path: Path) -> None:
    keep_in = tmp_path / "new-mount" / "keep"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "important.txt").write_text("do not delete", encoding="utf-8")
    outside_state = tmp_path / "state-outside"
    outside_state.mkdir()

    # Remounted volume: old absolute paths recorded in run.json, plus traversal entries.
    run_dir, state_dir = _make_kept_dir(
        keep_in,
        "sess-remount",
        with_state="state-remount1",
        directories_override=[
            "/old/mount/keep/sess-remount",
            "/old/mount/keep/state-remount1",
            "../outside",
            "../state-outside",
            str(outside),
        ],
    )
    assert state_dir is not None

    # Symlink placed inside keep_in pointing outside.
    sym_run = keep_in / "sess-symlink"
    sym_run.symlink_to(outside)

    store = InMemorySessionStore()
    listed = asyncio.run(list_kept_runs(keep_in, session_store=store))
    assert [item.session_id for item in listed] == ["sess-remount"]
    assert listed[0].state_directory == state_dir.resolve()

    # Dropping remounted run removes its remounted state-* dir and leaves outside untouched.
    assert asyncio.run(drop_kept_run(keep_in, "sess-remount", session_store=store)) is True
    assert not run_dir.exists()
    assert not state_dir.exists()
    assert (outside / "important.txt").read_text(encoding="utf-8") == "do not delete"
    assert outside_state.is_dir()

    # Path traversal and symlink targets are strictly rejected.
    for bad_id in ("../outside", "a/b", "..", ".", "", "state-outside", "sess-symlink"):
        with pytest.raises(ValueError):
            asyncio.run(drop_kept_run(keep_in, bad_id, session_store=store))
    assert (outside / "important.txt").read_text(encoding="utf-8") == "do not delete"

    # Symlink companion state-* referenced in run.json is rejected on both list and drop.
    sym_state = keep_in / "state-symlink"
    sym_state.symlink_to(outside)
    _make_kept_dir(
        keep_in,
        "sess-bad-state",
        directories_override=[str(keep_in / "sess-bad-state"), str(sym_state)],
    )
    listed_sym = asyncio.run(list_kept_runs(keep_in, session_store=store))
    assert listed_sym[0].state_directory is None
    assert listed_sym[0].corrupt is True
    assert listed_sym[0].can_drop is False
    assert listed_sym[0].drop_refusal is not None and "symbolic link" in listed_sym[0].drop_refusal
    with pytest.raises(ValueError, match="symbolic link"):
        asyncio.run(drop_kept_run(keep_in, "sess-bad-state", session_store=store))
    assert (outside / "important.txt").read_text(encoding="utf-8") == "do not delete"

    # Symlink keep_in root is rejected on both list and drop.
    keep_link = tmp_path / "keep-link"
    keep_link.symlink_to(keep_in)
    with pytest.raises(ValueError, match="symbolic link"):
        asyncio.run(list_kept_runs(keep_link, session_store=store))
    with pytest.raises(ValueError, match="symbolic link"):
        asyncio.run(drop_kept_run(keep_link, "sess-bad-state", session_store=store))

    # Group/world-writable keep_in root is rejected on both list and drop.
    keep_in.chmod(0o777)
    try:
        with pytest.raises(ExternalAgentError, match="only the current user can write"):
            asyncio.run(list_kept_runs(keep_in, session_store=store))
        with pytest.raises(ExternalAgentError, match="only the current user can write"):
            asyncio.run(drop_kept_run(keep_in, "sess-bad-state", session_store=store))
    finally:
        keep_in.chmod(0o700)


def test_corrupt_partial_directories_and_interrupted_drop_idempotency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keep_in = tmp_path / "keep"
    keep_in.mkdir(mode=0o700)
    store = InMemorySessionStore()

    # 1. Missing run.json with torn run.new only.
    torn_dir = keep_in / "sess-torn"
    torn_dir.mkdir(mode=0o700)
    (torn_dir / "run.new").write_text("{incomplete", encoding="utf-8")

    # 2. Invalid JSON in run.json.
    bad_json_dir = keep_in / "sess-bad-json"
    bad_json_dir.mkdir(mode=0o700)
    (bad_json_dir / "run.json").write_text("not-json", encoding="utf-8")

    # 3. Corrupt log header.
    bad_log_dir, _ = _make_kept_dir(keep_in, "sess-bad-log")
    (bad_log_dir / "log").write_bytes(b"wrong header\n")

    # 4. Partial directory whose session in store is still RUNNING -> must refuse drop!
    open_partial = keep_in / "sess-open-partial"
    open_partial.mkdir(mode=0o700)
    (open_partial / "run.new").write_text("{partial", encoding="utf-8")
    asyncio.run(_create_session(store, "sess-open-partial", status=SessionStatus.RUNNING))

    # 5. Healthy orphaned run with state-* to test crash/interruption mid-drop.
    crash_dir, crash_state = _make_kept_dir(keep_in, "sess-mid-crash", with_state="state-mid-crash")
    assert crash_state is not None

    listed = asyncio.run(list_kept_runs(keep_in, session_store=store))
    by_id = {item.session_id: item for item in listed}
    assert by_id["sess-torn"].corrupt is True
    assert by_id["sess-torn"].can_drop is True
    assert by_id["sess-bad-json"].corrupt is True
    assert by_id["sess-bad-json"].can_drop is True
    assert by_id["sess-bad-log"].corrupt is True
    assert by_id["sess-bad-log"].can_drop is True
    assert by_id["sess-open-partial"].corrupt is True
    assert by_id["sess-open-partial"].can_drop is False

    # Open session with corrupt/partial directory is still refused.
    with pytest.raises(ValueError, match="still running"):
        asyncio.run(drop_kept_run(keep_in, "sess-open-partial", session_store=store))

    # Corrupt directories with no open session drop cleanly.
    for sid in ("sess-torn", "sess-bad-json", "sess-bad-log"):
        assert asyncio.run(drop_kept_run(keep_in, sid, session_store=store)) is True
        assert not (keep_in / sid).exists()

    # Simulate process killed mid-drop after state-* and run.json removal, before rmtree(run_dir).
    from cayu.external_agents import kept_runs as kept_runs_mod

    real_remove = kept_runs_mod._remove_tree
    failed_once = False

    def interrupted_remove(path: Path) -> None:
        nonlocal failed_once
        if path == crash_dir.resolve() and not failed_once:
            failed_once = True
            raise RuntimeError("simulated crash mid-drop")
        real_remove(path)

    monkeypatch.setattr(kept_runs_mod, "_remove_tree", interrupted_remove)
    with pytest.raises(RuntimeError, match="simulated crash mid-drop"):
        asyncio.run(drop_kept_run(keep_in, "sess-mid-crash", session_store=store))

    # Companion state-* is already gone (no orphan), run dir stays visible as corrupt=True.
    assert not crash_state.exists()
    assert crash_dir.is_dir()
    mid_list = {
        item.session_id: item for item in asyncio.run(list_kept_runs(keep_in, session_store=store))
    }
    assert mid_list["sess-mid-crash"].corrupt is True
    assert mid_list["sess-mid-crash"].can_drop is True

    # Second drop finishes cleanup idempotently; third returns False.
    assert asyncio.run(drop_kept_run(keep_in, "sess-mid-crash", session_store=store)) is True
    assert not crash_dir.exists()
    assert asyncio.run(drop_kept_run(keep_in, "sess-mid-crash", session_store=store)) is False


def test_delete_session_leaves_keep_in_and_documents_cleanup(tmp_path: Path) -> None:
    doc = CayuApp.delete_session.__doc__ or ""
    assert "keep_in" in doc
    assert "drop_kept_run" in doc
    assert "cayu kept-runs" in doc

    keep_in = tmp_path / "keep"

    async def scenario() -> None:
        app = CayuApp(session_store=SQLiteSessionStore(tmp_path / "sessions.db"))
        try:
            inst = await _create_session(
                app.session_store, "sess-ext-del", status=SessionStatus.COMPLETED
            )
            run_dir, state_dir = _make_kept_dir(
                keep_in, "sess-ext-del", instance_id=inst, with_state="state-ext-del"
            )
            assert state_dir is not None

            report = await app.delete_session("sess-ext-del")
            assert report is not None and report.complete
            # Session deletion does not remove worker-local keep_in directories.
            assert run_dir.is_dir()
            assert state_dir.is_dir()

            listed = await list_kept_runs(keep_in, session_store=app.session_store)
            assert len(listed) == 1
            assert listed[0].session_exists is False
            assert listed[0].can_drop is True

            assert await drop_kept_run(keep_in, "sess-ext-del", session_store=app.session_store)
            assert not run_dir.exists()
            assert not state_dir.exists()
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_store_load_value_error_fails_closed_while_invalid_dir_name_is_tolerated(
    tmp_path: Path,
) -> None:
    keep_in = tmp_path / "keep"
    run_dir, _ = _make_kept_dir(keep_in, "sess-corrupt-record")

    class _CorruptRecordStore(InMemorySessionStore):
        async def load(self, session_id: str) -> Any:
            raise ValueError("corrupt stored session schema")

    store = _CorruptRecordStore()
    with pytest.raises(ValueError, match="corrupt stored session schema"):
        asyncio.run(list_kept_runs(keep_in, session_store=store))
    with pytest.raises(ValueError, match="corrupt stored session schema"):
        asyncio.run(drop_kept_run(keep_in, "sess-corrupt-record", session_store=store))
    assert run_dir.is_dir()

    # An invalid session ID directory name (surrounding whitespace) is tolerated without
    # calling store.load() and can be listed and dropped safely.
    weird_keep = tmp_path / "weird-keep"
    weird_dir, _ = _make_kept_dir(weird_keep, "  spaced-dir  ")
    listed = asyncio.run(list_kept_runs(weird_keep, session_store=store))
    assert len(listed) == 1
    assert listed[0].session_exists is False
    assert listed[0].can_drop is True
    assert asyncio.run(drop_kept_run(weird_keep, "  spaced-dir  ", session_store=store)) is True
    assert not weird_dir.exists()


def test_empty_or_nul_keep_in_is_rejected(tmp_path: Path) -> None:
    store = InMemorySessionStore()
    for bad_root in ("", "bad\x00path"):
        with pytest.raises(ValueError, match="non-empty path"):
            asyncio.run(list_kept_runs(bad_root, session_store=store))
        with pytest.raises(ValueError, match="non-empty path"):
            asyncio.run(drop_kept_run(bad_root, "sess-1", session_store=store))


def test_symlink_controller_and_lock_files_refused_by_list_and_drop(tmp_path: Path) -> None:
    keep_in = tmp_path / "keep"
    outside_file = tmp_path / "target.txt"
    outside_file.write_text("keep", encoding="utf-8")
    store = InMemorySessionStore()

    ctrl_dir, _ = _make_kept_dir(keep_in, "sess-sym-ctrl")
    (ctrl_dir / "controller").symlink_to(outside_file)

    lock_dir, _ = _make_kept_dir(keep_in, "sess-sym-lock")
    (lock_dir / "lock").symlink_to(outside_file)

    listed = {
        item.session_id: item for item in asyncio.run(list_kept_runs(keep_in, session_store=store))
    }
    assert listed["sess-sym-ctrl"].corrupt is True
    assert listed["sess-sym-ctrl"].can_drop is False
    assert (
        listed["sess-sym-ctrl"].drop_refusal is not None
        and "controller" in listed["sess-sym-ctrl"].drop_refusal
    )
    assert listed["sess-sym-lock"].corrupt is True
    assert listed["sess-sym-lock"].can_drop is False
    assert (
        listed["sess-sym-lock"].drop_refusal is not None
        and "lock" in listed["sess-sym-lock"].drop_refusal
    )

    with pytest.raises(ValueError, match="controller file is a symbolic link"):
        asyncio.run(drop_kept_run(keep_in, "sess-sym-ctrl", session_store=store))
    with pytest.raises(ValueError, match="lock file is a symbolic link"):
        asyncio.run(drop_kept_run(keep_in, "sess-sym-lock", session_store=store))
    assert outside_file.read_text(encoding="utf-8") == "keep"


def test_refused_drop_does_not_create_lock_and_control_probe_blocks_unlinked_lock(
    tmp_path: Path,
) -> None:
    keep_in = tmp_path / "keep"
    store = InMemorySessionStore()
    running_inst = asyncio.run(
        _create_session(store, "sess-no-lock-open", status=SessionStatus.RUNNING)
    )
    open_dir, _ = _make_kept_dir(keep_in, "sess-no-lock-open", instance_id=running_inst)
    assert not (open_dir / "lock").exists()

    with pytest.raises(ValueError, match="rejoin_external_agent_run"):
        asyncio.run(drop_kept_run(keep_in, "sess-no-lock-open", session_store=store))
    # Refused drop must not create a new lock file in the directory.
    assert not (open_dir / "lock").exists()

    # Defense-in-depth: even if ``lock`` was unlinked while a keeper still listens on control,
    # drop_kept_run still refuses via the control socket probe.
    work = tmp_path / "work"
    work.mkdir()
    ready_file = work / "cli_ready"
    cli_script = tmp_path / "sleep_cli.py"
    cli_script.write_text(
        f"import pathlib, time\npathlib.Path({str(ready_file)!r}).write_text('ok')\ntime.sleep(60)\n",
        encoding="utf-8",
    )
    live_dir, _ = _make_kept_dir(keep_in, "sess-unlinked-lock", nonce="d" * 64)
    stand_in = subprocess.Popen(
        [sys.executable, "-I", _keeper.__file__, str(live_dir), "start", "0", str(cli_script)],
        cwd=work,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and not ready_file.exists():
            time.sleep(0.02)
        assert ready_file.exists()
        assert (live_dir / "control").exists()
        stand_in.kill()
        stand_in.wait(timeout=10)
        (live_dir / "lock").unlink()
        with pytest.raises(ValueError, match="keeper or guard is still running"):
            asyncio.run(drop_kept_run(keep_in, "sess-unlinked-lock", session_store=store))
        assert live_dir.is_dir()
    finally:
        subprocess.run(
            [sys.executable, "-I", _keeper.__file__, str(live_dir), "stop", "0"],
            check=False,
            timeout=15,
        )
        if stand_in.poll() is None:
            stand_in.kill()
            stand_in.wait(timeout=10)


def test_drop_succeeds_across_brief_shared_lock_probe(tmp_path: Path) -> None:
    keep_in = tmp_path / "keep"
    run_dir, _ = _make_kept_dir(keep_in, "sess-brief-probe")
    lock_path = run_dir / "lock"
    lock_path.write_bytes(b"")
    store = InMemorySessionStore()

    ready = threading.Event()

    def brief_shared_lock() -> None:
        fd = os.open(lock_path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            ready.set()
            time.sleep(0.04)
        finally:
            os.close(fd)

    probe_thread = threading.Thread(target=brief_shared_lock)
    probe_thread.start()
    assert ready.wait(timeout=5.0)
    try:
        assert asyncio.run(drop_kept_run(keep_in, "sess-brief-probe", session_store=store)) is True
        assert not run_dir.exists()
    finally:
        probe_thread.join(timeout=5.0)


def test_unrelated_directories_are_ignored_by_list_and_refused_without_mutation(
    tmp_path: Path,
) -> None:
    keep_in = tmp_path / "parent"
    keep_in.mkdir(mode=0o700)

    # Unrelated directories: one with user files + a `log/` subdirectory, one empty.
    backups = keep_in / "backups"
    backups.mkdir(mode=0o700)
    (backups / "important.txt").write_text("keep forever", encoding="utf-8")
    (backups / "log").mkdir(mode=0o700)
    (backups / "log" / "archive.txt").write_text("old logs", encoding="utf-8")

    empty_dir = keep_in / "empty-dir"
    empty_dir.mkdir(mode=0o700)

    # Actual partial kept-run directories (with recognized markers) still show up.
    partial_run = keep_in / "sess-partial-marker"
    partial_run.mkdir(mode=0o700)
    (partial_run / "run.new").write_text("{torn", encoding="utf-8")

    store = InMemorySessionStore()
    listed = asyncio.run(list_kept_runs(keep_in, session_store=store))
    assert [item.session_id for item in listed] == ["sess-partial-marker"]
    assert listed[0].corrupt is True
    assert listed[0].can_drop is True

    # Dropping unrelated directories is refused BEFORE creating a `controller` file.
    for unrelated in ("backups", "empty-dir"):
        with pytest.raises(ValueError, match="does not appear to be a kept run directory"):
            asyncio.run(drop_kept_run(keep_in, unrelated, session_store=store))
        with pytest.raises(ValueError, match="does not appear to be a kept run directory"):
            asyncio.run(
                drop_kept_run(
                    keep_in,
                    unrelated,
                    session_store=None,
                    allow_without_session_store=True,
                )
            )
    assert (backups / "important.txt").read_text(encoding="utf-8") == "keep forever"
    assert (backups / "log" / "archive.txt").read_text(encoding="utf-8") == "old logs"
    assert not (backups / "controller").exists()
    assert not (empty_dir / "controller").exists()
    assert empty_dir.is_dir()

    # The partial kept-run directory with a real marker still drops cleanly.
    assert asyncio.run(drop_kept_run(keep_in, "sess-partial-marker", session_store=store)) is True
    assert not partial_run.exists()


async def _open_store_pair(
    backend: str, tmp_path: Path, postgres_dsn: str | None
) -> tuple[SessionStore, TaskStore]:
    if backend == "memory":
        return InMemorySessionStore(), InMemoryTaskStore()
    if backend == "sqlite":
        db_path = tmp_path / "shared.db"
        return SQLiteSessionStore(db_path), SQLiteTaskStore(db_path)
    assert postgres_dsn is not None
    session_store = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
    await session_store.ensure_schema()
    task_store = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
    return session_store, task_store


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_unsettled_worker_tasks_refuse_drop_until_settled(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    postgres_dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None
    keep_in = tmp_path / "keep"

    async def scenario() -> None:
        session_store, task_store = await _open_store_pair(backend, tmp_path, postgres_dsn)
        try:
            # Case A: COMPLETED session whose worker task was not yet completed.
            sid_done = f"sess-done-task-{backend}"
            inst_done = await _create_session(
                session_store, sid_done, status=SessionStatus.COMPLETED
            )
            _make_kept_dir(keep_in, sid_done, instance_id=inst_done, write_end_frame=True)
            t_done = await task_store.create_task(TaskCreate(type="cli-run", input={"case": "a"}))
            c_done = await task_store.claim_task(worker_id="worker-a", lease_seconds=60)
            assert c_done is not None and c_done.id == t_done.id
            a_done = await task_store.attach_task(
                c_done.id,
                session_id=sid_done,
                session_invocation=SessionInvocationBinding(
                    id=sid_done,
                    session_instance_id=inst_done,
                    invocation=session_invocation_from_task(c_done.invocation, session_id=sid_done),
                ),
                worker_id="worker-a",
                claim_generation=c_done.claim_generation,
            )

            # Case B: INTERRUPTED session whose worker task is parked on kept_run_wait.
            sid_int = f"sess-int-parked-{backend}"
            inst_int = await _create_session(
                session_store, sid_int, status=SessionStatus.INTERRUPTED
            )
            sess_int = await session_store.load(sid_int)
            assert sess_int is not None
            _make_kept_dir(keep_in, sid_int, instance_id=inst_int, write_end_frame=True)
            t_int = await task_store.create_task(TaskCreate(type="cli-run", input={"case": "b"}))
            c_int = await task_store.claim_task(worker_id="worker-b", lease_seconds=60)
            assert c_int is not None and c_int.id == t_int.id
            a_int = await task_store.attach_task(
                c_int.id,
                session_id=sid_int,
                session_invocation=SessionInvocationBinding(
                    id=sid_int,
                    session_instance_id=inst_int,
                    invocation=session_invocation_from_task(c_int.invocation, session_id=sid_int),
                ),
                worker_id="worker-b",
                claim_generation=c_int.claim_generation,
            )
            await task_store.release_interrupted_task_worker(
                interrupted_task_handoff_request(
                    a_int,
                    session_run_epoch=sess_int.run_epoch,
                    parked=kept_run_wait(sess_int),
                )
            )

            # Both must be reported can_drop=False and refused by drop_kept_run.
            listed = {
                item.session_id: item
                for item in await list_kept_runs(
                    keep_in, session_store=session_store, task_store=task_store
                )
            }
            assert listed[sid_done].can_drop is False
            assert (
                listed[sid_done].drop_refusal is not None
                and "continue_kept_runs" in listed[sid_done].drop_refusal
            )
            assert listed[sid_int].can_drop is False
            assert (
                listed[sid_int].drop_refusal is not None
                and "parked on this kept run" in listed[sid_int].drop_refusal
            )

            with pytest.raises(ValueError, match="continue_kept_runs"):
                await drop_kept_run(
                    keep_in, sid_done, session_store=session_store, task_store=task_store
                )
            with pytest.raises(ValueError, match="parked on this kept run"):
                await drop_kept_run(
                    keep_in, sid_int, session_store=session_store, task_store=task_store
                )
            assert (keep_in / sid_done).is_dir()
            assert (keep_in / sid_int).is_dir()

            # Once the task for Case A completes, dropping Case A succeeds.
            await task_store.complete_task(
                a_done.id,
                {"session_id": sid_done},
                worker_id="worker-a",
                claim_generation=a_done.claim_generation,
            )
            listed_after = {
                item.session_id: item
                for item in await list_kept_runs(
                    keep_in, session_store=session_store, task_store=task_store
                )
            }
            assert listed_after[sid_done].can_drop is True
            assert (
                await drop_kept_run(
                    keep_in, sid_done, session_store=session_store, task_store=task_store
                )
                is True
            )
            assert not (keep_in / sid_done).exists()
        finally:
            for st in (task_store, session_store):
                close = getattr(st, "close", None)
                if close is not None:
                    await close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_missing_terminal_event_refuses_drop_until_repaired(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    postgres_dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None
    keep_in = tmp_path / "keep"

    async def scenario() -> None:
        session_store, task_store = await _open_store_pair(backend, tmp_path, postgres_dsn)
        try:
            # 1. COMPLETED session whose worker task ALREADY completed, but SESSION_COMPLETED
            #    event was lost before publication -> still needs event repair!
            sid_done = f"sess-missing-done-ev-{backend}"
            inst_done = await _create_session(
                session_store,
                sid_done,
                status=SessionStatus.COMPLETED,
                record_terminal_event=False,
            )
            _make_kept_dir(keep_in, sid_done, instance_id=inst_done, write_end_frame=True)
            t_done = await task_store.create_task(TaskCreate(type="cli-run", input={"case": "ev"}))
            c_done = await task_store.claim_task(worker_id="worker-ev", lease_seconds=60)
            assert c_done is not None and c_done.id == t_done.id
            a_done = await task_store.attach_task(
                c_done.id,
                session_id=sid_done,
                session_invocation=SessionInvocationBinding(
                    id=sid_done,
                    session_instance_id=inst_done,
                    invocation=session_invocation_from_task(c_done.invocation, session_id=sid_done),
                ),
                worker_id="worker-ev",
                claim_generation=c_done.claim_generation,
            )
            await task_store.complete_task(
                a_done.id,
                {"session_id": sid_done},
                worker_id="worker-ev",
                claim_generation=a_done.claim_generation,
            )

            # 2. FAILED and INTERRUPTED sessions without task_store, also missing terminal events.
            sid_fail = f"sess-missing-fail-ev-{backend}"
            inst_fail = await _create_session(
                session_store,
                sid_fail,
                status=SessionStatus.FAILED,
                record_terminal_event=False,
            )
            _make_kept_dir(keep_in, sid_fail, instance_id=inst_fail, write_end_frame=True)

            sid_int = f"sess-missing-int-ev-{backend}"
            inst_int = await _create_session(
                session_store,
                sid_int,
                status=SessionStatus.INTERRUPTED,
                record_terminal_event=False,
            )
            _make_kept_dir(keep_in, sid_int, instance_id=inst_int, write_end_frame=True)

            # Refused both with task_store and without task_store.
            for ts in (task_store, None):
                listed = {
                    item.session_id: item
                    for item in await list_kept_runs(
                        keep_in, session_store=session_store, task_store=ts
                    )
                }
                for sid, event_type in (
                    (sid_done, EventType.SESSION_COMPLETED),
                    (sid_fail, EventType.SESSION_FAILED),
                    (sid_int, EventType.SESSION_INTERRUPTED),
                ):
                    assert listed[sid].can_drop is False
                    assert listed[sid].drop_refusal is not None
                    assert event_type.value in listed[sid].drop_refusal
                    assert "recover_external_agent_run" in listed[sid].drop_refusal
                    with pytest.raises(ValueError, match=event_type.value):
                        await drop_kept_run(
                            keep_in, sid, session_store=session_store, task_store=ts
                        )
                    assert (keep_in / sid).is_dir()

            # Once each missing terminal event is repaired, listing reports can_drop=True and drop succeeds.
            for sid, event_type in (
                (sid_done, EventType.SESSION_COMPLETED),
                (sid_fail, EventType.SESSION_FAILED),
                (sid_int, EventType.SESSION_INTERRUPTED),
            ):
                await session_store.append_event(
                    sid, Event(type=event_type, session_id=sid, payload={})
                )
            repaired = {
                item.session_id: item
                for item in await list_kept_runs(
                    keep_in, session_store=session_store, task_store=task_store
                )
            }
            for sid in (sid_done, sid_fail, sid_int):
                assert repaired[sid].can_drop is True
                assert (
                    await drop_kept_run(
                        keep_in, sid, session_store=session_store, task_store=task_store
                    )
                    is True
                )
                assert not (keep_in / sid).exists()
        finally:
            for st in (task_store, session_store):
                close = getattr(st, "close", None)
                if close is not None:
                    await close()

    asyncio.run(scenario())
