"""Real-container controller-kill rejoin tests for sandbox-kept external agent runs."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import NoReturn
from uuid import uuid4

import pytest

from cayu import CayuApp
from cayu.deadlines import ExecutionDeadlineExceeded
from cayu.events import EventType
from cayu.external_agents import (
    ClaudeAgentAdapter,
    ExternalAgentError,
    docker_agent_launch,
    drop_kept_run,
    list_kept_runs,
    recover_external_agent_run,
    rejoin_external_agent_run,
)
from cayu.sessions.records import SessionStatus
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore

_REQUIRE_ENV = "CAYU_REQUIRE_DOCKER_CODING"
_IMAGE_ENV = "CAYU_DOCKER_CODING_IMAGE"
_FALLBACK_IMAGE = "python:3.13-slim-bookworm"

pytestmark = pytest.mark.process

# Scripted Claude Code CLI that emits streaming usage, asks for tool approval,
# waits until approved, emits a second step + final result, and exits 0.
_SCRIPTED_CLI = """\
#!/usr/bin/env python3
import json, os, sys

def send(message):
    print(json.dumps({**message, "session_id": "s"}), flush=True)

def step(number, text):
    start = {"id": f"m{number}", "model": "test-model", "usage": {"input_tokens": 5, "output_tokens": 0}}
    for event in (
        {"type": "message_start", "message": start},
        {"type": "message_delta", "usage": {"output_tokens": 3}},
        {"type": "message_stop"},
    ):
        send({
            "type": "stream_event",
            "event": event,
            "parent_tool_use_id": None,
            "uuid": f"e{number}-{event['type']}",
        })
    send({
        "type": "assistant",
        "parent_tool_use_id": None,
        "uuid": f"a{number}",
        "message": {
            "id": f"m{number}",
            "model": "test-model",
            "role": "assistant",
            "content": [{"type": "text", "text": text}],
        },
    })

def ask(number):
    send({
        "type": "control_request",
        "request_id": f"ask{number}",
        "request": {
            "subtype": "hook_callback",
            "callback_id": "hook_0",
            "tool_use_id": f"tool{number}",
            "input": {"tool_name": "Read", "tool_input": {"n": number}},
        },
    })

with open("cli-pid", "w") as handle:
    handle.write(f"{os.getpid()}\\n")

for line in sys.stdin:
    message = json.loads(line)
    if message["type"] == "control_request":
        send({
            "type": "control_response",
            "response": {
                "subtype": "success",
                "request_id": message["request_id"],
                "response": {},
            },
        })
    elif message["type"] == "user":
        with open("prompt-received", "w") as handle:
            handle.write(message["message"]["content"] + "\\n")
        step(1, "first-step")
        ask(1)
    elif message["type"] == "control_response":
        answered = message["response"]["request_id"]
        with open("answers", "a") as handle:
            handle.write(answered + "\\n")
        if answered == "ask1":
            step(2, "second-step")
            send({
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "duration_ms": 1,
                "duration_api_ms": 1,
                "num_turns": 2,
                "result": "final-answer",
                "structured_output": "final-answer",
                "usage": {"input_tokens": 10, "output_tokens": 6},
                "total_cost_usd": 0,
            })
            sys.exit(0)
"""

# Subprocess helper: Controller 1 starts the run and blocks inside authorize()
# once the first tool request arrives so the test can SIGKILL Controller 1 mid-run.
_CONTROLLER_1_SCRIPT = """\
import asyncio, json, sys
from pathlib import Path
from cayu import CayuApp, RunRequest
from cayu.deadlines import ExecutionDeadline
from cayu.external_agents import ClaudeAgentAdapter, docker_agent_launch, run_external_agent
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore

cfg = json.loads(sys.argv[1])

async def main():
    app = CayuApp(
        session_store=SQLiteSessionStore(Path(cfg["sessions_db"])),
        task_store=SQLiteTaskStore(Path(cfg["tasks_db"])),
        enable_logging=False,
    )
    async def authorize(name, arguments, call_id):
        Path(cfg["ready_file"]).write_text(json.dumps({"call_id": call_id, "name": name}))
        await asyncio.sleep(600)
        return True
    try:
        adapter = ClaudeAgentAdapter(
            model="test-model",
            launch=lambda _ctx: docker_agent_launch(
                image=cfg["image"],
                cli=cfg["cli"],
                workspace=Path(cfg["workspace"]),
                network=cfg["network"],
                environment={},
                close_timeout_s=cfg.get("close_timeout_s", 10.0),
                keep=True,
            ),
        )
        await run_external_agent(
            app,
            RunRequest(
                agent_name="external",
                messages=[],
                execution_deadline=ExecutionDeadline.after(cfg["deadline_s"]),
            ),
            adapter,
            prompt="solve-task",
            authorize=authorize,
        )
    finally:
        await app.aclose()

asyncio.run(main())
"""

# Subprocess helper: Fresh Controller 2 with NO shared local directory rejoins
# using only the shared SQLite stores and Docker daemon.
_CONTROLLER_2_SCRIPT = """\
import asyncio, json, sys
from pathlib import Path
from cayu import CayuApp
from cayu.external_agents import ClaudeAgentAdapter, docker_agent_launch, rejoin_external_agent_run
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore

cfg = json.loads(sys.argv[1])

async def main():
    app = CayuApp(
        session_store=SQLiteSessionStore(Path(cfg["sessions_db"])),
        task_store=SQLiteTaskStore(Path(cfg["tasks_db"])),
        enable_logging=False,
    )
    approved = []
    async def authorize(name, arguments, call_id):
        approved.append({"name": name, "arguments": arguments, "call_id": call_id})
        return True
    try:
        adapter = ClaudeAgentAdapter(
            model="test-model",
            launch=lambda _ctx: docker_agent_launch(
                image=cfg["image"],
                cli=cfg["cli"],
                workspace=Path(cfg["workspace"]),
                network=cfg["network"],
                environment={},
                close_timeout_s=cfg.get("close_timeout_s", 10.0),
                keep=True,
            ),
        )
        result = await rejoin_external_agent_run(
            app,
            cfg["session_id"],
            adapter,
            authorize=authorize,
        )
        print(json.dumps({"output": result.output, "session_id": result.session_id, "approved": approved}))
    finally:
        await app.aclose()

asyncio.run(main())
"""


def _docker_and_image_or_skip() -> tuple[str, str]:
    docker_path = os.environ.get("CAYU_DOCKER_PATH") or shutil.which("docker")
    if docker_path is None:
        _unavailable("docker CLI is required")
    try:
        subprocess.run(
            [docker_path, "info"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=20,
        )
    except Exception as exc:
        _unavailable(f"Docker daemon unavailable: {exc}")
    candidates = [os.environ[_IMAGE_ENV]] if _IMAGE_ENV in os.environ else [_FALLBACK_IMAGE]
    for image in candidates:
        probe = subprocess.run(
            [docker_path, "image", "inspect", "--format", "{{.Id}}", image],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if probe.returncode == 0 and probe.stdout.strip().startswith("sha256:"):
            return docker_path, image
    _unavailable(f"Docker image unavailable (tried {candidates!r})")
    raise AssertionError("unreachable")


def _unavailable(reason: str) -> NoReturn:
    if os.environ.get(_REQUIRE_ENV) == "1":
        pytest.fail(reason)
    pytest.skip(reason)


def _container_exists(docker_path: str, container_id: str) -> bool:
    probe = subprocess.run(
        [docker_path, "inspect", container_id],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=15,
    )
    return probe.returncode == 0


def _container_running(docker_path: str, container_id: str) -> bool:
    probe = subprocess.run(
        [docker_path, "inspect", "--format", "{{.State.Running}}", container_id],
        capture_output=True,
        text=True,
        timeout=15,
    )
    return probe.returncode == 0 and probe.stdout.strip() == "true"


def _spawn_controller_1_and_sigkill(
    tmp_path: Path,
    *,
    image: str,
    network: str,
    deadline_s: float = 60.0,
    close_timeout_s: float = 10.0,
) -> tuple[Path, Path, Path, Path, str, str]:
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    cli = workspace / "fake_claude"
    cli.write_text(_SCRIPTED_CLI, encoding="utf-8")
    cli.chmod(0o755)
    sessions_db = tmp_path / "sessions.db"
    tasks_db = tmp_path / "tasks.db"
    ready_file = tmp_path / "ready.json"
    c1_home = tmp_path / "c1-home"
    c1_tmp = tmp_path / "c1-tmp"
    c1_home.mkdir()
    c1_tmp.mkdir()
    cfg = {
        "sessions_db": str(sessions_db),
        "tasks_db": str(tasks_db),
        "ready_file": str(ready_file),
        "image": image,
        "cli": str(cli),
        "workspace": str(workspace),
        "network": network,
        "deadline_s": deadline_s,
        "close_timeout_s": close_timeout_s,
    }
    env1 = {
        **os.environ,
        "HOME": str(c1_home),
        "TMPDIR": str(c1_tmp),
    }
    proc1 = subprocess.Popen(
        [sys.executable, "-c", _CONTROLLER_1_SCRIPT, json.dumps(cfg)],
        env=env1,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 45.0
        while not ready_file.exists():
            if proc1.poll() is not None:
                out, err = proc1.communicate(timeout=5)
                raise AssertionError(
                    f"Controller 1 exited early ({proc1.returncode}): stdout={out!r} stderr={err!r}"
                )
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for Controller 1 to reach authorize()")
            time.sleep(0.05)
        os.kill(proc1.pid, signal.SIGKILL)
        proc1.wait(timeout=10)
    finally:
        if proc1.poll() is None:
            proc1.kill()
            proc1.wait(timeout=10)
    # Remove Controller 1's entire local home/tmp to prove zero shared local state.
    shutil.rmtree(c1_home, ignore_errors=True)
    shutil.rmtree(c1_tmp, ignore_errors=True)

    async def _read_stored() -> tuple[str, str]:
        store = SQLiteSessionStore(sessions_db)
        try:
            runs = await store.list_kept_external_runs()
            assert len(runs) == 1
            return runs[0].session_id, str(runs[0].locator["container_id"])
        finally:
            await store.close()

    session_id, container_id = asyncio.run(_read_stored())
    return workspace, cli, sessions_db, tasks_db, session_id, container_id


def test_docker_kept_run_survives_controller_sigkill_without_shared_local_dir(
    tmp_path: Path,
) -> None:
    pytest.importorskip("claude_agent_sdk")
    docker_path, image = _docker_and_image_or_skip()
    network = f"cayu-kept-live-{uuid4().hex[:12]}"
    container_id: str | None = None
    subprocess.run(
        [docker_path, "network", "create", "--internal", network],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=20,
    )
    try:
        workspace, cli, sessions_db, tasks_db, session_id, container_id = (
            _spawn_controller_1_and_sigkill(tmp_path, image=image, network=network)
        )
        assert _container_running(docker_path, container_id)

        # Fresh Controller 2 subprocess with isolated HOME/TMPDIR and ONLY the shared DB + Docker.
        c2_home = tmp_path / "c2-home"
        c2_tmp = tmp_path / "c2-tmp"
        c2_home.mkdir()
        c2_tmp.mkdir()
        cfg2 = {
            "sessions_db": str(sessions_db),
            "tasks_db": str(tasks_db),
            "session_id": session_id,
            "image": image,
            "cli": str(cli),
            "workspace": str(workspace),
            "network": network,
        }
        proc2 = subprocess.run(
            [sys.executable, "-c", _CONTROLLER_2_SCRIPT, json.dumps(cfg2)],
            env={**os.environ, "HOME": str(c2_home), "TMPDIR": str(c2_tmp)},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc2.returncode == 0, f"Controller 2 failed: {proc2.stderr}"
        payload = json.loads(proc2.stdout.strip().splitlines()[-1])
        assert payload["output"] == "final-answer"
        assert payload["session_id"] == session_id
        assert len(payload["approved"]) == 1
        assert payload["approved"][0]["name"] == "Read"

        # Container removed and durable store record deleted.
        assert not _container_exists(docker_path, container_id)

        async def _verify_store() -> None:
            store = SQLiteSessionStore(sessions_db)
            try:
                assert await store.load_kept_external_run(session_id) is None
                session = await store.load(session_id)
                assert session is not None and session.status is SessionStatus.COMPLETED
                events = await store.load_events(session_id)
                model_events = [e for e in events if e.type is EventType.MODEL_COMPLETED]
                assert len(model_events) >= 2
                total_input = sum(
                    e.payload.get("usage", {}).get("input_tokens", 0) for e in model_events
                )
                total_output = sum(
                    e.payload.get("usage", {}).get("output_tokens", 0) for e in model_events
                )
                assert total_input == 10
                assert total_output == 6
            finally:
                await store.close()

        asyncio.run(_verify_store())
    finally:
        if container_id is not None:
            subprocess.run(
                [docker_path, "rm", "-f", container_id],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=20,
            )
        subprocess.run(
            [docker_path, "network", "rm", network],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
        )


def test_docker_kept_run_deadline_kills_cli_and_container_exits_automatically(
    tmp_path: Path,
) -> None:
    pytest.importorskip("claude_agent_sdk")
    docker_path, image = _docker_and_image_or_skip()
    network = f"cayu-kept-ddl-{uuid4().hex[:12]}"
    container_id: str | None = None
    subprocess.run(
        [docker_path, "network", "create", "--internal", network],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=20,
    )
    try:
        # Short deadline (~4s) and short close grace (2s -> container PID 1 sleeps ~14s max).
        workspace, cli, sessions_db, tasks_db, session_id, container_id = (
            _spawn_controller_1_and_sigkill(
                tmp_path,
                image=image,
                network=network,
                deadline_s=5.0,
                close_timeout_s=1.0,
            )
        )
        # Nobody returns: bounded PID 1 must cause the container to exit automatically.
        wait_until = time.monotonic() + 30.0
        while _container_running(docker_path, container_id):
            if time.monotonic() > wait_until:
                raise AssertionError("Bounded kept container did not exit after deadline + grace.")
            time.sleep(0.25)

        # Late Controller 2 arrives after container exited -> reads signed END(deadline) via docker cp.
        async def _late_rejoin() -> None:
            app = CayuApp(
                session_store=SQLiteSessionStore(sessions_db),
                task_store=SQLiteTaskStore(tasks_db),
                enable_logging=False,
            )
            try:
                adapter = ClaudeAgentAdapter(
                    model="test-model",
                    launch=lambda _ctx: docker_agent_launch(
                        image=image,
                        cli=str(cli),
                        workspace=workspace,
                        network=network,
                        environment={},
                        keep=True,
                    ),
                )
                with pytest.raises(ExecutionDeadlineExceeded):
                    await rejoin_external_agent_run(app, session_id, adapter)
                assert await app.session_store.load_kept_external_run(session_id) is None
            finally:
                await app.aclose()

        asyncio.run(_late_rejoin())
        assert not _container_exists(docker_path, container_id)
    finally:
        if container_id is not None:
            subprocess.run(
                [docker_path, "rm", "-f", container_id],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=20,
            )
        subprocess.run(
            [docker_path, "network", "rm", network],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
        )


def test_docker_kept_run_killed_container_and_tampered_log_rejected(
    tmp_path: Path,
) -> None:
    pytest.importorskip("claude_agent_sdk")
    docker_path, image = _docker_and_image_or_skip()
    network = f"cayu-kept-sec-{uuid4().hex[:12]}"
    container_ids: list[str] = []
    subprocess.run(
        [docker_path, "network", "create", "--internal", network],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=20,
    )
    try:
        # Case A: Tampered log (forged END frame appended inside container) is rejected by HMAC.
        run_a = tmp_path / "tamper"
        run_a.mkdir()
        ws_a, cli_a, sdb_a, tdb_a, sid_a, cid_a = _spawn_controller_1_and_sigkill(
            run_a, image=image, network=network
        )
        container_ids.append(cid_a)
        # Append a forged END frame with an all-zero MAC into /run/cayu-keeper/log.
        forged_script = (
            "import struct\n"
            "with open('/run/cayu-keeper/log', 'ab') as f:\n"
            "    f.write(struct.pack('>cQI32s', b'x', 999, 1, b'\\x00'*32) + b'0')\n"
        )
        subprocess.run(
            [docker_path, "exec", "--user", "0:0", cid_a, "python3", "-I", "-c", forged_script],
            check=True,
            timeout=20,
        )

        async def _verify_tamper_rejected() -> None:
            app = CayuApp(
                session_store=SQLiteSessionStore(sdb_a),
                task_store=SQLiteTaskStore(tdb_a),
                enable_logging=False,
            )
            try:
                adapter = ClaudeAgentAdapter(
                    model="test-model",
                    launch=lambda _ctx: docker_agent_launch(
                        image=image,
                        cli=str(cli_a),
                        workspace=ws_a,
                        network=network,
                        environment={},
                        keep=True,
                    ),
                )
                with pytest.raises(ValueError, match="authentication|sequence|tamper|END"):
                    await rejoin_external_agent_run(app, sid_a, adapter)
                # Explicit recovery cleans up tampered run & container.
                recovered = await recover_external_agent_run(app, sid_a, evidence_id="tamper-ev")
                assert recovered.status is SessionStatus.INTERRUPTED
                assert await app.session_store.load_kept_external_run(sid_a) is None
            finally:
                await app.aclose()

        asyncio.run(_verify_tamper_rejected())
        assert not _container_exists(docker_path, cid_a)

        # Case B: Killed guest container with no signed END fails cleanly (never fabricates completion).
        run_b = tmp_path / "killed"
        run_b.mkdir()
        ws_b, cli_b, sdb_b, tdb_b, sid_b, cid_b = _spawn_controller_1_and_sigkill(
            run_b, image=image, network=network
        )
        container_ids.append(cid_b)
        subprocess.run([docker_path, "kill", cid_b], check=True, timeout=20)

        async def _verify_killed_fails() -> None:
            app = CayuApp(
                session_store=SQLiteSessionStore(sdb_b),
                task_store=SQLiteTaskStore(tdb_b),
                enable_logging=False,
            )
            try:
                adapter = ClaudeAgentAdapter(
                    model="test-model",
                    launch=lambda _ctx: docker_agent_launch(
                        image=image,
                        cli=str(cli_b),
                        workspace=ws_b,
                        network=network,
                        environment={},
                        keep=True,
                    ),
                )
                with pytest.raises(ExternalAgentError):
                    await rejoin_external_agent_run(app, sid_b, adapter)
                session = await app.session_store.load(sid_b)
                assert session is not None and session.status is SessionStatus.FAILED
                assert await app.session_store.load_kept_external_run(sid_b) is None
            finally:
                await app.aclose()

        asyncio.run(_verify_killed_fails())
        assert not _container_exists(docker_path, cid_b)
    finally:
        for cid in container_ids:
            subprocess.run(
                [docker_path, "rm", "-f", cid],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=20,
            )
        subprocess.run(
            [docker_path, "network", "rm", network],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
        )


def test_docker_kept_run_list_and_drop_after_crash_between_completion_and_cleanup(
    tmp_path: Path,
) -> None:
    pytest.importorskip("claude_agent_sdk")
    docker_path, image = _docker_and_image_or_skip()
    network = f"cayu-kept-drop-{uuid4().hex[:12]}"
    container_id: str | None = None
    subprocess.run(
        [docker_path, "network", "create", "--internal", network],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=20,
    )
    try:
        _, _, sessions_db, tasks_db, session_id, container_id = _spawn_controller_1_and_sigkill(
            tmp_path, image=image, network=network
        )

        async def _verify_list_and_drop() -> None:
            store = SQLiteSessionStore(sessions_db)
            task_store = SQLiteTaskStore(tasks_db)
            try:
                infos = await list_kept_runs(None, session_store=store, task_store=task_store)
                assert len(infos) == 1
                info = infos[0]
                assert info.session_id == session_id
                assert info.backend == "docker"
                assert info.container_id == container_id
                assert info.cli_running is True
                assert info.can_drop is False
                # Dropping while session is open and CLI is running is refused.
                with pytest.raises(ValueError, match="still running"):
                    await drop_kept_run(
                        None, session_id, session_store=store, task_store=task_store
                    )
            finally:
                await task_store.close()
                await store.close()

            # Simulate crash after recovery settled session/task but before deleting the durable row.
            app = CayuApp(
                session_store=SQLiteSessionStore(sessions_db),
                task_store=SQLiteTaskStore(tasks_db),
                enable_logging=False,
            )
            try:
                stored_before = await app.session_store.load_kept_external_run(session_id)
                assert stored_before is not None
                recovered = await recover_external_agent_run(
                    app, session_id, evidence_id="pre-crash-ev"
                )
                assert recovered.status is SessionStatus.INTERRUPTED
                # Re-insert the stale durable record (as if process crashed before deletion).
                await app.session_store.save_kept_external_run(stored_before)
                # Idempotent recovery deletes the leftover durable record cleanly.
                recovered_again = await recover_external_agent_run(
                    app, session_id, evidence_id="retry-ev"
                )
                assert recovered_again.status is SessionStatus.INTERRUPTED
                assert await app.session_store.load_kept_external_run(session_id) is None

                # Re-insert again and verify drop_kept_run removes it cleanly now that session ended.
                await app.session_store.save_kept_external_run(stored_before)
                assert await drop_kept_run(
                    None, session_id, session_store=app.session_store, task_store=app.task_store
                )
                assert await app.session_store.load_kept_external_run(session_id) is None
            finally:
                await app.aclose()

        asyncio.run(_verify_list_and_drop())
        assert not _container_exists(docker_path, container_id)
    finally:
        if container_id is not None:
            subprocess.run(
                [docker_path, "rm", "-f", container_id],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=20,
            )
        subprocess.run(
            [docker_path, "network", "rm", network],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
        )
