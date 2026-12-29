"""Unit, security, FakeSandboxBroker, and SidecarProtocolRunner tests for sandbox-kept runs."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest

from cayu import CayuApp, RunRequest
from cayu.deadlines import ExecutionDeadline
from cayu.environments.factory import attach_environment_factory_cleanup_settlement_task
from cayu.events import Event, EventType
from cayu.external_agents import (
    ClaudeAgentAdapter,
    ExternalAgentError,
    _keeper,
    continue_kept_runs,
    docker_agent_launch,
    drop_kept_run,
    list_kept_runs,
    recover_external_agent_run,
    rejoin_external_agent_run,
    run_external_agent,
    runner_agent_launch,
)
from cayu.external_agents._sandbox_kept import (
    _KEPT_TEARDOWNS,
    _MISSING_KEEPER_RC,
    BROKERED_SANDBOX_BACKEND,
    DOCKER_BACKEND,
    DOCKER_LABEL_INSTANCE,
    DOCKER_LABEL_SESSION,
    SIDECAR_RUNNER_BACKEND,
    RunnerSandboxKeep,
    _cancel_runner_keeper_command,
    _HostVerifiedStandIn,
    _serve_verified_stand_in,
    _shim_frame,
    _sidecar_keeper_ready,
    attach_brokered_sandbox_runner,
    docker_inspect_container,
    docker_stop_kept_run,
    docker_verify_container,
    parse_signed_run_log,
    parse_stored_sandbox_run,
    require_reconnectable_runner,
    runner_stop_kept_run,
    stop_durable_sandbox_run,
)
from cayu.external_agents.server import ExternalAgentGateway, ExternalModelRoute
from cayu.runners._sidecar_runner import SidecarProtocolRunner
from cayu.runners.base import (
    ExecCommand,
    ExecResult,
    RunnerInteractiveProcess,
    RunnerInteractiveProcessCapability,
)
from cayu.sessions.records import SessionIdentity, SessionStatus
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore
from cayu.storage._kept_external_run_schema import StoredKeptExternalRun
from cayu.tasks import Task, TaskCreate, run_task_worker
from cayu.tasks._process_stop import process_stop
from cayu.testing import FakeSandboxBroker

# Scripted Claude Code CLI used in runner tests (writes marker files in cwd).
_SCRIPTED_CLI = """\
#!/usr/bin/env python3
import json, os, sys

def send(message):
    print(json.dumps({**message, "session_id": "s"}), flush=True)

def step(number, text):
    start = {"id": f"m{number}", "model": "test-model", "usage": {"input_tokens": 4, "output_tokens": 0}}
    for event in (
        {"type": "message_start", "message": start},
        {"type": "message_delta", "usage": {"output_tokens": 2}},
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

# Record login home visibility when guest_secret_files is used.
auth_path = os.path.join(os.environ.get("HOME", ""), ".claude", "auth.json")
with open("cli-env-check", "w") as handle:
    handle.write(json.dumps({
        "home": os.environ.get("HOME"),
        "auth_exists": os.path.exists(auth_path),
    }))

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
        step(1, "one")
        ask(1)
    elif message["type"] == "control_response":
        answered = message["response"]["request_id"]
        if answered == "ask1":
            # Verify login file is STILL present on disk when resumed after controller swap.
            still_exists = os.path.exists(auth_path)
            with open("cli-resume-check", "w") as handle:
                handle.write(json.dumps({"auth_still_exists": still_exists}))
            step(2, "two")
            send({
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "duration_ms": 1,
                "duration_api_ms": 1,
                "num_turns": 2,
                "result": "runner-answer",
                "structured_output": "runner-answer",
                "usage": {"input_tokens": 8, "output_tokens": 4},
                "total_cost_usd": 0,
            })
            sys.exit(0)
"""


def _build_signed_log(mac_key: bytes, nonce: bytes, items: list[tuple[bytes, bytes]]) -> bytearray:
    data = bytearray(_keeper.SIGNED_HEADER)
    prev = _keeper.initial_chain_mac(mac_key, nonce)
    for seq, (kind, body) in enumerate(items):
        tag = _keeper.frame_mac(mac_key, prev, seq, kind, body)
        data.extend(_keeper.SIGNED_FRAME.pack(kind, seq, len(body), tag))
        data.extend(body)
        prev = tag
    return data


# ---------------------------------------------------------------------------
# 1. Signed log HMAC chain & tampering unit tests
# ---------------------------------------------------------------------------


def test_signed_keeper_log_verifies_valid_chain_and_rejects_every_tampering_mode() -> None:
    mac_key = secrets.token_bytes(32)
    nonce = secrets.token_hex(32).encode("utf-8")
    prompt_msg = b'{"type":"user","message":{"role":"user","content":"hello"}}\n'
    result_msg = b'{"type":"result","result":"ok"}\n'
    frames = [
        (_keeper.TAKEN, b"0"),
        (_keeper.SAID, prompt_msg),
        (_keeper.HEARD, result_msg),
        (_keeper.END, b"0"),
    ]
    valid = _build_signed_log(mac_key, nonce, frames)

    # Valid log parses cleanly.
    verified = _keeper.verify_signed_log(bytes(valid), mac_key, nonce)
    assert verified == frames
    summary = parse_signed_run_log(bytes(valid), mac_key, nonce)
    assert summary.prompt == "hello"
    assert summary.answered is True
    assert summary.ended is not None

    # 1. Flip a byte in a frame body -> rejected.
    modified = bytearray(valid)
    modified[len(_keeper.SIGNED_HEADER) + _keeper.SIGNED_FRAME.size] ^= 0x01
    with pytest.raises(_keeper.UnreadableRun, match="authentication"):
        _keeper.verify_signed_log(bytes(modified), mac_key, nonce)

    # 2. Truncated frame -> rejected.
    with pytest.raises(_keeper.UnreadableRun, match="Truncated"):
        _keeper.verify_signed_log(bytes(valid[:-2]), mac_key, nonce)

    # 3. Dropped frame (skip frame 1) -> sequence mismatch rejected.
    dropped = bytearray(_keeper.SIGNED_HEADER)
    prev = _keeper.initial_chain_mac(mac_key, nonce)
    t0 = _keeper.frame_mac(mac_key, prev, 0, _keeper.TAKEN, b"0")
    dropped.extend(_keeper.SIGNED_FRAME.pack(_keeper.TAKEN, 0, 1, t0) + b"0")
    t2 = _keeper.frame_mac(mac_key, t0, 2, _keeper.END, b"0")
    dropped.extend(_keeper.SIGNED_FRAME.pack(_keeper.END, 2, 1, t2) + b"0")
    with pytest.raises(_keeper.UnreadableRun, match="sequence"):
        _keeper.verify_signed_log(bytes(dropped), mac_key, nonce)

    # 4. Forged END frame appended to an open log -> rejected.
    open_log = _build_signed_log(mac_key, nonce, frames[:-1])
    forged_end = _keeper.SIGNED_FRAME.pack(_keeper.END, 3, 1, b"\x00" * 32) + b"0"
    with pytest.raises(_keeper.UnreadableRun, match="authentication"):
        _keeper.verify_signed_log(bytes(open_log + forged_end), mac_key, nonce)

    # 5. Trailing data after valid END -> rejected.
    with pytest.raises(_keeper.UnreadableRun, match="trailing|after signed END"):
        _keeper.verify_signed_log(bytes(valid + b"extra"), mac_key, nonce)

    # 6. Cross-run replay with a different nonce -> rejected.
    other_nonce = secrets.token_hex(32).encode("utf-8")
    with pytest.raises(_keeper.UnreadableRun, match="authentication"):
        _keeper.verify_signed_log(bytes(valid), mac_key, other_nonce)

    # 7. Wrong key -> rejected.
    with pytest.raises(_keeper.UnreadableRun, match="authentication"):
        _keeper.verify_signed_log(bytes(valid), secrets.token_bytes(32), nonce)


def test_sandbox_keep_rejects_non_reconnectable_egress_and_gateway_grants(
    tmp_path: Path,
) -> None:
    pytest.importorskip("claude_agent_sdk")

    class _NonReconnectAdapter:
        supports_reconnect = False

    class _WrappedRunner:
        def __init__(self, inner: Any) -> None:
            self._runner = inner
            self._adapter = _NonReconnectAdapter()

        def interactive_process_capability(self) -> Any:
            return self._runner.interactive_process_capability()

    # Non-reconnectable egress adapter is refused up front.
    with pytest.raises(ExternalAgentError, match="supports_reconnect=True"):
        require_reconnectable_runner(_WrappedRunner(object()))

    async def _check_runner_refusals() -> None:
        broker = FakeSandboxBroker(tmp_path / "broker")
        runner = await broker.runner()
        try:
            wrapped = _WrappedRunner(runner)
            with pytest.raises(ExternalAgentError, match="supports_reconnect=True"):
                async with runner_agent_launch(
                    runner=cast("Any", wrapped),
                    cli="/usr/bin/true",
                    environment={},
                    keep=True,
                ):
                    pass

            with pytest.raises(ValueError, match="keep_on_stop needs keep=True"):
                async with runner_agent_launch(
                    runner=runner,
                    cli="/usr/bin/true",
                    environment={},
                    keep=False,
                    keep_on_stop=True,
                ):
                    pass

            # ExternalAgentGateway grant is rejected when keep=True is enabled.
            import httpx

            app = CayuApp(
                session_store=SQLiteSessionStore(tmp_path / "gw-sessions.db"),
                task_store=SQLiteTaskStore(tmp_path / "gw-tasks.db"),
                enable_logging=False,
            )
            async with httpx.AsyncClient() as http_client:
                gateway = ExternalAgentGateway(
                    client=http_client,
                    public_base_url="http://127.0.0.1:0",
                    routes={
                        "anthropic": ExternalModelRoute(
                            base_url="http://127.0.0.1:1",
                            headers={},
                            paths=("/v1/messages",),
                        )
                    },
                )
                try:
                    cli = tmp_path / "noop_cli"
                    cli.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                    cli.chmod(0o755)

                    @asynccontextmanager
                    async def gw_launch(context: Any) -> AsyncIterator[Any]:
                        async with (
                            gateway.grant(
                                context, route="anthropic", models=frozenset({"test-model"})
                            ),
                            runner_agent_launch(
                                runner=runner,
                                cli=str(cli),
                                environment={},
                                keep=True,
                            ) as launch,
                        ):
                            yield launch

                    adapter = ClaudeAgentAdapter(model="test-model", launch=gw_launch)
                    with pytest.raises(ExternalAgentError, match="ExternalAgentGateway"):
                        await run_external_agent(
                            app,
                            RunRequest(
                                agent_name="external",
                                messages=[],
                                execution_deadline=ExecutionDeadline.after(30),
                            ),
                            adapter,
                            prompt="hi",
                        )
                finally:
                    await app.aclose()
        finally:
            await runner.close()

    asyncio.run(_check_runner_refusals())


def test_sandbox_launcher_options_include_keep_parameters() -> None:
    docker_params = set(inspect.signature(docker_agent_launch).parameters)
    assert {"keep", "keep_on_stop", "close_timeout_s"} <= docker_params
    runner_params = set(inspect.signature(runner_agent_launch).parameters)
    assert {"keep", "keep_on_stop", "close_timeout_s", "sandbox_broker"} <= runner_params


# ---------------------------------------------------------------------------
# 2. FakeSandboxBroker (BrokeredSandboxRunner) controller-kill rejoin + lease renewal
# ---------------------------------------------------------------------------


def test_brokered_sandbox_rejoin_reattaches_by_sandbox_id_renews_lease_and_cleans_login_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("claude_agent_sdk")
    cli = tmp_path / "scripted_claude"
    cli.write_text(_SCRIPTED_CLI, encoding="utf-8")
    cli.chmod(0o755)
    login_file = tmp_path / "auth.json"
    login_file.write_text('{"token":"fake-subscription-token"}', encoding="utf-8")

    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path / "cloud")
        runner1 = await broker.runner()
        sandbox_id = runner1.sandbox_id
        sessions_db = tmp_path / "sessions.db"
        tasks_db = tmp_path / "tasks.db"
        app1 = CayuApp(
            session_store=SQLiteSessionStore(sessions_db),
            task_store=SQLiteTaskStore(tasks_db),
            enable_logging=False,
        )
        reached_authorize = asyncio.Event()

        async def authorize_1(name: str, arguments: dict[str, Any], call_id: str) -> bool:
            reached_authorize.set()
            await asyncio.sleep(600)
            return True

        # Start Controller 1 with keep=True + guest_secret_files.
        adapter1 = ClaudeAgentAdapter(
            model="test-model",
            launch=lambda _ctx: runner_agent_launch(
                runner=runner1,
                cli=str(cli),
                environment={},
                guest_secret_files={".claude/auth.json": login_file},
                keep=True,
                keep_on_stop=True,
            ),
        )
        # Simulate worker process stop (so keep_on_stop=True leaves keeper + login_home intact).
        await app1.create_task(
            TaskCreate(task_id="task-broker-1", type="external_agent", restartable=True)
        )
        stop1 = asyncio.Event()
        worker_done = asyncio.Event()

        async def handler1(app: CayuApp, task: Task, worker_id: str) -> None:
            await run_external_agent(
                app,
                RunRequest(
                    agent_name="external",
                    task_id=task.id,
                    task_worker_id=worker_id,
                    task_lease_expires_at=task.lease_expires_at,
                    messages=[],
                    execution_deadline=ExecutionDeadline.after(60),
                ),
                adapter1,
                prompt="do-broker-work",
                authorize=authorize_1,
            )

        with process_stop(stop1):
            assert app1.task_store is not None
            worker1 = asyncio.create_task(
                run_task_worker(
                    app1,
                    app1.task_store,
                    handler1,
                    worker_id="worker-1",
                    lease_seconds=1,
                    poll_interval_s=0.02,
                    stop=stop1,
                )
            )
            await asyncio.wait_for(reached_authorize.wait(), timeout=20.0)
            # Trigger graceful process stop: keeper & login_home stay alive!
            stop1.set()
            await asyncio.wait_for(worker1, timeout=20.0)
            worker_done.set()

        # Verify durable record exists with sandbox_id, keeper_command_id, and login_home.
        stored_runs = await app1.session_store.list_kept_external_runs()
        assert len(stored_runs) == 1
        stored = stored_runs[0]
        assert stored.backend == "brokered_sandbox"
        assert stored.locator["sandbox_id"] == sandbox_id
        assert stored.locator["keeper_command_id"]
        login_home = stored.locator["login_home"]
        assert isinstance(login_home, str) and Path(login_home).is_dir()
        assert (Path(login_home) / ".claude" / "auth.json").is_file()

        # Detach runner1 (stop its lease keeper without destroying sandbox — simulating dead container 1).
        if runner1.lease_keeper is not None:
            await runner1.lease_keeper.stop()
        runner1.destroy_on_close = False
        await runner1.close()
        await app1.aclose()

        # Fresh Controller 2 with NO runner1, ONLY shared DB + SandboxBrokerClient!
        app2 = CayuApp(
            session_store=SQLiteSessionStore(sessions_db),
            task_store=SQLiteTaskStore(tasks_db),
            enable_logging=False,
        )
        client2 = broker.client()
        renew_calls = 0
        original_renew = client2.renew

        async def counted_renew(*args: Any, **kwargs: Any) -> Any:
            nonlocal renew_calls
            renew_calls += 1
            return await original_renew(*args, **kwargs)

        monkeypatch.setattr(client2, "renew", counted_renew)

        # Wait briefly for worker-1's 1s lease to expire, then continue_kept_runs rejoins!
        rejoined_results: list[Any] = []
        adapter2 = ClaudeAgentAdapter(
            model="test-model",
            launch=lambda _ctx: runner_agent_launch(
                runner=None,
                sandbox_broker=client2,
                cli=str(cli),
                environment={},
                guest_secret_files={".claude/auth.json": login_file},
                keep=True,
            ),
        )

        async def handler2(app: CayuApp, task: Task, worker_id: str) -> None:
            assert task.session_id is not None
            res = await rejoin_external_agent_run(
                app,
                task.session_id,
                adapter2,
                authorize=lambda _n, _a, _c: asyncio.sleep(0, result=True),
                task_worker_id=worker_id,
                task_lease_expires_at=task.lease_expires_at,
            )
            rejoined_results.append(res)

        try:
            # Verify list_kept_runs works without keep_in and exposes non-secret metadata only.
            listed = await list_kept_runs(
                None,
                session_store=app2.session_store,
                task_store=app2.task_store,
                sandbox_broker=client2,
            )
            assert len(listed) == 1
            assert listed[0].backend == "brokered_sandbox"
            assert listed[0].sandbox_id == sandbox_id
            assert listed[0].cli_running is True
            assert listed[0].can_drop is False
            assert stored.record["mac_key"] not in repr(listed[0])
            assert stored.record["nonce"] not in repr(listed[0])

            await asyncio.wait_for(
                continue_kept_runs(
                    app2,
                    handler2,
                    worker_id="worker-2",
                    lease_seconds=30,
                    sandbox_broker=client2,
                ),
                timeout=30.0,
            )
            assert len(rejoined_results) == 1
            assert rejoined_results[0].output == "runner-answer"

            # Verify CLI saw the preserved login_home when resumed, and login_home was removed on close!
            resume_check = json.loads(
                (broker.sandboxes[sandbox_id].root / "cli-resume-check").read_text(encoding="utf-8")
            )
            assert resume_check["auth_still_exists"] is True
            assert not Path(login_home).exists()

            # Verify durable record deleted and session completed with usage.
            assert await app2.session_store.load_kept_external_run(stored.session_id) is None
            session = await app2.session_store.load(stored.session_id)
            assert session is not None and session.status is SessionStatus.COMPLETED
            events = await app2.session_store.load_events(stored.session_id)
            model_events = [e for e in events if e.type is EventType.MODEL_COMPLETED]
            assert sum(e.payload.get("usage", {}).get("input_tokens", 0) for e in model_events) == 8
            assert (
                sum(e.payload.get("usage", {}).get("output_tokens", 0) for e in model_events) == 4
            )
        finally:
            await app2.aclose()
            with suppress(Exception):
                await client2.destroy(sandbox_id)

    asyncio.run(scenario())


def test_attach_brokered_sandbox_runner_starts_active_lease_keeper(tmp_path: Path) -> None:
    from cayu.external_agents._sandbox_kept import attach_brokered_sandbox_runner

    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path / "cloud")
        runner1 = await broker.runner()
        sandbox_id = runner1.sandbox_id
        if runner1.lease_keeper is not None:
            await runner1.lease_keeper.stop()
        runner1.destroy_on_close = False
        await runner1.close()

        client2 = broker.client()
        reattached, lease_keeper = await attach_brokered_sandbox_runner(client2, sandbox_id)
        try:
            assert reattached.sandbox_id == sandbox_id
            assert reattached.lease_keeper is lease_keeper
            assert lease_keeper.lost is None
            assert lease_keeper._task is not None and not lease_keeper._task.done()
        finally:
            await reattached.close()
            with suppress(Exception):
                await client2.destroy(sandbox_id)

    asyncio.run(scenario())


def test_docker_sandbox_keep_cleans_up_container_if_store_save_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cayu.external_agents._kept import KeptRun
    from cayu.external_agents._sandbox_kept import DockerSandboxKeep
    from cayu.external_agents.base import ExternalAgentContext
    from cayu.sessions.memory import InMemorySessionStore
    from cayu.sessions.records import SessionIdentity
    from cayu.vaults.redaction import SecretRedactor

    workspace = tmp_path / "ws"
    workspace.mkdir()
    removed: list[str] = []
    created_sleep: list[int | None] = []
    created_labels: list[dict[str, str]] = []

    class _FakeDockerRunner:
        container_id = "a" * 64

        async def close(self) -> None:
            return None

    async def _fake_create(*args: Any, **kwargs: Any) -> _FakeDockerRunner:
        created_sleep.append(kwargs.get("_sleep_seconds"))
        created_labels.append(dict(kwargs.get("_labels") or {}))
        return _FakeDockerRunner()

    async def _fake_inspect(_docker: str, cid: str) -> dict[str, Any]:
        return {"Id": cid, "Image": "sha256:" + "b" * 64}

    async def _fake_install(_docker: str, _cid: str, _dir: str) -> None:
        return None

    async def _fake_run_docker(_docker: str, args: Any, **_kwargs: Any) -> tuple[int, bytes, bytes]:
        if list(args)[:2] == ["rm", "-f"]:
            removed.append(str(args[2]))
        return 0, b"", b""

    monkeypatch.setattr("cayu.external_agents._sandbox_kept.DockerRunner.create", _fake_create)
    monkeypatch.setattr(
        "cayu.external_agents._sandbox_kept.docker_inspect_container", _fake_inspect
    )
    monkeypatch.setattr(
        "cayu.external_agents._sandbox_kept._docker_install_and_check_python", _fake_install
    )
    monkeypatch.setattr("cayu.external_agents._sandbox_kept._run_docker_exec", _fake_run_docker)

    class _FailingStore(InMemorySessionStore):
        async def save_kept_external_run(self, run: Any) -> None:
            raise RuntimeError("simulated crash before store write")

    async def scenario() -> None:
        store = _FailingStore()
        session = await store.create(
            RunRequest(
                agent_name="external",
                session_id="sess-crash-write",
                messages=[],
            ),
            identity=SessionIdentity(
                provider_name="anthropic",
                model="test-model",
                runtime_name="external_agent",
            ),
        )
        session = await store.transition_status(
            session.id,
            from_statuses={SessionStatus.PENDING},
            to_status=SessionStatus.RUNNING,
        )
        kept = KeptRun(
            session,
            (),
            lambda: False,
            SecretRedactor,
            session_store=store,
        )
        ctx = ExternalAgentContext(
            session.id,
            "prompt",
            ExecutionDeadline.after(20),
            kept=kept,
        )
        dk = DockerSandboxKeep(
            docker_path="/usr/bin/docker",
            image="python:3.13-slim-bookworm",
            cli="/usr/bin/true",
            workspace=workspace,
            network="internal-net",
            environment={},
            allocation_identity=None,
            workspace_read_only=False,
            close_timeout_s=5.0,
            on_stop=False,
        )
        with pytest.raises(RuntimeError, match="simulated crash before store write"):
            await dk.begin(ctx, {"model": "test-model"})
        # Bounded PID 1 sleep & labels were passed at container creation time, and
        # container was cleaned up immediately when the store write failed.
        assert created_sleep and created_sleep[0] is not None and 20 <= created_sleep[0] <= 40
        assert created_labels[0]["io.cayu.kept-run-session"] == "sess-crash-write"
        assert "io.cayu.kept-run-expires-at" in created_labels[0]
        assert removed == ["a" * 64]

    asyncio.run(scenario())


def test_brokered_sandbox_explicit_cancel_kills_cli_and_cleans_login_home_and_store(
    tmp_path: Path,
) -> None:
    pytest.importorskip("claude_agent_sdk")
    cli = tmp_path / "scripted_claude"
    cli.write_text(_SCRIPTED_CLI, encoding="utf-8")
    cli.chmod(0o755)
    login_file = tmp_path / "auth.json"
    login_file.write_text('{"token":"cancel-token"}', encoding="utf-8")

    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path / "cloud")
        runner = await broker.runner()
        app = CayuApp(
            session_store=SQLiteSessionStore(tmp_path / "sessions.db"),
            task_store=SQLiteTaskStore(tmp_path / "tasks.db"),
            enable_logging=False,
        )
        reached = asyncio.Event()

        async def authorize(_n: str, _a: dict[str, Any], _c: str) -> bool:
            reached.set()
            await asyncio.sleep(600)
            return True

        adapter = ClaudeAgentAdapter(
            model="test-model",
            launch=lambda _ctx: runner_agent_launch(
                runner=runner,
                cli=str(cli),
                environment={},
                guest_secret_files={".claude/auth.json": login_file},
                keep=True,
                keep_on_stop=True,
            ),
        )
        try:
            run_task = asyncio.create_task(
                run_external_agent(
                    app,
                    RunRequest(
                        agent_name="external",
                        messages=[],
                        execution_deadline=ExecutionDeadline.after(60),
                    ),
                    adapter,
                    prompt="cancel-me",
                    authorize=authorize,
                )
            )
            await asyncio.wait_for(reached.wait(), timeout=20.0)
            stored_runs = await app.session_store.list_kept_external_runs()
            assert len(stored_runs) == 1
            login_home = stored_runs[0].locator["login_home"]
            assert isinstance(login_home, str) and Path(login_home).is_dir()

            # Explicit cancellation (NOT process stop) kills CLI, cleans login_home, deletes record.
            run_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run_task

            assert await app.session_store.list_kept_external_runs() == []
            assert not Path(login_home).exists()
        finally:
            await app.aclose()
            await runner.close()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 3. Fake SidecarProtocolRunner: carry_commands & detach_commands verification
# ---------------------------------------------------------------------------


class _LocalInteractiveProcess(RunnerInteractiveProcess):
    def __init__(
        self, command_id: str, proc: asyncio.subprocess.Process, *, interactive: bool = True
    ) -> None:
        self.command_id = command_id
        self._proc = proc
        self.interactive = interactive
        self._closed = False

    async def write(self, data: bytes) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write(data)
        await self._proc.stdin.drain()

    async def close_stdin(self) -> None:
        if self._proc.stdin is not None and not self._proc.stdin.is_closing():
            self._proc.stdin.close()

    async def read(self) -> bytes:
        assert self._proc.stdout is not None
        return await self._proc.stdout.read(65536)

    async def wait(self) -> int:
        return await self._proc.wait()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._proc.returncode is None:
            with suppress(ProcessLookupError):
                self._proc.kill()
            with suppress(Exception):
                await self._proc.wait()


class _FakeSidecarCapability(RunnerInteractiveProcessCapability):
    def __init__(self, runner: _FakeSidecarRunner) -> None:
        self._runner = runner

    async def open_interactive_process(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | None = None,
    ) -> RunnerInteractiveProcess:
        cid = f"cmd-{secrets.token_hex(8)}"
        self._runner.claim_for_command()
        assert command.argv is not None
        proc = await asyncio.create_subprocess_exec(
            *command.argv,
            cwd=cwd or self._runner.default_cwd,
            env={**os.environ, **(env or {})},
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        handle = _LocalInteractiveProcess(cid, proc, interactive=True)
        self._runner.shared_commands[cid] = handle
        self._runner.interactive_command_ids.append(cid)
        return handle


class _FakeSidecarRunner(SidecarProtocolRunner):
    """SidecarProtocolRunner test double enforcing the real supervisor carry contract.

    Matches the real sidecar supervisor rule: interactive commands are never carried
    across owner claims and are still stopped on close; only non-interactive ``exec``
    commands are carried by ``carry_commands`` and left running by ``detach_commands``.
    """

    def __init__(
        self,
        shared_commands: dict[str, _LocalInteractiveProcess],
        cwd: str,
        *,
        owner_epoch: int,
        carry_commands: tuple[str, ...] = (),
        allow_carry: bool = True,
    ) -> None:
        self.shared_commands = shared_commands
        self.default_cwd = cwd
        self._resource_id_value = "k8s-pod-fake-1"
        self._owner_epoch = owner_epoch
        self._carry_requested = tuple(carry_commands)
        self._carried_commands: tuple[str, ...] = ()
        self._owner_claimed = False
        self._detached = False
        self._allow_carry = allow_carry
        self.cancelled_on_claim: list[str] = []
        self.exec_command_ids: list[str] = []
        self.interactive_command_ids: list[str] = []

    @property
    def _resource_id(self) -> str:
        return self._resource_id_value

    async def _endpoint_token(self, *, force_refresh: bool = False) -> str:
        del force_refresh
        return "fake-token"

    def _admission_local_identity(self) -> tuple[object, ...]:
        return ("fake-sidecar",)

    def _admission_observer(self, requirements: Any) -> Any:  # pragma: no cover
        raise NotImplementedError

    def claim_for_command(self) -> None:
        if self._owner_claimed:
            return
        self._owner_claimed = True
        carried: list[str] = []
        for cid, handle in list(self.shared_commands.items()):
            # Real supervisor rule: interactive commands are NEVER carried!
            if self._allow_carry and not handle.interactive and cid in self._carry_requested:
                carried.append(cid)
            else:
                self.cancelled_on_claim.append(cid)
                if handle._proc.returncode is None:
                    with suppress(ProcessLookupError):
                        handle._proc.kill()
        self._carried_commands = tuple(carried)

    @property
    def carried_commands(self) -> tuple[str, ...]:
        return self._carried_commands

    def detach_commands(self) -> None:
        self._detached = True

    def interactive_process_capability(self) -> RunnerInteractiveProcessCapability:
        return _FakeSidecarCapability(self)

    async def exec(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        env_remove: tuple[str, ...] = (),
        timeout_s: int | None = None,
        stdin: str | None = None,
        output_limit_bytes: int | None = None,
        command_id: str | None = None,
        output_tail: bool = False,
    ) -> ExecResult:
        del env_remove, timeout_s, output_limit_bytes, output_tail
        self.claim_for_command()
        cid = command_id or f"cmd-{secrets.token_hex(8)}"
        assert command.argv is not None
        proc = await asyncio.create_subprocess_exec(
            *command.argv,
            cwd=cwd or self.default_cwd,
            env={**os.environ, **(env or {})},
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        handle = _LocalInteractiveProcess(cid, proc, interactive=False)
        self.shared_commands[cid] = handle
        self.exec_command_ids.append(cid)
        try:
            stdin_bytes = None if stdin is None else stdin.encode("utf-8")
            stdout, stderr = await proc.communicate(stdin_bytes)
            return ExecResult(
                stdout=stdout.decode("utf-8", errors="replace"),
                stderr=stderr.decode("utf-8", errors="replace"),
                exit_code=proc.returncode or 0,
            )
        except asyncio.CancelledError:
            if not self._detached:
                await handle.close()
            raise

    async def resume_exec(self, command_id: str, *, timeout_s: int | None = None) -> ExecResult:
        del timeout_s
        if command_id not in self._carried_commands:
            raise ValueError("resume_exec takes only a command this runner carried over.")
        handle = self.shared_commands[command_id]
        try:
            rc = await handle.wait()
            return ExecResult(stdout="", stderr="", exit_code=rc)
        except asyncio.CancelledError:
            if not self._detached:
                await handle.close()
            raise

    async def close(self) -> None:
        # Interactive commands always stop on close; detached non-interactive execs survive.
        for handle in list(self.shared_commands.values()):
            if handle.interactive or not self._detached:
                await handle.close()


def test_sidecar_protocol_runner_enforces_carry_commands_and_rejoins(tmp_path: Path) -> None:
    pytest.importorskip("claude_agent_sdk")
    cli = tmp_path / "scripted_claude"
    cli.write_text(_SCRIPTED_CLI, encoding="utf-8")
    cli.chmod(0o755)
    workdir = tmp_path / "work"
    workdir.mkdir()

    async def scenario() -> None:
        shared_commands: dict[str, _LocalInteractiveProcess] = {}
        runner1 = _FakeSidecarRunner(shared_commands, str(workdir), owner_epoch=1)
        sessions_db = tmp_path / "sessions.db"
        tasks_db = tmp_path / "tasks.db"
        app1 = CayuApp(
            session_store=SQLiteSessionStore(sessions_db),
            task_store=SQLiteTaskStore(tasks_db),
            enable_logging=False,
        )
        reached = asyncio.Event()

        async def authorize_1(_n: str, _a: dict[str, Any], _c: str) -> bool:
            reached.set()
            await asyncio.sleep(600)
            return True

        adapter1 = ClaudeAgentAdapter(
            model="test-model",
            launch=lambda _ctx: runner_agent_launch(
                runner=runner1,
                cli=str(cli),
                environment={},
                keep=True,
                keep_on_stop=True,
            ),
        )
        await app1.create_task(
            TaskCreate(task_id="task-sidecar-1", type="external_agent", restartable=True)
        )
        stop1 = asyncio.Event()

        async def handler1(app: CayuApp, task: Task, worker_id: str) -> None:
            await run_external_agent(
                app,
                RunRequest(
                    agent_name="external",
                    task_id=task.id,
                    task_worker_id=worker_id,
                    task_lease_expires_at=task.lease_expires_at,
                    messages=[],
                    execution_deadline=ExecutionDeadline.after(60),
                ),
                adapter1,
                prompt="sidecar-prompt",
                authorize=authorize_1,
            )

        with process_stop(stop1):
            assert app1.task_store is not None
            w1 = asyncio.create_task(
                run_task_worker(
                    app1,
                    app1.task_store,
                    handler1,
                    worker_id="w1",
                    lease_seconds=1,
                    poll_interval_s=0.02,
                    stop=stop1,
                )
            )
            await asyncio.wait_for(reached.wait(), timeout=20.0)
            stop1.set()
            await asyncio.wait_for(w1, timeout=20.0)

        # keep_on_stop=True detached commands on runner1 so close() does NOT cancel keeper!
        assert runner1._detached is True
        await runner1.close()
        stored_runs = await app1.session_store.list_kept_external_runs()
        assert len(stored_runs) == 1
        stored = stored_runs[0]
        assert stored.backend == "sidecar_runner"
        keeper_cmd_id = str(stored.locator["keeper_command_id"])
        # Keeper MUST have been launched via non-interactive exec (carryable by sidecar)!
        assert keeper_cmd_id in runner1.exec_command_ids
        assert keeper_cmd_id not in runner1.interactive_command_ids
        assert shared_commands[keeper_cmd_id].interactive is False
        assert shared_commands[keeper_cmd_id]._proc.returncode is None
        await app1.aclose()

        # Controller 2 WITHOUT carry_commands is refused BEFORE claiming the sidecar!
        app2 = CayuApp(
            session_store=SQLiteSessionStore(sessions_db),
            task_store=SQLiteTaskStore(tasks_db),
            enable_logging=False,
        )
        try:
            # Wait for w1's 1s lease to expire, then try rejoining WITHOUT carry_commands:
            # refused BEFORE claiming the sidecar so the running keeper is NOT cancelled!
            bad_runner = _FakeSidecarRunner(shared_commands, str(workdir), owner_epoch=2)
            bad_adapter = ClaudeAgentAdapter(
                model="test-model",
                launch=lambda _ctx: runner_agent_launch(
                    runner=bad_runner, cli=str(cli), environment={}, keep=True
                ),
            )
            bad_errors: list[Exception] = []

            async def bad_handler(app: CayuApp, task: Task, worker_id: str) -> None:
                assert task.session_id is not None
                try:
                    await rejoin_external_agent_run(
                        app,
                        task.session_id,
                        bad_adapter,
                        authorize=lambda _n, _a, _c: asyncio.sleep(0, result=True),
                        task_worker_id=worker_id,
                        task_lease_expires_at=task.lease_expires_at,
                    )
                except Exception as exc:
                    bad_errors.append(exc)
                    raise

            await asyncio.wait_for(
                continue_kept_runs(
                    app2,
                    bad_handler,
                    worker_id="w2-bad",
                    lease_seconds=30,
                    runner=bad_runner,
                ),
                timeout=30.0,
            )
            assert len(bad_errors) == 1
            assert isinstance(bad_errors[0], ValueError)
            assert "carry_commands" in str(bad_errors[0])
            # Refusal happened BEFORE claiming, so keeper command was NOT cancelled!
            assert bad_runner._owner_claimed is False
            assert bad_runner.cancelled_on_claim == []
            assert shared_commands[keeper_cmd_id]._proc.returncode is None

            # An already-claimed runner whose claim did NOT carry keeper_cmd_id is ALSO refused!
            uncarried_runner = _FakeSidecarRunner(
                {},
                str(workdir),
                owner_epoch=2,
                carry_commands=(keeper_cmd_id,),
                allow_carry=False,
            )
            uncarried_runner.claim_for_command()
            assert uncarried_runner._owner_claimed is True
            assert keeper_cmd_id not in uncarried_runner.carried_commands
            uncarried_keep = RunnerSandboxKeep(
                runner=uncarried_runner,
                sandbox_broker=None,
                cli=str(cli),
                environment={},
                cwd=None,
                timeout_s=None,
                guest_home="/tmp/cayu-agent",
                login=await _resolve_empty_login(),
                close_timeout_s=5.0,
                on_stop=False,
            )
            with pytest.raises(ValueError, match="did not carry keeper command"):
                await uncarried_keep.verify_rejoin(parse_stored_sandbox_run(stored))

            # Controller 2 WITH carry_commands=(keeper_cmd_id,) carries the keeper and finishes!
            good_runner = _FakeSidecarRunner(
                shared_commands,
                str(workdir),
                owner_epoch=2,
                carry_commands=(keeper_cmd_id,),
            )
            good_adapter = ClaudeAgentAdapter(
                model="test-model",
                launch=lambda _ctx: runner_agent_launch(
                    runner=good_runner, cli=str(cli), environment={}, keep=True
                ),
            )
            rejoined_results: list[Any] = []

            async def handler2(app: CayuApp, task: Task, worker_id: str) -> None:
                assert task.session_id is not None
                res = await rejoin_external_agent_run(
                    app,
                    task.session_id,
                    good_adapter,
                    authorize=lambda _n, _a, _c: asyncio.sleep(0, result=True),
                    task_worker_id=worker_id,
                    task_lease_expires_at=task.lease_expires_at,
                )
                rejoined_results.append(res)

            await asyncio.wait_for(
                continue_kept_runs(
                    app2,
                    handler2,
                    worker_id="w2",
                    lease_seconds=30,
                    runner=good_runner,
                ),
                timeout=30.0,
            )
            assert good_runner._owner_claimed is True
            assert keeper_cmd_id in good_runner.carried_commands
            assert keeper_cmd_id not in good_runner.cancelled_on_claim
            assert len(rejoined_results) == 1
            assert rejoined_results[0].output == "runner-answer"
            assert await app2.session_store.load_kept_external_run(stored.session_id) is None
            await good_runner.close()
        finally:
            for handle in list(shared_commands.values()):
                await handle.close()
            await app2.aclose()

    asyncio.run(scenario())


async def _resolve_empty_login() -> Any:
    from cayu.external_agents._guest_login import resolve_guest_login

    return await resolve_guest_login({}, {}, None, home_prefix="/tmp/cayu-agent")


# ---------------------------------------------------------------------------
# 4. Regression tests for security, fencing, recovery, and lifecycle edge cases
# ---------------------------------------------------------------------------


def test_owned_runner_close_failure_preserves_cleanup_owners_without_type_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        settled_events: list[str] = []

        async def _make_failing_runner(label: str) -> Any:
            async def _background_teardown() -> None:
                await asyncio.sleep(0.01)
                settled_events.append(label)

            class _FailingRunner:
                resource_key = ("test-owned-runner", label)

                async def close(self) -> None:
                    err = RuntimeError(f"close failed: {label}")
                    attach_environment_factory_cleanup_settlement_task(
                        err, asyncio.create_task(_background_teardown())
                    )
                    raise err

            return _FailingRunner()

        # 1) RunnerSandboxKeep.release_resources() preserves handed-off teardown tasks cleanly.
        keep = RunnerSandboxKeep(
            runner=None,
            sandbox_broker=None,
            cli="/usr/bin/true",
            environment={},
            cwd=None,
            timeout_s=None,
            guest_home="/tmp/cayu-agent",
            login=await _resolve_empty_login(),
            close_timeout_s=5.0,
            on_stop=False,
        )
        keep._owned_runner = await _make_failing_runner("release")
        await keep.release_resources()
        assert "release" in settled_events
        assert keep._owned_runner is None

        # 2) stop_durable_sandbox_run() preserves handed-off teardown tasks when owned_runner.close fails.
        failing_broker_runner = await _make_failing_runner("stop")

        class _NoCapRunner:
            resource_key = ("test-owned-runner", "stop")

            def interactive_process_capability(self) -> Any:
                return None

            async def close(self) -> None:
                await failing_broker_runner.close()

        async def _fake_attach(_broker: Any, _sandbox_id: str) -> tuple[Any, Any]:
            return _NoCapRunner(), None

        monkeypatch.setattr(
            "cayu.external_agents._sandbox_kept.attach_brokered_sandbox_runner",
            _fake_attach,
        )
        now = datetime.now(UTC)
        stored = StoredKeptExternalRun(
            session_id="sess-teardown",
            instance_id="inst-teardown",
            backend=BROKERED_SANDBOX_BACKEND,
            locator={"sandbox_id": "sbx-1", "keeper_dir": "/tmp/k", "keeper_command_id": "cmd-1"},
            record={
                "protocol": _keeper.PROTOCOL,
                "nonce": secrets.token_hex(32),
                "mac_key": secrets.token_hex(32),
                "checks": {},
                "deadline": ExecutionDeadline.after(60).model_dump(mode="json"),
                "budget_limits": [],
            },
            controller_epoch=1,
            owner_token="tok",
            created_at=now,
            expires_at=now + timedelta(seconds=60),
        )
        broker = FakeSandboxBroker(tmp_path / "cloud")
        with pytest.raises(ExternalAgentError, match="interactive processes"):
            await stop_durable_sandbox_run(
                parse_stored_sandbox_run(stored),
                1,
                sandbox_broker=broker.client(),
            )
        assert "stop" in settled_events
        assert _KEPT_TEARDOWNS.settling() == ()

    asyncio.run(scenario())


def test_runner_sandbox_keep_begin_failure_rolls_back_stored_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("claude_agent_sdk")

    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path / "cloud")
        runner = await broker.runner()
        app = CayuApp(
            session_store=SQLiteSessionStore(tmp_path / "sessions.db"),
            task_store=SQLiteTaskStore(tmp_path / "tasks.db"),
            enable_logging=False,
        )

        async def _boom(self: Any, **kwargs: Any) -> tuple[str, str]:
            del self, kwargs
            raise RuntimeError("simulated shim setup failure")

        monkeypatch.setattr(RunnerSandboxKeep, "_create_shim_server", _boom)
        adapter = ClaudeAgentAdapter(
            model="test-model",
            launch=lambda _ctx: runner_agent_launch(
                runner=runner,
                cli="/usr/bin/true",
                environment={},
                keep=True,
            ),
        )
        try:
            with pytest.raises(ExternalAgentError, match="RuntimeError"):
                await run_external_agent(
                    app,
                    RunRequest(
                        agent_name="external",
                        messages=[],
                        execution_deadline=ExecutionDeadline.after(30),
                    ),
                    adapter,
                    prompt="hi",
                )
            # Failed begin() MUST roll back the persisted kept-run row.
            assert await app.session_store.list_kept_external_runs() == []
        finally:
            await runner.close()
            await app.aclose()

    asyncio.run(scenario())


def test_runner_early_crash_before_keeper_written_recovers_cleanly(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path / "cloud")
        runner = await broker.runner()
        sandbox_id = runner.sandbox_id
        app = CayuApp(
            session_store=SQLiteSessionStore(tmp_path / "sessions.db"),
            task_store=SQLiteTaskStore(tmp_path / "tasks.db"),
            enable_logging=False,
        )
        try:
            session = await app.session_store.create(
                RunRequest(agent_name="external", session_id="sess-early-crash", messages=[]),
                identity=SessionIdentity(
                    provider_name="anthropic",
                    model="test-model",
                    runtime_name="external_agent",
                ),
            )
            session = await app.session_store.transition_status(
                session.id, from_statuses={SessionStatus.PENDING}, to_status=SessionStatus.RUNNING
            )
            now = datetime.now(UTC)
            stored = StoredKeptExternalRun(
                session_id=session.id,
                instance_id=session.instance_id,
                backend=BROKERED_SANDBOX_BACKEND,
                locator={
                    "sandbox_id": sandbox_id,
                    "keeper_dir": str(tmp_path / "never-created-keeper-dir"),
                    "keeper_command_id": "cayu-keeper-never-started",
                    "cwd": None,
                    "login_home": None,
                },
                record={
                    "protocol": _keeper.PROTOCOL,
                    "nonce": secrets.token_hex(32),
                    "mac_key": secrets.token_hex(32),
                    "checks": {},
                    "deadline": ExecutionDeadline.after(60).model_dump(mode="json"),
                    "budget_limits": [],
                },
                controller_epoch=session.run_epoch,
                owner_token="tok-early-crash",
                created_at=now,
                expires_at=now + timedelta(seconds=60),
            )
            await app.session_store.save_kept_external_run(stored)

            recovered = await recover_external_agent_run(
                app,
                session.id,
                evidence_id="ev-early-crash-1",
                sandbox_broker=broker.client(),
            )
            assert recovered.status is SessionStatus.INTERRUPTED
            assert await app.session_store.load_kept_external_run(session.id) is None
        finally:
            await runner.close()
            await app.aclose()

    asyncio.run(scenario())


def test_runner_keeper_loader_handles_large_config_over_64kib_without_deadlock(
    tmp_path: Path,
) -> None:
    pytest.importorskip("claude_agent_sdk")
    large_cli = tmp_path / "large_env_cli"
    large_cli.write_text(
        """#!/usr/bin/env python3
import json, os, sys

def send(message):
    print(json.dumps({**message, "session_id": "s"}), flush=True)

for line in sys.stdin:
    message = json.loads(line)
    kind = message.get("type")
    if kind == "control_request":
        send({"type": "control_response", "response": {"subtype": "success", "request_id": message["request_id"], "response": {}}})
    elif kind == "user":
        blob_len = len(os.environ.get("LARGE_CONFIG_BLOB", ""))
        start = {"id": "m1", "model": "test-model", "usage": {"input_tokens": 2, "output_tokens": 0}}
        for event in (
            {"type": "message_start", "message": start},
            {"type": "message_delta", "usage": {"output_tokens": 2}},
            {"type": "message_stop"},
        ):
            send({
                "type": "stream_event",
                "event": event,
                "parent_tool_use_id": None,
                "uuid": f"e-{event['type']}",
            })
        send({
            "type": "assistant",
            "parent_tool_use_id": None,
            "uuid": "a1",
            "message": {
                "id": "m1",
                "model": "test-model",
                "role": "assistant",
                "content": [{"type": "text", "text": f"len={blob_len}"}],
            },
        })
        send({
            "type": "result",
            "subtype": "success",
            "duration_ms": 1,
            "duration_api_ms": 1,
            "is_error": False,
            "num_turns": 1,
            "result": f"len={blob_len}",
            "usage": {"input_tokens": 2, "output_tokens": 2},
            "total_cost_usd": 0.0,
        })
        sys.exit(0)
""",
        encoding="utf-8",
    )
    large_cli.chmod(0o755)

    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path / "cloud")
        runner = await broker.runner()
        app = CayuApp(
            session_store=SQLiteSessionStore(tmp_path / "sessions.db"),
            task_store=SQLiteTaskStore(tmp_path / "tasks.db"),
            enable_logging=False,
        )
        big_value = "a" * 75_000
        try:
            adapter = ClaudeAgentAdapter(
                model="test-model",
                launch=lambda _ctx: runner_agent_launch(
                    runner=runner,
                    cli=str(large_cli),
                    environment={"LARGE_CONFIG_BLOB": big_value},
                    keep=True,
                ),
            )
            result = await asyncio.wait_for(
                run_external_agent(
                    app,
                    RunRequest(
                        agent_name="external",
                        messages=[],
                        execution_deadline=ExecutionDeadline.after(30),
                    ),
                    adapter,
                    prompt="check-large-config",
                ),
                timeout=20.0,
            )
            assert result.output == "len=75000"
            assert await app.session_store.load_kept_external_run(result.session_id) is None
        finally:
            await runner.close()
            await app.aclose()

    asyncio.run(scenario())


def test_concurrent_sandbox_rejoin_serializes_without_corrupting_run_epoch(
    tmp_path: Path,
) -> None:
    pytest.importorskip("claude_agent_sdk")
    cli = tmp_path / "scripted_claude"
    cli.write_text(_SCRIPTED_CLI, encoding="utf-8")
    cli.chmod(0o755)

    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path / "cloud")
        runner1 = await broker.runner()
        sessions_db = tmp_path / "sessions.db"
        tasks_db = tmp_path / "tasks.db"
        app1 = CayuApp(
            session_store=SQLiteSessionStore(sessions_db),
            task_store=SQLiteTaskStore(tasks_db),
            enable_logging=False,
        )
        reached = asyncio.Event()

        async def authorize_1(_n: str, _a: dict[str, Any], _c: str) -> bool:
            reached.set()
            await asyncio.sleep(600)
            return True

        adapter1 = ClaudeAgentAdapter(
            model="test-model",
            launch=lambda _ctx: runner_agent_launch(
                runner=runner1,
                cli=str(cli),
                environment={},
                keep=True,
                keep_on_stop=True,
            ),
        )
        await app1.create_task(
            TaskCreate(task_id="task-race-1", type="external_agent", restartable=True)
        )
        stop1 = asyncio.Event()

        async def handler1(app: CayuApp, task: Task, worker_id: str) -> None:
            await run_external_agent(
                app,
                RunRequest(
                    agent_name="external",
                    task_id=task.id,
                    task_worker_id=worker_id,
                    task_lease_expires_at=task.lease_expires_at,
                    messages=[],
                    execution_deadline=ExecutionDeadline.after(60),
                ),
                adapter1,
                prompt="race-prompt",
                authorize=authorize_1,
            )

        with process_stop(stop1):
            assert app1.task_store is not None
            worker1 = asyncio.create_task(
                run_task_worker(
                    app1,
                    app1.task_store,
                    handler1,
                    worker_id="race-w1",
                    lease_seconds=30,
                    poll_interval_s=0.02,
                    stop=stop1,
                )
            )
            await asyncio.wait_for(reached.wait(), timeout=20.0)
            stop1.set()
            await asyncio.wait_for(worker1, timeout=20.0)

        stored_runs = await app1.session_store.list_kept_external_runs()
        assert len(stored_runs) == 1
        session_id = stored_runs[0].session_id
        before = await app1.session_store.load(session_id)
        assert before is not None
        epoch_before = before.run_epoch
        if runner1.lease_keeper is not None:
            await runner1.lease_keeper.stop()
        runner1.destroy_on_close = False
        await runner1.close()
        await app1.aclose()

        # Two separate controller apps race concurrently to rejoin the exact same kept run.
        app_a = CayuApp(
            session_store=SQLiteSessionStore(sessions_db),
            task_store=SQLiteTaskStore(tasks_db),
            enable_logging=False,
        )
        app_b = CayuApp(
            session_store=SQLiteSessionStore(sessions_db),
            task_store=SQLiteTaskStore(tasks_db),
            enable_logging=False,
        )
        try:
            adapter_a = ClaudeAgentAdapter(
                model="test-model",
                launch=lambda _ctx: runner_agent_launch(
                    sandbox_broker=broker.client(),
                    cli=str(cli),
                    environment={},
                    keep=True,
                ),
            )
            adapter_b = ClaudeAgentAdapter(
                model="test-model",
                launch=lambda _ctx: runner_agent_launch(
                    sandbox_broker=broker.client(),
                    cli=str(cli),
                    environment={},
                    keep=True,
                ),
            )
            outcomes: list[Any] = []

            async def racing_handler(_app: CayuApp, task: Task, worker_id: str) -> None:
                assert task.session_id is not None
                outcomes.extend(
                    await asyncio.gather(
                        rejoin_external_agent_run(
                            app_a,
                            task.session_id,
                            adapter_a,
                            authorize=lambda _n, _a, _c: asyncio.sleep(0, result=True),
                            task_worker_id=worker_id,
                            task_lease_expires_at=task.lease_expires_at,
                        ),
                        rejoin_external_agent_run(
                            app_b,
                            task.session_id,
                            adapter_b,
                            authorize=lambda _n, _a, _c: asyncio.sleep(0, result=True),
                            task_worker_id=worker_id,
                            task_lease_expires_at=task.lease_expires_at,
                        ),
                        return_exceptions=True,
                    )
                )

            await asyncio.wait_for(
                continue_kept_runs(
                    app_a,
                    racing_handler,
                    worker_id="race-w2",
                    lease_seconds=30,
                    sandbox_broker=broker.client(),
                ),
                timeout=30.0,
            )
            errors = [item for item in outcomes if isinstance(item, BaseException)]
            successes = [item for item in outcomes if not isinstance(item, BaseException)]
            assert len(successes) == 1, f"outcomes={outcomes!r}"
            assert len(errors) == 1
            assert isinstance(errors[0], ValueError)
            assert successes[0].output == "runner-answer"

            after = await app_a.session_store.load(session_id)
            assert after is not None
            assert after.status is SessionStatus.COMPLETED
            # Concurrent contention must never double-bump session.run_epoch!
            assert after.run_epoch == epoch_before + 1
        finally:
            await app_a.aclose()
            await app_b.aclose()

    asyncio.run(scenario())


def test_recover_durable_non_worker_run_refuses_while_remote_owner_is_live(
    tmp_path: Path,
) -> None:
    pytest.importorskip("claude_agent_sdk")
    cli = tmp_path / "scripted_claude"
    cli.write_text(_SCRIPTED_CLI, encoding="utf-8")
    cli.chmod(0o755)

    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path / "cloud")
        runner = await broker.runner()
        sessions_db = tmp_path / "sessions.db"
        tasks_db = tmp_path / "tasks.db"
        app1 = CayuApp(
            session_store=SQLiteSessionStore(sessions_db),
            task_store=SQLiteTaskStore(tasks_db),
            enable_logging=False,
        )
        app2 = CayuApp(
            session_store=SQLiteSessionStore(sessions_db),
            task_store=SQLiteTaskStore(tasks_db),
            enable_logging=False,
        )
        reached = asyncio.Event()
        release = asyncio.Event()

        async def authorize_1(_n: str, _a: dict[str, Any], _c: str) -> bool:
            reached.set()
            await release.wait()
            return True

        adapter1 = ClaudeAgentAdapter(
            model="test-model",
            launch=lambda _ctx: runner_agent_launch(
                runner=runner,
                cli=str(cli),
                environment={},
                keep=True,
            ),
        )
        try:
            run_task = asyncio.create_task(
                run_external_agent(
                    app1,
                    RunRequest(
                        agent_name="external",
                        messages=[],
                        execution_deadline=ExecutionDeadline.after(60),
                    ),
                    adapter1,
                    prompt="live-owner-prompt",
                    authorize=authorize_1,
                )
            )
            await asyncio.wait_for(reached.wait(), timeout=20.0)
            stored_before = await app2.session_store.list_kept_external_runs()
            assert len(stored_before) == 1
            session_id = stored_before[0].session_id
            epoch_before = stored_before[0].controller_epoch

            # Separate app2 sees app1's live execution lease and refuses without touching anything.
            with pytest.raises(ValueError, match="still shows the run's owner"):
                await recover_external_agent_run(
                    app2,
                    session_id,
                    evidence_id="ev-live-owner-refused",
                    sandbox_broker=broker.client(),
                )
            stored_after = await app2.session_store.load_kept_external_run(session_id)
            assert stored_after is not None
            assert stored_after.controller_epoch == epoch_before

            # Live controller 1 finishes unharmed.
            release.set()
            result = await asyncio.wait_for(run_task, timeout=20.0)
            assert result.output == "runner-answer"
        finally:
            release.set()
            await runner.close()
            await app1.aclose()
            await app2.aclose()

    asyncio.run(scenario())


def test_keeper_privilege_drop_clears_groups_and_rejects_symlinks_and_fifos(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Dropping uid while gid == egid still clears supplementary groups!
    calls: list[tuple[str, Any]] = []
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(os, "getegid", lambda: 0)
    monkeypatch.setattr(os, "setgroups", lambda groups: calls.append(("setgroups", list(groups))))
    monkeypatch.setattr(os, "setgid", lambda gid: calls.append(("setgid", gid)))
    monkeypatch.setattr(os, "setuid", lambda uid: calls.append(("setuid", uid)))

    _keeper._drop_privileges(uid=1000, gid=0)
    assert calls == [("setgroups", []), ("setuid", 1000)]

    # 2) _ensure_private_directory refuses a symlink without chmodding its target!
    target_dir = tmp_path / "target"
    target_dir.mkdir(mode=0o755)
    os.chmod(target_dir, 0o755)
    link_dir = tmp_path / "link"
    link_dir.symlink_to(target_dir)
    with pytest.raises(_keeper.UnreadableRun, match="link or not a directory"):
        _keeper._ensure_private_directory(str(link_dir))
    assert (target_dir.stat().st_mode & 0o777) == 0o755

    # 3) _open_regular_log rejects both a symlink log and a FIFO log without blocking!
    prev_cwd = os.getcwd()
    try:
        symlink_run = tmp_path / "run_symlink_log"
        symlink_run.mkdir(mode=0o700)
        real_file = tmp_path / "outside.txt"
        real_file.write_text("secret", encoding="utf-8")
        (symlink_run / "log").symlink_to(real_file)
        os.chdir(symlink_run)
        with pytest.raises(_keeper.UnreadableRun, match="symbolic link"):
            _keeper._open_regular_log()

        fifo_run = tmp_path / "run_fifo_log"
        fifo_run.mkdir(mode=0o700)
        os.mkfifo(fifo_run / "log")
        os.chdir(fifo_run)
        with pytest.raises(_keeper.UnreadableRun, match="not a regular file"):
            _keeper._open_regular_log()
    finally:
        os.chdir(prev_cwd)


def test_list_and_drop_durable_kept_run_refuse_unknown_liveness_and_cleanup_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path / "cloud")
        runner = await broker.runner()
        store = SQLiteSessionStore(tmp_path / "sessions.db")
        try:
            session = await store.create(
                RunRequest(agent_name="external", session_id="sess-drop-check", messages=[]),
                identity=SessionIdentity(
                    provider_name="anthropic",
                    model="test-model",
                    runtime_name="external_agent",
                ),
            )
            session = await store.transition_status(
                session.id, from_statuses={SessionStatus.PENDING}, to_status=SessionStatus.RUNNING
            )
            session = await store.transition_status(
                session.id, from_statuses={SessionStatus.RUNNING}, to_status=SessionStatus.COMPLETED
            )
            await store.append_event(
                session.id,
                Event(
                    id="evt-done-1",
                    type=EventType.SESSION_COMPLETED,
                    session_id=session.id,
                    payload={},
                ),
            )
            now = datetime.now(UTC)
            stored = StoredKeptExternalRun(
                session_id=session.id,
                instance_id=session.instance_id,
                backend=BROKERED_SANDBOX_BACKEND,
                locator={
                    "sandbox_id": runner.sandbox_id,
                    "keeper_dir": str(tmp_path / "missing-kdir"),
                    "keeper_command_id": "cayu-keeper-not-running",
                    "login_home": None,
                },
                record={
                    "protocol": _keeper.PROTOCOL,
                    "nonce": secrets.token_hex(32),
                    "mac_key": secrets.token_hex(32),
                    "checks": {},
                    "deadline": ExecutionDeadline.after(60).model_dump(mode="json"),
                    "budget_limits": [],
                },
                controller_epoch=1,
                owner_token="tok-1",
                created_at=now,
                expires_at=now + timedelta(seconds=60),
            )
            await store.save_kept_external_run(stored)

            # Without sandbox_broker/runner, cli_running is None and can_drop MUST be False.
            infos_unknown = await list_kept_runs(session_store=store)
            assert len(infos_unknown) == 1
            assert infos_unknown[0].cli_running is None
            assert infos_unknown[0].can_drop is False
            assert infos_unknown[0].drop_refusal is not None

            with pytest.raises(ValueError, match="CLI liveness could not be verified"):
                await drop_kept_run(None, session.id, session_store=store)
            assert await store.load_kept_external_run(session.id) is not None

            # With runner supplied, liveness probes cleanly (False -> can_drop=True).
            infos_probed = await list_kept_runs(session_store=store, runner=runner)
            assert len(infos_probed) == 1
            assert infos_probed[0].cli_running is False
            assert infos_probed[0].can_drop is True

            # If stop_durable_sandbox_run fails, drop_kept_run MUST propagate and keep the row!
            async def _failing_stop(*args: Any, **kwargs: Any) -> int:
                del args, kwargs
                raise ExternalAgentError("cleanup refused")

            monkeypatch.setattr(
                "cayu.external_agents._sandbox_kept.stop_durable_sandbox_run",
                _failing_stop,
            )
            with pytest.raises(ExternalAgentError, match="cleanup refused"):
                await drop_kept_run(None, session.id, session_store=store, runner=runner)
            assert await store.load_kept_external_run(session.id) is not None

            # Restoring real stop_durable_sandbox_run allows clean drop & row deletion.
            monkeypatch.setattr(
                "cayu.external_agents._sandbox_kept.stop_durable_sandbox_run",
                stop_durable_sandbox_run,
            )
            assert await drop_kept_run(None, session.id, session_store=store, runner=runner) is True
            assert await store.load_kept_external_run(session.id) is None
        finally:
            await runner.close()
            await store.close()

    asyncio.run(scenario())


def test_brokered_sandbox_timeout_clamped_to_sandbox_max_expires_at(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("claude_agent_sdk")
    cli = tmp_path / "scripted_claude"
    cli.write_text(_SCRIPTED_CLI, encoding="utf-8")
    cli.chmod(0o755)

    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path / "cloud")
        runner = await broker.runner()
        # Shrink the sandbox's max_expires_at to 180s while execution_deadline is 3600s!
        runner.sandbox = runner.sandbox.model_copy(
            update={"max_expires_at": datetime.now(UTC) + timedelta(seconds=180)}
        )
        observed_timeouts: list[int | None] = []
        original_open = runner.interactive_process_capability()
        assert original_open is not None
        orig_method = original_open.open_interactive_process

        async def _recording_open(*args: Any, **kwargs: Any) -> Any:
            observed_timeouts.append(kwargs.get("timeout_s"))
            return await orig_method(*args, **kwargs)

        monkeypatch.setattr(original_open, "open_interactive_process", _recording_open)
        monkeypatch.setattr(runner, "interactive_process_capability", lambda: original_open)

        app = CayuApp(
            session_store=SQLiteSessionStore(tmp_path / "sessions.db"),
            task_store=SQLiteTaskStore(tmp_path / "tasks.db"),
            enable_logging=False,
        )
        try:
            adapter = ClaudeAgentAdapter(
                model="test-model",
                launch=lambda _ctx: runner_agent_launch(
                    runner=runner,
                    cli=str(cli),
                    environment={},
                    keep=True,
                ),
            )
            result = await run_external_agent(
                app,
                RunRequest(
                    agent_name="external",
                    messages=[],
                    execution_deadline=ExecutionDeadline.after(3600),
                ),
                adapter,
                prompt="clamp-timeout",
                authorize=lambda _n, _a, _c: asyncio.sleep(0, result=True),
            )
            assert result.output == "runner-answer"
            # Every keeper/relay command timeout must be clamped <= 180 - 60 = 120s.
            assert observed_timeouts
            assert all(t is not None and t <= 120 for t in observed_timeouts)
        finally:
            await runner.close()
            await app.aclose()

    asyncio.run(scenario())


def test_signed_frame_verifier_rejects_oversized_frame_header_before_buffering() -> None:
    mac_key = secrets.token_bytes(32)
    nonce = b"oversize-test-nonce"
    cases = [
        (_keeper.TAKEN, 65),
        (_keeper.END, 65),
        (_keeper.HEARD, 65537),
        (_keeper.SAID, 16 * 1024 * 1024 + 1),
    ]
    for kind, claimed_size in cases:
        verifier = _keeper.SignedFrameVerifier(mac_key, nonce)
        header_only = _keeper.SIGNED_HEADER + _keeper.SIGNED_FRAME.pack(
            kind, 0, claimed_size, b"\x00" * 32
        )
        with pytest.raises(_keeper.UnreadableRun, match="exceeds maximum allowed size"):
            verifier.feed(header_only)


def test_host_verified_stand_in_only_calls_on_prompted_after_send_input_succeeds() -> None:
    async def scenario() -> None:
        user_line = (json.dumps({"type": "user", "message": {"role": "user"}}) + "\n").encode(
            "utf-8"
        )

        class _FailingRelay:
            async def send_input(self, data: bytes) -> None:
                del data
                raise BrokenPipeError("relay closed")

        class _OkRelay:
            def __init__(self) -> None:
                self.sent: list[bytes] = []

            async def send_input(self, data: bytes) -> None:
                self.sent.append(data)

        # Case 1: send_input fails -> on_prompted MUST NOT be called!
        fail_marks: list[bool] = []
        stand_in_fail = _HostVerifiedStandIn(
            epoch=1,
            initial_frames=[],
            relay=cast("Any", _FailingRelay()),
            relay_live=True,
            on_prompted=lambda: fail_marks.append(True),
        )
        reader1 = asyncio.StreamReader()
        reader1.feed_data(_shim_frame(b"i", user_line) + _shim_frame(b"e"))
        reader1.feed_eof()
        await stand_in_fail.listen(reader1)
        assert fail_marks == []
        assert stand_in_fail.relay_live is False

        # Case 2: send_input succeeds -> on_prompted IS called!
        ok_marks: list[bool] = []
        ok_relay = _OkRelay()
        stand_in_ok = _HostVerifiedStandIn(
            epoch=1,
            initial_frames=[],
            relay=cast("Any", ok_relay),
            relay_live=True,
            on_prompted=lambda: ok_marks.append(True),
        )
        reader2 = asyncio.StreamReader()
        reader2.feed_data(_shim_frame(b"i", user_line) + _shim_frame(b"e"))
        reader2.feed_eof()
        await stand_in_ok.listen(reader2)
        assert ok_relay.sent == [user_line]
        assert ok_marks == [True]

    asyncio.run(scenario())


def test_docker_verify_container_and_stop_enforce_image_network_and_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        base_info: dict[str, Any] = {
            "Id": "cid-1",
            "Image": "sha256:abc",
            "State": {"Running": True},
            "Config": {
                "Labels": {
                    DOCKER_LABEL_SESSION: "sess-1",
                    DOCKER_LABEL_INSTANCE: "inst-1",
                }
            },
            "NetworkSettings": {"Networks": {"net-isolated": {}}},
            "Mounts": [
                {
                    "Type": "bind",
                    "Source": "/ws",
                    "Destination": "/ws",
                    "RW": True,
                }
            ],
        }
        current_info: dict[str, Any] = base_info

        async def _fake_inspect(_docker: str, _cid: str) -> dict[str, Any]:
            return current_info

        exec_calls: list[list[str]] = []

        async def _fake_exec(
            _docker: str, args: list[str], **kwargs: Any
        ) -> tuple[int, bytes, bytes]:
            del kwargs
            exec_calls.append(args)
            return 0, b"", b""

        monkeypatch.setattr(
            "cayu.external_agents._sandbox_kept.docker_inspect_container", _fake_inspect
        )
        monkeypatch.setattr("cayu.external_agents._sandbox_kept._run_docker_exec", _fake_exec)

        # 1) Missing image_id is rejected.
        with pytest.raises(ValueError, match="missing its image_id"):
            await docker_verify_container(
                "docker",
                {
                    "container_id": "cid-1",
                    "image_id": "",
                    "network": "net-isolated",
                    "workspace": "/ws",
                },
                session_id="sess-1",
                instance_id="inst-1",
            )

        # 2) Extra attached network fails exact network set check.
        current_info = {
            **base_info,
            "NetworkSettings": {"Networks": {"net-isolated": {}, "bridge": {}}},
        }
        with pytest.raises(ValueError, match="no longer attached to the kept run's network"):
            await docker_verify_container(
                "docker",
                {
                    "container_id": "cid-1",
                    "image_id": "sha256:abc",
                    "network": "net-isolated",
                    "workspace": "/ws",
                },
                session_id="sess-1",
                instance_id="inst-1",
            )

        # 3) docker_stop_kept_run refuses to exec or rm -f when labels mismatch!
        current_info = {
            **base_info,
            "Config": {
                "Labels": {DOCKER_LABEL_SESSION: "other-sess", DOCKER_LABEL_INSTANCE: "inst-1"}
            },
        }
        now = datetime.now(UTC)
        stored = StoredKeptExternalRun(
            session_id="sess-1",
            instance_id="inst-1",
            backend=DOCKER_BACKEND,
            locator={
                "container_id": "cid-1",
                "image_id": "sha256:abc",
                "network": "net-isolated",
                "workspace": "/ws",
                "keeper_dir": "/run/cayu-keeper",
            },
            record={
                "protocol": _keeper.PROTOCOL,
                "nonce": secrets.token_hex(32),
                "mac_key": secrets.token_hex(32),
                "checks": {},
                "deadline": ExecutionDeadline.after(60).model_dump(mode="json"),
                "budget_limits": [],
            },
            controller_epoch=1,
            owner_token="tok",
            created_at=now,
            expires_at=now + timedelta(seconds=60),
        )
        with pytest.raises(ValueError, match="labels do not match"):
            await docker_stop_kept_run("docker", parse_stored_sandbox_run(stored), 1)
        assert exec_calls == []

    asyncio.run(scenario())


def test_sidecar_keeper_readiness_waits_for_signed_header_and_rejects_dead_header_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("claude_agent_sdk")
    header = _keeper.SIGNED_HEADER
    assert _sidecar_keeper_ready(True, None) is False
    assert _sidecar_keeper_ready(True, b"") is False
    assert _sidecar_keeper_ready(True, header[:-1]) is False
    assert _sidecar_keeper_ready(False, header) is False
    assert _sidecar_keeper_ready(True, header) is True
    assert _sidecar_keeper_ready(False, header + b"extra") is True

    async def scenario() -> None:
        workdir = tmp_path / "work"
        workdir.mkdir()
        shared_commands: dict[str, _LocalInteractiveProcess] = {}

        # Case 1: probe sees (True, None) then (True, b"") before real readiness -> keeps waiting!
        runner1 = _FakeSidecarRunner(shared_commands, str(workdir), owner_epoch=1)
        cli = tmp_path / "scripted_claude"
        cli.write_text(_SCRIPTED_CLI, encoding="utf-8")
        cli.chmod(0o755)
        real_find = __import__(
            "cayu.external_agents._sandbox_kept", fromlist=["runner_find_kept_run"]
        ).runner_find_kept_run
        probe_calls = 0

        async def _staged_find(capability: Any, record: Any) -> tuple[bool, bytes | None]:
            nonlocal probe_calls
            probe_calls += 1
            if probe_calls == 1:
                return True, None
            if probe_calls == 2:
                return True, b""
            return await real_find(capability, record)

        monkeypatch.setattr("cayu.external_agents._sandbox_kept.runner_find_kept_run", _staged_find)
        app1 = CayuApp(
            session_store=SQLiteSessionStore(tmp_path / "s1.db"),
            task_store=SQLiteTaskStore(tmp_path / "t1.db"),
            enable_logging=False,
        )
        try:
            adapter1 = ClaudeAgentAdapter(
                model="test-model",
                launch=lambda _ctx: runner_agent_launch(
                    runner=runner1, cli=str(cli), environment={}, keep=True
                ),
            )
            res = await run_external_agent(
                app1,
                RunRequest(
                    agent_name="external",
                    messages=[],
                    execution_deadline=ExecutionDeadline.after(30),
                ),
                adapter1,
                prompt="wait-for-header",
                authorize=lambda _n, _a, _c: asyncio.sleep(0, result=True),
            )
            assert res.output == "runner-answer"
            assert probe_calls >= 3
        finally:
            await runner1.close()
            await app1.aclose()

        # Case 2: keeper crashes right after writing SIGNED_HEADER -> (False, SIGNED_HEADER) fails!
        runner2 = _FakeSidecarRunner({}, str(workdir), owner_epoch=1)

        async def _crashing_exec(*args: Any, **kwargs: Any) -> ExecResult:
            del args, kwargs
            return ExecResult(stdout="", stderr="crashed", exit_code=1)

        async def _dead_header_find(_capability: Any, _record: Any) -> tuple[bool, bytes | None]:
            return False, header

        monkeypatch.setattr(runner2, "exec", _crashing_exec)
        monkeypatch.setattr(
            "cayu.external_agents._sandbox_kept.runner_find_kept_run", _dead_header_find
        )
        app2 = CayuApp(
            session_store=SQLiteSessionStore(tmp_path / "s2.db"),
            task_store=SQLiteTaskStore(tmp_path / "t2.db"),
            enable_logging=False,
        )
        try:
            adapter2 = ClaudeAgentAdapter(
                model="test-model",
                launch=lambda _ctx: runner_agent_launch(
                    runner=runner2, cli=str(cli), environment={}, keep=True
                ),
            )
            with pytest.raises(ExternalAgentError):
                await run_external_agent(
                    app2,
                    RunRequest(
                        agent_name="external",
                        messages=[],
                        execution_deadline=ExecutionDeadline.after(30),
                    ),
                    adapter2,
                    prompt="dead-header-only",
                )
        finally:
            await runner2.close()
            await app2.aclose()

    asyncio.run(scenario())


def test_mismatched_resource_id_and_sandbox_id_rejected_across_list_drop_stop_and_rejoin(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        workdir = tmp_path / "work"
        workdir.mkdir()
        store = SQLiteSessionStore(tmp_path / "sessions.db")
        broker = FakeSandboxBroker(tmp_path / "cloud")
        runner_a = await broker.runner()
        runner_b = await broker.runner()
        try:
            now = datetime.now(UTC)

            # 1) Sidecar run bound to resource_id="k8s-pod-original".
            sess_sc = await store.create(
                RunRequest(agent_name="external", session_id="sess-sc-mismatch", messages=[]),
                identity=SessionIdentity(
                    provider_name="anthropic",
                    model="test-model",
                    runtime_name="external_agent",
                ),
            )
            sess_sc = await store.transition_status(
                sess_sc.id, from_statuses={SessionStatus.PENDING}, to_status=SessionStatus.RUNNING
            )
            sess_sc = await store.transition_status(
                sess_sc.id, from_statuses={SessionStatus.RUNNING}, to_status=SessionStatus.COMPLETED
            )
            await store.append_event(
                sess_sc.id,
                Event(
                    id="evt-sc-done",
                    type=EventType.SESSION_COMPLETED,
                    session_id=sess_sc.id,
                    payload={},
                ),
            )
            stored_sc = StoredKeptExternalRun(
                session_id=sess_sc.id,
                instance_id=sess_sc.instance_id,
                backend=SIDECAR_RUNNER_BACKEND,
                locator={
                    "resource_id": "k8s-pod-original",
                    "keeper_dir": str(tmp_path / "missing-sc-kdir"),
                    "keeper_command_id": "cmd-keeper-orig",
                    "login_home": None,
                },
                record={
                    "protocol": _keeper.PROTOCOL,
                    "nonce": secrets.token_hex(32),
                    "mac_key": secrets.token_hex(32),
                    "checks": {},
                    "deadline": ExecutionDeadline.after(60).model_dump(mode="json"),
                    "budget_limits": [],
                },
                controller_epoch=1,
                owner_token="tok-sc",
                created_at=now,
                expires_at=now + timedelta(seconds=60),
            )
            await store.save_kept_external_run(stored_sc)

            wrong_sidecar = _FakeSidecarRunner(
                {}, str(workdir), owner_epoch=2, carry_commands=("cmd-keeper-orig",)
            )
            wrong_sidecar._resource_id_value = "k8s-pod-wrong"

            infos_sc = await list_kept_runs(session_store=store, runner=wrong_sidecar)
            assert len(infos_sc) == 1
            assert infos_sc[0].cli_running is None
            assert infos_sc[0].can_drop is False

            with pytest.raises(ValueError, match="CLI liveness could not be verified"):
                await drop_kept_run(None, sess_sc.id, session_store=store, runner=wrong_sidecar)
            assert await store.load_kept_external_run(sess_sc.id) is not None

            parsed_sc = parse_stored_sandbox_run(stored_sc)
            with pytest.raises(ValueError, match="different sandbox"):
                await stop_durable_sandbox_run(parsed_sc, 1, runner=wrong_sidecar)

            keep_sc = RunnerSandboxKeep(
                runner=wrong_sidecar,
                sandbox_broker=None,
                cli="/usr/bin/true",
                environment={},
                cwd=None,
                timeout_s=None,
                guest_home="/tmp/cayu-agent",
                login=await _resolve_empty_login(),
                close_timeout_s=5.0,
                on_stop=False,
            )
            with pytest.raises(ValueError, match="different sandbox"):
                await keep_sc.verify_rejoin(parsed_sc)

            # 2) Brokered run bound to runner_a.sandbox_id, probed/stopped with runner_b.
            sess_br = await store.create(
                RunRequest(agent_name="external", session_id="sess-br-mismatch", messages=[]),
                identity=SessionIdentity(
                    provider_name="anthropic",
                    model="test-model",
                    runtime_name="external_agent",
                ),
            )
            sess_br = await store.transition_status(
                sess_br.id, from_statuses={SessionStatus.PENDING}, to_status=SessionStatus.RUNNING
            )
            sess_br = await store.transition_status(
                sess_br.id, from_statuses={SessionStatus.RUNNING}, to_status=SessionStatus.COMPLETED
            )
            await store.append_event(
                sess_br.id,
                Event(
                    id="evt-br-done",
                    type=EventType.SESSION_COMPLETED,
                    session_id=sess_br.id,
                    payload={},
                ),
            )
            stored_br = StoredKeptExternalRun(
                session_id=sess_br.id,
                instance_id=sess_br.instance_id,
                backend=BROKERED_SANDBOX_BACKEND,
                locator={
                    "sandbox_id": runner_a.sandbox_id,
                    "keeper_dir": str(tmp_path / "missing-br-kdir"),
                    "keeper_command_id": "cayu-keeper-br",
                    "login_home": None,
                },
                record={
                    "protocol": _keeper.PROTOCOL,
                    "nonce": secrets.token_hex(32),
                    "mac_key": secrets.token_hex(32),
                    "checks": {},
                    "deadline": ExecutionDeadline.after(60).model_dump(mode="json"),
                    "budget_limits": [],
                },
                controller_epoch=1,
                owner_token="tok-br",
                created_at=now,
                expires_at=now + timedelta(seconds=60),
            )
            await store.save_kept_external_run(stored_br)

            infos_br = [
                info
                for info in await list_kept_runs(session_store=store, runner=runner_b)
                if info.session_id == sess_br.id
            ]
            assert len(infos_br) == 1
            assert infos_br[0].cli_running is None
            assert infos_br[0].can_drop is False

            with pytest.raises(ValueError, match="CLI liveness could not be verified"):
                await drop_kept_run(None, sess_br.id, session_store=store, runner=runner_b)
            assert await store.load_kept_external_run(sess_br.id) is not None

            parsed_br = parse_stored_sandbox_run(stored_br)
            with pytest.raises(ValueError, match="different sandbox"):
                await stop_durable_sandbox_run(parsed_br, 1, runner=runner_b)
        finally:
            await runner_a.close()
            await runner_b.close()
            await store.close()

    asyncio.run(scenario())


def test_cancel_sidecar_keeper_command_confirms_terminal_state_and_rejects_failures(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        workdir = tmp_path / "work"
        workdir.mkdir()
        now = datetime.now(UTC)
        stored = StoredKeptExternalRun(
            session_id="sess-sc-cancel",
            instance_id="inst-sc-cancel",
            backend=SIDECAR_RUNNER_BACKEND,
            locator={
                "resource_id": "k8s-pod-fake-1",
                "keeper_dir": str(tmp_path / "missing-keeper-dir"),
                "keeper_command_id": "cmd-keeper-1",
                "login_home": None,
            },
            record={
                "protocol": _keeper.PROTOCOL,
                "nonce": secrets.token_hex(32),
                "mac_key": secrets.token_hex(32),
                "checks": {},
                "deadline": ExecutionDeadline.after(60).model_dump(mode="json"),
                "budget_limits": [],
            },
            controller_epoch=1,
            owner_token="tok",
            created_at=now,
            expires_at=now + timedelta(seconds=60),
        )
        record = parse_stored_sandbox_run(stored)

        class _TransportSidecarRunner(_FakeSidecarRunner):
            def __init__(self, cancel_responses: list[Any], get_responses: list[Any]) -> None:
                super().__init__({}, str(workdir), owner_epoch=2, carry_commands=("cmd-keeper-1",))
                self._endpoint_transport = object()
                self._cancel_responses = list(cancel_responses)
                self._get_responses = list(get_responses)
                self.cancel_calls = 0
                self.get_calls = 0

            async def _endpoint_cancel(self, command_id: str) -> dict[str, Any]:
                del command_id
                self.cancel_calls += 1
                item = self._cancel_responses.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

            async def _endpoint_get(self, command_id: str) -> dict[str, Any]:
                del command_id
                self.get_calls += 1
                if not self._get_responses:
                    return {"state": "running"}
                item = self._get_responses.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        # 1) Endpoint cancel error -> returns False and runner_stop_kept_run refuses to return 0.
        runner_err = _TransportSidecarRunner(
            [RuntimeError("sidecar unreachable"), RuntimeError("sidecar unreachable")], []
        )
        assert await _cancel_runner_keeper_command(runner_err, record, timeout_s=0.1) is False
        assert runner_err.cancel_calls == 1
        rc_err = await runner_stop_kept_run(
            runner_err.interactive_process_capability(),
            record,
            1,
            timeout_s=0.1,
            runner=runner_err,
        )
        assert rc_err == _MISSING_KEEPER_RC
        assert runner_err.cancel_calls == 2

        # 2) Endpoint never reaches a terminal state before timeout -> returns False.
        runner_timeout = _TransportSidecarRunner([{"state": "running"}], [{"state": "running"}])
        assert await _cancel_runner_keeper_command(runner_timeout, record, timeout_s=0.1) is False
        assert runner_timeout.cancel_calls == 1
        assert runner_timeout.get_calls >= 1

        # 3) Endpoint transitions cancelling -> cancelled -> confirmed True & runner_stop_kept_run returns 0!
        runner_ok = _TransportSidecarRunner(
            [{"state": "cancelling"}],
            [{"state": "cancelling"}, {"state": "cancelled"}],
        )
        rc_ok = await runner_stop_kept_run(
            runner_ok.interactive_process_capability(),
            record,
            1,
            timeout_s=2.0,
            runner=runner_ok,
        )
        assert rc_ok == 0
        assert runner_ok.cancel_calls == 1
        assert runner_ok.get_calls == 2

        # 4) Fallback test double without _endpoint_transport: failed resume_exec returns False.
        class _FailingResumeRunner(_FakeSidecarRunner):
            async def resume_exec(
                self, command_id: str, *, timeout_s: int | None = None
            ) -> ExecResult:
                del command_id, timeout_s
                raise RuntimeError("resume failed")

        runner_fail_resume = _FailingResumeRunner(
            {}, str(workdir), owner_epoch=2, carry_commands=("cmd-keeper-1",)
        )
        runner_fail_resume._carried_commands = ("cmd-keeper-1",)
        assert await _cancel_runner_keeper_command(runner_fail_resume, record) is False

    asyncio.run(scenario())


def test_runner_cleanup_removes_keeper_directory_on_completion_and_recovery(tmp_path: Path) -> None:
    pytest.importorskip("claude_agent_sdk")
    cli = tmp_path / "scripted_claude"
    cli.write_text(_SCRIPTED_CLI, encoding="utf-8")
    cli.chmod(0o755)

    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path / "cloud")
        runner = await broker.runner()
        app = CayuApp(
            session_store=SQLiteSessionStore(tmp_path / "sessions.db"),
            task_store=SQLiteTaskStore(tmp_path / "tasks.db"),
            enable_logging=False,
        )
        observed_keeper_dirs: list[str] = []

        async def _authorize(_n: str, _a: dict[str, Any], _c: str) -> bool:
            rows = await app.session_store.list_kept_external_runs()
            if rows:
                kdir = rows[0].locator.get("keeper_dir")
                if isinstance(kdir, str):
                    observed_keeper_dirs.append(kdir)
            return True

        try:
            adapter = ClaudeAgentAdapter(
                model="test-model",
                launch=lambda _ctx: runner_agent_launch(
                    runner=runner, cli=str(cli), environment={}, keep=True
                ),
            )
            result = await run_external_agent(
                app,
                RunRequest(
                    agent_name="external",
                    messages=[],
                    execution_deadline=ExecutionDeadline.after(30),
                ),
                adapter,
                prompt="cleanup-kdir",
                authorize=_authorize,
            )
            assert result.output == "runner-answer"
            assert len(observed_keeper_dirs) == 1
            # Final settlement MUST remove the keeper directory from the sandbox!
            assert not Path(observed_keeper_dirs[0]).exists()

            # Standalone recovery path MUST also remove keeper_dir after confirmed stop!
            recovery_kdir = tmp_path / "cayu-keeper-recovery-dir"
            recovery_kdir.mkdir(mode=0o700)
            (recovery_kdir / "stale-marker").write_text("x", encoding="utf-8")
            session = await app.session_store.create(
                RunRequest(agent_name="external", session_id="sess-kdir-rec", messages=[]),
                identity=SessionIdentity(
                    provider_name="anthropic",
                    model="test-model",
                    runtime_name="external_agent",
                ),
            )
            session = await app.session_store.transition_status(
                session.id, from_statuses={SessionStatus.PENDING}, to_status=SessionStatus.RUNNING
            )
            now = datetime.now(UTC)
            await app.session_store.save_kept_external_run(
                StoredKeptExternalRun(
                    session_id=session.id,
                    instance_id=session.instance_id,
                    backend=BROKERED_SANDBOX_BACKEND,
                    locator={
                        "sandbox_id": runner.sandbox_id,
                        "keeper_dir": str(recovery_kdir),
                        "keeper_command_id": "cayu-keeper-gone",
                        "login_home": None,
                    },
                    record={
                        "protocol": _keeper.PROTOCOL,
                        "nonce": secrets.token_hex(32),
                        "mac_key": secrets.token_hex(32),
                        "checks": {},
                        "deadline": ExecutionDeadline.after(60).model_dump(mode="json"),
                        "budget_limits": [],
                    },
                    controller_epoch=session.run_epoch,
                    owner_token="tok",
                    created_at=now,
                    expires_at=now + timedelta(seconds=60),
                )
            )
            recovered = await recover_external_agent_run(
                app,
                session.id,
                evidence_id="ev-kdir-rec",
                runner=runner,
            )
            assert recovered.status is SessionStatus.INTERRUPTED
            assert not recovery_kdir.exists()
        finally:
            await runner.close()
            await app.aclose()

    asyncio.run(scenario())


def test_docker_inspect_errors_do_not_report_container_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        responses: list[tuple[int, bytes, bytes]] = []

        async def _fake_exec(
            _docker: str, _args: list[str], **kwargs: Any
        ) -> tuple[int, bytes, bytes]:
            del kwargs
            return responses.pop(0)

        monkeypatch.setattr("cayu.external_agents._sandbox_kept._run_docker_exec", _fake_exec)

        # 1) Confirmed missing container -> returns None cleanly.
        responses.append((1, b"", b"Error: No such object: cid-missing\n"))
        assert await docker_inspect_container("docker", "cid-missing") is None

        # 2) Daemon/permission error -> raises ExternalAgentError (NEVER None / 0!).
        responses.append(
            (1, b"", b"permission denied while trying to connect to the Docker daemon socket\n")
        )
        with pytest.raises(ExternalAgentError, match="Failed to inspect"):
            await docker_inspect_container("docker", "cid-live")

        now = datetime.now(UTC)
        stored = StoredKeptExternalRun(
            session_id="sess-docker-err",
            instance_id="inst-docker-err",
            backend=DOCKER_BACKEND,
            locator={
                "container_id": "cid-live",
                "image_id": "sha256:abc",
                "network": "net-1",
                "workspace": "/ws",
                "keeper_dir": "/run/cayu-keeper",
            },
            record={
                "protocol": _keeper.PROTOCOL,
                "nonce": secrets.token_hex(32),
                "mac_key": secrets.token_hex(32),
                "checks": {},
                "deadline": ExecutionDeadline.after(60).model_dump(mode="json"),
                "budget_limits": [],
            },
            controller_epoch=1,
            owner_token="tok",
            created_at=now,
            expires_at=now + timedelta(seconds=60),
        )
        responses.append((1, b"", b"Cannot connect to the Docker daemon at unix:///var/run\n"))
        with pytest.raises(ExternalAgentError, match="Failed to inspect"):
            await docker_stop_kept_run("docker", parse_stored_sandbox_run(stored), 1)

    asyncio.run(scenario())


def test_rejoin_sidecar_checks_owner_before_claiming_sidecar(tmp_path: Path) -> None:
    pytest.importorskip("claude_agent_sdk")
    cli = tmp_path / "scripted_claude"
    cli.write_text(_SCRIPTED_CLI, encoding="utf-8")
    cli.chmod(0o755)
    workdir = tmp_path / "work"
    workdir.mkdir()

    async def scenario() -> None:
        shared_commands: dict[str, _LocalInteractiveProcess] = {}
        runner1 = _FakeSidecarRunner(shared_commands, str(workdir), owner_epoch=1)
        sessions_db = tmp_path / "sessions.db"
        tasks_db = tmp_path / "tasks.db"
        app1 = CayuApp(
            session_store=SQLiteSessionStore(sessions_db),
            task_store=SQLiteTaskStore(tasks_db),
            enable_logging=False,
        )
        app2 = CayuApp(
            session_store=SQLiteSessionStore(sessions_db),
            task_store=SQLiteTaskStore(tasks_db),
            enable_logging=False,
        )
        reached = asyncio.Event()
        release = asyncio.Event()

        async def authorize_1(_n: str, _a: dict[str, Any], _c: str) -> bool:
            reached.set()
            await release.wait()
            return True

        adapter1 = ClaudeAgentAdapter(
            model="test-model",
            launch=lambda _ctx: runner_agent_launch(
                runner=runner1, cli=str(cli), environment={}, keep=True
            ),
        )
        try:
            run_task = asyncio.create_task(
                run_external_agent(
                    app1,
                    RunRequest(
                        agent_name="external",
                        messages=[],
                        execution_deadline=ExecutionDeadline.after(60),
                    ),
                    adapter1,
                    prompt="live-sidecar",
                    authorize=authorize_1,
                )
            )
            await asyncio.wait_for(reached.wait(), timeout=20.0)
            rows = await app2.session_store.list_kept_external_runs()
            assert len(rows) == 1
            stored = rows[0]
            keeper_cmd = str(stored.locator["keeper_command_id"])

            runner2 = _FakeSidecarRunner(
                shared_commands,
                str(workdir),
                owner_epoch=2,
                carry_commands=(keeper_cmd,),
            )
            adapter2 = ClaudeAgentAdapter(
                model="test-model",
                launch=lambda _ctx: runner_agent_launch(
                    runner=runner2, cli=str(cli), environment={}, keep=True
                ),
            )
            with pytest.raises(ValueError, match="still shows the run's owner"):
                await rejoin_external_agent_run(app2, stored.session_id, adapter2)
            # Replacement sidecar runner MUST NOT have claimed the sidecar or displaced runner1!
            assert runner2._owner_claimed is False
            assert runner2.cancelled_on_claim == []

            release.set()
            result = await asyncio.wait_for(run_task, timeout=20.0)
            assert result.output == "runner-answer"
        finally:
            release.set()
            await runner1.close()
            await app1.aclose()
            await app2.aclose()

    asyncio.run(scenario())


def test_keeper_sandbox_serve_redirects_stdio_before_spawning_cli(tmp_path: Path) -> None:
    import sys

    noisy_cli = tmp_path / "noisy_cli"
    noisy_cli.write_text(
        "#!/usr/bin/env python3\n"
        "import sys, time\n"
        "sys.stderr.write('CLI_STDERR_LEAK\\n')\n"
        "sys.stderr.flush()\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    noisy_cli.chmod(0o755)

    async def scenario() -> None:
        keeper_script = str(Path(_keeper.__file__))
        for mode in ("sandbox-serve-daemon", "sandbox-serve-foreground"):
            kdir = tmp_path / f"kdir-{mode}"
            nonce = secrets.token_hex(16)
            mac_key_hex = secrets.token_hex(32)
            cfg = (
                json.dumps(
                    {
                        "protocol": _keeper.PROTOCOL,
                        "nonce": nonce,
                        "mac_key": mac_key_hex,
                        "expires_at": datetime.now(UTC).timestamp() + 15.0,
                        "cli": str(noisy_cli),
                        "argv": [],
                        "cwd": str(tmp_path),
                        "env": {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
                    }
                )
                + "\n"
            ).encode("utf-8")
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-I",
                keeper_script,
                str(kdir),
                mode,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                assert (
                    proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
                )
                proc.stdin.write(cfg)
                await proc.stdin.drain()
                proc.stdin.close()
                # Both stdout (after READY\n) and stderr MUST reach EOF promptly even while the
                # noisy CLI keeps sleeping for 30s!
                stdout_data, stderr_data = await asyncio.wait_for(
                    asyncio.gather(proc.stdout.read(), proc.stderr.read()),
                    timeout=5.0,
                )
                assert stdout_data == b"READY\n"
                assert b"CLI_STDERR_LEAK" not in stderr_data
                if mode == "sandbox-serve-daemon":
                    assert await asyncio.wait_for(proc.wait(), timeout=5.0) == 0
            finally:
                stop_proc = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-I",
                    keeper_script,
                    str(kdir),
                    "sandbox-stop",
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await stop_proc.communicate(
                    (json.dumps({"nonce": nonce, "epoch": 1}) + "\n").encode()
                )
                if proc.returncode is None:
                    await asyncio.wait_for(proc.wait(), timeout=5.0)

    asyncio.run(scenario())


def test_require_reconnectable_runner_accepts_production_sidecar_adapter_labels() -> None:
    from cayu.runners.aws_lambda_microvm import LambdaMicroVMRunner
    from cayu.runners.kubernetes_sandbox import KubernetesSandboxRunner

    assert KubernetesSandboxRunner._adapter == "kubernetes-sandbox"
    assert LambdaMicroVMRunner._adapter == "lambda-microvm"

    class _K8sShape:
        _adapter = KubernetesSandboxRunner._adapter

    class _LambdaShape:
        _adapter = LambdaMicroVMRunner._adapter

    class _ReconnectableWrapper:
        def __init__(self, inner: Any) -> None:
            self._runner = inner
            self._adapter = type("_GoodAdapter", (), {"supports_reconnect": True})()

    # Production diagnostic string labels MUST NOT be rejected as non-reconnectable adapters!
    require_reconnectable_runner(_K8sShape())
    require_reconnectable_runner(_LambdaShape())
    require_reconnectable_runner(_ReconnectableWrapper(_K8sShape()))
    require_reconnectable_runner(_ReconnectableWrapper(_LambdaShape()))


def test_signed_snapshot_tolerates_unfinished_trailing_frame_without_fabricating_end() -> None:
    mac_key = secrets.token_bytes(32)
    nonce = secrets.token_hex(16).encode("utf-8")
    prompt_msg = b'{"type":"user","message":{"role":"user","content":"mid-write"}}\n'
    heard_msg = b'{"type":"assistant","message":{"content":[{"type":"text","text":"hi"}]}}\n'
    full_with_end = _build_signed_log(
        mac_key,
        nonce,
        [
            (_keeper.TAKEN, b"0"),
            (_keeper.SAID, prompt_msg),
            (_keeper.HEARD, heard_msg),
            (_keeper.END, b"0"),
        ],
    )
    # Truncate mid-way through the trailing END frame -> complete frames verify, ended stays None!
    mid_write_end = bytes(full_with_end[:-2])
    summary = parse_signed_run_log(mid_write_end, mac_key, nonce)
    assert summary.prompt == "mid-write"
    assert summary.ended is None

    # Truncate mid-way through the trailing HEARD frame -> earlier frames still parse cleanly!
    full_heard = _build_signed_log(
        mac_key,
        nonce,
        [(_keeper.TAKEN, b"0"), (_keeper.SAID, prompt_msg), (_keeper.HEARD, heard_msg)],
    )
    summary_heard = parse_signed_run_log(bytes(full_heard[:-5]), mac_key, nonce)
    assert summary_heard.prompt == "mid-write"
    assert summary_heard.ended is None

    # Tampering a complete frame before the unfinished tail STILL fails authentication!
    tampered = bytearray(mid_write_end)
    tampered[len(_keeper.SIGNED_HEADER) + _keeper.SIGNED_FRAME.size] ^= 0x01
    with pytest.raises(ValueError, match="authentication"):
        parse_signed_run_log(bytes(tampered), mac_key, nonce)

    # Reads-mode stand-in also tolerates an unfinished tail without returning UNREADABLE.
    async def check_reads_mode() -> None:
        sdk_reader = asyncio.StreamReader()
        sdk_reader.feed_data(_shim_frame(b"i", prompt_msg) + _shim_frame(b"e"))
        sdk_reader.feed_eof()
        written = bytearray()

        class _FakeWriter:
            def write(self, data: bytes) -> None:
                written.extend(data)

            async def drain(self) -> None:
                return None

        was_read_marks: list[bool] = []
        rc = await _serve_verified_stand_in(
            sdk_reader=sdk_reader,
            sdk_writer=cast("Any", _FakeWriter()),
            mac_key=mac_key,
            nonce=nonce,
            epoch=1,
            reads=True,
            read_log=lambda: asyncio.sleep(0, result=mid_write_end),
            on_was_read=lambda: was_read_marks.append(True),
        )
        assert rc == 0
        assert was_read_marks == [True]

    asyncio.run(check_reads_mode())


def test_brokered_attach_handles_destroyed_sandbox_and_restores_borrowed_lease_keeper(
    tmp_path: Path,
) -> None:
    from cayu.sandbox_broker.client import SandboxNotReadyError

    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path / "cloud")
        runner = await broker.runner()
        sandbox_id = runner.sandbox_id

        # 1) Destroyed sandbox: attach raises SandboxNotReadyError without leaking a lease keeper,
        #    and stop_durable_sandbox_run treats it as already stopped (rc == 0).
        destroyed_record = runner.sandbox.model_copy(update={"status": "destroyed"})
        client = broker.client()
        original_get = client.get

        async def _get_destroyed(sid: str) -> Any:
            if sid == sandbox_id:
                return destroyed_record
            return await original_get(sid)

        client_any: Any = client
        client_any.get = _get_destroyed
        with pytest.raises(SandboxNotReadyError, match="destroyed"):
            await attach_brokered_sandbox_runner(client, sandbox_id)

        now = datetime.now(UTC)
        stored = StoredKeptExternalRun(
            session_id="sess-destroyed-sbx",
            instance_id="inst-destroyed-sbx",
            backend=BROKERED_SANDBOX_BACKEND,
            locator={
                "sandbox_id": sandbox_id,
                "keeper_dir": "/tmp/cayu-keeper-gone",
                "keeper_command_id": "cayu-keeper-gone",
                "login_home": None,
            },
            record={
                "protocol": _keeper.PROTOCOL,
                "nonce": secrets.token_hex(32),
                "mac_key": secrets.token_hex(32),
                "checks": {},
                "deadline": ExecutionDeadline.after(60).model_dump(mode="json"),
                "budget_limits": [],
            },
            controller_epoch=1,
            owner_token="tok",
            created_at=now,
            expires_at=now + timedelta(seconds=60),
        )
        assert (
            await stop_durable_sandbox_run(
                parse_stored_sandbox_run(stored), 1, sandbox_broker=client
            )
            == 0
        )

        # 2) Borrowed runner with lease_keeper=None: installing a temporary lease keeper on rejoin
        #    and then releasing resources restores inner.lease_keeper back to None!
        if runner.lease_keeper is not None:
            await runner.lease_keeper.stop()
            runner.lease_keeper = None
        keep = RunnerSandboxKeep(
            runner=runner,
            sandbox_broker=None,
            cli="/usr/bin/true",
            environment={},
            cwd=None,
            timeout_s=None,
            guest_home="/tmp/cayu-agent",
            login=await _resolve_empty_login(),
            close_timeout_s=5.0,
            on_stop=False,
        )
        await keep.verify_rejoin(parse_stored_sandbox_run(stored))
        assert runner.lease_keeper is not None
        await keep.release_resources()
        assert runner.lease_keeper is None

        await runner.close()

    asyncio.run(scenario())


def test_sidecar_keep_requires_numbered_initial_owner_epoch(tmp_path: Path) -> None:
    pytest.importorskip("claude_agent_sdk")
    workdir = tmp_path / "work"
    workdir.mkdir()

    async def scenario() -> None:
        runner = _FakeSidecarRunner({}, str(workdir), owner_epoch=1)
        runner._owner_epoch = None
        app = CayuApp(
            session_store=SQLiteSessionStore(tmp_path / "sessions.db"),
            task_store=SQLiteTaskStore(tmp_path / "tasks.db"),
            enable_logging=False,
        )
        try:
            adapter = ClaudeAgentAdapter(
                model="test-model",
                launch=lambda _ctx: runner_agent_launch(
                    runner=runner, cli="/usr/bin/true", environment={}, keep=True
                ),
            )
            with pytest.raises(ExternalAgentError, match="ValueError"):
                await run_external_agent(
                    app,
                    RunRequest(
                        agent_name="external",
                        messages=[],
                        execution_deadline=ExecutionDeadline.after(30),
                    ),
                    adapter,
                    prompt="need-epoch",
                )
            assert await app.session_store.list_kept_external_runs() == []
        finally:
            await runner.close()
            await app.aclose()

    asyncio.run(scenario())


def test_runner_keep_preserves_enforced_env_overlay_precedence(tmp_path: Path) -> None:
    pytest.importorskip("claude_agent_sdk")
    env_cli = tmp_path / "env_check_cli"
    env_cli.write_text(
        """#!/usr/bin/env python3
import json, os, sys

def send(message):
    print(json.dumps({**message, "session_id": "s"}), flush=True)

for line in sys.stdin:
    message = json.loads(line)
    kind = message.get("type")
    if kind == "control_request":
        send({"type": "control_response", "response": {"subtype": "success", "request_id": message["request_id"], "response": {}}})
    elif kind == "user":
        summary = json.dumps({
            "target": os.environ.get("EGRESS_TARGET"),
            "proxy": os.environ.get("HTTPS_PROXY"),
            "cert": os.environ.get("SSL_CERT_FILE"),
            "app": os.environ.get("APP_FLAG"),
        }, sort_keys=True)
        start = {"id": "m1", "model": "test-model", "usage": {"input_tokens": 2, "output_tokens": 0}}
        for event in (
            {"type": "message_start", "message": start},
            {"type": "message_delta", "usage": {"output_tokens": 2}},
            {"type": "message_stop"},
        ):
            send({"type": "stream_event", "event": event, "parent_tool_use_id": None, "uuid": f"e-{event['type']}"})
        send({"type": "assistant", "parent_tool_use_id": None, "uuid": "a1", "message": {"id": "m1", "model": "test-model", "role": "assistant", "content": [{"type": "text", "text": summary}]}})
        send({"type": "result", "subtype": "success", "duration_ms": 1, "duration_api_ms": 1, "is_error": False, "num_turns": 1, "result": summary, "usage": {"input_tokens": 2, "output_tokens": 2}, "total_cost_usd": 0.0})
        sys.exit(0)
""",
        encoding="utf-8",
    )
    env_cli.chmod(0o755)

    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path / "cloud")
        brokered = await broker.runner()
        # FakeSandboxBroker reserves HTTPS_PROXY for the broker itself; test runner overlay keys
        # such as EGRESS_TARGET + SSL_CERT_FILE on BrokeredSandboxRunner and HTTPS_PROXY +
        # SSL_CERT_FILE on SidecarProtocolRunner.
        brokered._env_overlay = {
            "EGRESS_TARGET": "http://enforced-broker:8080",
            "SSL_CERT_FILE": "/etc/ssl/enforced.pem",
        }
        workdir = tmp_path / "work"
        workdir.mkdir()
        sidecar = _FakeSidecarRunner({}, str(workdir), owner_epoch=1)
        sidecar.env_overlay = {
            "HTTPS_PROXY": "http://sidecar-proxy:9090",
            "SSL_CERT_FILE": "/etc/ssl/sidecar.pem",
        }
        app = CayuApp(
            session_store=SQLiteSessionStore(tmp_path / "sessions.db"),
            task_store=SQLiteTaskStore(tmp_path / "tasks.db"),
            enable_logging=False,
        )
        try:
            adapter_br = ClaudeAgentAdapter(
                model="test-model",
                launch=lambda _ctx: runner_agent_launch(
                    runner=brokered,
                    cli=str(env_cli),
                    environment={
                        "EGRESS_TARGET": "http://caller-override:1111",
                        "APP_FLAG": "from-caller",
                    },
                    keep=True,
                ),
            )
            res_br = await run_external_agent(
                app,
                RunRequest(
                    agent_name="external",
                    messages=[],
                    execution_deadline=ExecutionDeadline.after(30),
                ),
                adapter_br,
                prompt="check-broker-overlay",
            )
            obs_br = json.loads(res_br.output)
            assert obs_br["target"] == "http://enforced-broker:8080"
            assert obs_br["cert"] == "/etc/ssl/enforced.pem"
            assert obs_br["app"] == "from-caller"

            adapter_sc = ClaudeAgentAdapter(
                model="test-model",
                launch=lambda _ctx: runner_agent_launch(
                    runner=sidecar,
                    cli=str(env_cli),
                    environment={
                        "HTTPS_PROXY": "http://caller-override:1111",
                        "APP_FLAG": "from-caller",
                    },
                    keep=True,
                ),
            )
            res_sc = await run_external_agent(
                app,
                RunRequest(
                    agent_name="external",
                    messages=[],
                    execution_deadline=ExecutionDeadline.after(30),
                ),
                adapter_sc,
                prompt="check-sidecar-overlay",
            )
            obs_sc = json.loads(res_sc.output)
            assert obs_sc["proxy"] == "http://sidecar-proxy:9090"
            assert obs_sc["cert"] == "/etc/ssl/sidecar.pem"
            assert obs_sc["app"] == "from-caller"
        finally:
            await brokered.close()
            await sidecar.close()
            await app.aclose()

    asyncio.run(scenario())
