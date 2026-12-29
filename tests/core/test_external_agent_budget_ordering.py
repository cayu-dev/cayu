"""External agent tool permissions wait for prior CLI usage to be recorded."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import asynccontextmanager, suppress
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.external_agent_sdk import require_or_skip_codex_sdk

from cayu import CayuApp, RunRequest
from cayu.approvals import PendingToolApprovalEventView
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.budgets import BudgetLimit, ModelPrice, PriceBook
from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineExceeded
from cayu.events import Event, EventType
from cayu.external_agents import (
    ClaudeAgentAdapter,
    CodexAgentAdapter,
    ExternalAgentBudgetExceeded,
    ExternalAgentContext,
    ExternalAgentError,
    ExternalAgentLaunch,
    _keeper,
    continue_kept_runs,
    local_agent_launch,
    rejoin_external_agent_run,
    run_external_agent,
)
from cayu.external_agents import _kept as kept_module
from cayu.external_agents.tools import (
    CayuToolBridge,
    ExternalPermissionTool,
    external_tool_price_book,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks import InMemoryTaskStore, Task, TaskStatus
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy


@pytest.fixture(autouse=True)
def _require_vendor_sdk(request: pytest.FixtureRequest) -> None:
    if request.node.name.startswith("test_codex_"):
        require_or_skip_codex_sdk()
    else:
        pytest.importorskip("claude_agent_sdk")


def _pricing(provider_name: str, model: str) -> PriceBook:
    # $1.00 per 1,000,000 input tokens so 1_000_000 input tokens costs $1.00.
    return PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name=provider_name,
                model=model,
                input_per_million=Decimal("1"),
                output_per_million=Decimal("1"),
            ),
        )
    )


def _write_script(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(0o700)
    return path


def _make_stores(backend: str, tmp_path: Path):
    if backend == "memory":
        return InMemorySessionStore(), InMemoryTaskStore()
    db_path = tmp_path / "store.sqlite3"
    return SQLiteSessionStore(db_path), SQLiteTaskStore(db_path)


def _delay_store_appends(store: Any, *, delay_s: float, event_types: set[str]) -> None:
    original = store.append_event

    async def slow_append(session_id: str, event: Event, *args: Any, **kwargs: Any) -> Any:
        if str(event.type) in event_types:
            await asyncio.sleep(delay_s)
        return await original(session_id, event, *args, **kwargs)

    store.append_event = slow_append


def _read_cli_log(log_file: Path) -> list[dict[str, Any]]:
    if not log_file.exists():
        return []
    return [json.loads(line) for line in log_file.read_text().splitlines() if line]


def _received_control_response_ids(entries: list[dict[str, Any]]) -> list[str]:
    return [
        entry["received"]["response"]["request_id"]
        for entry in entries
        if entry.get("received", {}).get("type") == "control_response"
    ]


def _keeper_said_response_ids(raw_log: bytes) -> list[str]:
    found: list[str] = []
    import io

    for kind, body in _keeper.frames(io.BytesIO(raw_log)):
        if kind != _keeper.SAID:
            continue
        with suppress(ValueError):
            msg = json.loads(body)
            if isinstance(msg, dict) and msg.get("type") == "control_response":
                rid = (msg.get("response") or {}).get("request_id")
                if isinstance(rid, str):
                    found.append(rid)
    return found


_CLAUDE_CLI = """
import json
import os
import sys
import time

if "-v" in sys.argv or "--version" in sys.argv:
    print("2.1.0", flush=True)
    sys.exit(0)

MODE = os.environ.get("CLI_MODE", "steps")
STEPS = int(os.environ.get("CLI_STEPS", "5"))
TOKENS_PER_STEP = int(os.environ.get("CLI_TOKENS_PER_STEP", "1000000"))
TOOL_NAME = os.environ.get("CLI_TOOL_NAME", "Read")
LOG_FILE = os.environ.get("CLI_LOG_FILE", "")
WAIT_FILE = os.environ.get("CLI_WAIT_FILE", "")
READY_FILE = os.environ.get("CLI_READY_FILE", "")


def send(payload):
    line = json.dumps(payload)
    if MODE == "concurrent_requests" and payload.get("type") == "control_response":
        # Both frames arrive on one read. The SDK may begin sending the visible frame
        # before its connect coroutine resumes from the initialization response.
        frame = {"type": "system", "subtype": "session_state_changed", "state": "idle", **ids}
        line += "\\n" + json.dumps(frame)
    print(line, flush=True)


def record(entry):
    if LOG_FILE:
        with open(LOG_FILE, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\\n")


def wait_response(expected_id):
    for raw in sys.stdin:
        msg = json.loads(raw)
        record({"received": msg})
        if msg.get("type") == "control_response":
            resp = msg.get("response", {})
            if resp.get("request_id") == expected_id:
                return resp
    sys.exit(0)


def send_usage(msg_id, tokens, ids, parent_tool_use_id=None):
    send(
        {
            "type": "stream_event",
            "event": {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "model": "claude-test",
                    "usage": {"input_tokens": tokens, "output_tokens": 0},
                },
            },
            "parent_tool_use_id": parent_tool_use_id,
            **ids,
        }
    )
    send(
        {
            "type": "stream_event",
            "event": {"type": "message_delta", "usage": {"output_tokens": 0}},
            "parent_tool_use_id": parent_tool_use_id,
            **ids,
        }
    )
    send(
        {
            "type": "stream_event",
            "event": {"type": "message_stop"},
            "parent_tool_use_id": parent_tool_use_id,
            **ids,
        }
    )


def send_text(msg_id, uuid, text, parent_tool_use_id=None):
    send(
        {
            "type": "assistant",
            "message": {
                "id": msg_id,
                "role": "assistant",
                "model": "claude-test",
                "content": [{"type": "text", "text": text}],
            },
            "parent_tool_use_id": parent_tool_use_id,
            "session_id": "test-session",
            "uuid": uuid,
        }
    )


def send_pre_tool(hook_callback_id, req_id, tool_name, tool_input, call_id):
    send(
        {
            "type": "control_request",
            "request_id": req_id,
            "request": {
                "subtype": "hook_callback",
                "callback_id": hook_callback_id,
                "input": {
                    "hook_event_name": "PreToolUse",
                    "tool_name": tool_name,
                    "tool_input": tool_input,
                },
                "tool_use_id": call_id,
            },
        }
    )


def send_permission(req_id, tool_name, tool_input, call_id):
    send(
        {
            "type": "control_request",
            "request_id": req_id,
            "request": {
                "subtype": "can_use_tool",
                "tool_name": tool_name,
                "input": tool_input,
                "tool_use_id": call_id,
            },
        }
    )


def send_result(ids, *, total_tokens, result_text="done", structured_output=None):
    payload = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "duration_ms": 1,
        "duration_api_ms": 1,
        "num_turns": 1,
        "result": result_text,
        "usage": {"input_tokens": total_tokens, "output_tokens": 0},
        **ids,
    }
    if structured_output is not None:
        payload["structured_output"] = structured_output
    send(payload)


hook_callback_id = None
ids = {"session_id": "test-session", "uuid": "event-uuid"}

for raw in sys.stdin:
    msg = json.loads(raw)
    record({"received": msg})
    if msg.get("type") == "control_request":
        req = msg["request"]
        if req.get("subtype") == "initialize":
            hooks = req.get("hooks") or {}
            pre = hooks.get("PreToolUse") or []
            if pre and pre[0].get("hookCallbackIds"):
                hook_callback_id = pre[0]["hookCallbackIds"][0]
        send(
            {
                "type": "control_response",
                "response": {
                    "subtype": "success",
                    "request_id": msg["request_id"],
                    "response": {},
                },
            }
        )
        continue
    if msg.get("type") != "user":
        continue

    send(
        {
            "type": "system",
            "subtype": "init",
            "model": "claude-test",
            "claude_code_version": "2.1.0",
            "tools": ["Read"],
            **ids,
        }
    )

    if MODE == "steps":
        for step in range(1, STEPS + 1):
            call_id = f"call-{step}"
            msg_id = f"msg-{step}"
            tool_input = {"path": f"file-{step}.txt"}
            if step == 2 and WAIT_FILE:
                if READY_FILE:
                    open(READY_FILE, "w", encoding="utf-8").write("ready")
                while not os.path.exists(WAIT_FILE):
                    time.sleep(0.02)
            send_text(msg_id, f"text-{step}", f"step {step}")
            send_usage(msg_id, TOKENS_PER_STEP, ids)
            send(
                {
                    "type": "assistant",
                    "message": {
                        "id": msg_id,
                        "role": "assistant",
                        "model": "claude-test",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": call_id,
                                "name": TOOL_NAME,
                                "input": tool_input,
                            }
                        ],
                    },
                    "parent_tool_use_id": None,
                    "session_id": "test-session",
                    "uuid": f"tool-{step}",
                }
            )
            if hook_callback_id is not None:
                send_pre_tool(hook_callback_id, f"pre-{step}", TOOL_NAME, tool_input, call_id)
                wait_response(f"pre-{step}")
            send_permission(f"perm-{step}", TOOL_NAME, tool_input, call_id)
            wait_response(f"perm-{step}")
            record({"step_executed": step})
        send_result(ids, total_tokens=STEPS * TOKENS_PER_STEP)
        sys.exit(0)

    if MODE == "structured":
        send_text("msg-1", "text-1", "preparing structured output")
        send_usage("msg-1", TOKENS_PER_STEP, ids)
        payload = {"answer": 42}
        if hook_callback_id is not None:
            send_pre_tool(hook_callback_id, "pre-struct", "StructuredOutput", payload, "struct-1")
            wait_response("pre-struct")
        send_permission("perm-struct", "StructuredOutput", payload, "struct-1")
        wait_response("perm-struct")
        record({"structured_admitted": True})
        send_result(ids, total_tokens=TOKENS_PER_STEP, structured_output=payload)
        sys.exit(0)

    if MODE == "streaming_before_stop":
        # Emits assistant text and control_request BEFORE message_stop, waiting on
        # control_response before emitting message_stop.
        send_text("msg-1", "text-1", "streaming tool")
        send(
            {
                "type": "stream_event",
                "event": {
                    "type": "message_start",
                    "message": {
                        "id": "msg-1",
                        "model": "claude-test",
                        "usage": {"input_tokens": TOKENS_PER_STEP, "output_tokens": 0},
                    },
                },
                "parent_tool_use_id": None,
                **ids,
            }
        )
        send_pre_tool(hook_callback_id, "pre-stream", "Read", {"path": "a.txt"}, "call-stream")
        wait_response("pre-stream")
        send_permission("perm-stream", "Read", {"path": "a.txt"}, "call-stream")
        wait_response("perm-stream")
        send(
            {
                "type": "stream_event",
                "event": {"type": "message_delta", "usage": {"output_tokens": 0}},
                "parent_tool_use_id": None,
                **ids,
            }
        )
        send(
            {
                "type": "stream_event",
                "event": {"type": "message_stop"},
                "parent_tool_use_id": None,
                **ids,
            }
        )
        send_result(ids, total_tokens=TOKENS_PER_STEP)
        sys.exit(0)

    if MODE == "unknown_frames":
        send({"type": "newer_than_the_sdk", "note": "ignored-by-parser", **ids})
        send(
            {
                "type": "stream_event",
                "event": {
                    "type": "content_block_delta",
                    "delta": {"type": "text_delta", "text": "hello"},
                },
                "parent_tool_use_id": None,
                **ids,
            }
        )
        send_pre_tool(hook_callback_id, "pre-unk", "Read", {"path": "a.txt"}, "call-unk")
        wait_response("pre-unk")
        send_permission("perm-unk", "Read", {"path": "a.txt"}, "call-unk")
        wait_response("perm-unk")
        send_usage("msg-1", TOKENS_PER_STEP, ids)
        send_result(ids, total_tokens=TOKENS_PER_STEP)
        sys.exit(0)

    if MODE == "concurrent_requests":
        send_text("msg-1", "text-1", "two calls")
        send_usage("msg-1", TOKENS_PER_STEP, ids)
        send_pre_tool(hook_callback_id, "pre-a", "Read", {"path": "a.txt"}, "call-a")
        send_pre_tool(hook_callback_id, "pre-b", "Read", {"path": "b.txt"}, "call-b")
        wait_response("pre-a")
        wait_response("pre-b")
        send_result(ids, total_tokens=TOKENS_PER_STEP)
        sys.exit(0)

    if MODE == "cancel_on_barrier":
        send_text("msg-1", "text-1", "slow text")
        send_pre_tool(hook_callback_id, "pre-cancel", "Read", {"path": "a.txt"}, "call-cancel")
        send({"type": "control_cancel_request", "request_id": "pre-cancel"})
        send_usage("msg-1", TOKENS_PER_STEP, ids)
        send_result(ids, total_tokens=TOKENS_PER_STEP)
        sys.exit(0)

    if MODE == "deadline_on_barrier":
        send_text("msg-1", "text-1", "stalled text")
        while not os.path.exists(WAIT_FILE):
            time.sleep(0.02)
        send_pre_tool(hook_callback_id, "pre-1", "Read", {"path": "a.txt"}, "call-1")
        wait_response("pre-1")
        send_usage("msg-1", TOKENS_PER_STEP, ids)
        send_result(ids, total_tokens=TOKENS_PER_STEP)
        sys.exit(0)

    if MODE == "parallel_subagent_during_approval":
        # Step 1 asks for approval (which blocks waiting on human approval). Once the
        # test writes WAIT_FILE, emit slow text + over-budget subagent usage without
        # waiting for step 1's response.
        send_text("msg-1", "text-1", "asking approval")
        send_usage("msg-1", 100000, ids)
        send_pre_tool(hook_callback_id, "pre-1", "Read", {"path": "a.txt"}, "call-1")
        while not os.path.exists(WAIT_FILE):
            time.sleep(0.02)
        send_text("msg-sub", "text-sub", "subagent work", parent_tool_use_id="sub-1")
        send_usage("msg-sub", TOKENS_PER_STEP, ids, parent_tool_use_id="sub-1")
        wait_response("pre-1")
        send_result(ids, total_tokens=100000 + TOKENS_PER_STEP)
        sys.exit(0)
"""


_CODEX_CLI = """
import json
import os
import sys

if "-v" in sys.argv or "--version" in sys.argv:
    print("2.1.0", flush=True)
    sys.exit(0)

TOKENS = int(os.environ.get("CLI_TOKENS", "2000000"))
MID_TURN = os.environ.get("CLI_MID_TURN", "") == "1"


def send(payload):
    print(json.dumps(payload), flush=True)


def wait_response(expected_id):
    for raw in sys.stdin:
        msg = json.loads(raw)
        if msg.get("id") == expected_id and "result" in msg:
            return msg["result"]
    sys.exit(0)


for raw in sys.stdin:
    msg = json.loads(raw)
    method, rid = msg.get("method"), msg.get("id")
    if method == "initialize":
        send({"id": rid, "result": {"userAgent": "codex/1.2.3"}})
    elif method == "thread/start":
        thread = {
            "id": "thread-1",
            "sessionId": "thread-1",
            "createdAt": 1,
            "updatedAt": 1,
            "cwd": os.getcwd(),
            "ephemeral": True,
            "modelProvider": "openai",
            "preview": "",
            "source": "appServer",
            "status": {"type": "idle"},
            "turns": [],
            "cliVersion": "1.2.3",
        }
        send(
            {
                "id": rid,
                "result": {
                    "thread": thread,
                    "model": msg["params"].get("model", "codex-test"),
                    "modelProvider": "openai",
                    "cwd": os.getcwd(),
                    "approvalPolicy": "untrusted",
                    "approvalsReviewer": "user",
                    "sandbox": {"type": "readOnly"},
                },
            }
        )
    elif method == "turn/start":
        turn = {"id": "turn-1", "status": "inProgress", "items": [], "error": None}
        send({"id": rid, "result": {"turn": turn}})
        where = {"threadId": "thread-1", "turnId": "turn-1"}
        if MID_TURN:
            send(
                {
                    "method": "item/agentMessage/delta",
                    "params": {**where, "itemId": "msg-1", "delta": "working"},
                }
            )
        total = {
            "inputTokens": TOKENS,
            "outputTokens": 0,
            "cachedInputTokens": 0,
            "reasoningOutputTokens": 0,
            "totalTokens": TOKENS,
        }
        send(
            {
                "method": "thread/tokenUsage/updated",
                "params": {
                    **where,
                    "tokenUsage": {"total": total, "last": total, "modelContextWindow": None},
                },
            }
        )
        send(
            {
                "id": "approval-1",
                "method": "item/commandExecution/requestApproval",
                "params": {**where, "itemId": "cmd-1", "command": ["echo", "hi"]},
            }
        )
        wait_response("approval-1")
        answer = {
            "id": "answer-1",
            "type": "agentMessage",
            "phase": "final_answer",
            "text": "done",
        }
        send({"method": "item/completed", "params": {**where, "completedAtMs": 1, "item": answer}})
        done_turn = {"id": "turn-1", "status": "completed", "items": [], "error": None}
        send({"method": "turn/completed", "params": {"threadId": "thread-1", "turn": done_turn}})
        sys.exit(0)
"""


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("raw_events", [False, True])
def test_claude_slow_store_waits_for_prior_usage_before_tool_authorization(
    tmp_path: Path, backend: str, raw_events: bool
) -> None:
    cli = _write_script(tmp_path / "claude_cli.py", _CLAUDE_CLI)
    log_file = tmp_path / "cli.jsonl"

    async def scenario() -> None:
        session_store, task_store = _make_stores(backend, tmp_path)
        _delay_store_appends(
            session_store,
            delay_s=0.12,
            event_types={"custom.external_agent.text", "custom.external_agent.raw"},
        )
        app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
        authorized: list[str] = []

        async def authorize(name: str, arguments: dict[str, Any], call_id: str) -> bool:
            authorized.append(call_id)
            return True

        adapter = ClaudeAgentAdapter(
            model="claude-test",
            raw_events=raw_events,
            launch=lambda _ctx: local_agent_launch(
                cli=str(cli),
                cwd=tmp_path,
                environment={
                    "CLI_STEPS": "5",
                    "CLI_TOKENS_PER_STEP": "1000000",
                    "CLI_LOG_FILE": str(log_file),
                },
            ),
        )
        limit = BudgetLimit.usd("1.5", pricing=_pricing("anthropic", "claude-test"))
        try:
            with pytest.raises(ExternalAgentBudgetExceeded):
                await run_external_agent(
                    app,
                    RunRequest(
                        agent_name="claude-agent",
                        messages=[],
                        budget_limits=(limit,),
                        execution_deadline=ExecutionDeadline.after(30),
                    ),
                    adapter,
                    prompt="go",
                    authorize=authorize,
                )
            assert authorized == ["call-1"]
            entries = _read_cli_log(log_file)
            responses = _received_control_response_ids(entries)
            assert "pre-2" not in responses and "perm-2" not in responses
            executed = [entry["step_executed"] for entry in entries if "step_executed" in entry]
            assert executed == [1]
            sessions = (await session_store.list_sessions()).sessions
            assert len(sessions) == 1 and sessions[0].status is SessionStatus.FAILED
        finally:
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("delay_s", [0.12, 0.0], ids=["slow-store", "direct-handoff"])
def test_claude_single_step_over_budget_blocks_first_tool_request(
    tmp_path: Path, delay_s: float
) -> None:
    cli = _write_script(tmp_path / "claude_cli.py", _CLAUDE_CLI)
    log_file = tmp_path / "cli.jsonl"

    async def scenario() -> None:
        session_store, task_store = _make_stores("memory", tmp_path)
        if delay_s > 0:
            _delay_store_appends(
                session_store, delay_s=delay_s, event_types={"custom.external_agent.text"}
            )
        app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
        authorized: list[str] = []

        async def authorize(name: str, arguments: dict[str, Any], call_id: str) -> bool:
            authorized.append(call_id)
            return True

        adapter = ClaudeAgentAdapter(
            model="claude-test",
            launch=lambda _ctx: local_agent_launch(
                cli=str(cli),
                cwd=tmp_path,
                environment={
                    "CLI_STEPS": "2",
                    "CLI_TOKENS_PER_STEP": "2000000",
                    "CLI_LOG_FILE": str(log_file),
                },
            ),
        )
        limit = BudgetLimit.usd("1.5", pricing=_pricing("anthropic", "claude-test"))
        try:
            with pytest.raises(ExternalAgentBudgetExceeded):
                await run_external_agent(
                    app,
                    RunRequest(
                        agent_name="claude-agent",
                        messages=[],
                        budget_limits=(limit,),
                        execution_deadline=ExecutionDeadline.after(30),
                    ),
                    adapter,
                    prompt="go",
                    authorize=authorize,
                )
            assert authorized == []
            responses = _received_control_response_ids(_read_cli_log(log_file))
            assert "pre-1" not in responses and "perm-1" not in responses
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_claude_structured_output_waits_for_prior_usage_before_admission(tmp_path: Path) -> None:
    cli = _write_script(tmp_path / "claude_cli.py", _CLAUDE_CLI)
    log_file = tmp_path / "cli.jsonl"

    async def scenario() -> None:
        session_store, task_store = _make_stores("memory", tmp_path)
        _delay_store_appends(
            session_store, delay_s=0.12, event_types={"custom.external_agent.text"}
        )
        app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
        adapter = ClaudeAgentAdapter(
            model="claude-test",
            launch=lambda _ctx: local_agent_launch(
                cli=str(cli),
                cwd=tmp_path,
                environment={
                    "CLI_MODE": "structured",
                    "CLI_TOKENS_PER_STEP": "2000000",
                    "CLI_LOG_FILE": str(log_file),
                },
            ),
        )
        limit = BudgetLimit.usd("1.5", pricing=_pricing("anthropic", "claude-test"))
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "integer"}},
            "required": ["answer"],
        }
        try:
            with pytest.raises(ExternalAgentBudgetExceeded):
                await run_external_agent(
                    app,
                    RunRequest(
                        agent_name="claude-agent",
                        messages=[],
                        budget_limits=(limit,),
                        execution_deadline=ExecutionDeadline.after(30),
                    ),
                    adapter,
                    prompt="go",
                    output_schema=schema,
                )
            entries = _read_cli_log(log_file)
            responses = _received_control_response_ids(entries)
            assert "pre-struct" not in responses and "perm-struct" not in responses
            assert not any(entry.get("structured_admitted") for entry in entries)
        finally:
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.skipif(os.name != "posix", reason="keep_in is POSIX only")
def test_claude_keep_in_initial_run_withholds_over_budget_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = _write_script(tmp_path / "claude_cli.py", _CLAUDE_CLI)
    log_file = tmp_path / "cli.jsonl"
    keep_dir = tmp_path / "keep"
    keep_dir.mkdir()
    captured_logs: list[bytes] = []
    original_discard = kept_module.KeptRun.discard

    async def snapshot_and_discard(self: Any, store: Any) -> None:
        if self.directories:
            log_path = self.directories[0] / "log"
            if log_path.exists():
                captured_logs.append(log_path.read_bytes())
        await original_discard(self, store)

    monkeypatch.setattr(kept_module.KeptRun, "discard", snapshot_and_discard)

    async def scenario() -> None:
        session_store, task_store = _make_stores("sqlite", tmp_path)
        _delay_store_appends(
            session_store, delay_s=0.12, event_types={"custom.external_agent.text"}
        )
        app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
        authorized: list[str] = []

        async def authorize(name: str, arguments: dict[str, Any], call_id: str) -> bool:
            authorized.append(call_id)
            return True

        adapter = ClaudeAgentAdapter(
            model="claude-test",
            launch=lambda _ctx: local_agent_launch(
                cli=str(cli),
                cwd=tmp_path,
                keep_in=keep_dir,
                environment={
                    "CLI_STEPS": "3",
                    "CLI_TOKENS_PER_STEP": "1000000",
                    "CLI_LOG_FILE": str(log_file),
                },
            ),
        )
        limit = BudgetLimit.usd("1.5", pricing=_pricing("anthropic", "claude-test"))
        try:
            with pytest.raises(ExternalAgentBudgetExceeded):
                await run_external_agent(
                    app,
                    RunRequest(
                        agent_name="claude-agent",
                        messages=[],
                        budget_limits=(limit,),
                        execution_deadline=ExecutionDeadline.after(30),
                    ),
                    adapter,
                    prompt="go",
                    authorize=authorize,
                )
            assert authorized == ["call-1"]
            responses = _received_control_response_ids(_read_cli_log(log_file))
            assert "pre-2" not in responses and "perm-2" not in responses
            assert captured_logs
            said = _keeper_said_response_ids(captured_logs[-1])
            assert "pre-2" not in said and "perm-2" not in said
        finally:
            await app.aclose()

    asyncio.run(scenario())


_WORKER1_HELPER = """
import asyncio
import json
import os
import signal
import sys
from decimal import Decimal
from pathlib import Path

from cayu import CayuApp, RunRequest
from cayu.budgets import BudgetLimit, ModelPrice, PriceBook
from cayu.deadlines import ExecutionDeadline
from cayu.external_agents import ClaudeAgentAdapter, local_agent_launch, run_external_agent
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks import TaskCreate, run_task_worker
from cayu.tasks._process_stop import process_stop

cfg = json.loads(sys.argv[1])


async def main() -> None:
    db = Path(cfg["db"])
    session_store = SQLiteSessionStore(db)
    task_store = SQLiteTaskStore(db)
    if cfg.get("gate_text_started"):
        started_file = Path(cfg["gate_text_started"])
        release_file = Path(cfg["gate_text_release"])
        original_append = session_store.append_event
        gated = False

        async def gated_append(session_id, event, *args, **kwargs):
            nonlocal gated
            if str(event.type) == "custom.external_agent.text" and not gated:
                gated = True
                started_file.write_text("started")
                while not release_file.exists():
                    await asyncio.sleep(0.02)
            return await original_append(session_id, event, *args, **kwargs)

        session_store.append_event = gated_append

    app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
    authorized = []

    async def authorize(name, arguments, call_id):
        authorized.append(call_id)
        return True

    limits = ()
    if cfg.get("budget_limit"):
        book = PriceBook(
            prices=(
                ModelPrice.fixed(
                    provider_name="anthropic",
                    model="claude-test",
                    input_per_million=Decimal("1"),
                    output_per_million=Decimal("1"),
                ),
            )
        )
        limits = (BudgetLimit.usd(cfg["budget_limit"], pricing=book),)

    adapter = ClaudeAgentAdapter(
        model="claude-test",
        launch=lambda _ctx: local_agent_launch(
            cli=cfg["cli"],
            cwd=cfg["cwd"],
            keep_in=cfg["keep_in"],
            keep_on_stop=True,
            environment=cfg["env"],
        ),
    )
    await app.create_task(TaskCreate(type="ext-kept", input={}, restartable=True))
    stop = asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)

    async def handler(worker_app, task_item, worker_id):
        await run_external_agent(
            worker_app,
            RunRequest(
                agent_name="claude-agent",
                messages=[],
                task_id=task_item.id,
                task_worker_id=worker_id,
                task_lease_expires_at=task_item.lease_expires_at,
                budget_limits=limits,
                execution_deadline=ExecutionDeadline.after(60),
            ),
            adapter,
            prompt="go",
            authorize=authorize,
        )

    try:
        with process_stop(stop):
            await run_task_worker(
                app,
                task_store,
                handler,
                worker_id="w1",
                lease_seconds=60,
                poll_interval_s=0.05,
                max_tasks=1,
                stop=stop,
            )
        Path(cfg["authorized_out"]).write_text(json.dumps(authorized))
    finally:
        await app.aclose()


asyncio.run(main())
"""


@pytest.mark.skipif(os.name != "posix", reason="keep_in is POSIX only")
def test_claude_keep_in_live_rejoin_waits_for_step_usage_before_authorization(
    tmp_path: Path,
) -> None:
    cli = _write_script(tmp_path / "claude_cli.py", _CLAUDE_CLI)
    worker1_script = _write_script(tmp_path / "worker1.py", _WORKER1_HELPER)
    log_file = tmp_path / "cli.jsonl"
    keep_dir = tmp_path / "keep"
    keep_dir.mkdir()
    ready_file = tmp_path / "step1_done"
    wait_file = tmp_path / "release_step2"
    authorized_out = tmp_path / "auth1.json"
    db_path = tmp_path / "store.sqlite3"
    env1 = {
        "CLI_STEPS": "3",
        "CLI_TOKENS_PER_STEP": "1000000",
        "CLI_LOG_FILE": str(log_file),
        "CLI_READY_FILE": str(ready_file),
        "CLI_WAIT_FILE": str(wait_file),
    }

    proc = subprocess.Popen(
        [
            sys.executable,
            str(worker1_script),
            json.dumps(
                {
                    "db": str(db_path),
                    "cli": str(cli),
                    "cwd": str(tmp_path),
                    "keep_in": str(keep_dir),
                    "env": env1,
                    "budget_limit": "1.5",
                    "authorized_out": str(authorized_out),
                }
            ),
        ],
        stdin=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 90
        while not ready_file.exists():
            assert proc.poll() is None, f"worker1 exited early: {proc.returncode}"
            assert time.monotonic() < deadline, "CLI did not finish step 1"
            time.sleep(0.05)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=90) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)

    assert json.loads(authorized_out.read_text()) == ["call-1"]

    async def rejoin_scenario() -> None:
        session_store2 = SQLiteSessionStore(db_path)
        task_store2 = SQLiteTaskStore(db_path)
        sessions = (await session_store2.list_sessions()).sessions
        assert len(sessions) == 1 and sessions[0].status is SessionStatus.RUNNING
        session_id = sessions[0].id

        _delay_store_appends(
            session_store2, delay_s=0.15, event_types={"custom.external_agent.text"}
        )
        app2 = CayuApp(session_store=session_store2, task_store=task_store2, enable_logging=False)
        authorized_2: list[str] = []

        async def auth2(name: str, arguments: dict[str, Any], call_id: str) -> bool:
            authorized_2.append(call_id)
            return True

        adapter2 = ClaudeAgentAdapter(
            model="claude-test",
            launch=lambda _ctx: local_agent_launch(
                cli=str(cli), cwd=tmp_path, keep_in=keep_dir, environment=env1
            ),
        )
        rejoin_errors: list[Exception] = []

        async def rejoin_handler(app: CayuApp, task_item: Task, worker_id: str) -> None:
            assert task_item.session_id is not None

            async def release_soon() -> None:
                await asyncio.sleep(0.15)
                wait_file.write_text("go")

            releaser = asyncio.create_task(release_soon())
            try:
                await rejoin_external_agent_run(
                    app,
                    task_item.session_id,
                    adapter2,
                    keep_in=keep_dir,
                    authorize=auth2,
                    task_worker_id=worker_id,
                    task_lease_expires_at=task_item.lease_expires_at,
                )
            except Exception as exc:
                rejoin_errors.append(exc)
                raise
            finally:
                await releaser

        try:
            await continue_kept_runs(
                app2,
                rejoin_handler,
                keep_in=keep_dir,
                worker_id="w2",
                lease_seconds=60,
                stop=asyncio.Event(),
            )
            assert any(isinstance(exc, ExternalAgentBudgetExceeded) for exc in rejoin_errors)
            assert authorized_2 == []
            responses = _received_control_response_ids(_read_cli_log(log_file))
            assert "pre-2" not in responses and "perm-2" not in responses
            final_session = await session_store2.load(session_id)
            assert final_session is not None and final_session.status is SessionStatus.FAILED
        finally:
            await app2.aclose()

    asyncio.run(rejoin_scenario())


@pytest.mark.skipif(os.name != "posix", reason="keep_in is POSIX only")
def test_claude_keep_on_stop_during_barrier_withholds_response_for_next_worker(
    tmp_path: Path,
) -> None:
    cli = _write_script(tmp_path / "claude_cli.py", _CLAUDE_CLI)
    worker1_script = _write_script(tmp_path / "worker1.py", _WORKER1_HELPER)
    log_file = tmp_path / "cli.jsonl"
    keep_dir = tmp_path / "keep"
    keep_dir.mkdir()
    started_file = tmp_path / "text_started"
    release_file = tmp_path / "release_text"
    authorized_out = tmp_path / "auth1.json"
    db_path = tmp_path / "store.sqlite3"
    env_stop = {
        "CLI_STEPS": "1",
        "CLI_TOKENS_PER_STEP": "100000",
        "CLI_LOG_FILE": str(log_file),
    }

    proc = subprocess.Popen(
        [
            sys.executable,
            str(worker1_script),
            json.dumps(
                {
                    "db": str(db_path),
                    "cli": str(cli),
                    "cwd": str(tmp_path),
                    "keep_in": str(keep_dir),
                    "env": env_stop,
                    "gate_text_started": str(started_file),
                    "gate_text_release": str(release_file),
                    "authorized_out": str(authorized_out),
                }
            ),
        ],
        stdin=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 90
        while not started_file.exists():
            assert proc.poll() is None, f"worker1 exited early: {proc.returncode}"
            assert time.monotonic() < deadline, "worker1 did not reach gated text write"
            time.sleep(0.05)
        # Let pre-1 control_request arrive and park on the barrier, then ask worker1 to stop.
        time.sleep(0.15)
        proc.send_signal(signal.SIGTERM)
        time.sleep(0.05)
        release_file.write_text("go")
        assert proc.wait(timeout=90) == 0
    finally:
        release_file.write_text("go")
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)

    assert json.loads(authorized_out.read_text()) == []

    async def rejoin_scenario() -> None:
        session_store2 = SQLiteSessionStore(db_path)
        task_store2 = SQLiteTaskStore(db_path)
        sessions = (await session_store2.list_sessions()).sessions
        assert len(sessions) == 1 and sessions[0].status is SessionStatus.RUNNING
        session_id = sessions[0].id
        keeper_log = (keep_dir / session_id / "log").read_bytes()
        said = _keeper_said_response_ids(keeper_log)
        assert "pre-1" not in said and "perm-1" not in said

        app2 = CayuApp(session_store=session_store2, task_store=task_store2, enable_logging=False)
        authorized_2: list[str] = []

        async def auth2(name: str, arguments: dict[str, Any], call_id: str) -> bool:
            authorized_2.append(call_id)
            return True

        adapter2 = ClaudeAgentAdapter(
            model="claude-test",
            launch=lambda _ctx: local_agent_launch(
                cli=str(cli), cwd=tmp_path, keep_in=keep_dir, environment=env_stop
            ),
        )

        async def rejoin_handler(app: CayuApp, task_item: Task, worker_id: str) -> None:
            assert task_item.session_id is not None
            await rejoin_external_agent_run(
                app,
                task_item.session_id,
                adapter2,
                keep_in=keep_dir,
                authorize=auth2,
                task_worker_id=worker_id,
                task_lease_expires_at=task_item.lease_expires_at,
            )

        try:
            await continue_kept_runs(
                app2,
                rejoin_handler,
                keep_in=keep_dir,
                worker_id="w2",
                lease_seconds=60,
                stop=asyncio.Event(),
            )
            assert authorized_2 == ["call-1"]
            final_session = await session_store2.load(session_id)
            assert final_session is not None and final_session.status is SessionStatus.COMPLETED
            tasks = await task_store2.list_tasks()
            assert len(tasks) == 1 and tasks[0].status is TaskStatus.COMPLETED
        finally:
            await app2.aclose()

    asyncio.run(rejoin_scenario())


def test_claude_streaming_tool_before_message_stop_does_not_deadlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = _write_script(tmp_path / "claude_cli.py", _CLAUDE_CLI)

    async def scenario() -> None:
        session_store, task_store = _make_stores("memory", tmp_path)
        events_order: list[str] = []
        original_append = session_store.append_event

        async def slow_text(session_id: str, event: Event, *args: Any, **kwargs: Any) -> Any:
            if str(event.type) == "custom.external_agent.text":
                await asyncio.sleep(0.1)
                result = await original_append(session_id, event, *args, **kwargs)
                events_order.append("text_stored")
                return result
            return await original_append(session_id, event, *args, **kwargs)

        monkeypatch.setattr(session_store, "append_event", slow_text)
        app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)

        async def authorize(name: str, arguments: dict[str, Any], call_id: str) -> bool:
            events_order.append(f"authorize:{call_id}")
            return True

        adapter = ClaudeAgentAdapter(
            model="claude-test",
            launch=lambda _ctx: local_agent_launch(
                cli=str(cli),
                cwd=tmp_path,
                environment={
                    "CLI_MODE": "streaming_before_stop",
                    "CLI_TOKENS_PER_STEP": "100000",
                },
            ),
        )
        try:
            result = await run_external_agent(
                app,
                RunRequest(
                    agent_name="claude-agent",
                    messages=[],
                    execution_deadline=ExecutionDeadline.after(30),
                ),
                adapter,
                prompt="go",
                authorize=authorize,
            )
            assert result.output == "done"
            assert events_order == ["text_stored", "authorize:call-stream"]
        finally:
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("raw_events", [False, True])
def test_claude_unknown_and_unparsed_frames_before_control_request_do_not_deadlock(
    tmp_path: Path, raw_events: bool
) -> None:
    cli = _write_script(tmp_path / "claude_cli.py", _CLAUDE_CLI)

    async def scenario() -> None:
        session_store, task_store = _make_stores("memory", tmp_path)
        app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
        authorized: list[str] = []

        async def authorize(name: str, arguments: dict[str, Any], call_id: str) -> bool:
            authorized.append(call_id)
            return True

        adapter = ClaudeAgentAdapter(
            model="claude-test",
            raw_events=raw_events,
            launch=lambda _ctx: local_agent_launch(
                cli=str(cli),
                cwd=tmp_path,
                environment={"CLI_MODE": "unknown_frames", "CLI_TOKENS_PER_STEP": "100000"},
            ),
        )
        try:
            result = await run_external_agent(
                app,
                RunRequest(
                    agent_name="claude-agent",
                    messages=[],
                    execution_deadline=ExecutionDeadline.after(30),
                ),
                adapter,
                prompt="go",
                authorize=authorize,
            )
            assert result.output == "done"
            assert authorized == ["call-unk"]
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_claude_multiple_concurrent_control_requests_both_wait_and_block(tmp_path: Path) -> None:
    cli = _write_script(tmp_path / "claude_cli.py", _CLAUDE_CLI)
    log_file = tmp_path / "cli.jsonl"

    async def scenario() -> None:
        session_store, task_store = _make_stores("memory", tmp_path)
        _delay_store_appends(
            session_store, delay_s=0.12, event_types={"custom.external_agent.text"}
        )
        app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
        authorized: list[str] = []

        async def authorize(name: str, arguments: dict[str, Any], call_id: str) -> bool:
            authorized.append(call_id)
            return True

        adapter = ClaudeAgentAdapter(
            model="claude-test",
            launch=lambda _ctx: local_agent_launch(
                cli=str(cli),
                cwd=tmp_path,
                environment={
                    "CLI_MODE": "concurrent_requests",
                    "CLI_TOKENS_PER_STEP": "2000000",
                    "CLI_LOG_FILE": str(log_file),
                },
            ),
        )
        limit = BudgetLimit.usd("1.5", pricing=_pricing("anthropic", "claude-test"))
        try:
            with pytest.raises(ExternalAgentBudgetExceeded):
                await run_external_agent(
                    app,
                    RunRequest(
                        agent_name="claude-agent",
                        messages=[],
                        budget_limits=(limit,),
                        execution_deadline=ExecutionDeadline.after(30),
                    ),
                    adapter,
                    prompt="go",
                    authorize=authorize,
                )
            assert authorized == []
            responses = _received_control_response_ids(_read_cli_log(log_file))
            assert "pre-a" not in responses and "pre-b" not in responses
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_claude_control_cancel_request_cancels_handler_waiting_on_barrier(tmp_path: Path) -> None:
    cli = _write_script(tmp_path / "claude_cli.py", _CLAUDE_CLI)
    log_file = tmp_path / "cli.jsonl"

    async def scenario() -> None:
        session_store, task_store = _make_stores("memory", tmp_path)
        _delay_store_appends(session_store, delay_s=0.2, event_types={"custom.external_agent.text"})
        app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
        authorized: list[str] = []

        async def authorize(name: str, arguments: dict[str, Any], call_id: str) -> bool:
            authorized.append(call_id)
            return True

        adapter = ClaudeAgentAdapter(
            model="claude-test",
            launch=lambda _ctx: local_agent_launch(
                cli=str(cli),
                cwd=tmp_path,
                environment={
                    "CLI_MODE": "cancel_on_barrier",
                    "CLI_TOKENS_PER_STEP": "100000",
                    "CLI_LOG_FILE": str(log_file),
                },
            ),
        )
        try:
            result = await run_external_agent(
                app,
                RunRequest(
                    agent_name="claude-agent",
                    messages=[],
                    execution_deadline=ExecutionDeadline.after(30),
                ),
                adapter,
                prompt="go",
                authorize=authorize,
            )
            assert result.output == "done"
            assert authorized == []
            responses = _received_control_response_ids(_read_cli_log(log_file))
            assert "pre-cancel" not in responses
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_claude_store_failure_wakes_waiting_control_request_without_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = _write_script(tmp_path / "claude_cli.py", _CLAUDE_CLI)
    log_file = tmp_path / "cli.jsonl"

    async def scenario() -> None:
        session_store, task_store = _make_stores("memory", tmp_path)
        original_append = session_store.append_event

        async def failing_text(session_id: str, event: Event, *args: Any, **kwargs: Any) -> Any:
            if str(event.type) == "custom.external_agent.text":
                await asyncio.sleep(0.1)
                raise OSError("storage unavailable")
            return await original_append(session_id, event, *args, **kwargs)

        monkeypatch.setattr(session_store, "append_event", failing_text)
        app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
        authorized: list[str] = []

        async def authorize(name: str, arguments: dict[str, Any], call_id: str) -> bool:
            authorized.append(call_id)
            return True

        adapter = ClaudeAgentAdapter(
            model="claude-test",
            launch=lambda _ctx: local_agent_launch(
                cli=str(cli),
                cwd=tmp_path,
                environment={
                    "CLI_STEPS": "1",
                    "CLI_TOKENS_PER_STEP": "100000",
                    "CLI_LOG_FILE": str(log_file),
                },
            ),
        )
        try:
            with pytest.raises(ExternalAgentError):
                await run_external_agent(
                    app,
                    RunRequest(
                        agent_name="claude-agent",
                        messages=[],
                        execution_deadline=ExecutionDeadline.after(30),
                    ),
                    adapter,
                    prompt="go",
                    authorize=authorize,
                )
            assert authorized == []
            responses = _received_control_response_ids(_read_cli_log(log_file))
            assert "pre-1" not in responses and "perm-1" not in responses
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_claude_deadline_expiry_cancels_waiting_control_request_without_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = _write_script(tmp_path / "claude_cli.py", _CLAUDE_CLI)
    log_file = tmp_path / "cli.jsonl"
    wait_file = tmp_path / "send_pre"

    async def scenario() -> None:
        session_store, task_store = _make_stores("memory", tmp_path)
        text_started = asyncio.Event()
        release_text = asyncio.Event()
        deadline = ExecutionDeadline.after(30)
        original_append = session_store.append_event

        async def stalled_text(session_id: str, event: Event, *args: Any, **kwargs: Any) -> Any:
            if str(event.type) == "custom.external_agent.text" and not text_started.is_set():
                text_started.set()
                # Shorten remaining deadline deterministically once the CLI is live, then let
                # the CLI emit pre-1 while this write remains stalled.
                deadline._monotonic_expiry = time.monotonic() + 0.2
                wait_file.write_text("go")
                await release_text.wait()
            return await original_append(session_id, event, *args, **kwargs)

        monkeypatch.setattr(session_store, "append_event", stalled_text)
        app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
        authorized: list[str] = []

        async def authorize(name: str, arguments: dict[str, Any], call_id: str) -> bool:
            authorized.append(call_id)
            return True

        adapter = ClaudeAgentAdapter(
            model="claude-test",
            launch=lambda _ctx: local_agent_launch(
                cli=str(cli),
                cwd=tmp_path,
                environment={
                    "CLI_MODE": "deadline_on_barrier",
                    "CLI_TOKENS_PER_STEP": "100000",
                    "CLI_LOG_FILE": str(log_file),
                    "CLI_WAIT_FILE": str(wait_file),
                },
            ),
        )
        run_task = asyncio.create_task(
            run_external_agent(
                app,
                RunRequest(
                    agent_name="claude-agent",
                    messages=[],
                    execution_deadline=deadline,
                ),
                adapter,
                prompt="go",
                authorize=authorize,
            )
        )
        try:
            await asyncio.wait_for(text_started.wait(), timeout=30)
            # Wait past the shortened deadline while the store write is still stalled so
            # wait_recorded exits on deadline and raises CancelledError before text finishes.
            await asyncio.sleep(0.45)
            assert deadline.expired
            release_text.set()
            # Even after the stalled write finishes, the expired request must not resume or reply.
            await asyncio.sleep(0.2)
            assert authorized == []
            responses = _received_control_response_ids(_read_cli_log(log_file))
            assert "pre-1" not in responses
            run_task.cancel()
            with suppress(asyncio.CancelledError, ExecutionDeadlineExceeded):
                await asyncio.wait_for(run_task, timeout=20)
            assert authorized == []
            responses = _received_control_response_ids(_read_cli_log(log_file))
            assert "pre-1" not in responses
        finally:
            release_text.set()
            if not run_task.done():
                run_task.cancel()
            with suppress(BaseException):
                await run_task
            await app.aclose()

    asyncio.run(scenario())


def test_claude_tool_bridge_approval_resolution_drains_buffered_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = _write_script(tmp_path / "claude_cli.py", _CLAUDE_CLI)
    wait_file = tmp_path / "emit_subagent"

    async def scenario() -> None:
        session_store, task_store = _make_stores("memory", tmp_path)
        subagent_text_started = asyncio.Event()
        release_subagent_text = asyncio.Event()
        original_append = session_store.append_event

        async def gated_subagent_text(
            session_id: str, event: Event, *args: Any, **kwargs: Any
        ) -> Any:
            if (
                str(event.type) == "custom.external_agent.text"
                and event.payload.get("text") == "subagent work"
            ):
                subagent_text_started.set()
                await release_subagent_text.wait()
            return await original_append(session_id, event, *args, **kwargs)

        monkeypatch.setattr(session_store, "append_event", gated_subagent_text)
        app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
        tool_executed: list[dict[str, Any]] = []

        class TrackedPermission(ExternalPermissionTool):
            async def run(self, ctx: Any, args: dict[str, Any]) -> Any:
                tool_executed.append(args)
                return await super().run(ctx, args)

        bridge = CayuToolBridge(
            app,
            name="bridge",
            tools=[TrackedPermission("Read")],
            policy=AlwaysRequireApprovalToolPolicy(),
        )
        parent_ids: list[str] = []

        async def authorize(name: str, arguments: dict[str, Any], call_id: str) -> bool:
            assert parent_ids
            return await bridge.authorize(
                name,
                arguments,
                call_id,
                parent_session_id=parent_ids[0],
                execution_deadline=ExecutionDeadline.after(30),
            )

        book = external_tool_price_book(_pricing("anthropic", "claude-test"))
        limit = BudgetLimit.usd("1.5", pricing=book)
        adapter = ClaudeAgentAdapter(
            model="claude-test",
            launch=lambda _ctx: local_agent_launch(
                cli=str(cli),
                cwd=tmp_path,
                environment={
                    "CLI_MODE": "parallel_subagent_during_approval",
                    "CLI_TOKENS_PER_STEP": "2000000",
                    "CLI_WAIT_FILE": str(wait_file),
                },
            ),
        )
        run_task = asyncio.create_task(
            run_external_agent(
                app,
                RunRequest(
                    agent_name="claude-agent",
                    messages=[],
                    budget_limits=(limit,),
                    execution_deadline=ExecutionDeadline.after(30),
                ),
                adapter,
                prompt="go",
                authorize=authorize,
            )
        )
        try:
            # Capture the parent external session id as soon as it starts.
            async with asyncio.timeout(30):
                while not parent_ids:
                    for sess in (await session_store.list_sessions()).sessions:
                        if sess.runtime_name == "external_agent":
                            parent_ids.append(sess.id)
                            break
                    if not parent_ids:
                        await asyncio.sleep(0.02)
            # Wait for the child tool session to request human approval.
            async with asyncio.timeout(20):
                while True:
                    child = next(iter(bridge.active), None)
                    if child is not None and await session_store.load(child) is not None:
                        events = await session_store.load_events(child)
                        pending = next(
                            (e for e in events if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED),
                            None,
                        )
                        if pending is not None:
                            break
                    await asyncio.sleep(0.02)
            approval = PendingToolApprovalEventView.from_event(pending)
            # Trigger the CLI to emit slow subagent text + over-budget usage.
            wait_file.write_text("go")
            await asyncio.wait_for(subagent_text_started.wait(), timeout=20)
            # Give the CLI's subagent message_stop time to enqueue behind the gated text.
            await asyncio.sleep(0.1)

            async def resolve() -> list[Event]:
                return [
                    event
                    async for event in app.resolve_tool_approval(
                        ToolApprovalRequest(
                            session_id=child,
                            approval_id=approval.approval_id,
                            tool_round_id=approval.tool_round_id,
                            tool_call_id=approval.tool_call_id,
                            decision=ToolApprovalDecision.APPROVE,
                        )
                    )
                ]

            resolver = asyncio.create_task(resolve())
            await asyncio.sleep(0.1)
            # Approval resolution must wait for the buffered subagent usage to drain.
            assert not resolver.done()
            assert tool_executed == []
            release_subagent_text.set()
            resolved_events = await asyncio.wait_for(resolver, timeout=20)
            assert any(e.type is EventType.TOOL_CALL_BLOCKED for e in resolved_events)
            assert tool_executed == []
            with pytest.raises(ExternalAgentBudgetExceeded):
                await asyncio.wait_for(run_task, timeout=20)
        finally:
            release_subagent_text.set()
            if not run_task.done():
                run_task.cancel()
            with suppress(BaseException):
                await run_task
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("raw_events", [False, True])
@pytest.mark.parametrize("mid_turn", [False, True], ids=["immediate", "mid-turn"])
def test_codex_slow_store_waits_for_prior_usage_before_approval(
    tmp_path: Path, backend: str, raw_events: bool, mid_turn: bool
) -> None:
    cli = _write_script(tmp_path / "codex_cli.py", _CODEX_CLI)

    async def scenario() -> None:
        session_store, task_store = _make_stores(backend, tmp_path)
        _delay_store_appends(
            session_store,
            delay_s=0.12,
            event_types={
                str(EventType.MODEL_COMPLETED),
                "custom.external_agent.text",
                "custom.external_agent.raw",
            },
        )
        app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
        authorized: list[str] = []

        async def authorize(name: str, arguments: dict[str, Any], call_id: str) -> bool:
            authorized.append(call_id)
            return True

        adapter = CodexAgentAdapter(
            model="codex-test",
            raw_events=raw_events,
            launch=lambda _ctx: local_agent_launch(
                cli=str(cli),
                cwd=tmp_path,
                environment={"CLI_TOKENS": "2000000", "CLI_MID_TURN": "1" if mid_turn else "0"},
            ),
        )
        limit = BudgetLimit.usd("1.5", pricing=_pricing("openai", "codex-test"))
        try:
            with pytest.raises(ExternalAgentBudgetExceeded):
                await run_external_agent(
                    app,
                    RunRequest(
                        agent_name="codex-agent",
                        messages=[],
                        budget_limits=(limit,),
                        execution_deadline=ExecutionDeadline.after(30),
                    ),
                    adapter,
                    prompt="go",
                    authorize=authorize,
                )
            assert authorized == []
            sessions = (await session_store.list_sessions()).sessions
            assert len(sessions) == 1 and sessions[0].status is SessionStatus.FAILED
        finally:
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("raw_events", [False, True])
def test_codex_under_budget_approval_completes_without_deadlock(
    tmp_path: Path, raw_events: bool
) -> None:
    cli = _write_script(tmp_path / "codex_cli.py", _CODEX_CLI)

    async def scenario() -> None:
        session_store, task_store = _make_stores("memory", tmp_path)
        app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
        authorized: list[str] = []

        async def authorize(name: str, arguments: dict[str, Any], call_id: str) -> bool:
            authorized.append(call_id)
            return True

        adapter = CodexAgentAdapter(
            model="codex-test",
            raw_events=raw_events,
            launch=lambda _ctx: local_agent_launch(
                cli=str(cli),
                cwd=tmp_path,
                environment={"CLI_TOKENS": "500000", "CLI_MID_TURN": "1"},
            ),
        )
        limit = BudgetLimit.usd("1.5", pricing=_pricing("openai", "codex-test"))
        try:
            result = await run_external_agent(
                app,
                RunRequest(
                    agent_name="codex-agent",
                    messages=[],
                    budget_limits=(limit,),
                    execution_deadline=ExecutionDeadline.after(30),
                ),
                adapter,
                prompt="go",
                authorize=authorize,
            )
            assert result.output == "done"
            assert authorized == ["cmd-1"]
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_claude_deadline_exceeded_inside_decide_withholds_control_response(
    tmp_path: Path,
) -> None:
    """Expiring inside decide() must never send an error control_response to the CLI."""
    cli = _write_script(tmp_path / "claude_cli.py", _CLAUDE_CLI)
    log_file = tmp_path / "cli.jsonl"

    async def scenario() -> None:
        session_store, task_store = _make_stores("memory", tmp_path)
        app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
        deadline = ExecutionDeadline.after(30)
        entered = asyncio.Event()

        async def expiring_authorize(name: str, arguments: dict[str, Any], call_id: str) -> bool:
            del name, arguments, call_id
            entered.set()
            deadline._monotonic_expiry = time.monotonic() - 1.0
            deadline.require_admission("external tool authorization")
            return True

        env = {"CLI_STEPS": "1", "CLI_TOKENS_PER_STEP": "100000", "CLI_LOG_FILE": str(log_file)}
        run_task = asyncio.create_task(
            run_external_agent(
                app,
                RunRequest(agent_name="claude-agent", messages=[], execution_deadline=deadline),
                ClaudeAgentAdapter(
                    model="claude-test",
                    launch=lambda _: local_agent_launch(
                        cli=str(cli), cwd=tmp_path, environment=env
                    ),
                ),
                prompt="go",
                authorize=expiring_authorize,
            )
        )
        try:
            await asyncio.wait_for(entered.wait(), timeout=30)
            await asyncio.sleep(0.2)
            assert "pre-1" not in _received_control_response_ids(_read_cli_log(log_file))
            run_task.cancel()
            with suppress(asyncio.CancelledError, ExecutionDeadlineExceeded):
                await asyncio.wait_for(run_task, timeout=20)
            assert "pre-1" not in _received_control_response_ids(_read_cli_log(log_file))
        finally:
            if not run_task.done():
                run_task.cancel()
            with suppress(BaseException):
                await run_task
            await app.aclose()

    asyncio.run(scenario())


def test_message_tracker_wait_recorded_loops_past_early_timeout_until_deadline_expires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An early asyncio.wait_for TimeoutError before deadline expiry must not return early."""

    from cayu.external_agents.claude import _MessageTracker

    async def scenario() -> None:
        tracker = _MessageTracker()
        tracker.enqueued = 1
        deadline = ExecutionDeadline.after(30)
        attempts = 0
        original_wait_for = asyncio.wait_for

        async def early_timeout(coro: Any, timeout: float | None = None) -> Any:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                coro.close()
                raise TimeoutError
            deadline._monotonic_expiry = time.monotonic() - 1.0
            return await original_wait_for(coro, timeout=0.01)

        monkeypatch.setattr(asyncio, "wait_for", early_timeout)
        assert await tracker.wait_recorded(1, deadline) is False
        assert attempts == 2 and deadline.expired

    asyncio.run(scenario())


def test_claude_shorter_tool_deadline_sends_error_response_without_stalling(
    tmp_path: Path,
) -> None:
    """A shorter tool approval deadline must still send an error control_response while the run is live."""
    cli = _write_script(tmp_path / "claude_cli.py", _CLAUDE_CLI)
    log_file = tmp_path / "cli.jsonl"

    async def scenario() -> None:
        session_store, task_store = _make_stores("memory", tmp_path)
        app = CayuApp(session_store=session_store, task_store=task_store, enable_logging=False)
        bridge = CayuToolBridge(
            app,
            name="bridge",
            tools=[ExternalPermissionTool("Read")],
            policy=AlwaysRequireApprovalToolPolicy(),
        )
        parent_ids: list[str] = []
        calls = 0

        async def authorize(name: str, arguments: dict[str, Any], call_id: str) -> bool:
            nonlocal calls
            calls += 1
            if calls == 1:
                while not parent_ids:
                    for sess in (await session_store.list_sessions()).sessions:
                        if sess.runtime_name == "external_agent":
                            parent_ids.append(sess.id)
                            break
                    if not parent_ids:
                        await asyncio.sleep(0.01)
                return await bridge.authorize(
                    name,
                    arguments,
                    call_id,
                    parent_session_id=parent_ids[0],
                    execution_deadline=ExecutionDeadline.after(0.05),
                )
            return True

        env = {"CLI_STEPS": "1", "CLI_TOKENS_PER_STEP": "100000", "CLI_LOG_FILE": str(log_file)}
        try:
            result = await asyncio.wait_for(
                run_external_agent(
                    app,
                    RunRequest(
                        agent_name="claude-agent",
                        messages=[],
                        execution_deadline=ExecutionDeadline.after(30),
                    ),
                    ClaudeAgentAdapter(
                        model="claude-test",
                        launch=lambda _: local_agent_launch(
                            cli=str(cli), cwd=tmp_path, environment=env
                        ),
                    ),
                    prompt="go",
                    authorize=authorize,
                ),
                timeout=10,
            )
            assert result.output == "done"
            entries = _read_cli_log(log_file)
            pre_responses = [
                entry["received"]["response"]
                for entry in entries
                if entry.get("received", {}).get("type") == "control_response"
                and entry["received"].get("response", {}).get("request_id") == "pre-1"
            ]
            assert len(pre_responses) == 1 and pre_responses[0]["subtype"] == "error"
            assert "Execution deadline expired" in pre_responses[0].get("error", "")
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_claude_untracked_caller_does_not_cancel_when_deadline_expires_during_decide(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An untracked direct caller without ends_run must not get CancelledError after decide returns."""
    import cayu.external_agents.claude as claude_module

    hook_decisions: list[str] = []

    class Result:
        model_usage: dict[str, Any] = {}
        usage: dict[str, Any] = {}
        total_cost_usd: float = 0.0
        is_error: bool = False
        structured_output: Any = None
        result: str = "done"

    class FakeClient:
        def __init__(self, *, options: Any) -> None:
            self.options = options

        async def __aenter__(self) -> FakeClient:
            return self

        async def __aexit__(self, *args: object) -> bool:
            return False

        async def query(self, prompt: Any) -> None:
            self.prompt = prompt

        async def receive_response(self):
            hook = self.options.hooks["PreToolUse"][0].hooks[0]
            response = await hook({"tool_name": "Read", "tool_input": {"path": "a"}}, "call-1", {})
            hook_decisions.append(response["hookSpecificOutput"]["permissionDecision"])
            yield Result()

    sdk = SimpleNamespace(
        ClaudeSDKClient=FakeClient,
        ClaudeAgentOptions=SimpleNamespace,
        HookMatcher=SimpleNamespace,
        AssistantMessage=type("Assistant", (), {}),
        RateLimitEvent=type("RateLimit", (), {}),
        ResultMessage=Result,
        TextBlock=type("Text", (), {}),
        ToolUseBlock=type("ToolUse", (), {}),
        UserMessage=type("User", (), {}),
        StreamEvent=type("Stream", (), {}),
        PermissionResultAllow=SimpleNamespace,
        PermissionResultDeny=SimpleNamespace,
    )
    monkeypatch.setattr(claude_module, "import_module", lambda _name: sdk)

    async def scenario() -> None:
        async def close() -> None:
            return None

        @asynccontextmanager
        async def launch(_context: ExternalAgentContext):
            yield ExternalAgentLaunch("/fake/claude", "/fake/cwd", close)

        async def slow_allow(_name: str, _args: dict[str, Any], _call_id: str) -> bool:
            await asyncio.sleep(0.08)
            return True

        adapter = ClaudeAgentAdapter(model="claude-test", launch=launch)
        events = [
            event
            async for event in adapter.stream(
                ExternalAgentContext(
                    "session",
                    "go",
                    ExecutionDeadline.after(0.05),
                    None,
                    slow_allow,
                )
            )
        ]
        assert hook_decisions == ["allow"]
        assert any(event.kind == "result" for event in events)

    asyncio.run(scenario())
