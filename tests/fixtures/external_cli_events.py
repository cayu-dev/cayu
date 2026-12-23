"""Minimal CLI protocols that report a chosen model, their own events, and a failure."""

import json
import os
import sys
import time

FAILURE = os.environ.get("CLI_FAILURE", "")
HELD = os.environ.get("HELD_TOKEN", "")
WHY = f"why it failed with {HELD}"
QUOTA_RESET = 1_900_000_000


def send(value):
    print(json.dumps(value), flush=True)


def claude(message):
    if message.get("type") == "control_request":
        response = {"subtype": "success", "request_id": message["request_id"], "response": {}}
        send({"type": "control_response", "response": response})
        return
    if message.get("type") != "user":
        return
    ids = {"session_id": "test", "uuid": "event"}
    send({"type": "system", "subtype": "init", "model": "chosen-model", "tools": ["Read"], **ids})
    info = {"status": "allowed", "rateLimitType": "five_hour", "utilization": 0.25, "resetsAt": 9}
    if FAILURE in {"quota", "quota_exit", "quota_garbled", "overage"}:
        # The login's window is used up: this event ends the run, and says when it resets.
        info = {"status": "rejected", "rateLimitType": "seven_day", "resetsAt": QUOTA_RESET}
        if FAILURE == "overage":
            info["overageStatus"] = "allowed"
    send({"type": "rate_limit_event", "rate_limit_info": info, **ids})
    if FAILURE == "hang":
        time.sleep(60)
    if FAILURE == "quota_garbled":
        # Not what the adapter can read, from a CLI that is still running.
        event = {"type": "message_start", "message": {"id": "one"}}
        send({"type": "stream_event", "event": event, "parent_tool_use_id": None, **ids})
        time.sleep(60)
    if FAILURE in {"quota_exit", "exit"}:
        sys.exit(3)
    if os.environ.get("CLI_UNSTORABLE"):
        send({"type": "newer_than_the_sdk", "note": "a\0b", **ids})
        for _ in range(3):
            send({"type": "newer_than_the_sdk", "note": "x" * 900_000, **ids})
    send(
        {
            "type": "newer_than_the_sdk",
            "note": f"holds {HELD}",
            "nested": json.dumps({"v": HELD}),
            **ids,
        }
    )
    for piece in (HELD[:5], HELD[5:]):
        delta = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": piece}}
        send({"type": "stream_event", "event": delta, "parent_tool_use_id": None, **ids})
    send(
        {
            "type": "result",
            "subtype": FAILURE or "success",
            "is_error": bool(FAILURE),
            "terminal_reason": "max_turns" if FAILURE else "completed",
            "api_error_status": 529 if FAILURE else None,
            "duration_ms": 1,
            "duration_api_ms": 1,
            "num_turns": 1,
            "result": "answer",
            "errors": [WHY] if FAILURE else [],
            "usage": {} if FAILURE else {"input_tokens": 3, "output_tokens": 2},
            **ids,
        }
    )
    sys.exit(0)


def codex(message):
    method, rid = message.get("method"), message.get("id")
    if method == "initialize":
        send({"id": rid, "result": {"userAgent": "codex/1.2.3"}})
    elif method == "thread/start" and FAILURE == "rejected":
        send({"id": rid, "error": {"code": -32602, "message": WHY}})
    elif method == "thread/start":
        assert "model" not in message["params"] or message["params"]["model"]
        thread = {
            "id": "thread",
            "sessionId": "thread",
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
        result = {
            "thread": thread,
            "model": message["params"].get("model", "chosen-model"),
            "modelProvider": "openai",
            "cwd": os.getcwd(),
            "approvalPolicy": "untrusted",
            "approvalsReviewer": "user",
            "sandbox": {"type": "readOnly"},
        }
        send({"id": rid, "result": result})
    elif method == "turn/start":
        turn = {"id": "turn", "status": "inProgress", "items": [], "error": None}
        send({"id": rid, "result": {"turn": turn}})
        where = {"threadId": "thread", "turnId": "turn"}
        for piece in (HELD[:5], HELD[5:]):
            params = {**where, "itemId": "answer", "delta": piece}
            send({"method": "item/agentMessage/delta", "params": params})
        for _ in range(int(os.environ.get("CLI_DELTAS") or 0)):
            params = {**where, "itemId": "thought", "delta": "more"}
            send({"method": "item/reasoning/textDelta", "params": params})
        send({"method": "newer/thanTheSdk", "params": {**where, "note": 1}})
        if os.environ.get("CLI_UNSTORABLE"):
            for note in ("a\0b", "x" * 3 * 1024 * 1024):
                send({"method": "newer/thanTheSdk", "params": {**where, "note": note}})
        search = {"id": "search", "type": "webSearch", "query": f"about {json.dumps({'v': HELD})}"}
        answer = {"id": "answer", "type": "agentMessage", "phase": "final_answer", "text": "answer"}
        for item in (search, answer):
            params = {**where, "completedAtMs": 1, "item": item}
            send({"method": "item/completed", "params": params})
        total = {
            "inputTokens": 3,
            "outputTokens": 2,
            "cachedInputTokens": 0,
            "reasoningOutputTokens": 0,
            "totalTokens": 5,
        }
        usage = {"total": total, "last": total, "modelContextWindow": None}
        params = {**where, "tokenUsage": usage}
        if FAILURE != "failed":
            send({"method": "thread/tokenUsage/updated", "params": params})
        if FAILURE == "hang":
            time.sleep(60)
        while FAILURE == "flood":
            send({"method": "newer/thanTheSdk", "params": {**where, "note": "x" * 100_000}})
        if FAILURE == "crash":
            sys.exit(3)
        status, error = "completed", None
        if FAILURE:
            primary = {"usedPercent": 100, "resetsAt": QUOTA_RESET}
            secondary = {"usedPercent": 40, "resetsAt": QUOTA_RESET + 1}
            other = {"usedPercent": 10, "resetsAt": QUOTA_RESET + 2}
            # An update can leave a window out, and another metered limit has its own.
            for limits in (
                {"limitId": "codex", "primary": primary},
                {"limitId": "codex", "primary": None, "secondary": secondary},
                {"limitId": "codex_other", "primary": other},
            ):
                send({"method": "account/rateLimits/updated", "params": {"rateLimits": limits}})
            if FAILURE == "quota_cut":
                print('{"method": "turn/comp', end="", flush=True)
            if FAILURE in {"quota_exit", "quota_cut"}:
                sys.exit(3)
            if FAILURE == "quota":
                status, info = "failed", "usageLimitExceeded"
            else:
                status, info = FAILURE, {"httpConnectionFailed": {"httpStatusCode": 502}}
            error = {"message": WHY, "codexErrorInfo": info}
        turn = {"id": "turn", "status": status, "items": [], "error": error}
        send({"method": "turn/completed", "params": {"threadId": "thread", "turn": turn}})
        sys.exit(0)


if "--version" in sys.argv:
    print("2.1.0")
    sys.exit(0)

for line in sys.stdin:
    (codex if "app-server" in sys.argv else claude)(json.loads(line))
