"""A Codex whose every model step is paid and asks for a command; an answer brings the next."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(sys.argv[0]).parent
STEPS = 3


def send(value):
    print(json.dumps(value), flush=True)


def note(name, line):
    with (ROOT / name).open("a") as file:
        file.write(line + "\n")


def step(number):
    """Pay for one model step, then ask for the command that it wants."""

    note("steps", str(number))
    where = {"threadId": "thread", "turnId": "turn"}
    total = {
        "inputTokens": 0,
        "outputTokens": 2 * number,
        "cachedInputTokens": 0,
        "reasoningOutputTokens": 0,
        "totalTokens": 2 * number,
    }
    usage = {"total": total, "last": total, "modelContextWindow": None}
    send({"method": "thread/tokenUsage/updated", "params": {**where, "tokenUsage": usage}})
    command = os.environ.get("CODEX_COMMAND") or "ls"
    params = {**where, "itemId": f"command{number}", "command": command, "startedAtMs": 1}
    send(
        {"id": f"ask{number}", "method": "item/commandExecution/requestApproval", "params": params}
    )


def receive(message):
    method, request = message.get("method"), message.get("id")
    if method == "initialize":
        send({"id": request, "result": {"userAgent": "codex/1.2.3"}})
    elif method == "thread/start":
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
            "model": "test",
            "modelProvider": "openai",
            "cwd": os.getcwd(),
            "approvalPolicy": "untrusted",
            "approvalsReviewer": "user",
            "sandbox": {"type": "readOnly"},
        }
        send({"id": request, "result": result})
    elif method == "turn/start":
        turn = {"id": "turn", "status": "inProgress", "items": [], "error": None}
        send({"id": request, "result": {"turn": turn}})
        step(1)
    elif isinstance(request, str) and request.startswith("ask"):
        note("answers", message["result"]["decision"])
        number = int(request.removeprefix("ask"))
        if number < STEPS:
            step(number + 1)
            return
        item = {"id": "answer", "type": "agentMessage", "phase": "final_answer", "text": "done"}
        params = {"threadId": "thread", "turnId": "turn", "completedAtMs": 1, "item": item}
        send({"method": "item/completed", "params": params})
        turn = {"id": "turn", "status": "completed", "items": [], "error": None}
        send({"method": "turn/completed", "params": {"threadId": "thread", "turn": turn}})
        sys.exit(0)


for line in sys.stdin:
    receive(json.loads(line))
