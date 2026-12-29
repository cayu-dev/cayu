"""A scripted Claude Code, and a controller that dies at a chosen write."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from contextlib import nullcontext
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from cayu import CayuApp, Message, RunRequest
from cayu.budgets import BudgetLimit, ModelPrice, PriceBook
from cayu.deadlines import ExecutionDeadline
from cayu.external_agents import (
    ClaudeAgentAdapter,
    linux_agent_launch,
    local_agent_launch,
    rejoin_external_agent_run,
    run_external_agent,
)
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks import Task, TaskCreate, TaskSchedulePolicy, run_task_worker
from cayu.tasks import worker as task_worker
from cayu.tasks._process_stop import process_stop

SCHEMA = {"type": "string"}

# Two model steps (or seven) that each ask for a tool, then the answer. Writes the answers it gets.
CLI = """\
import json, os, sys

def send(message):
    print(json.dumps({**message, "session_id": "s"}), flush=True)

def step(number, text):
    usage = {"input_tokens": 3, "output_tokens": 0}
    start = {"id": f"m{number}", "model": "test", "usage": usage}
    for event in (
        {"type": "message_start", "message": start},
        {"type": "message_delta", "usage": {"output_tokens": 2}},
        {"type": "message_stop"},
    ):
        send({"type": "stream_event", "event": event, "parent_tool_use_id": None,
              "uuid": f"e{number}{event['type']}"})
    content = [{"type": "text", "text": text}]
    send({"type": "assistant", "parent_tool_use_id": None, "uuid": f"a{number}",
          "message": {"id": f"m{number}", "model": "test", "role": "assistant",
                      "content": content}})

def ask(number):
    send({"type": "control_request", "request_id": f"ask{number}", "request": {
        "subtype": "hook_callback", "callback_id": "hook_0", "tool_use_id": f"tool{number}",
        "input": {"tool_name": "Read", "tool_input": {"n": number}}}})

last = 8 if os.path.exists("asks-often") else 3

def finish():
    step(last, "three")
    ends = open("ends").read() if os.path.exists("ends") else ""
    if ends == "without a result":
        sys.exit(3)  # Any number is the CLI's to use, also one the keeper's reader knows.
    send({"type": "result", "subtype": "success", "is_error": ends == "in an error",
          "duration_ms": 1,
          "duration_api_ms": 1, "num_turns": 1, "result": "answer",
          "structured_output": "answer",
          "usage": {"input_tokens": 9, "output_tokens": 6}, "total_cost_usd": 0})
    sys.exit(0)

with open("started", "a") as file:
    file.write(f"{os.getpid()}\\n")
for line in sys.stdin:
    message = json.loads(line)
    if os.path.exists("never-ready"):
        continue
    if message["type"] == "control_request":
        send({"type": "control_response", "response": {
            "subtype": "success", "request_id": message["request_id"], "response": {}}})
    elif message["type"] == "user":
        with open("prompts", "a") as file:
            file.write(message["message"]["content"] + "\\n")
        step(1, "one")
        if os.path.exists("asks-nothing"):
            step(2, "two")
            finish()
        ask(1)
    elif message["type"] == "control_response":
        answered = message["response"]["request_id"]
        with open("answers", "a") as file:
            file.write(answered + "\\n")
        number = int(answered.removeprefix("ask")) + 1
        if number < last:
            step(number, "two")
            ask(number)
        else:
            finish()
"""


def prepare(root: Path) -> None:
    (root / "work").mkdir()
    script = root / "cli"
    script.write_text(f"#!{sys.executable}\n{CLI}")
    script.chmod(0o755)


def open_app(root: Path) -> CayuApp:
    return CayuApp(
        session_store=SQLiteSessionStore(root / "sessions.db"),
        task_store=SQLiteTaskStore(root / "tasks.db"),
    )


def adapter(
    root: Path, launcher: str = "local", *, on_stop: bool = False, **options: Any
) -> ClaudeAgentAdapter:
    def launch(_context: object) -> Any:
        if launcher == "linux":
            return linux_agent_launch(
                cli=str(root / "cli"),
                cwd=root / "work",
                read_only_paths=[root / "cli", *_interpreter()],
                writable_paths=[root / "work"],
                keep_in=root / "keep",
                keep_on_stop=on_stop,
            )
        token = root / "token"
        return local_agent_launch(
            cli=str(root / "cli"),
            cwd=root / "work",
            keep_in=root / "keep",
            keep_on_stop=on_stop,
            environment={"API_TOKEN": token.read_text()} if token.exists() else None,
        )

    settings: dict[str, Any] = {"model": "test", "launch": launch, **options}
    return ClaudeAgentAdapter(**settings)


def _interpreter() -> list[Path]:
    return sorted({Path(sys.prefix), Path(sys.base_prefix), Path(sys.executable).resolve()})


def request(seconds: float = 300.0, **options: Any) -> RunRequest:
    return RunRequest(
        agent_name="vendor",
        messages=[Message.text("user", "go")],
        execution_deadline=ExecutionDeadline.after(seconds),
        **options,
    )


def dollar_steps(caps: str) -> tuple[BudgetLimit, ...]:
    """Limits like ``1.5 notify=2.5``, for which each of the CLI's model steps costs a dollar."""

    prices = tuple(
        ModelPrice.fixed(
            provider_name="anthropic",
            model=model,
            input_per_million=Decimal(0),
            output_per_million=Decimal(500_000),
        )
        for model in ("test", "chosen")
    )
    pricing = PriceBook(prices=prices)
    return tuple(
        BudgetLimit.usd(cap.removeprefix("notify="), pricing=pricing, action="notify")
        if cap.startswith("notify=")
        else BudgetLimit.usd(cap, pricing=pricing)
        for cap in caps.split()
    )


async def run(
    root: Path,
    launcher: str,
    dies_at: str,
    count: int,
    seconds: float,
    cap: str,
    lease: int = 0,
    scheduled: bool = False,
    stops: str = "",
) -> None:
    """Run the CLI, and kill this process right after the write (or in the call) named.

    With ``lease`` the run belongs to a task worker with a lease of that many seconds.
    With ``stops`` this process is asked to stop there instead of killed, and its launcher has
    ``keep_on_stop`` unless that is "ended". With "killed before parking" or "killed after
    parking" it is killed around the write that gives the task up, and with "cancelled before parking" the
    task is cancelled there.
    """

    app = open_app(root)
    seen = 0

    def die(at: str) -> None:
        nonlocal seen
        seen += at == dies_at
        if at == dies_at and seen == count:
            os.kill(os.getpid(), signal.SIGTERM if stops else signal.SIGKILL)

    def dying(owner: Any, name: str) -> None:
        method = getattr(owner, name)

        async def call(*arguments: Any, **options: Any) -> Any:
            if name == "emit_event":
                die(f"before {arguments[0].type}")
            result = await method(*arguments, **options)
            die(name)
            if name == "emit_event":
                die(str(result.type))
            return result

        setattr(owner, name, call)

    dying(app, "emit_event")
    dying(app.session_store, "append_transcript_messages")
    dying(app.session_store, "transition_status")

    async def authorize(_name: str, arguments: dict[str, Any], _call: str) -> bool:
        die("authorize")
        if dies_at == "waiting" and arguments["n"] == count:
            (root / "waiting").touch()
            await asyncio.sleep(600)
        return True

    async def start(**owned: Any) -> None:
        await run_external_agent(
            app,
            request(seconds, budget_limits=dollar_steps(cap), **owned),
            adapter(root, launcher, on_stop=stops not in {"", "ended"}),
            prompt="go",
            output_schema=SCHEMA,
            authorize=authorize,
        )

    if not lease:
        return await start()

    async def handler(_app: CayuApp, task: Task, worker_id: str) -> None:
        await start(
            task_id=task.id,
            task_worker_id=worker_id,
            task_lease_expires_at=task.lease_expires_at,
        )

    assert app.task_store is not None
    schedule = {
        "task_id": "planned",
        "available_at": datetime.now(UTC),
        "schedule_policy": TaskSchedulePolicy(),
    }
    await app.create_task(
        TaskCreate(
            type="review",
            concurrency_key="checkout",
            restartable=bool(stops),
            **(schedule if scheduled else {}),
        )
    )
    if stops.endswith("parking"):
        park = task_worker._settle_interrupted_task_handoff_once

        async def parks(*arguments: Any, **options: Any) -> Any:
            if stops == "cancelled before parking":
                [task] = await app.task_store.list_tasks()
                await app.task_store.request_claimed_task_cancellation(
                    task.id, "first", claim_generation=task.claim_generation
                )
                return await park(*arguments, **options)
            if stops == "killed after parking":
                await park(*arguments, **options)
            os.kill(os.getpid(), signal.SIGKILL)

        setattr(task_worker, "_settle_interrupted_task_handoff_once", parks)  # noqa: B010
    stop = asyncio.Event()
    if stops:
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
    with process_stop(stop) if stops else nullcontext():
        await run_task_worker(
            app,
            app.task_store,
            handler,
            worker_id="first",
            lease_seconds=lease,
            max_tasks=1,
            stop=stop,
        )


async def serve(root: Path) -> None:
    """What the guide tells a service to do when it starts."""

    async def go_on(session_id: str) -> None:
        await rejoin_external_agent_run(
            app, session_id, adapter(root), keep_in=root / "keep", output_schema=SCHEMA
        )

    app = open_app(root)
    kept = [run.name for run in (root / "keep").glob("*") if not run.name.startswith("state-")]
    await asyncio.gather(*(go_on(session_id) for session_id in kept), return_exceptions=True)


if __name__ == "__main__" and sys.argv[2:] == ["serve"]:
    asyncio.run(serve(Path(sys.argv[1])))
elif __name__ == "__main__":
    asyncio.run(
        run(
            Path(sys.argv[1]),
            *sys.argv[2:4],
            count=int(sys.argv[4]),
            seconds=float(sys.argv[5]),
            cap=sys.argv[6],
            lease=int(sys.argv[7]),
            scheduled=sys.argv[8] == "True",
            stops=sys.argv[9],
        )
    )
