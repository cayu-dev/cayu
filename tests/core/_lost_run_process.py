"""One worker of ``test_files_of_a_lost_run``: it dies at a chosen point of the turn, or sweeps."""

from __future__ import annotations

import asyncio
import os
import sys

from tests.core._run_once_process import identity
from tests.core.late_copy_back_support import Worker
from tests.core.test_ended_run_lets_go import Calls, add_agent

from cayu import AgentSpec, EventType, Message, RunRequest
from cayu.providers import ModelStreamEvent
from cayu.runtime.tool_completion import ToolCompletionPolicy
from cayu.tasks import InMemoryTaskStore
from cayu.tools import SleepUntilTool, Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.workspaces import LocalWorkspace

LOST = {"kept.txt": "kept", "draft.txt": "of the lost turn"}
AGENTS = {"approve": "writer", "answer": "writer", "wake": "sleeper", "finish": "finisher"}


class Finish(Tool):
    spec = ToolSpec(
        name="finish",
        description="Finish.",
        input_schema={"type": "object", "properties": {}},
        effect=ToolEffect.NONE,
        execution_profile_identity=identity("finish"),
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        del ctx, args
        return ToolResult(content="Finished.")


def _add_caller(app, agent, provider, tool, arguments):
    def respond(request):
        if any(message.role == "tool" for message in request.messages):
            return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
        return [
            ModelStreamEvent.tool_call(id="call-1", name=tool.spec.name, arguments=arguments),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    app.register_provider(Calls(response_factory=respond, name=provider))
    app.register_agent(
        AgentSpec(name=agent, model="fake-model", provider_name=provider), tools=[tool]
    )


def equip(worker, lost_at):
    """Give ``worker`` the agents of every point at which its run can be lost."""

    add_agent(worker.app, "answer" if lost_at == "answer" else "approve")
    _add_caller(worker.app, "sleeper", "sleeps", SleepUntilTool(), {"duration_seconds": 1})
    _add_caller(worker.app, "finisher", "finishes", Finish(), {})
    return worker


async def lose(worker, lost_at, die=lambda: os._exit(9)):
    """Run a turn until ``lost_at``, and ``die`` there."""

    async def die_asleep():
        while not (await worker.store.load_checkpoint(worker.session_id) or {}).get("pending_wake"):
            await asyncio.sleep(0)
        die()

    if lost_at == "wake":
        asleep = asyncio.create_task(die_asleep())
        asleep.add_done_callback(lambda task: task.cancelled() or task.result())
    last = {
        "approve": EventType.TOOL_CALL_APPROVAL_REQUESTED,
        "answer": EventType.SESSION_AWAITING_USER_INPUT,
        "finish": EventType.TOOL_CALL_COMPLETED,
        "model": EventType.MODEL_STARTED,
    }.get(lost_at)
    request = RunRequest(
        agent_name=AGENTS.get(lost_at, "assistant"),
        session_id=worker.session_id,
        messages=[Message.text("user", "go")],
        tool_completion=(
            ToolCompletionPolicy(tool_names=("finish",)) if lost_at == "finish" else None
        ),
    )
    async for event in worker.app.run(request):
        if event.type is EventType.MODEL_STARTED:
            await worker.write("draft.txt", LOST["draft.txt"])
        if event.type is last:
            die()
    raise AssertionError("The run was not lost.")


async def sweep(worker):
    """Run one sweep when told to, which notes each file that it writes to the source."""

    write = LocalWorkspace.write_bytes

    async def noted(workspace, path, *args, **kwargs):
        if workspace.id == "source":
            with (worker.source.parent / "copied").open("a") as copied:
                copied.write(f"{path}\n")
            await asyncio.sleep(1)  # Long enough for the other sweep to look.
        return await write(workspace, path, *args, **kwargs)

    LocalWorkspace.write_bytes = noted
    print("ready", flush=True)
    await asyncio.to_thread(sys.stdin.readline)
    await worker.app.reconcile_orphaned_sessions(inactive_for_seconds=0)
    await worker.close()


if __name__ == "__main__":
    lost_at, Worker.kind, *arguments = sys.argv[1:]
    # A session sleeps only with a task store. The wake is read from the session.
    Worker.tasks = InMemoryTaskStore()
    act = equip(Worker(*arguments), lost_at)
    asyncio.run(sweep(act) if lost_at == "sweep" else lose(act, lost_at))
