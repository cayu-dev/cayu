"""One caller of the ``run_once(attempts=N)`` tests, told by its options what to do.

A test calls ``perform`` itself, or runs this module in a process of its own that takes
the options as JSON, prints the answer, and can be killed or frozen.

``do`` is ``ask`` (call ``run_once``), ``stop`` (interrupt the session), ``settle`` or
``sweep`` (settle it alone, or by the whole sweep), ``recover`` (by hand, for ``reason``
and with ``metadata``), or ``approve`` (approve the call that waits, and fail to go on
once that is stored). ``dies_at`` ends the process at a
point of its run and ``holds_at`` keeps it there until the ``release`` file exists.
With ``sandbox``, a factory makes its environment, and a file stands for each container.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from tests.core.test_environment_allocation_record_faults import Factory, World

from cayu import AgentSpec, CayuApp, Event, Message, RunRequest
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.environments import Environment, EnvironmentSpec
from cayu.environments._copy_back_guard import copy_back_found_settled
from cayu.observability.events import EventSink
from cayu.providers import ModelProvider, ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.sessions import (
    EventQuery,
    IncompleteSessionRecoveryRequest,
    InterruptSessionRequest,
    PendingActionQuery,
    RunOnceSessionNotFinished,
    SessionExecutionConfig,
    SessionStatus,
    run_once,
)
from cayu.storage import PostgresSessionStore, SQLiteSessionStore
from cayu.tools import AlwaysRequireApprovalToolPolicy, UserInputTool
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec

DEFAULTS = {
    "do": "ask",
    "dsn": None,
    "attempts": 3,
    "plan": "answer",
    "effect": "none",
    "dies_at": None,
    "holds_at": None,
    "environment": False,
    "sandbox": False,
    "lease_seconds": 60,
    "reason": None,
    "metadata": None,
}


def identity(name: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=f"tests:run-once:{name}", behavior_version="1", implementation_version="1"
    )


async def reach(options: dict, point: str) -> None:
    if options["dies_at"] == point:
        os._exit(9)
    if options["holds_at"] == point:
        folder = Path(options["folder"])
        (folder / "holding").touch()
        while not (folder / "release").exists():
            await asyncio.sleep(0.02)


def model_calls(options: dict) -> int:
    calls = Path(options["folder"]) / "calls"
    return len(calls.read_text().split()) if calls.exists() else 0


class Post(Tool):
    def __init__(self, options: dict) -> None:
        self.options = options
        self.spec = ToolSpec(
            name="post",
            description="Post something outside.",
            input_schema={"type": "object", "properties": {}},
            effect=ToolEffect(options["effect"]),
            max_terminal_payload_bytes=4096,
            execution_profile_identity=identity("post"),
        )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        await reach(self.options, "effect")
        return ToolResult(content="Posted.")


class Provider(ModelProvider):
    name = "scripted"
    execution_profile_identity = identity("provider")

    def __init__(self, options: dict) -> None:
        self.options = options

    async def stream(self, request):
        plan = self.options["plan"]
        with (Path(self.options["folder"]) / "calls").open("a") as log:
            log.write("call\n")
        first = model_calls(self.options) == 1
        if first:
            await reach(self.options, "model")
        if first and plan == "stopped":
            await asyncio.sleep(3600)
        if first and plan == "fail":
            raise RuntimeError("The provider broke.")
        if first and plan in {"post", "approve", "question"}:
            name, arguments = (
                ("ask_user", {"question": "Which?"}) if plan == "question" else ("post", {})
            )
            yield ModelStreamEvent.tool_call(id="call-1", name=name, arguments=arguments)
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            return
        yield ModelStreamEvent.text_delta("done")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


def reach_the_end(options: dict, store_type: type) -> None:
    """``ended``: the final status is committed and its event is not published yet."""

    publish = store_type.publish_interaction_transition

    async def publish_then_reach(self, *args, **kwargs):
        published = await publish(self, *args, **kwargs)
        if kwargs["to_status"] is not SessionStatus.RUNNING:
            await reach(options, "ended")
        return published

    store_type.publish_interaction_transition = publish_then_reach


class Containers(World):
    """The containers, as files that outlive the process."""

    def __init__(self, options: dict) -> None:
        super().__init__()
        self.options = options
        self.folder = Path(options["folder"]) / "containers"
        self.folder.mkdir(exist_ok=True)

    async def create(self, allocation_id: str) -> str:
        container = f"container-{len(list(self.folder.iterdir())) + 1}"
        (self.folder / container).write_text(allocation_id)
        return container

    async def find(self, allocation_id: str) -> str | None:
        found = (path for path in self.folder.iterdir() if path.read_text() == allocation_id)
        return next((path.name for path in found), None)

    async def remove(self, container: str | None) -> None:
        # A finalization asks first, as those of the sandbox bindings do: once somebody else has
        # settled it, the container belongs to whoever has the session.
        if container is not None and not await copy_back_found_settled():
            await reach(self.options, "removing")
            with (Path(self.options["folder"]) / "removals").open("a") as log:
                log.write(f"{container}\n")
            (self.folder / container).write_text("")
            await reach(self.options, "removed")


class SandboxFactory(Factory):
    secret_resolution_scope = "static"  # The next process has the same execution profile.


class Records(EventSink):
    """A point is an event's type, or the ``phase`` it carries, once the store has it."""

    def __init__(self, options: dict) -> None:
        self.options = options

    async def emit(self, event: Event) -> None:
        await reach(self.options, event.type)
        await reach(self.options, event.payload.get("phase", ""))


def reach_each_step(options: dict, store_type: type) -> None:
    """The steps of an allocation, which are stored without a delivery."""

    publish = store_type.publish_checkpoint_and_events

    async def publish_then_reach(self, *args, **kwargs):
        published = await publish(self, *args, **kwargs)
        for event in kwargs["events"]:
            await reach(options, event.payload.get("phase", ""))
        return published

    store_type.publish_checkpoint_and_events = publish_then_reach


async def look(app: CayuApp, session_id: str) -> dict:
    """What the store keeps of the first attempt."""

    store = app.session_store
    session = await store.load(session_id)
    if session is None:
        return {"first": None}
    endings = ("session.completed", "session.failed", "session.interrupted")
    records = await store.query_events(EventQuery(session_id=session_id, event_types=endings))
    pending = await store.query_pending_actions(PendingActionQuery(session_id=session_id))
    checkpoint = await store.load_checkpoint(session_id) or {}
    return {
        "first": session.status.value,
        "marker": "pending_session_interrupt" in checkpoint,
        "ends": [
            [record.event.type.value, record.event.payload.get("interruption_type")]
            for record in records
        ],
        "pending": [action.kind.value for action in pending.actions],
    }


async def ask(app: CayuApp, session_id: str, attempts: int) -> dict:
    request = RunRequest(
        agent_name="writer", session_id=session_id, messages=[Message.text("user", "Write it.")]
    )
    try:
        outcome = await run_once(app, request, attempts=attempts)
    except RunOnceSessionNotFinished as refused:
        return {"refused": refused.session_id, "status": refused.status.value}
    kind = None if outcome.interruption is None else outcome.interruption.kind
    return {
        "session": outcome.session_id,
        "status": outcome.status.value,
        "text": outcome.final_text,
        "kind": kind,
    }


async def stop(app: CayuApp, session_id: str) -> None:
    async for _ in app.interrupt_session(InterruptSessionRequest(session_id=session_id)):
        pass


async def approve_and_fail(app: CayuApp, session_id: str, options: dict) -> None:
    """The approval closes, and then its transcript can't be read. Reaches ``failed``."""

    store = app._runtime_session_store
    publish, read = store.publish_runtime_publication, store.load_transcript_snapshot
    closed = False

    async def note_the_close(published_id, **kwargs):
        nonlocal closed
        receipt = await publish(published_id, **kwargs)
        closed = closed or kwargs["request"].kind == "approval-close"
        return receipt

    async def lose_the_read(read_id):
        nonlocal closed
        if closed:
            closed = False
            raise OSError("The transcript was not read.")
        return await read(read_id)

    def then_reach(name: str) -> None:
        move = getattr(store, name)

        async def move_then_reach(moved_id, **kwargs):
            moved = await move(moved_id, **kwargs)
            if kwargs["to_status"] is SessionStatus.FAILED:
                await reach(options, "failed")
            return moved

        setattr(store, name, move_then_reach)

    store.publish_runtime_publication = note_the_close
    store.load_transcript_snapshot = lose_the_read
    then_reach("transition_status")
    then_reach("transition_status_and_checkpoint")
    [waiting] = (
        await store.query_pending_actions(PendingActionQuery(session_id=session_id))
    ).actions
    async for _ in app.resolve_tool_approval(
        ToolApprovalRequest(
            session_id=session_id,
            approval_id=waiting.approval_id,
            tool_round_id=waiting.round_id,
            tool_call_id=waiting.tool_call_id,
            decision=ToolApprovalDecision.APPROVE,
        )
    ):
        pass


async def perform(**given) -> dict:
    options = {**DEFAULTS, **given}
    session_id, plan = options["session"], options["plan"]
    if options["dsn"] is None:
        store = SQLiteSessionStore(Path(options["folder"]) / "sessions.db")
    else:
        store = PostgresSessionStore(options["dsn"], min_size=1, max_size=3)
    if "ended" in (options["dies_at"], options["holds_at"]):
        reach_the_end(options, type(store))
    if options["sandbox"] and options["dies_at"] is not None:
        reach_each_step(options, type(store))
    lease = options["lease_seconds"]
    app = CayuApp(
        session_store=store,
        event_sinks=[Records(options)],
        enable_logging=False,
        session_execution=SessionExecutionConfig(
            lease_seconds=lease, heartbeat_interval_seconds=lease / 6
        ),
    )
    app.register_provider(Provider(options), default=True)
    if options["sandbox"]:
        containers = Containers(options)
        app.register_environment_factory(
            EnvironmentSpec(name="box", execution_profile_identity=identity("box")),
            SandboxFactory(containers, by_name=False, attests=True, keeps_interrupted=True),
            default=True,
        )
    if options["environment"]:
        box = EnvironmentSpec(name="box", execution_profile_identity=identity("box"))
        app.register_environment(Environment(box), default=True)
    app.register_agent(
        AgentSpec(name="writer", model="scripted-model"),
        tools=[Post(options), UserInputTool()],
        tool_policy=AlwaysRequireApprovalToolPolicy() if plan == "approve" else None,
    )
    answer = {}
    if options["do"] == "settle":
        await app._reconcile_orphaned_session(await store.load(session_id))
    elif options["do"] == "sweep":
        swept = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
        finished = " ".join(result.session_id for result in swept)
        (Path(options["folder"]) / "swept").write_text(finished)
    elif options["do"] == "recover":
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
                reason=options["reason"],
                metadata=options["metadata"],
            )
        )
    elif options["do"] == "approve":
        await approve_and_fail(app, session_id, options)
    elif options["do"] == "stop":
        # The worker that holds the session is frozen, so the stop is only recorded.
        stopping = asyncio.create_task(stop(app, session_id))
        while (await store.load(session_id)).status is SessionStatus.RUNNING:
            await asyncio.sleep(0.02)
        stopping.cancel()
        await asyncio.gather(stopping, return_exceptions=True)
    else:
        asking = asyncio.create_task(ask(app, session_id, options["attempts"]))
        if plan == "stopped" and options["dies_at"] is not None:
            while not model_calls(options):
                await asyncio.sleep(0.02)
            await stop(app, session_id)
        answer = await asking
    answer |= await look(app, session_id)
    answer["calls"] = model_calls(options)
    await store.close()
    return answer


if __name__ == "__main__":
    print(json.dumps(asyncio.run(perform(**json.loads(sys.argv[1])))))
