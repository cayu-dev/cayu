"""Closing a session leaves its forks alone, whatever they are doing."""

from __future__ import annotations

import asyncio

import pytest
from tests.core.test_session_execution_presence import _stores

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, SessionStatus
from cayu.budgets import RunLimits
from cayu.context.base import CheckpointCompactionContextPolicy
from cayu.providers import ModelProvider, ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import ForkSessionRequest, ResumeRequest, SessionStatusConflict
from cayu.sessions.bulk_deletion import delete_sessions
from cayu.sessions.queries import SessionQuery
from cayu.tasks import InMemoryTaskStore
from cayu.tools import SleepUntilTool, SubagentSpec, SubagentTool, UserInputTool
from cayu.tools.base import Tool, ToolEffect, ToolResult, ToolSpec

MESSAGES = [Message.text("user", "go on")]
ARGUMENTS = {
    "ask_user": {"question": "Which?"},
    "sleep_until": {"duration_seconds": 3600},
    "subagent": {"agent": "writer", "task": "ask"},
}


# The same in each application, so that a further one can go on with a session.
IDENTITY = ExecutionProfileBehaviorIdentity(
    name="close-tests", behavior_version="1", implementation_version="1"
)


class _Look(Tool):
    spec = ToolSpec(
        name="look",
        description="d",
        input_schema={"type": "object", "properties": {}},
        effect=ToolEffect.NONE,
        execution_profile_identity=IDENTITY,
    )

    async def run(self, ctx, args):
        return ToolResult(content="ok")


class _Script(ModelProvider):
    name = "script"
    execution_profile_identity = IDENTITY

    def __init__(self):
        self.steps, self.calls = [], 0
        self.entered, self.go_on = asyncio.Event(), asyncio.Event()

    async def stream(self, request):
        self.calls += 1
        step = self.steps.pop(0) if self.steps else "answer"
        if step == "wait":
            self.entered.set()
            await self.go_on.wait()
            step = "answer"
        if step == "answer":
            yield ModelStreamEvent.text_delta("done")
            yield ModelStreamEvent.completed({"finish_reason": "stop"})
            return
        yield ModelStreamEvent.tool_call(
            id=f"call-{self.calls}", name=step, arguments=ARGUMENTS.get(step, {})
        )
        yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})


class _World:
    def __init__(self, store, *tools, clock=None):
        self.store, self.model = store, _Script()
        self.app = CayuApp(
            session_store=store, task_store=InMemoryTaskStore(), enable_logging=False, clock=clock
        )
        self.app.register_provider(self.model, default=True)
        self.app.register_agent(
            AgentSpec(name="writer", model="m"),
            context_policy=CheckpointCompactionContextPolicy(),
            tools=[
                _Look(),
                UserInputTool(),
                SleepUntilTool(),
                *tools,
                SubagentTool(
                    self.app,
                    agents={"writer": SubagentSpec(agent_name="writer")},
                    execution_profile_identity=IDENTITY,
                ),
            ],
        )

    async def status(self, session_id):
        return (await self.store.load(session_id)).status

    async def resume(self, session_id, *steps):
        self.model.steps = list(steps)
        request = ResumeRequest(session_id=session_id, messages=MESSAGES)
        return [event.type async for event in self.app.resume(request)]

    async def source(self, session_id="source", parent=None):
        """A session that stopped at a limit."""

        self.model.steps = ["look", "look"]
        request = RunRequest(
            agent_name="writer",
            session_id=session_id,
            parent_session_id=parent,
            messages=MESSAGES,
            labels={"job": session_id},
            limits=RunLimits(max_tool_calls=1),
        )
        _ = [event async for event in self.app.run(request)]
        assert await self.status(session_id) is SessionStatus.INTERRUPTED

    async def fork(self, does, session_id="fork", source="source"):
        """A fork that has done work of its own and then does ``does``."""

        request = ForkSessionRequest(source_session_id=source, session_id=session_id)
        _ = [event async for event in self.app.fork_session(request)]
        if does == "nothing":
            return None
        await self.resume(session_id, "answer")
        if does == "runs":
            running = asyncio.create_task(self.resume(session_id, "wait"))
            await asyncio.wait_for(self.model.entered.wait(), 30)
            return running
        if does == "stopped":
            await self.resume(session_id, "look", "look")  # The limit is the source's.
        else:
            await self.resume(session_id, does)
        return None


def _in_world(scenario, backend, request, sqlite_resources):
    async def run():
        async with _stores(backend, request, sqlite_resources) as (store, _):
            world = _World(store)
            try:
                await scenario(world)
                # The tests on a server share its tables.
                for session_id in ("fork", "child", "source") if backend == "postgres" else ():
                    if await store.load(session_id) is not None:
                        await store.delete_session(session_id)
            finally:
                await world.app.aclose()

    asyncio.run(run())


async def _as_stored(world, session_id):
    return (
        await world.store.load(session_id),
        await world.store.load_checkpoint(session_id),
        await world.store.load_events(session_id),
    )


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("does", ["nothing", "stopped", "ask_user", "sleep_until", "runs"])
def test_a_close_leaves_a_fork_as_it_is(does, backend, request, sqlite_resources):
    async def scenario(world):
        await world.source()
        await world.source("child", parent="source")
        running = await world.fork(does)
        before = await _as_stored(world, "fork")

        closed = await world.app.close_session("source", reason="No longer needed.")
        assert closed.status is SessionStatus.FAILED
        # What belongs to the session is closed with it.
        assert await world.status("child") is SessionStatus.FAILED
        await world.app.close_session("source", reason="Again.")
        await world.app.recover_abandoned_sessions(inactive_for_seconds=0)
        assert await _as_stored(world, "fork") == before

        if running is not None:
            world.model.go_on.set()
            assert EventType.SESSION_COMPLETED in await running
        elif does in {"nothing", "stopped"}:
            assert EventType.SESSION_COMPLETED in await world.resume("fork", "answer")
        else:
            # It waits on, for its own answer or its own wake.
            assert before[0].status is SessionStatus.INTERRUPTED
            if does == "ask_user":
                await world.app.close_session("fork", reason="Its own close.")
            else:
                with pytest.raises(SessionStatusConflict, match="asleep until its wake"):
                    await world.app.close_session("fork", reason="Its own close.")

    _in_world(scenario, backend, request, sqlite_resources)


def test_a_fork_below_a_child_stays_too(request, sqlite_resources):
    async def scenario(world):
        await world.source()
        await world.source("child", parent="source")
        await world.fork("ask_user", source="child")
        await world.app.close_session("source", reason="No longer needed.")
        assert await world.status("child") is SessionStatus.FAILED
        assert await world.status("fork") is SessionStatus.INTERRUPTED

    _in_world(scenario, "memory", request, sqlite_resources)


def test_a_deletion_closes_and_takes_the_forks(request, sqlite_resources):
    async def scenario(world):
        await world.source()
        await world.fork("ask_user")
        gone = await delete_sessions(
            world.app, SessionQuery(labels={"job": "source"}), close_reason="Reset"
        )
        assert gone.done and gone.deleted == ("source", "fork")
        assert await world.store.load("source") is None
        assert await world.store.load("fork") is None

    _in_world(scenario, "memory", request, sqlite_resources)


@pytest.mark.parametrize("does", ["runs", "sleep_until"])
def test_a_fork_that_cannot_be_closed_refuses_the_deletion_first(does, request, sqlite_resources):
    async def scenario(world):
        await world.source()
        await world.source("child", parent="source")
        running = await world.fork(does)
        kept = await delete_sessions(
            world.app, SessionQuery(labels={"job": "source"}), close_reason="Reset"
        )
        assert kept.deleted == () and kept.closed == ()
        assert "A fork below it can't be closed" in kept.refused[0].reason
        assert await world.status("source") is SessionStatus.INTERRUPTED
        assert await world.status("child") is SessionStatus.INTERRUPTED
        if running is not None:
            world.model.go_on.set()
            await running

    _in_world(scenario, "memory", request, sqlite_resources)


@pytest.mark.parametrize("source_ends", [False, True], ids=["open source", "finished source"])
def test_a_deletion_closes_a_fork_before_the_child_it_waits_on(
    source_ends, request, sqlite_resources
):
    async def scenario(world):
        await world.source()
        await world.source("child", parent="source")
        # Each waits on a subagent of its own, which asks a person.
        await world.fork("nothing")
        await world.resume("fork", "subagent", "ask_user")
        await world.resume("child", "subagent", "ask_user")
        for waiting in ("fork", "child"):
            page = await world.store.list_sessions(SessionQuery(parent_session_id=waiting))
            [subagent] = page.sessions
            assert subagent.status is SessionStatus.INTERRUPTED
            with pytest.raises(SessionStatusConflict, match="waits on it"):
                await world.app.close_session(subagent.id, reason="By itself.")
        if source_ends:
            await world.resume("source", "answer")
        gone = await delete_sessions(
            world.app, SessionQuery(labels={"job": "source"}), close_reason="Reset"
        )
        # The calls whose subagents were closed have no outcome, which keeps the tree. All of
        # it is closed though, and nothing was refused for the order.
        assert "settled protected tool effects" in gone.refused[0].reason
        left = await world.store.list_sessions(SessionQuery())
        ended = {session.id: session.status for session in left.sessions}
        assert len(ended) == 5
        source = ended.pop("source")
        assert source is (SessionStatus.COMPLETED if source_ends else SessionStatus.FAILED)
        assert set(ended.values()) == {SessionStatus.FAILED}

    _in_world(scenario, "memory", request, sqlite_resources)


@pytest.mark.parametrize("rolled_over", ["source", "fork"])
def test_a_deletion_takes_a_session_that_a_successor_followed(
    rolled_over, request, sqlite_resources
):
    async def scenario(world):
        await world.source()
        await world.fork("stopped")
        await world.app.roll_over_session(rolled_over, successor_session_id="next", seed="Go on.")
        # It keeps its status, though nothing can continue it, and has nothing to close.
        assert await world.status(rolled_over) is SessionStatus.INTERRUPTED
        await world.resume("next", "ask_user")
        gone = await delete_sessions(
            world.app, SessionQuery(labels={"job": "source"}), close_reason="Reset"
        )
        assert gone.done and not gone.refused
        assert "next" in gone.closed and rolled_over not in gone.closed
        assert (await world.store.list_sessions(SessionQuery())).sessions == []

    _in_world(scenario, "memory", request, sqlite_resources)
