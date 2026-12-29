"""A closed session whose call waited on a subagent can be deleted once that has ended too."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from tests.core.test_close_leaves_forks_alone import (
    MESSAGES,
    _in_world,
    _Script,
)

from cayu import AgentSpec, CayuApp, EventType, RunRequest, SessionStatus
from cayu.runtime import _closed_subagent_calls
from cayu.runtime._session_abandonment import abandoned_session_from_checkpoint
from cayu.runtime.session_closure import SessionClosureChildPolicy
from cayu.sessions import InMemorySessionStore
from cayu.sessions.bulk_deletion import delete_sessions
from cayu.sessions.queries import SessionQuery
from cayu.tools import SubagentSpec, SubagentTool, UserInputTool
from cayu.tools.base import Tool, ToolEffect, ToolResult, ToolSpec

BACKENDS = ["memory", "sqlite", "postgres"]


async def _waits(world, *steps):
    """A new session each time: the tests on a server share its tables, and an ID is used once."""

    session_id = f"source-{uuid4().hex}"
    world.model.steps = list(steps)
    request = RunRequest(
        agent_name="writer", session_id=session_id, messages=MESSAGES, labels={"job": session_id}
    )
    _ = [event async for event in world.app.run(request)]
    assert await world.status(session_id) is SessionStatus.INTERRUPTED
    return session_id


async def _below(world, session_id):
    page = await world.store.list_sessions(SessionQuery(parent_session_id=session_id))
    [subagent] = page.sessions
    return subagent.id


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("deep", [False, True], ids=["one", "one below another"])
def test_a_deletion_closes_and_takes_both(deep, backend, request, sqlite_resources):
    async def scenario(world):
        source = await _waits(world, "subagent", *(["subagent"] if deep else []), "ask_user")
        gone = await delete_sessions(
            world.app, SessionQuery(labels={"job": source}), close_reason="Reset"
        )
        assert gone.done and not gone.refused
        assert len(gone.deleted) == 2 + deep
        assert await world.store.load(source) is None

    _in_world(scenario, backend, request, sqlite_resources)


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_call_is_recorded_as_failed_once(backend, monkeypatch, request, sqlite_resources):
    async def scenario(world):
        source = await _waits(world, "subagent", "ask_user")
        subagent = await _below(world, source)

        async def failed():
            events = await world.store.load_events(source)
            return [event for event in events if event.type is EventType.TOOL_CALL_FAILED]

        # A session that an earlier version closed, or a close that stopped before this step.
        async def nothing(**_):
            return None

        with monkeypatch.context() as earlier:
            earlier.setattr(_closed_subagent_calls, "settle_closed_subagent_calls", nothing)
            await world.app.close_session(source, reason="No longer needed.")
        assert await failed() == []
        with pytest.raises(ValueError, match="settled protected tool effects"):
            await world.app.delete_session(source, child_policy=SessionClosureChildPolicy.RECURSIVE)
        for _ in range(2):
            await world.app.close_session(source, reason="Again.")
        [event] = await failed()
        assert event.payload["result"]["structured"] == {
            "recovery_reason": "session_closed",
            "child_session_id": subagent,
        }
        await world.app.delete_session(source, child_policy=SessionClosureChildPolicy.RECURSIVE)
        assert await world.store.load(subagent) is None

    _in_world(scenario, backend, request, sqlite_resources)


@pytest.mark.parametrize("terminal_tasks", [False, True])
@pytest.mark.parametrize("deep", [False, True], ids=["its own call", "one of its subagent"])
def test_the_sweep_finishes_a_close_that_stopped_before_it(
    deep, terminal_tasks, monkeypatch, request, sqlite_resources
):
    """Whichever part of the sweep publishes the session's own end first."""

    async def scenario(world):
        source = await _waits(world, "subagent", *(["subagent"] if deep else []), "ask_user")
        waits = await _below(world, source) if deep else source
        abandonment = world.app._session_abandonment
        settle = abandonment._incomplete_recovery.settle_closed_subagent_calls

        async def stops(session, record, **options):
            if session.id == waits and session.status is SessionStatus.FAILED:
                below = await world.store.load(await _below(world, waits))
                if below.status is SessionStatus.FAILED:
                    raise ConnectionError("The process is gone.")
            return await settle(session, record, **options)

        with monkeypatch.context() as stopping:
            stopping.setattr(
                abandonment._incomplete_recovery, "settle_closed_subagent_calls", stops
            )
            with pytest.raises(ConnectionError):
                await world.app.close_session(source, reason="No longer needed.")
        for _ in range(2):
            await world.app.recover_abandoned_sessions(
                inactive_for_seconds=0, abandon_sessions_of_terminal_tasks=terminal_tasks
            )
        for session_id in {source, waits}:
            types = [event.type for event in await world.store.load_events(session_id)]
            assert types.count(EventType.TOOL_CALL_FAILED) == 1
            assert types.count(EventType.SESSION_FAILED) == 1
        await world.app.delete_session(source, child_policy=SessionClosureChildPolicy.RECURSIVE)

    _in_world(scenario, "memory", request, sqlite_resources)


def test_two_finishers_at_once_settle_it_once(monkeypatch, request, sqlite_resources):
    async def scenario(world):
        source = await _waits(world, "subagent", "ask_user")
        find, both = _closed_subagent_calls.subagent_calls_to_settle, asyncio.Barrier(2)

        async def nothing(**_):
            return None

        with monkeypatch.context() as earlier:
            earlier.setattr(_closed_subagent_calls, "settle_closed_subagent_calls", nothing)
            await world.app.close_session(source, reason="No longer needed.")
        session = await world.store.load(source)
        record = abandoned_session_from_checkpoint(await world.store.load_checkpoint(source))

        async def finds_at_once(**options):
            found = await find(**options)
            await both.wait()
            return found

        monkeypatch.setattr(_closed_subagent_calls, "subagent_calls_to_settle", finds_at_once)
        abandonment = world.app._session_abandonment
        settle = abandonment._incomplete_recovery.settle_closed_subagent_calls
        await asyncio.gather(
            *(settle(session, record, superseded=abandonment.superseded) for _ in range(2))
        )
        types = [event.type for event in await world.store.load_events(source)]
        assert types.count(EventType.TOOL_CALL_FAILED) == 1

    _in_world(scenario, "memory", request, sqlite_resources)


@pytest.mark.parametrize("by", ["source", "subagent"])
def test_an_outside_call_of_unknown_outcome_still_keeps_the_session(by) -> None:
    """It may have done something that a person has to look up."""

    entered = asyncio.Event()

    class _Send(Tool):
        spec = ToolSpec(
            name="send",
            description="d",
            input_schema={"type": "object", "properties": {}},
            effect=ToolEffect.EXTERNAL,
        )

        async def run(self, ctx, args):
            entered.set()
            await asyncio.Event().wait()
            return ToolResult(content="sent")

    async def scenario():
        model = _Script()
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        app.register_provider(model, default=True)
        app.register_agent(
            AgentSpec(name="writer", model="m"),
            tools=[
                _Send(),
                UserInputTool(),
                SubagentTool(app, agents={"writer": SubagentSpec(agent_name="writer")}),
            ],
        )
        try:
            model.steps = ["send"] if by == "source" else ["subagent", "send"]
            request = RunRequest(agent_name="writer", session_id="source", messages=MESSAGES)

            async def run():
                return [event async for event in app.run(request)]

            running = asyncio.create_task(run())
            await asyncio.wait_for(entered.wait(), 30)
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)
            await app.close_session("source", reason="No longer needed.")
            for session in (await app.session_store.list_sessions(SessionQuery())).sessions:
                assert session.status is SessionStatus.FAILED
            with pytest.raises(ValueError, match="settled protected tool effects"):
                await app.delete_session("source", child_policy=SessionClosureChildPolicy.RECURSIVE)
            assert await app.session_store.load("source") is not None
        finally:
            await app.aclose()

    asyncio.run(scenario())
