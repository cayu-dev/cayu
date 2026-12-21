"""A model-step stop owes its terminal evidence even after a consumer disconnects."""

import pytest
from tests.core.test_run_limit_finish import ReadTool

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, SessionStatus
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.sessions import InMemorySessionStore
from cayu.storage import SQLiteSessionStore


@pytest.mark.anyio
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(
    "close_at", [None, EventType.INTERACTION_INTERRUPTED, EventType.TURN_COMPLETED]
)
async def test_close_after_model_step_limit_commits(backend, close_at, sqlite_resources):
    async with sqlite_resources as resources:
        store = (
            InMemorySessionStore()
            if backend == "memory"
            else resources.own(SQLiteSessionStore(resources.path()))
        )
        app = CayuApp(session_store=store, enable_logging=False)
        provider = ScriptedModelProvider(
            [
                ModelStreamEvent.tool_call(id="read-1", name="read", arguments={}),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ]
        )
        app.register_provider(provider, default=True)
        tool = ReadTool()
        app.register_agent(AgentSpec(name="helper", model="fake"), tools=[tool])
        sid = "limit-close"
        stream = app.run(
            RunRequest(
                session_id=sid,
                agent_name="helper",
                messages=[Message.text("user", "Read the answer")],
                max_steps=1,
            )
        )
        try:
            try:
                async for event in stream:
                    if event.type is close_at:
                        assert (await store.load(sid)).status is SessionStatus.INTERRUPTED
                        break
                else:
                    assert close_at is None
            finally:
                await stream.aclose()
            assert await app.drain_recovery_cleanups(timeout_s=5)
            assert await app.drain_environment_cleanups(timeout_s=5)
            assert tool.calls == 1
            assert (await store.load(sid)).status is SessionStatus.INTERRUPTED
            events = await store.load_events(sid)
            types = [e.type for e in events]
            assert types.count(EventType.SESSION_LIMIT_REACHED) == 1
            assert types.count(EventType.INTERACTION_INTERRUPTED) == 1
            stops = [e for e in events if e.type is EventType.SESSION_INTERRUPTED]
            assert len(stops) == 1, [str(t) for t in types[-5:]]
            assert stops[0].payload["interruption_type"] == "limit_reached"
            assert stops[0].payload["limit"] == "model_steps"
            assert types.count(EventType.TURN_COMPLETED) == 1
        finally:
            await app.aclose()
