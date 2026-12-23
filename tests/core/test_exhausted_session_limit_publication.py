"""Reapplying an exhausted lifetime cap must publish the new turn's stop."""

from contextlib import aclosing

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest, SessionStatus
from cayu.budgets.run_limits import RunLimits
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.sessions import InMemorySessionStore
from cayu.storage import SQLiteSessionStore


@pytest.mark.anyio
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("early_close", [False, True])
async def test_repeated_session_token_stop_is_durable(backend, early_close, sqlite_resources):
    async with sqlite_resources as resources:
        store = (
            InMemorySessionStore()
            if backend == "memory"
            else resources.own(SQLiteSessionStore(resources.path()))
        )
        sid = "cumulative-limit"
        provider = ScriptedModelProvider(
            [
                ModelStreamEvent.text_delta("First answer"),
                ModelStreamEvent.completed({"usage": {"input_tokens": 1, "output_tokens": 10}}),
            ]
        )
        limits = RunLimits(scope="session", max_output_tokens=5)
        async with CayuApp(session_store=store, enable_logging=False) as app:
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="agent", model="model"))
            initial = [
                e
                async for e in app.run(
                    RunRequest(
                        session_id=sid,
                        agent_name="agent",
                        messages=[Message.text("user", "First question")],
                        limits=limits,
                    )
                )
            ]
            assert initial[-1].type is EventType.SESSION_INTERRUPTED
            assert initial[-1].payload["limit"] == "output_tokens"
            baseline = len(await store.load_events(sid))
            request = ResumeRequest(
                session_id=sid, messages=[Message.text("user", "Continue")], limits=limits
            )
            async with aclosing(app.resume(request)) as stream:
                async for event in stream:
                    if early_close and event.type is EventType.INTERACTION_INTERRUPTED:
                        assert (await store.load(sid)).status is SessionStatus.INTERRUPTED
                        break
                else:
                    assert not early_close
            assert await app.drain_recovery_cleanups(timeout_s=5)
            assert await app.drain_environment_cleanups(timeout_s=5)
            assert len(provider.requests) == 1
            events = (await store.load_events(sid))[baseline:]
            types = [event.type for event in events]
            assert types.count(EventType.SESSION_LIMIT_REACHED) == 1
            assert types.count(EventType.INTERACTION_INTERRUPTED) == 1
            assert types.count(EventType.SESSION_INTERRUPTED) == 1, [t.value for t in types]
            assert types.count(EventType.TURN_COMPLETED) == 1
            assert events[-1].payload["limit"] == "output_tokens"
