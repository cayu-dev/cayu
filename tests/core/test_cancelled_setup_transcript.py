"""Interrupted initial setup still publishes its admitted source messages."""

import asyncio

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, SessionStatus
from cayu.environments import EnvironmentSpec
from cayu.environments.factory import EnvironmentFactory
from cayu.evals import ScriptedModelProvider
from cayu.sessions import InMemorySessionStore
from cayu.storage import SQLiteSessionStore


class WaitingFactory(EnvironmentFactory):
    def __init__(self):
        self.creating = asyncio.Event()

    async def create(self, request):
        self.creating.set()
        await asyncio.Event().wait()
        raise AssertionError("not cancelled")


@pytest.mark.anyio
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("cancel", [False, True])
async def test_initial_input_is_readable_after_setup_interruption(
    backend, cancel, sqlite_resources
):
    async with sqlite_resources as resources:
        store = (
            InMemorySessionStore()
            if backend == "memory"
            else resources.own(SQLiteSessionStore(resources.path()))
        )
        factory = WaitingFactory()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_environment_factory(EnvironmentSpec(name="managed"), factory, default=True)
        provider = ScriptedModelProvider([])
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake"))
        sid = "setup-transcript"
        source = [Message.text("user", "Find my order")]

        async def consume():
            stream = app.run(RunRequest(session_id=sid, agent_name="assistant", messages=source))
            try:
                async for event in stream:
                    if not cancel and event.type is EventType.INTERACTION_STARTED:
                        break
            finally:
                await stream.aclose()

        try:
            if cancel:
                owner = asyncio.create_task(consume())
                try:
                    await asyncio.wait_for(factory.creating.wait(), 10)
                    assert (
                        await store.load_deferred_interaction_input(sid)
                    ).source_messages == source
                finally:
                    owner.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await owner
            else:
                await consume()
            assert await app.drain_recovery_cleanups(timeout_s=5)
            assert await app.drain_environment_cleanups(timeout_s=5)
            assert (await store.load(sid)).status is SessionStatus.INTERRUPTED
            types = [event.type for event in await store.load_events(sid)]
            assert EventType.INTERACTION_INTERRUPTED in types
            assert EventType.SESSION_INTERRUPTED in types
            assert not provider.requests
            assert await store.load_transcript(sid) == source
            assert await store.load_deferred_interaction_input(sid) is None
        finally:
            await app.aclose()
