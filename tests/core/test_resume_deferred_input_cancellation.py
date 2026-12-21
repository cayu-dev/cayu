"""Interrupted recovery must not orphan the accepted message behind a closed interaction."""

import asyncio

import pytest
from tests.core.test_model_completion_recovery import (
    _RecordingProvider,
    _stage_completed_model_boundary,
)

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, SessionStatus
from cayu.observability.events import EventSink
from cayu.providers import ModelStreamEvent
from cayu.sessions import InMemorySessionStore
from cayu.storage import SQLiteSessionStore


class PauseAtResume(EventSink):
    def __init__(self):
        self.started = asyncio.Event()

    async def emit(self, event):
        if event.type is EventType.SESSION_RESUMED and not self.started.is_set():
            self.started.set()
            await asyncio.Event().wait()


@pytest.mark.anyio
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("cancel", [True, False])
async def test_deferred_message_survives_interruption_after_promotion(
    backend, cancel, sqlite_resources
):
    async with sqlite_resources as resources:
        store = (
            InMemorySessionStore()
            if backend == "memory"
            else resources.own(SQLiteSessionStore(resources.path()))
        )
        provider = _RecordingProvider(
            [[ModelStreamEvent.text_delta("continued"), ModelStreamEvent.completed()]]
        )
        sid = "promotion-tail"
        staged = await _stage_completed_model_boundary(
            store, session_id=sid, provider_name=provider.name
        )
        await store.release_run_fence(sid)
        await store.update_status(sid, SessionStatus.INTERRUPTED)
        sink = PauseAtResume()
        app = CayuApp(
            session_store=store, enable_logging=False, event_sinks=[sink] if cancel else []
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name=staged.session.agent_name, model=staged.session.model))
        user = Message.text("user", "input accepted during promotion")

        async def drive():
            stream = app.resume(ResumeRequest(session_id=sid, messages=[user]))
            try:
                async for event in stream:
                    if event.type is EventType.SESSION_RESUMED:
                        break
            finally:
                await stream.aclose()

        try:
            if cancel:
                owner = asyncio.create_task(drive())
                try:
                    await asyncio.wait_for(sink.started.wait(), 10)
                    assert await store.load_active_model_completion_stage(sid) is None
                    assert (await store.load_deferred_interaction_input(sid)).source_messages == [
                        user
                    ]
                finally:
                    owner.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await owner
            else:
                await drive()
            assert await app.drain_recovery_cleanups(timeout_s=5)
            assert await app.drain_environment_cleanups(timeout_s=5)
            assert (await store.load(sid)).status is SessionStatus.INTERRUPTED
            assert not provider.requests
            history = await store.load_transcript(sid)
            followup = ResumeRequest(session_id=sid, messages=[Message.text("user", "retry")])
            events = [event async for event in app.resume(followup)]
            assert events[-1].type is EventType.SESSION_COMPLETED
            assert history[-1] == user and history.count(user) == 1
            assert provider.requests[-1].messages.count(user) == 1
        finally:
            await app.aclose()
