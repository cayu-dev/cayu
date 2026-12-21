"""An unavailable provider pause is the terminal evidence for the resumed run."""

import asyncio

import pytest
from tests.core.test_provider_operation_offline_recovery import (
    _OfflineOperationProvider,
    _SimulatedProcessLoss,
)

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.providers import ModelStreamEvent
from cayu.providers.operations import ProviderOperationConnection, ProviderOperationStatus
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryRequest,
    IncompleteSessionsRecoveryRequest,
)
from cayu.sessions.requests import ResumeRequest


def test_unavailable_provider_pause_finishes_the_resumed_run(monkeypatch):
    async def scenario():
        store = InMemorySessionStore()
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        try:
            provider.adapter.start_events = (
                ModelStreamEvent.text_delta("Hello"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            )
            async for _ in app.run(
                RunRequest(
                    session_id="s", agent_name="assistant", messages=[Message.text("user", "Hi")]
                )
            ):
                pass
            assert (await store.load("s")).status is SessionStatus.COMPLETED
            start = provider.adapter.start

            async def lose_worker(request):
                connection = await start(request)

                async def events():
                    raise _SimulatedProcessLoss()
                    yield

                provider.adapter.state = connection.state
                return ProviderOperationConnection(
                    state=connection.state, status=connection.status, events=events()
                )

            with monkeypatch.context() as patch:
                patch.setattr(provider.adapter, "start", lose_worker)
                with pytest.raises(_SimulatedProcessLoss):
                    async for _ in app.resume(
                        ResumeRequest(session_id="s", messages=[Message.text("user", "one more")])
                    ):
                        pass
            operation_id = (await store.load_checkpoint("s"))["session_run_operation"][
                "operation_id"
            ]
            request = IncompleteSessionRecoveryRequest(session_id="s", inactive_for_seconds=0)
            result = await app.recover_incomplete_session(request)
            assert result.status is SessionStatus.INTERRUPTED
            [pause] = [
                e for e in await store.load_events("s") if e.type is EventType.SESSION_INTERRUPTED
            ]
            assert pause.payload["interruption_type"] == "provider_operation_unavailable"
            await app.recover_incomplete_sessions(
                IncompleteSessionsRecoveryRequest(
                    statuses={SessionStatus.INTERRUPTED}, inactive_for_seconds=0
                )
            )
            pauses = [
                e for e in await store.load_events("s") if e.type is EventType.SESSION_INTERRUPTED
            ]
            assert len(pauses) == 1, [e.payload["interruption_type"] for e in pauses]
            assert pause.payload.get("session_run_operation_id") == operation_id
            assert "session_run_operation" not in await store.load_checkpoint("s")
        finally:
            await app.aclose()

    asyncio.run(scenario())
