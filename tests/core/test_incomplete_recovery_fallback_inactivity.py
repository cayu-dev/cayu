import asyncio

import pytest
from tests.core.test_provider_operation_offline_recovery import (
    stage_provider_resolution_process_loss,
)

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.providers.base import ModelStreamEvent
from cayu.runtime.provider_operations import (
    ProviderOperationResolutionAction,
    load_pending_provider_operation_disposition,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.recovery import IncompleteSessionRecoveryAction, IncompleteSessionRecoveryRequest
from cayu.storage.sqlite import SQLiteSessionStore


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_recently_accepted_fallback_waits_for_the_recovery_window(backend, tmp_path):

    async def scenario():
        store = (
            InMemorySessionStore()
            if backend == "memory"
            else SQLiteSessionStore(tmp_path / "sessions.db")
        )
        try:
            await check(store)
        finally:
            if backend == "sqlite":
                await store.close()

    async def check(store):
        session_id, provider = await stage_provider_resolution_process_loss(
            store,
            action=ProviderOperationResolutionAction.FALLBACK_RETRY,
            after_status_transition=False,
        )
        provider.adapter.start_events = (
            ModelStreamEvent.text_delta("fallback answer"),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        before = await store.load(session_id)
        result = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=session_id, inactive_for_seconds=3600)
        )
        assert provider.adapter.start_calls == 0, result.actions
        assert result.actions == (IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,)
        assert await store.load(session_id) == before
        assert await load_pending_provider_operation_disposition(store, session_id) is not None

        admitted = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=session_id, inactive_for_seconds=0)
        )
        assert provider.adapter.start_calls == 1
        assert (
            IncompleteSessionRecoveryAction.REPAIRED_PROVIDER_OPERATION_RESOLUTION
            in admitted.actions
        )
        assert await load_pending_provider_operation_disposition(store, session_id) is None
        await app.aclose()

    asyncio.run(scenario())
