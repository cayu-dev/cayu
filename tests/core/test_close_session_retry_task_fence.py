import asyncio

import pytest

from cayu import AgentSpec, CayuApp, Message, RunRequest, SessionStatus
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionIdentity
from cayu.tasks import InMemoryTaskStore


def test_retry_close_after_session_write_failure_can_reclaim_task_fence(monkeypatch):
    async def scenario():
        tasks = InMemoryTaskStore()
        app = CayuApp(session_store=InMemorySessionStore(), task_store=tasks, enable_logging=False)
        app.register_agent(AgentSpec(name="assistant", model="model"))
        try:
            await app.session_store.create(
                RunRequest(
                    session_id="pending",
                    agent_name="assistant",
                    messages=[Message.text("user", "hello")],
                ),
                identity=SessionIdentity(provider_name="provider", model="model"),
            )
            store = app._runtime_session_store
            transition = store.transition_status_and_checkpoint

            async def unavailable(*args, **kwargs):
                if kwargs.get("to_status") is SessionStatus.FAILED:
                    assert await tasks.load_session_closure_claim("pending") is not None
                    raise OSError("session write unavailable")
                return await transition(*args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(store, "transition_status_and_checkpoint", unavailable)
                with pytest.raises(OSError, match="session write unavailable"):
                    await app.close_session("pending", reason="Cancelled")
            assert (await store.load("pending")).status is SessionStatus.PENDING
            assert await tasks.load_session_closure_claim("pending") is None
            result = await app.close_session("pending", reason="Cancelled")
            assert result.status is SessionStatus.FAILED
            assert await tasks.load_session_closure_claim("pending") is not None
        finally:
            await app.aclose()

    asyncio.run(scenario())


class _EpochOnlyTaskStore(InMemoryTaskStore):
    """A custom store written against the retention protocol without plan release."""

    supports_session_retention_plan_release = False

    def __init__(self) -> None:
        super().__init__()
        self.advances: list[int] = []

    async def advance_session_retention_epoch(
        self,
        session_id: str,
        *,
        session_instance_id: str,
        run_epoch: int,
        expected_session_instance_id: str | None = None,
    ) -> None:
        self.advances.append(run_epoch)
        await super().advance_session_retention_epoch(
            session_id,
            session_instance_id=session_instance_id,
            run_epoch=run_epoch,
            expected_session_instance_id=expected_session_instance_id,
        )


def test_failed_close_releases_the_claim_of_a_store_without_plan_release(monkeypatch):
    async def scenario():
        tasks = _EpochOnlyTaskStore()
        app = CayuApp(session_store=InMemorySessionStore(), task_store=tasks, enable_logging=False)
        app.register_agent(AgentSpec(name="assistant", model="model"))
        try:
            session = await app.session_store.create(
                RunRequest(
                    session_id="pending",
                    agent_name="assistant",
                    messages=[Message.text("user", "hello")],
                ),
                identity=SessionIdentity(provider_name="provider", model="model"),
            )
            store = app._runtime_session_store
            transition = store.transition_status_and_checkpoint

            async def unavailable(*args, **kwargs):
                if kwargs.get("to_status") is SessionStatus.FAILED:
                    raise OSError("session write unavailable")
                return await transition(*args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(store, "transition_status_and_checkpoint", unavailable)
                with pytest.raises(OSError, match="session write unavailable"):
                    await app.close_session("pending", reason="Cancelled")
            # The cleanup fences the epoch, as before the store could release one plan.
            assert tasks.advances == [session.run_epoch + 1]
            assert await tasks.load_session_closure_claim("pending") is None
        finally:
            await app.aclose()

    asyncio.run(scenario())
