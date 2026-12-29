import asyncio
from datetime import timedelta

import pytest
from tests.core.test_tool_completion import CrashStore, FinalTool, call, request
from tests.core.test_tool_round_publication_failure_matrix import (
    _SimulatedProcessLoss,
    _TwoCallProvider,
)
from tests.fault_injection.harness import ManualClock

from cayu import AgentSpec, CayuApp, EventType, SessionStatus
from cayu.sessions import InMemorySessionStore
from cayu.storage.sqlite import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskStatus
from cayu.tasks.worker import _recover_expired_interrupted_task_handoffs


@pytest.mark.parametrize("backend", ["memory", "sqlite", "page-only"])
def test_recovery_of_expired_worker_after_successful_final_tool(backend, tmp_path, monkeypatch):
    class Store(CrashStore, InMemorySessionStore):
        invocation_lifecycle_command_version = 1
        terminal_interaction_publication_version = 1

    class SQLite(CrashStore, SQLiteSessionStore):
        invocation_lifecycle_command_version = 1
        terminal_interaction_publication_version = 1

    async def scenario():
        clock = ManualClock()
        if backend == "sqlite":
            sessions = SQLite(
                tmp_path / "sessions.db", boundary="tool-publication", ownership_clock=clock
            )
            tasks = SQLiteTaskStore(tmp_path / "tasks.db", clock=clock, ownership_clock=clock)
        else:
            sessions = Store(boundary="tool-publication", ownership_clock=clock)
            tasks = InMemoryTaskStore(clock=clock, ownership_clock=clock)
        try:
            await check(sessions, tasks, clock)
        finally:
            if backend == "sqlite":
                await sessions.close()
                await tasks.close()

    async def check(sessions, tasks, clock):
        await tasks.create_task(TaskCreate(task_id="job", type="support"))
        claim = await tasks.claim_task("first", lease_seconds=60)
        tool = FinalTool()
        provider = _TwoCallProvider([call()])

        def application():
            app = CayuApp(session_store=sessions, task_store=tasks, enable_logging=False)
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="support", model="scripted-model"), tools=[tool])
            return app

        with pytest.raises(_SimulatedProcessLoss):
            async for _ in application().run(
                request(
                    tool_completion={"tool_names": ["ask_customer"]},
                    task_id="job",
                    task_worker_id="first",
                    task_lease_expires_at=claim.lease_expires_at,
                )
            ):
                pass
        assert sessions.crashed
        assert (await sessions.load("s")).status is SessionStatus.RUNNING
        if backend == "page-only":

            async def unsupported(*args):
                raise NotImplementedError

            monkeypatch.setattr(
                InMemoryTaskStore, "supports_exact_interrupted_task_handoffs", False
            )
            monkeypatch.setattr(
                InMemoryTaskStore, "load_expired_interrupted_task_handoff_candidate", unsupported
            )
        clock.advance(timedelta(hours=1))
        app = application()
        for _ in range(2):
            page = await _recover_expired_interrupted_task_handoffs(
                app, tasks, worker_id="next", after=None, limit=10, stop=None
            )
        session = await sessions.load("s")
        task = await tasks.load_task("job")
        assert task.status is TaskStatus.COMPLETED, (page, session.status, task.worker_id)
        assert session.status is SessionStatus.COMPLETED
        assert tool.calls == len(provider.requests) == 1
        events = await sessions.load_events("s")
        assert sum(event.type is EventType.TASK_COMPLETED for event in events) == 1

    asyncio.run(scenario())
