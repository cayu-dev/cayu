"""A lost admission acknowledgement must leave pending work resumable."""

import asyncio
from contextlib import aclosing

import pytest
from tests.core.test_run_limit_finish import ReadTool

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest, SessionStatus
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.sessions import InMemorySessionStore
from cayu.sessions.requests import InterruptSessionRequest
from cayu.storage import SQLiteSessionStore


class AdmissionBarrier:
    invocation_lifecycle_command_version = 1
    barrier = None

    async def admit_session_invocation(self, *args, **kwargs):
        result = await super().admit_session_invocation(*args, **kwargs)
        if self.barrier is not None:
            barrier, self.barrier = self.barrier, None
            barrier.set()
            await asyncio.Event().wait()
        return result


class MemoryStore(AdmissionBarrier, InMemorySessionStore):
    invocation_lifecycle_command_version = 1


class SQLiteStore(AdmissionBarrier, SQLiteSessionStore):
    invocation_lifecycle_command_version = 1


@pytest.mark.anyio
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(("pending", "stop"), [(False, False), (True, False), (True, True)])
async def test_cancel_after_resume_admission_commit(backend, pending, stop, sqlite_resources):
    async with sqlite_resources as resources:
        store = (
            MemoryStore() if backend == "memory" else resources.own(SQLiteStore(resources.path()))
        )
        sid = "pending-admission"
        done = [ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed()]
        call = [
            ModelStreamEvent.tool_call(id="fetch", name="read", arguments={}),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]
        provider = ScriptedModelProvider([call if pending else done, done])
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        tool = ReadTool()
        app.register_agent(AgentSpec(name="helper", model="fake"), tools=[tool])

        async def resume(text):
            request = ResumeRequest(session_id=sid, messages=[Message.text("user", text)])
            return [e async for e in app.resume(request)]

        try:
            run = RunRequest(
                session_id=sid, agent_name="helper", messages=[Message.text("user", "go")]
            )
            async with aclosing(app.run(run)) as stream:
                async for event in stream:
                    if pending and event.type is EventType.MODEL_COMPLETED:
                        break
            before = await store.load(sid)
            check = await store.load_checkpoint(sid)
            assert ("pending_tool_round" in check) is pending
            assert before.status is (
                SessionStatus.INTERRUPTED if pending else SessionStatus.COMPLETED
            )
            committed = store.barrier = asyncio.Event()
            owner = asyncio.create_task(resume("second input"))
            try:
                await asyncio.wait_for(committed.wait(), 10)
                admitted = await store.load(sid)
                assert admitted.status is SessionStatus.RUNNING
                assert admitted.run_epoch == before.run_epoch + 1
                if stop:

                    async def interrupt():
                        return [
                            e
                            async for e in app.interrupt_session(
                                InterruptSessionRequest(session_id=sid)
                            )
                        ]

                    stopper = asyncio.create_task(interrupt())
                    async with asyncio.timeout(15):
                        while (await store.load(sid)).status is not SessionStatus.INTERRUPTING:
                            await asyncio.sleep(0.01)
            finally:
                owner.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await owner
            assert await app.drain_recovery_cleanups(timeout_s=5)
            assert await app.drain_environment_cleanups(timeout_s=5)
            assert len(provider.requests) == 1 and tool.calls == 0
            if stop:
                assert (await asyncio.wait_for(stopper, 15))[
                    -1
                ].type is EventType.SESSION_INTERRUPTED
                assert "pending_tool_round" not in await store.load_checkpoint(sid)
            elif pending:
                assert (await store.load_checkpoint(sid))["pending_tool_round"] == check[
                    "pending_tool_round"
                ]
                deferred = await store.load_deferred_interaction_input(sid)
                assert deferred.source_messages[0] == Message.text("user", "second input")
            settled = await store.load(sid)
            assert settled.status is SessionStatus.INTERRUPTED
            assert settled.run_epoch > admitted.run_epoch
            retried = await resume("retry")
            assert retried[-1].type is (
                EventType.SESSION_INTERRUPTED
                if pending and not stop
                else EventType.SESSION_COMPLETED
            )
        finally:
            await app.aclose()
