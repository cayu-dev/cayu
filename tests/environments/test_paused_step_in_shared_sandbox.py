"""Nobody decides a paused step's call while the run that paused still holds the step."""

import asyncio
from types import SimpleNamespace

import pytest
from tests.core.test_ended_run_lets_go import from_another_process, hold_copy_back
from tests.core.test_late_copy_back_of_failed_approval import add_writer, approve
from tests.environments import test_durable_shared_allocations as shared
from tests.environments.test_failed_approval_in_shared_sandbox import RUN, _Factory

from cayu import EventType, SessionStatus
from cayu.providers import ModelStreamEvent
from cayu.sessions import SessionRunEnding
from cayu.sessions.queries import SessionQuery
from cayu.workflows import StepError, WorkflowBase, WorkflowSpec, step


class _WriteOnceApproved(WorkflowBase):
    spec = WorkflowSpec(name="write-once-approved")

    async def run(self, session_id: str):
        ctx = self.context(session_id)
        yield await ctx.start()
        options = {"prompt": "write", "run_options": shared._SHARED}
        with pytest.raises(StepError) as paused:
            await step(ctx, agent="writer", step_id="write", **options)
        await approve(self.app, paused.value.session_id)
        yield await ctx.completed()


def test_a_steps_decision_is_refused_until_its_run_has_let_go(tmp_path, monkeypatch):
    world = shared._World(tmp_path, factory_type=_Factory)

    async def scenario():
        done = [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
        first, second = world.app(done), world.app(done)
        for app in (first, second):
            add_writer(app)
        held = hold_copy_back(SimpleNamespace(lifecycle=first._environment_lifecycle))

        async def run():
            return [event.type async for event in _WriteOnceApproved(first).run(RUN)]

        running = asyncio.create_task(run())
        reached = asyncio.create_task(held.reached.wait())
        await asyncio.wait({running, reached}, timeout=60, return_when=asyncio.FIRST_COMPLETED)
        assert held.reached.is_set(), running
        store = first.session_store
        [paused] = (await store.list_sessions(SessionQuery(parent_session_id=RUN))).sessions
        assert paused.status is SessionStatus.INTERRUPTED
        with monkeypatch.context() as elsewhere:
            from_another_process(elsewhere)
            with pytest.raises(SessionRunEnding):
                await approve(second, paused.id)
        assert await store.load(paused.id) == paused
        held.opened.set()
        assert (await running)[-1] is EventType.WORKFLOW_COMPLETED
        # The sandbox is the run's, which copies the step's file back when it ends.
        assert (world.source / "answer.txt").exists()
        assert len(world.sandboxes.disposed) == 1
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 90))
