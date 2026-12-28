"""A step's approved call fails after its approval closed, and then the run's worker is lost.

The sandbox is the run's. Whoever finishes the step's failure leaves it there, with the
files that no step has copied back yet, for the run to go on in.
"""

from __future__ import annotations

import asyncio
import functools

import pytest
from tests.core._run_once_process import identity
from tests.core.late_copy_back_support import MARKER, Gate
from tests.core.test_late_copy_back_of_failed_approval import (
    add_writer,
    approve,
    fail_after_the_close,
    hold_the_failure,
    in_another_process,
)
from tests.environments import test_durable_shared_allocations as shared
from tests.sandbox_broker.test_brokered_shared_allocation import _call, _done

from cayu import CayuApp, EventType, SessionStatus
from cayu.sessions import SessionExecutionConfig
from cayu.workflows import StepError, WorkflowBase, WorkflowSpec, step

RUN = "run-1"


class _Factory(shared._ReconnectingFactory):
    """Another process can tell that it registers the same one."""

    execution_profile_identity = identity("sandbox-factory")


class _WriteThenSolve(WorkflowBase):
    spec = WorkflowSpec(name="write-then-solve")

    def __init__(self, app, options, after_the_write) -> None:
        super().__init__(app)
        self._options, self._after_the_write = options, after_the_write

    async def run(self, session_id: str):
        ctx = self.context(session_id)
        yield await ctx.start()
        options = {"run_options": self._options}
        await step(ctx, agent="planner", step_id="plan", prompt="plan", **options)
        with pytest.raises(StepError) as write:
            await step(ctx, agent="writer", step_id="write", prompt="write", **options)
        await self._after_the_write(write.value.session_id)
        await step(ctx, agent="solver", step_id="solve", prompt="solve", **options)
        yield await ctx.completed()


@pytest.mark.parametrize("shared_by", ["environment", "step"])
def test_a_failed_approval_leaves_the_runs_sandbox_to_the_run(tmp_path, monkeypatch, shared_by):
    lease = SessionExecutionConfig(heartbeat_interval_seconds=0.3, lease_seconds=1.5)
    monkeypatch.setattr(shared, "CayuApp", functools.partial(CayuApp, session_execution=lease))
    world = shared._World(tmp_path, factory_type=_Factory)
    by_environment = shared_by == "environment"

    def worker(*turns):
        app = world.app(*turns)
        add_writer(app)
        if by_environment:
            registry = app._environment_lifecycle.shared_allocations
            registry.set_default_scope("sandbox", "parent")
        return app

    async def go_on(app, after_the_write):
        options = None if by_environment else shared._SHARED
        workflow = _WriteThenSolve(app, options, after_the_write)
        return [event async for event in workflow.run(RUN)]

    async def scenario():
        first, held = worker(_call("write_plan"), _done()), Gate()
        fail_after_the_close(first)
        hold_the_failure(first, held)
        sessions: list[str] = []

        async def approve_it(session_id):
            sessions.append(session_id)
            await approve(first, session_id)

        running = asyncio.create_task(go_on(first, approve_it))
        reached = asyncio.create_task(held.reached.wait())
        await asyncio.wait({running, reached}, timeout=60, return_when=asyncio.FIRST_COMPLETED)
        assert held.reached.is_set(), running
        [failed] = sessions
        assert (await first.session_store.load(failed)).status is SessionStatus.FAILED
        # The step owes nothing itself. Its files are the run's to copy back.
        assert MARKER not in await first.session_store.load_checkpoint(failed)

        async def unreachable(*_args, **_kwargs):
            raise RuntimeError("store unreachable")

        world.stores[0]._renew_session_execution = unreachable
        shared._crash(first)
        in_another_process(monkeypatch)
        second = worker(_call("solve"), _done())

        async def ends():
            events = await second.session_store.load_events(failed)
            return [event.type for event in events].count(EventType.SESSION_FAILED)

        while not await ends():
            await second.reconcile_orphaned_sessions(inactive_for_seconds=0)
            await asyncio.sleep(0.1)
        assert world.sandboxes.disposed == []
        assert not (world.source / "plan.md").exists()

        async def go_past_it(_session_id):
            pass

        events = await go_on(second, go_past_it)
        assert events[-1].type == EventType.WORKFLOW_COMPLETED, events[-1].payload
        assert {file.name for file in world.source.iterdir()} == {
            "answer.txt",
            "calc.py",
            "plan.md",
            "solution.py",
        }
        assert len(world.sandboxes.disposed) == 1

        held.opened.set()
        await asyncio.gather(running, return_exceptions=True)
        assert await ends() == 1
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 90))
