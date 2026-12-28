"""The last session to detach starts a shared allocation's release, but doesn't decide about it."""

from __future__ import annotations

import asyncio
import uuid

import pytest
from tests.core.late_copy_back_support import Gate
from tests.environments.test_durable_shared_allocations import _SHARED, _World
from tests.environments.test_shared_allocation_step_copy_back import _Steps
from tests.sandbox_broker.test_brokered_shared_allocation import _call, _done

import cayu.environments.bindings as bindings
from cayu import AgentSpec, EventType
from cayu.environments._completed_turn_copy_back import completed_turn_copy_back
from cayu.environments._copy_back_guard import copy_back_guard
from cayu.environments._finalization_disposal import finalization_disposal_checkpoint
from cayu.runtime._copy_back_claim import start_apart_from_session
from cayu.sessions.event_queries import EventQuery
from cayu.tools.base import Tool, ToolResult, ToolSpec
from cayu.workflows import WorkflowBase, WorkflowSpec, step


@pytest.fixture
def copy_back(monkeypatch) -> Gate:
    """Holds every copy-back at its first question, as a slow sandbox would."""

    gate, ask = Gate(), bindings.require_copy_back_owed

    async def slow():
        await gate()
        await ask()

    monkeypatch.setattr(bindings, "require_copy_back_owed", slow)
    return gate


async def _step_completed(app, run):
    while True:
        events = await app.session_store.query_events(EventQuery(session_id=run))
        if any(record.event.type == EventType.WORKFLOW_STEP_COMPLETED for record in events):
            return
        await asyncio.sleep(0.05)


@pytest.mark.parametrize("recorded", [True, False], ids=["recorded", "process-local"])
def test_a_session_that_completed_meanwhile_does_not_refuse_the_shared_files(
    tmp_path, copy_back, recorded
):
    world, run = _World(tmp_path), f"run-{uuid.uuid4().hex}"

    async def scenario():
        app = world.app(_call("write_plan"), _done())
        registry = app._environment_lifecycle.shared_allocations
        detach = registry._detach

        def owner_ended_first(entry, attachment):
            if registry._live.pop(entry.key, None) is not None:
                entry.release_outcome = "completed"
                registry._closing.add(entry)
                if not recorded:
                    entry.record = None
            detach(entry, attachment)

        registry._detach = owner_ended_first
        steps = _Steps(app, ["planner"], copy_back="on_release")

        async def events():
            return [event async for event in steps.run(run)]

        running = asyncio.create_task(events())
        await copy_back.reached.wait()
        await _step_completed(app, run)
        copy_back.opened.set()
        await running
        assert (world.source / "plan.md").exists()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 120))


class _WriteLate(Tool):
    spec = ToolSpec(name="write_late", parallel_safe=False, workspace_mutation=True)

    def __init__(self) -> None:
        self.gate = Gate()

    async def run(self, ctx, args):
        await self.gate()
        await ctx.workspace.write_bytes("late.md", b"late")
        return ToolResult(content="written")


def test_a_run_that_released_its_sandbox_during_a_step_gets_the_steps_files(tmp_path, copy_back):
    world, run = _World(tmp_path), f"run-{uuid.uuid4().hex}"
    tool = _WriteLate()

    async def scenario():
        app = world.app(_call("write_late"), _done())
        app.register_agent(AgentSpec(name="writer", model="scripted"), tools=[tool])
        registry = app._environment_lifecycle.shared_allocations

        class ReleasesDuringStep(WorkflowBase):
            spec = WorkflowSpec(name="releases-during-step")

            async def run(self, session_id: str):
                ctx = self.context(session_id)
                yield await ctx.start()
                writing = asyncio.create_task(
                    step(ctx, agent="writer", step_id="w", prompt="w", run_options=_SHARED)
                )
                await tool.gate.reached.wait()
                await ctx.release_environments()
                tool.gate.opened.set()
                await writing
                # The step's session has ended, and the release it left behind still copies.
                await copy_back.reached.wait()
                assert not (world.source / "late.md").exists()
                [release] = registry._background
                copy_back.opened.set()
                await release
                assert (world.source / "late.md").read_bytes() == b"late"
                assert not registry._closing
                yield await ctx.completed()

        assert [event async for event in ReleasesDuringStep(app).run(run)]
        assert len(world.sandboxes.disposed) == 1
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 120))


def test_work_apart_from_a_session_sees_nothing_of_its_finalization():
    of_the_session = (copy_back_guard, completed_turn_copy_back, finalization_disposal_checkpoint)

    async def scenario():
        for variable in of_the_session:
            variable.set(object())  # type: ignore[arg-type]

        async def seen():
            return [variable.get() for variable in of_the_session]

        assert await start_apart_from_session(seen()) == [None, None, None]
        assert None not in await seen()

    asyncio.run(scenario())
