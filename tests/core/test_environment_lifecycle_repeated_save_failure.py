"""One drain gives a workspace whose save keeps failing one more attempt."""

import asyncio

import pytest
from tests.runtime.runtime_provider_support import FakeProvider
from tests.runtime.runtime_session_support import collect_events

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.environments import Environment, EnvironmentSpec
from cayu.environments.bindings import BoundWorkspace, WorkspaceBinding
from cayu.providers import ModelStreamEvent


class FailingSave(WorkspaceBinding):
    def __init__(self, delay):
        self.delay = delay
        self.attempts = 0
        self.saves = False

    async def bind(self, workspace, runner, **unused):
        return BoundWorkspace(workspace=workspace, runner=runner)

    async def finalize(self, bound, *, outcome=None, metadata=None):
        self.attempts += 1
        await asyncio.sleep(self.delay)
        if not self.saves:
            raise RuntimeError("The workspace could not be published.")

    def _completion_requires_successful_finalization(self, bound):
        return True

    def _completion_finalization_recovery_state(self, bound):
        return {}


# A sweep polls its tasks for 10 ms and the drain then sleeps for 50 ms, so a save
# can fail during the poll, during the sleep, or after several sweeps. The last
# case fails at once while another workspace is still being saved.
@pytest.mark.parametrize("delays", [(0,), (0.03,), (0.2,), (0, 0.4)])
def test_drain_retries_each_failing_save_once(delays):
    async def scenario():
        app = CayuApp(enable_logging=False)
        app.register_provider(
            FakeProvider([ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed()]),
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        bindings = [FailingSave(delay) for delay in delays]
        for index, binding in enumerate(bindings):
            name = f"unsaved-{index}"
            app.register_environment(Environment(EnvironmentSpec(name=name), binding=binding))
            events = await collect_events(
                app,
                RunRequest(
                    agent_name="assistant",
                    session_id=name,
                    environment_name=name,
                    messages=[Message.text("user", "run")],
                ),
            )
            assert events[-1].type is EventType.SESSION_FAILED
        before = [binding.attempts for binding in bindings]
        # A generous deadline: reaching it means the drain did not stop by itself.
        async with asyncio.timeout(20):
            assert await app.drain_environment_cleanups(timeout_s=60) is False
        assert [binding.attempts for binding in bindings] == [count + 1 for count in before]

        for binding in bindings:
            binding.saves = True
        assert await app.drain_environment_cleanups(timeout_s=60) is True

    asyncio.run(scenario())
