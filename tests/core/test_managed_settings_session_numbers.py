"""An unusable numeric agent setting must not prevent the session from starting."""

import asyncio

from tests.core.test_managed_settings_controller import FakeCloud, _controller, _Provider

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.managed_settings import ManagedSetting
from cayu.sessions.outcomes import run_to_completion


def test_unsigned_seed_outside_durable_integer_range_does_not_break_a_run():
    async def scenario():
        cloud = FakeCloud()
        controller = _controller(cloud)
        app = CayuApp(enable_logging=False, managed_settings=controller)
        try:
            app.register_provider(_Provider(), default=True)
            app.register_agent(
                AgentSpec(name="assistant", model="model-a"),
                settings=[ManagedSetting(key="seed", type="int", label="Seed", default=7)],
            )

            async def run_with(seed):
                cloud.set(agent__assistant__seed=seed)
                await controller.poll_once()
                request = RunRequest(agent_name="assistant", messages=[Message.text("user", "go")])
                return await run_to_completion(app, request)

            assert (await run_with(2**63 - 1)).ok
            result = await run_with(2**63)
            seed = next(
                item
                for item in cloud.reports[-1]["settings"]
                if item["key"] == "agent.assistant.seed"
            )
            assert result.ok, (seed, result.failure, result.error)
        finally:
            await app.aclose()

    asyncio.run(scenario())
