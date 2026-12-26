"""A recovered task whose handler is refused a new message waits for the call to be settled."""

import asyncio

import pytest
from tests.core.test_sleep_until_tasks import _stores
from tests.core.test_task_worker import _seed_receipt_backed_continuation

from cayu import AgentSpec, CayuApp
from cayu.evals.testing import ScriptedModelProvider
from cayu.sessions import SessionToolEffectPending
from cayu.tasks import TaskStatus, run_task_worker


@pytest.mark.parametrize("raised", ["alone", "in_a_task_group", "with_another_failure"])
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_refusal_hands_the_recovered_task_back(backend, raised, tmp_path) -> None:
    async def scenario() -> None:
        sessions, store = _stores(backend, tmp_path, None)
        app = CayuApp(session_store=sessions, task_store=store, enable_logging=False)
        app.register_provider(ScriptedModelProvider([]), default=True)
        app.register_agent(AgentSpec(name="worker-agent", model="scripted-model"))

        async def refused() -> None:
            raise SessionToolEffectPending(tool_name="pay", tool_call_id="call_1")

        async def fails() -> None:
            raise ValueError("The handler's own failure.")

        async def handler(_app, _task, _worker_id) -> None:
            if raised == "alone":
                await refused()
            async with asyncio.TaskGroup() as group:
                group.create_task(refused())
                if raised == "with_another_failure":
                    group.create_task(fails())

        try:
            await _seed_receipt_backed_continuation(app, store, task_id="job", session_id="s")
            before = await store.load_task("job")
            handled = await run_task_worker(
                app,
                store,
                handler,
                worker_id="one",
                max_tasks=1,
                recovered_interrupted_task_handler=handler,
                reclaim=False,
                recover_interrupted_handoffs=False,
            )
            assert handled == 1
            task = await store.load_task("job")
            if raised == "with_another_failure":
                assert task.status is TaskStatus.FAILED
            else:
                assert (task.status, task.error) == (before.status, None)
                assert task.worker_id is None and task.interrupted_handoff_id is not None
        finally:
            await app.aclose()
            if backend == "sqlite":
                await sessions.close()
                await store.close()

    asyncio.run(scenario())
