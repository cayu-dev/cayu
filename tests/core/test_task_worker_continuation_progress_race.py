"""Input committed before the continuation history read must break a stall streak."""

import asyncio

import pytest
from tests.core.test_sleep_until_tasks import _stores
from tests.core.test_task_worker import _seed_receipt_backed_continuation

from cayu import AgentSpec, CayuApp, EventType
from cayu.evals.testing import ScriptedModelProvider
from cayu.sessions.messaging import EnqueueSessionMessageRequest, SessionMessageDeliveryMode
from cayu.tasks import TaskHandlerOutcome, TaskStatus, complete_managed_task, run_task_worker


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("during_scan", [False, True])
def test_new_input_breaks_the_unproductive_handoff_streak(
    backend, during_scan, tmp_path, monkeypatch
):
    async def scenario():
        sessions, store = _stores(backend, tmp_path, None)
        app = CayuApp(session_store=sessions, task_store=store, enable_logging=False)
        app.register_provider(ScriptedModelProvider([]), default=True)
        app.register_agent(AgentSpec(name="worker-agent", model="scripted-model"))
        calls = []

        async def continuation(_app, task, worker_id):
            calls.append(worker_id)
            if worker_id == "first":
                return TaskHandlerOutcome.SESSION_INTERRUPTED
            await complete_managed_task(store, task, worker_id, {"continued": True})

        async def run(name):
            return await run_task_worker(
                app,
                store,
                continuation,
                worker_id=name,
                max_tasks=1,
                recovered_interrupted_task_handler=continuation,
                max_unproductive_interrupted_handoffs=2,
                reclaim=False,
                recover_interrupted_handoffs=False,
            )

        reading, resume = asyncio.Event(), asyncio.Event()
        query_events = sessions.query_events

        async def delayed_history(query=None):
            if query is not None and query.event_type is EventType.TASK_INTERRUPTED_HANDOFF:
                reading.set()
                await resume.wait()
            return await query_events(query)

        async def enqueue():
            accepted = await app.enqueue_session_message(
                EnqueueSessionMessageRequest(
                    session_id="s",
                    idempotency_key="additional-input",
                    content="The missing details are now available.",
                    delivery_mode=SessionMessageDeliveryMode.NEXT_TURN,
                    admit_idle=True,
                )
            )
            assert accepted.event.type is EventType.SESSION_MESSAGE_QUEUED
            assert not accepted.replayed

        worker = None
        try:
            await _seed_receipt_backed_continuation(app, store, task_id="job", session_id="s")
            # These two real handoffs reach the bound in the absence of input.
            assert await run("first") == await run("first") == 1
            if not during_scan:
                await enqueue()
            monkeypatch.setattr(sessions, "query_events", delayed_history)
            worker = asyncio.create_task(run("next"))
            if during_scan:
                await asyncio.wait_for(reading.wait(), 5)
                await enqueue()
            resume.set()
            assert await asyncio.wait_for(worker, 5) == 1
            current = await store.load_task("job")
            assert current.status is TaskStatus.COMPLETED, (calls, current.status, current.error)
            assert calls == ["first", "first", "next"]
        finally:
            resume.set()
            if worker is not None:
                await asyncio.gather(worker, return_exceptions=True)
            await app.aclose()
            if backend == "sqlite":
                await sessions.close()
                await store.close()

    asyncio.run(scenario())
