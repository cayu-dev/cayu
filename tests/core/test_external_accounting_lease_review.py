"""Gateway receipts and worker identity survive independent observation/lease changes."""

from __future__ import annotations

import asyncio

import pytest
from tests.core.test_external_agents import ScriptedAdapter, request
from tests.core.test_external_lifecycle_review import _launch, _noop, _Result, _sdk

from cayu import CayuApp
from cayu.external_agents import ExternalAgentError, ExternalAgentEvent, run_external_agent
from cayu.external_agents.claude import ClaudeAgentAdapter
from cayu.sessions import InterruptSessionRequest
from cayu.sessions.records import SessionStatus
from cayu.storage import SQLiteTaskStore
from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskStatus, run_task_worker
from cayu.tasks import worker as task_worker


def test_empty_claude_output_schema_uses_structured_result(monkeypatch):
    async def scenario():
        async def receive(options):
            assert options.output_format == {"type": "json_schema", "schema": {}}
            yield _Result()

        _sdk(monkeypatch, receive, _noop)
        app = CayuApp(task_store=InMemoryTaskStore(), enable_logging=False)
        try:
            result = await run_external_agent(
                app,
                request(),
                ClaudeAgentAdapter(model="claude", launch=_launch),
                prompt="review",
                output_schema={},
            )
            assert result.output == {"answer": 42}
        finally:
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("outcome", ["complete", "fail", "interrupt"])
def test_external_settlement_keeps_original_managed_lease(monkeypatch, tmp_path, backend, outcome):
    async def scenario():
        app = CayuApp(
            task_store=InMemoryTaskStore()
            if backend == "memory"
            else SQLiteTaskStore(tmp_path / "tasks.db"),
            enable_logging=False,
        )
        task = await app.create_task(TaskCreate(type="external"))
        generations = []
        attached = asyncio.Event()
        first_renewal = asyncio.Event()
        intermediate_checked = asyncio.Event()
        second_renewal = asyncio.Event()
        heartbeat = app.task_store.heartbeat
        wait = task_worker._wait_or_stop

        async def renew(*args, **kwargs):
            current = await heartbeat(*args, **kwargs)
            generations.append(current.lease_expires_at)
            return current

        async def wait_for_renewal(seconds, stop):
            # The next wait starts after acknowledgement, outside the lease lock.
            # Keep the first renewal stable until we inspect the attached task.
            if len(generations) == 2:
                first_renewal.set()
                await intermediate_checked.wait()
            elif len(generations) == 3:
                second_renewal.set()
            return await wait(seconds, stop)

        monkeypatch.setattr(app.task_store, "heartbeat", renew)
        monkeypatch.setattr(task_worker, "_wait_or_stop", wait_for_renewal)
        sessions = []
        failures = []

        class Adapter(ScriptedAdapter):
            async def stream(self, context):
                sessions.append(context.session_id)
                attached.set()
                await second_renewal.wait()
                if outcome == "fail":
                    raise RuntimeError("vendor failed")
                if outcome == "interrupt":
                    await asyncio.Event().wait()
                yield ExternalAgentEvent("result", {"output": "done"}, "result")

        async def handle(current_app, claimed, worker_id):
            await first_renewal.wait()
            try:
                await run_external_agent(
                    current_app,
                    request(
                        task_id=claimed.id,
                        task_worker_id=worker_id,
                        task_lease_expires_at=claimed.lease_expires_at,
                    ),
                    Adapter([]),
                    prompt="review",
                )
            except ExternalAgentError as exc:
                failures.append(str(exc))
                if outcome != "fail":
                    raise

        worker = asyncio.create_task(
            run_task_worker(
                app,
                app.task_store,
                handle,
                worker_id="worker",
                max_tasks=1,
                poll_interval_s=0.01,
            )
        )
        try:
            await asyncio.wait_for(attached.wait(), 10)
            intermediate = await app.task_store.load_task(task.id)
            assert intermediate.lease_expires_at == generations[1]
            intermediate_checked.set()
            await asyncio.wait_for(second_renewal.wait(), 10)
            if outcome == "interrupt":
                async for _ in app.interrupt_session(
                    InterruptSessionRequest(session_id=sessions[0])
                ):
                    pass
            await asyncio.wait_for(worker, 10)
            assert len(set(generations)) >= 3
            settled = await app.task_store.load_task(task.id)
            assert (
                settled.status
                is {
                    "complete": TaskStatus.COMPLETED,
                    "fail": TaskStatus.FAILED,
                    "interrupt": TaskStatus.CANCELLED,
                }[outcome]
            )
            assert (await app.session_store.load(sessions[0])).status is {
                "complete": SessionStatus.COMPLETED,
                "fail": SessionStatus.FAILED,
                "interrupt": SessionStatus.INTERRUPTED,
            }[outcome]
            assert (
                failures
                == {
                    "complete": [],
                    "fail": ["External harness failed (RuntimeError)."],
                    "interrupt": ["External session was interrupted by its operator."],
                }[outcome]
            )
        finally:
            intermediate_checked.set()
            if not worker.done():
                worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            await app.aclose()

    asyncio.run(scenario())
