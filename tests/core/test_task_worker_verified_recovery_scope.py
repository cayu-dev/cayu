"""Governed recovery must stay inside the queue this worker was asked to serve."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.test_completion_result_resolvers import _Resolver
from tests.core.test_completion_verifier_adapters import (
    RecordingVerifier,
    _accepted_decision,
    _contract,
)
from tests.core.test_verified_task_worker import _StaticHandler
from tests.core.test_verified_work_contracts import _RecordingProvider, _task_result

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.sessions import InMemorySessionStore
from cayu.storage.sqlite import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskQuery,
    TaskStatus,
    complete_managed_task,
    run_task_worker,
)
from cayu.tasks.admission import WorkAttemptExecutionRequest


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("scope", ["ordinary-only", "other-types", "matching", "matching-many"])
def test_registered_recovery_respects_worker_query(backend, scope, tmp_path):
    async def scenario():
        now = [datetime.now(UTC) - timedelta(seconds=10)]

        def clock():
            return now[0]

        if backend == "memory":
            tasks = InMemoryTaskStore(clock=clock, ownership_clock=clock)
            sessions = InMemorySessionStore(ownership_clock=clock)
        else:
            tasks = SQLiteTaskStore(tmp_path / "tasks.db", clock=clock, ownership_clock=clock)
            sessions = SQLiteSessionStore(tmp_path / "sessions.db", ownership_clock=clock)
        contract = _contract()
        source = CayuApp(session_store=sessions, task_store=tasks, enable_logging=False)
        recovery = CayuApp(session_store=sessions, task_store=tasks, enable_logging=False)
        for app in (source, recovery):
            app.register_provider(_RecordingProvider(), default=True)
            app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        handler = _StaticHandler()
        recovery.register_verified_task_handler(contract.contract_id, handler)
        recovery.register_completion_verifier(
            contract.verifier, RecordingVerifier(_accepted_decision())
        )
        recovery.register_completion_result_resolver(
            contract.result_resolver, _Resolver(_task_result())
        )
        try:
            await tasks.publish_work_contract(contract)
            governed = await tasks.create_task(
                TaskCreate(type="governed", work_contract=contract.reference())
            )
            admission = await source.admit_work_attempt(
                RunRequest(
                    agent_name="worker",
                    task_id=governed.id,
                    session_id="unentered",
                    messages=[Message.text("user", "Prepare the result.")],
                ),
                execution=WorkAttemptExecutionRequest(
                    admission_id="unentered-admission",
                    claim_id="unentered-claim",
                    attempt_id="unentered-attempt",
                    interaction_id="unentered-interaction",
                    worker_id="original",
                    generation=1,
                    lease_seconds=1,
                ),
            )
            assert admission.execution_entry is None
            now[0] = datetime.now(UTC)
            assert admission.claim.lease_expires_at < clock()
            ordinary = await tasks.create_task(TaskCreate(type="ordinary"))
            query = {
                "ordinary-only": TaskQuery(has_work_contract=False),
                "other-types": TaskQuery(types=("ordinary", "another")),
                "matching": TaskQuery(type="governed"),
                "matching-many": TaskQuery(types=("another", "governed")),
            }[scope]

            async def process(_app, task, worker_id):
                await complete_managed_task(tasks, task, worker_id, {"processed": True})

            handled = await asyncio.wait_for(
                run_task_worker(
                    recovery,
                    tasks,
                    process,
                    worker_id="replacement",
                    query=query,
                    max_tasks=1,
                    poll_interval_s=0.01,
                ),
                15,
            )
            assert handled == 1
            held = await tasks.load_task(governed.id)
            fresh = await tasks.load_task(ordinary.id)
            if scope.startswith("matching"):
                assert held.status is TaskStatus.COMPLETED and len(handler.proposals) == 1
                assert fresh.status is TaskStatus.PENDING
            else:
                assert not handler.proposals, (scope, held.status, fresh.status)
                assert await tasks.load_work_attempt_admission(admission.admission_id) == admission
                assert fresh.status is TaskStatus.COMPLETED
        finally:
            await recovery.aclose()
            await source.aclose()
            if backend == "sqlite":
                await tasks.close()
                await sessions.close()

    asyncio.run(scenario())
