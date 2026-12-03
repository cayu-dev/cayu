"""The ordinary task worker runs contracted tasks with the handlers the app registered."""

import asyncio

from tests.core.test_completion_result_resolvers import _Resolver
from tests.core.test_completion_verifier_adapters import (
    RecordingVerifier,
    _accepted_decision,
    _contract,
    _rejected_decision,
)
from tests.core.test_verified_task_worker import _StaticHandler
from tests.core.test_verified_work_contracts import _RecordingProvider, _task_result

from cayu import AgentSpec, CayuApp
from cayu.sessions import InMemorySessionStore
from cayu.tasks import (
    CompletionContinuationPolicy,
    InMemoryTaskStore,
    Task,
    TaskCreate,
    TaskStatus,
    run_task_worker,
)
from cayu.tasks.contracts import CompletionRejectionAction


class _RejectFirst(RecordingVerifier):
    async def verify(self, request):
        self.requests.append(request)
        return _rejected_decision() if request.attempt.ordinal == 1 else _accepted_decision()


async def _app() -> tuple[CayuApp, InMemoryTaskStore, _RecordingProvider]:
    tasks = InMemoryTaskStore()
    app = CayuApp(session_store=InMemorySessionStore(), task_store=tasks, enable_logging=False)
    provider = _RecordingProvider()
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
    return app, tasks, provider


async def _run(
    app: CayuApp, tasks: InMemoryTaskStore, ordinary: list[Task], lease_seconds: int = 300
) -> int:
    async def handle(_app: CayuApp, task: Task, _worker_id: str) -> None:
        ordinary.append(task)
        await tasks.complete_task(
            task.id, {"done": True}, worker_id="worker", lease_expires_at=task.lease_expires_at
        )

    return await asyncio.wait_for(
        run_task_worker(
            app,
            tasks,
            handle,
            worker_id="worker",
            poll_interval_s=0.01,
            max_tasks=1,
            lease_seconds=lease_seconds,
        ),
        20,
    )


def test_a_registered_contract_task_is_rejected_then_completed_by_the_task_worker() -> None:
    async def scenario() -> None:
        app, tasks, provider = await _app()
        contract = _contract(
            continuation_policy=CompletionContinuationPolicy(
                rejection_action=CompletionRejectionAction.CONTINUE,
                max_attempts=3,
                max_repeated_gap_count=3,
            )
        )
        await tasks.publish_work_contract(contract)
        task = await tasks.create_task(
            TaskCreate(task_id="bid", type="bid", work_contract=contract.reference())
        )
        verifier = _RejectFirst(_accepted_decision())
        app.register_completion_verifier(contract.verifier, verifier)
        app.register_completion_result_resolver(contract.result_resolver, _Resolver(_task_result()))
        handler = _StaticHandler()
        app.register_verified_task_handler(contract.contract_id, handler)
        ordinary: list[Task] = []
        try:
            assert await _run(app, tasks, ordinary) == 1
            done = await tasks.load_task(task.id)
        finally:
            await app.aclose()

        assert done is not None and done.status is TaskStatus.COMPLETED
        assert done.result == _task_result()
        assert [request.attempt.ordinal for request in verifier.requests] == [1, 2]
        assert len(provider.requests) == 2
        assert len(handler.preparations) == 1 and len(handler.proposals) == 2
        assert ordinary == []

    asyncio.run(scenario())


def test_a_contract_task_without_a_registered_handler_stays_parked() -> None:
    async def scenario() -> None:
        app, tasks, provider = await _app()
        contract = _contract()
        await tasks.publish_work_contract(contract)
        handler = _StaticHandler()
        app.register_verified_task_handler("other-contract", handler)
        task = await tasks.create_task(
            TaskCreate(task_id="bid", type="bid", work_contract=contract.reference())
        )
        ordinary: list[Task] = []
        try:
            assert await _run(app, tasks, ordinary) == 1
            held = await tasks.load_task(task.id)
        finally:
            await app.aclose()

        assert held is not None and held.status is TaskStatus.NEEDS_ATTENTION
        assert held.status_reason == "verified_work_contract_runner_required"
        assert handler.preparations == [] and provider.requests == [] and ordinary == []

    asyncio.run(scenario())


def test_plain_tasks_still_go_to_the_ordinary_handler_with_a_short_lease() -> None:
    async def scenario() -> None:
        app, tasks, provider = await _app()
        contract = _contract()
        handler = _StaticHandler()
        app.register_verified_task_handler(contract.contract_id, handler)
        task = await tasks.create_task(TaskCreate(task_id="plain", type="plain"))
        ordinary: list[Task] = []
        try:
            # A lease no longer than the verified worker's default callback timeout.
            assert await _run(app, tasks, ordinary, lease_seconds=30) == 1
            done = await tasks.load_task(task.id)
        finally:
            await app.aclose()

        assert [item.id for item in ordinary] == [task.id]
        assert done is not None and done.status is TaskStatus.COMPLETED
        assert done.result == {"done": True}
        assert handler.preparations == [] and provider.requests == []

    asyncio.run(scenario())


def test_recovery_reads_past_a_skipped_candidate_in_one_pass() -> None:
    """A skipped candidate (another contract, or not yet due) never hides a later one."""

    from cayu.runtime._durable_worker_loop import DurableWorkerStep
    from cayu.verification.verified_task_worker import registered_verified_task_worker

    async def scenario() -> None:
        app, tasks, _provider = await _app()
        app.register_verified_task_handler("some-contract", _StaticHandler())
        worker = registered_verified_task_worker(
            app, tasks, worker_id="worker", query=None, lease_seconds=300, poll_interval_s=0.01
        )
        assert worker is not None
        candidates = iter([("a1", None), ("a2", DurableWorkerStep(handled=1, activity=True))])

        async def discover() -> DurableWorkerStep | None:
            admission_id, step = next(candidates)
            worker._recovery_cursor = admission_id
            return step

        worker._discover_unfinished_attempt = discover
        try:
            assert await worker._recover_one() == 1
        finally:
            await worker.aclose()
            await app.aclose()

    asyncio.run(scenario())
