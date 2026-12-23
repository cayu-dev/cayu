"""Task types the library handles itself, and the proof that something runs them."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from tests.core.test_outside_content import Model

from cayu import AgentSpec, CayuApp
from cayu.releases import ReleaseIdentity
from cayu.sessions.invocation import TaskExecutionSource
from cayu.sessions.memory import InMemorySessionStore
from cayu.tasks import run_task_worker, run_task_worker_until_idle
from cayu.tasks._own_tasks import handle_task_type, own_tasks_run, probe_as_receiver
from cayu.tasks.creation import TaskCreate, task_create_with_execution_source
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import TaskStatus
from cayu.tasks.worker import complete_managed_task, fail_managed_task
from cayu.tools.base import Tool, ToolContext, ToolResult, ToolSpec

KIND = "example.outside-event.v1"


def _app(store: InMemoryTaskStore, release: str | None, ran: list[str]) -> CayuApp:
    app = CayuApp(
        session_store=InMemorySessionStore(),
        task_store=store,
        release_identity=None if release is None else ReleaseIdentity(id=release),
        enable_logging=False,
    )

    async def handle(app: CayuApp, task: Any, worker_id: str) -> None:
        ran.append(task.id)
        await complete_managed_task(store, task, worker_id, {})

    handle_task_type(app, KIND, handle)
    return app


def _received() -> TaskCreate:
    request = TaskCreate(type=KIND, input={"delivery": 1})
    return task_create_with_execution_source(request, source=TaskExecutionSource.WEBHOOK)


async def _applications_handler(app: CayuApp, task: Any, worker_id: str) -> None:
    raise AssertionError(f"The application's handler got {task.type}.")


async def _work(app: CayuApp, query: TaskQuery | None = None) -> None:
    assert app.task_store is not None
    await run_task_worker_until_idle(
        app, app.task_store, _applications_handler, worker_id="w", query=query
    )


def test_a_worker_runs_the_librarys_own_type_whatever_handler_it_has() -> None:
    async def scenario() -> None:
        store, ran = InMemoryTaskStore(), []
        app = _app(store, None, ran)
        task = await app.create_task(_received())
        await _work(app)
        assert ran == [task.id]
        # Without a Release there is nothing to name a proof by, so none is queued.
        assert len(await store.list_tasks(TaskQuery())) == 1
        assert not await own_tasks_run(app, KIND)

    asyncio.run(scenario())


def test_a_release_with_a_worker_proves_it_and_another_release_does_not() -> None:
    async def scenario() -> None:
        store, ran = InMemoryTaskStore(), []
        web, worker = _app(store, "r1", ran), _app(store, "r1", ran)
        assert not await own_tasks_run(web, KIND)
        await _work(worker)
        await _work(worker)
        assert await own_tasks_run(web, KIND)
        [proof] = await store.list_tasks(TaskQuery())
        assert (proof.type, proof.status, ran) == (KIND, TaskStatus.COMPLETED, [])
        assert not await own_tasks_run(_app(store, "r2", ran), KIND)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "query", [TaskQuery(type="other"), TaskQuery(assigned_agent_name="desk")], ids=["type", "agent"]
)
def test_a_worker_that_claims_other_tasks_proves_nothing(query: TaskQuery) -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        app = _app(store, "r1", [])
        await _work(app, query)
        assert await store.list_tasks(TaskQuery()) == [] and not await own_tasks_run(app, KIND)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "query",
    [
        TaskQuery(has_work_contract=False),
        TaskQuery(status=TaskStatus.PENDING),
        TaskQuery(type=KIND),
    ],
    ids=["contract", "pending", "type"],
)
def test_a_query_that_still_claims_the_type_proves_it(query: TaskQuery) -> None:
    async def scenario() -> None:
        app = _app(InMemoryTaskStore(), "r1", [])
        await _work(app, query)
        assert await own_tasks_run(app, KIND)

    asyncio.run(scenario())


def test_a_probe_another_release_ran_proves_nothing_and_is_followed_by_another() -> None:
    async def scenario() -> None:
        store, ran = InMemoryTaskStore(), []
        old, web = _app(store, "r1", ran), _app(store, "r2", ran)
        await probe_as_receiver(web)
        await probe_as_receiver(web)
        assert len(await store.list_tasks(TaskQuery())) == 1
        # The draining worker takes the new Release's probe, and its handler isn't given it.
        await _work(old)
        assert ran == [] and not await own_tasks_run(web, KIND)
        assert await own_tasks_run(old, KIND)
        # Asking queued the next probe, and this time the Release's own worker answers.
        await _work(_app(store, "r2", ran))
        assert await own_tasks_run(web, KIND)

    asyncio.run(scenario())


def test_a_probe_never_reaches_an_application_that_does_not_know_its_type() -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        web = _app(store, "r2", [])
        await probe_as_receiver(web)
        # The previous Release, from before the type, and one of this Release without it.
        for release in ("r1", "r2"):
            other = CayuApp(
                session_store=InMemorySessionStore(),
                task_store=store,
                release_identity=ReleaseIdentity(id=release),
                enable_logging=False,
            )
            await _work(other)
            probes = await store.list_tasks(TaskQuery())
            assert {probe.status for probe in probes} == {TaskStatus.COMPLETED}
            assert not await own_tasks_run(web, KIND)
        await _work(_app(store, "r2", []))
        assert await own_tasks_run(web, KIND)

    asyncio.run(scenario())


@pytest.mark.parametrize("ended", ["cancelled", "failed"])
def test_a_probe_that_ended_otherwise_is_followed_by_another(ended: str) -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        app = _app(store, "r1", [])
        await probe_as_receiver(app)
        [probe] = await store.list_tasks(TaskQuery())
        if ended == "cancelled":
            await store.cancel_task(probe.id)
        else:
            claimed = await store.claim_task("lost", lease_seconds=60)
            assert claimed is not None
            await fail_managed_task(store, claimed, "lost", {"message": "down"})
        assert not await own_tasks_run(app, KIND)
        await _work(app)
        assert await own_tasks_run(app, KIND)

    asyncio.run(scenario())


def test_a_task_no_event_made_is_refused() -> None:
    async def scenario() -> None:
        store, ran = InMemoryTaskStore(), []
        app = _app(store, None, ran)
        forged = await app.create_task(TaskCreate(type=KIND, input={"delivery": 1}))
        await _work(app)
        task = await store.load_task(forged.id)
        assert task is not None and task.status is TaskStatus.FAILED and ran == []

    asyncio.run(scenario())


@pytest.mark.parametrize("argument", ["tools", "proposal_tools"])
def test_a_registered_tool_sets_the_application_up(argument: str) -> None:
    class Connector(Tool):
        spec = ToolSpec(
            name="send", description="Send.", input_schema={"type": "object", "properties": {}}
        )

        async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
            return ToolResult(content="Sent.")

    tool, seen = Connector(), []
    tool.on_registered = seen.append
    app = _app(InMemoryTaskStore(), None, [])
    app.register_provider(Model(), default=True)
    app.register_agent(AgentSpec(name="desk", model="m"), **{argument: [tool]})
    assert seen == [app]


def test_a_worker_in_this_process_counts_while_it_runs() -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        app, stop = _app(store, None, []), asyncio.Event()
        worker = asyncio.create_task(
            run_task_worker(app, store, _applications_handler, worker_id="w", stop=stop)
        )
        async with asyncio.timeout(10):
            while not await own_tasks_run(app, KIND):
                await asyncio.sleep(0.01)
        stop.set()
        await worker
        assert not await own_tasks_run(app, KIND)

    asyncio.run(scenario())
