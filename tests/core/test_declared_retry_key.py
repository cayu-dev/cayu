"""A task type that declares a retry key gives the same input one task, whoever creates it."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError

from cayu import CayuApp
from cayu.cli._control_plane_actions import _mutation_result
from cayu.storage.migrations import SchemaMode
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskCreationDefaults,
    TaskCreationOperation,
    TaskQuery,
    TaskStatus,
    TaskStore,
    TaskTypeSpec,
    create_task_once,
    task_create_for,
)
from cayu.tasks.operations import creation_operation_digest, task_replay_source
from cayu.tasks.outbox import TaskOutbox, TaskOutboxEntry, drain_task_outbox, task_outbox_row
from cayu.tasks.retry_budgets import TaskEventAlreadyCompleted, TaskRetryKeyHeld

DAY = {"day": "monday"}


class _Case:
    """One application, its API and one declared type, under names no other test uses."""

    def __init__(
        self, app: CayuApp, store: TaskStore, client: httpx.AsyncClient, spec: TaskTypeSpec
    ) -> None:
        self.app, self.store, self.client, self.spec = app, store, client, spec

    async def create(self, operation: str, day: object = "monday") -> tuple[str, bool]:
        answer = await self.client.post(
            "/api/tasks",
            json={
                "operation_id": f"{self.spec.name}:{operation}",
                "type": self.spec.name,
                "input": {"day": day},
            },
        )
        assert answer.status_code == 200, answer.text
        return answer.json()["task_id"], answer.json()["created"]

    async def finish(self, *, fail: bool = False) -> None:
        task = await self.store.claim_task("worker", TaskQuery(type=self.spec.name))
        assert task is not None
        lease = {"worker_id": "worker", "lease_expires_at": task.lease_expires_at}
        if fail:
            await self.store.fail_task(task.id, {"message": "no"}, **lease)
        else:
            await self.store.complete_task(task.id, {}, **lease)

    async def count(self) -> int:
        return len(await self.store.list_tasks(TaskQuery(type=self.spec.name)))


def _digest(name: str = "digest") -> TaskTypeSpec:
    return TaskTypeSpec(
        name=name,
        input_schema={
            "type": "object",
            "properties": {"day": {"type": ["string", "integer", "null"]}},
        },
        creation=TaskCreationDefaults(retry_key=f"{name}-", retry_key_input="day"),
    )


@asynccontextmanager
async def _opened(store: TaskStore) -> AsyncIterator[_Case]:
    from cayu.server import ServerConfig, create_server

    spec = _digest(f"digest-{uuid4().hex}")
    app = CayuApp(task_store=store, enable_logging=False)
    app.register_task_type(spec)
    server = create_server(app, config=ServerConfig.local_development())
    transport = httpx.ASGITransport(app=server)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            yield _Case(app, store, client, spec)
    finally:
        await app.aclose()


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def case(request, tmp_path) -> Callable[[], AbstractAsyncContextManager[_Case]]:
    dsn = request.getfixturevalue("postgres_dsn") if request.param == "postgres" else None

    def opened():
        if request.param == "memory":
            return _opened(InMemoryTaskStore())
        if request.param == "sqlite":
            return _opened(SQLiteTaskStore(tmp_path / "tasks.sqlite"))
        from cayu.storage.tasks_postgres import PostgresTaskStore

        return _opened(PostgresTaskStore(dsn, schema_mode=SchemaMode.CREATE))

    return opened


def test_the_same_input_is_one_task_for_every_operation(case) -> None:
    async def scenario() -> None:
        async with case() as it:
            first, created = await it.create("one")
            assert created is True
            # Queued, and then completed: another operation gets the same task.
            assert await it.create("two") == (first, False)
            await it.finish()
            assert await it.create("two") == (first, False)
            assert await it.create("three") == (first, False)
            # An operation retried is told it made its task, as the first time.
            assert await it.create("one") == (first, True)
            other, created = await it.create("four", day=7)
            assert created and other != first
            state = await it.store.load_task_retry_key(f"{it.spec.name}-monday")
            assert state.attempts == 1 and state.budget.max_attempts == 1
            assert await it.count() == 2

    asyncio.run(scenario())


def test_the_route_and_the_applications_own_call_share_the_task(case) -> None:
    async def scenario() -> None:
        async with case() as it:
            made, _ = await it.create("one")
            once = await create_task_once(it.store, task_create_for(it.spec, DAY))
            assert once.task is not None and (once.task.id, once.created) == (made, False)

            queued = await create_task_once(it.store, task_create_for(it.spec, {"day": 2}))
            assert queued.created and queued.task is not None
            assert await it.create("two", day=2) == (queued.task.id, False)

    asyncio.run(scenario())


def test_a_plain_create_task_of_the_type_takes_one_task_at_a_time_too(case) -> None:
    async def scenario() -> None:
        async with case() as it:
            request = task_create_for(it.spec, DAY)
            first = await it.store.create_task(request)
            with pytest.raises(TaskRetryKeyHeld, match=first.id):
                await it.store.create_task(request)
            await it.finish(fail=True)
            second = await it.store.create_task(request)
            assert second.id != first.id
            await it.finish()
            with pytest.raises(TaskEventAlreadyCompleted):
                await it.store.create_task(request)
            assert await it.count() == 2

    asyncio.run(scenario())


def test_a_task_queued_with_the_applications_rows_takes_one_at_a_time_too(case) -> None:
    class Rows(TaskOutbox):
        def __init__(self, requests) -> None:
            self.rows = [TaskOutboxEntry(**task_outbox_row(request)) for request in requests]

        async def read(self, limit):
            return self.rows[:limit]

        async def remove(self, ids) -> None:
            self.rows = [row for row in self.rows if row.id not in ids]

    async def scenario() -> None:
        async with case() as opened:
            outbox = Rows([task_create_for(opened.spec, DAY) for _ in range(2)])
            first, second = [row.id for row in outbox.rows]
            # A drain of an earlier release parses the same rows, and so loses none.
            for row in outbox.rows:
                TaskCreate.model_validate_json(row.request_json)
            drained = await drain_task_outbox(opened.store, outbox)
            assert drained.created == (first,) and outbox.rows == []
            [refused] = drained.refused
            # Which task the input has, for whoever reads why this row made none.
            assert refused.id == second and first in refused.reason
            assert await opened.count() == 1
            task = await opened.store.load_task(first)
            assert task is not None and task.metadata == {}

    asyncio.run(scenario())


def test_a_replay_source_read_before_the_key_was_declared_makes_no_task(case) -> None:
    async def scenario() -> None:
        async with case() as it:
            # Attempts are left, so the key alone would admit another task.
            once = await create_task_once(it.store, task_create_for(it.spec, DAY), attempts=3)
            await it.finish(fail=True)
            assert once.task is not None
            failed = await it.store.load_task(once.task.id)
            assert failed is not None
            answer = await it.client.post(
                f"/api/tasks/{failed.id}/replay",
                json={
                    "operation_id": f"{it.spec.name}:replay",
                    "type": it.spec.name,
                    "source": task_replay_source(failed).model_dump(mode="json"),
                },
            )
            assert answer.status_code == 409, answer.text
            assert answer.json()["detail"]["code"] == "task_creation_conflict"
            assert await it.count() == 1

    asyncio.run(scenario())


def test_an_events_completed_key_is_still_refused_for_a_type_without_one(tmp_path) -> None:
    async def scenario() -> None:
        async with _opened(SQLiteTaskStore(tmp_path / "tasks.sqlite")) as it:
            plain = TaskTypeSpec(name="report", input_schema={"type": "object"})
            it.app.register_task_type(plain)

            async def post(operation: str) -> httpx.Response:
                body = {"operation_id": operation, "type": "report", "input": {"event_id": "e1"}}
                return await it.client.post("/api/tasks", json=body)

            assert (await post("one")).json()["created"] is True
            task = await it.store.claim_task("worker", TaskQuery(type="report"))
            assert task is not None
            await it.store.complete_task(
                task.id, {}, worker_id="worker", lease_expires_at=task.lease_expires_at
            )
            refused = await post("two")
            assert refused.status_code == 422, refused.text
            assert refused.json()["detail"]["code"] == "task_creation_invalid"

    asyncio.run(scenario())


def test_a_failed_only_attempt_keeps_the_key(case) -> None:
    async def scenario() -> None:
        async with case() as it:
            made, _ = await it.create("one")
            await it.finish(fail=True)
            assert await it.create("two") == (made, False)
            assert (await it.store.load_task(made)).status is TaskStatus.FAILED

    asyncio.run(scenario())


def test_the_budget_the_application_fixed_allows_one_task_at_a_time(case) -> None:
    async def scenario() -> None:
        async with case() as it:
            request = task_create_for(it.spec, DAY)
            first = await create_task_once(it.store, request, attempts=3)
            assert first.task is not None
            assert await it.create("one") == (first.task.id, False)
            await it.finish(fail=True)

            # The failed attempt freed the key. Whoever asks next, one task takes it.
            answers = await asyncio.gather(*(it.create(f"race-{i}") for i in range(4)))
            [second] = {task_id for task_id, _ in answers}
            assert second != first.task.id
            assert sorted(created for _, created in answers) == [False, False, False, True]
            once = await create_task_once(it.store, request, attempts=3)
            assert once.task is not None and (once.task.id, once.created) == (second, False)
            assert once.key is not None and once.key.attempts == 2

    asyncio.run(scenario())


def test_an_application_call_that_read_the_key_too_early_still_makes_no_second_task(
    case, monkeypatch
) -> None:
    async def scenario() -> None:
        async with case() as it:
            request = task_create_for(it.spec, DAY)
            await create_task_once(it.store, request, attempts=3)
            await it.finish(fail=True)
            load, made = it.store.load_task_retry_key, []

            async def then_the_route_creates(key):
                state = await load(key)
                if not made:
                    made.append(await it.create("between"))
                return state

            monkeypatch.setattr(it.store, "load_task_retry_key", then_the_route_creates)
            once = await create_task_once(it.store, request, attempts=3)
            [(task_id, created)] = made
            assert created and once.task is not None
            assert (once.task.id, once.created) == (task_id, False)
            assert await it.count() == 2

    asyncio.run(scenario())


def test_what_a_declared_retry_key_rules_out() -> None:
    async def scenario() -> None:
        async with _opened(InMemoryTaskStore()) as it:
            made, _ = await it.create("one")
            offer = (await it.client.get(f"/api/tasks/{made}/replay")).json()
            assert (offer["available"], offer["unavailable_reason"]) == (
                False,
                "one_task_per_retry_key",
            )
            node = {"key": "a", "type": it.spec.name, "input": DAY}
            graph = await it.client.post(
                "/api/task-graphs", json={"operation_id": "g", "nodes": [node]}
            )
            assert graph.status_code == 422
            assert graph.json()["detail"]["code"] == "task_graph_retry_key_unsupported"
            body = {"operation_id": "none", "type": it.spec.name, "input": {"day": None}}
            assert (await it.client.post("/api/tasks", json=body)).status_code == 422

    asyncio.run(scenario())
    with pytest.raises(ValueError, match="'day' must be a nonempty string or an integer: .* retry"):
        task_create_for(_digest(), {})
    for fields in ({"retry_key_input": "day"}, {"retry_key": ""}, {"retry_key": "x" * 5000}):
        with pytest.raises(ValidationError):
            TaskCreationDefaults(**fields)


def test_a_declaration_without_a_retry_key_keeps_its_digest() -> None:
    spec = TaskTypeSpec(
        name="audit",
        input_schema={"type": "object"},
        creation=TaskCreationDefaults(title="Audit", concurrency_key="audits"),
    )
    assert spec.creation is not None
    assert set(spec.creation.model_dump(mode="json")) == {
        "title",
        "concurrency_key",
        "concurrency_key_input",
        "restartable",
        "max_restarts",
    }
    # Receipts kept from before the retry key was added are compared with this.
    digest = creation_operation_digest(
        TaskCreate(task_id="audit-1", type="audit", input={"a": 1}),
        TaskCreationOperation(operation_id="one", declaration=spec),
    )
    assert digest == "e200eed98badfd384508498435ec1fb6654e07a0628b1fec64b0c62e07f35a49"


def test_the_cli_says_whether_it_made_the_task() -> None:
    args = SimpleNamespace(command="task", task_command="create")
    answer = {"task_id": "t", "created": False}
    assert _mutation_result(args, {}, answer) == answer
    # An older Agent doesn't say.
    assert _mutation_result(args, {}, {"task_id": "t"}) == {"task_id": "t"}
