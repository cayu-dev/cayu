"""Creation fields a declared task type gives every task of that type."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from cayu import CayuApp
from cayu.storage.migrations import SchemaMode
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskCreationConflict,
    TaskCreationDefaults,
    TaskCreationOperation,
    TaskQuery,
    TaskRecurrence,
    TaskSeries,
    TaskTypeSpec,
    task_create_for,
)
from cayu.tasks.operations import task_replay_source

AUDIT = TaskTypeSpec(
    name="site-audit",
    agent_name=None,
    input_schema={
        "type": "object",
        "properties": {"site": {"type": ["string", "integer", "boolean", "null"]}},
    },
    creation=TaskCreationDefaults(
        title="Site audit",
        concurrency_key="audit-",
        concurrency_key_input="site",
        restartable=True,
        max_restarts=1,
    ),
)


def _fields(task) -> tuple:
    return (task.title, task.concurrency_key, task.restartable, task.max_restarts)


EXPECTED = ("Site audit", "audit-docs", True, 1)


def test_a_declaration_without_defaults_keeps_its_json() -> None:
    spec = TaskTypeSpec(name="report", input_schema={"type": "object"})
    assert "creation" not in spec.model_dump(mode="json")
    assert _fields(task_create_for(spec, {})) == (None, None, False, None)


@pytest.mark.parametrize(
    "fields",
    [
        {"concurrency_key_input": "site"},
        {"concurrency_key": "has space"},
        {"concurrency_key": ""},
        {"max_restarts": 1},
        {"title": " "},
        {"priority": 1},
    ],
)
def test_invalid_defaults_are_refused(fields: dict) -> None:
    with pytest.raises(ValidationError):
        TaskCreationDefaults(**fields)


def test_the_applications_own_code_gets_the_declared_fields() -> None:
    request = task_create_for(AUDIT, {"site": "docs"}, task_id="audit-1")
    assert (request.task_id, request.type) == ("audit-1", "site-audit")
    assert _fields(request) == EXPECTED
    assert task_create_for(AUDIT, {"site": 7}).concurrency_key == "audit-7"
    fixed = AUDIT.model_copy(update={"creation": TaskCreationDefaults(concurrency_key="audits")})
    assert task_create_for(fixed, {}).concurrency_key == "audits"


@pytest.mark.parametrize(
    "task_input", [{}, *({"site": site} for site in (None, True, "", "two words", "x" * 300))]
)
def test_input_that_cannot_complete_the_key_is_refused_without_its_value(task_input) -> None:
    with pytest.raises(ValueError, match="'site'") as refused:
        task_create_for(AUDIT, task_input)
    assert "two words" not in str(refused.value)


def test_input_must_match_the_declared_schema() -> None:
    with pytest.raises(ValueError, match="declared schema"):
        task_create_for(AUDIT, {"site": ["docs"]})


def test_a_series_template_carries_the_declared_fields() -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        state = await store.save_task_series(
            TaskSeries(
                series_id="audit-docs",
                recurrence=TaskRecurrence(every_seconds=3600, start_at=datetime.now(UTC)),
                task=task_create_for(AUDIT, {"site": "docs"}),
            )
        )
        assert state.next_task_id is not None
        queued = await store.load_task(state.next_task_id)
        assert queued is not None and _fields(queued) == EXPECTED

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_exact_creation_and_replay_apply_the_declared_fields(backend, tmp_path, request) -> None:
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario() -> None:
        from cayu.storage.tasks_postgres import PostgresTaskStore

        store = (
            InMemoryTaskStore()
            if backend == "memory"
            else SQLiteTaskStore(tmp_path / "tasks.sqlite")
            if backend == "sqlite"
            else PostgresTaskStore(dsn, schema_mode=SchemaMode.CREATE)
        )
        app = CayuApp(task_store=store, enable_logging=False)
        app.register_task_type(AUDIT)
        operation = TaskCreationOperation(operation_id="one", declaration=AUDIT)
        plain = TaskCreate(task_id="first", type="site-audit", input={"site": "docs"})
        first = await app.create_task_operation(plain, operation)
        assert _fields(first) == EXPECTED
        # The same operation returns the same task, read back from the store.
        assert _fields(await app.create_task_operation(plain, operation)) == EXPECTED

        # Only the declaration sets these fields, never the request.
        for extra in ({"concurrency_key": "other"}, {"restartable": True}):
            with pytest.raises(ValueError, match="fresh ordinary root task"):
                await app.create_task_operation(
                    TaskCreate(
                        task_id="own-fields", type="site-audit", input={"site": "docs"}, **extra
                    ),
                    operation,
                )
        with pytest.raises(ValueError, match="'site'"):
            await app.create_task_operation(
                TaskCreate(task_id="no-site", type="site-audit"), operation
            )
        assert await store.load_task("no-site") is None

        # A replay's key comes from its source's stored input.
        replayed = await app.create_task_operation(
            TaskCreate(task_id="second", type="site-audit"),
            TaskCreationOperation(
                operation_id="two", declaration=AUDIT, replay_source=task_replay_source(first)
            ),
        )
        assert replayed.input == {"site": "docs"}
        assert _fields(replayed) == EXPECTED

        # Both hold one key, so the second waits for the first.
        assert await store.claim_task("worker", TaskQuery(type="site-audit")) is not None
        assert await store.claim_task("worker", TaskQuery(type="site-audit")) is None
        await app.aclose()

    asyncio.run(scenario())


def test_changed_defaults_are_a_changed_declaration() -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        app = CayuApp(task_store=store, enable_logging=False)
        app.register_task_type(AUDIT)
        changed = AUDIT.model_copy(update={"creation": None})
        with pytest.raises(TaskCreationConflict):
            await app.create_task_operation(
                TaskCreate(task_id="first", type="site-audit", input={"site": "docs"}),
                TaskCreationOperation(operation_id="one", declaration=changed),
            )
        await app.aclose()

    asyncio.run(scenario())


def test_the_routes_apply_the_declared_fields() -> None:
    from fastapi.testclient import TestClient

    from cayu.server import ServerConfig, create_server

    store = InMemoryTaskStore()
    app = CayuApp(task_store=store, enable_logging=False)
    app.register_task_type(AUDIT)

    def load(task_id: str):
        return asyncio.run(store.load_task(task_id))

    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        catalog = client.get("/api/task-types").json()["task_types"]
        assert catalog[0]["creation"]["concurrency_key_input"] == "site"

        body = {"operation_id": "one", "type": "site-audit", "input": {"site": "docs"}}
        created = client.post("/api/tasks", json=body)
        assert created.status_code == 200, created.text
        task_id = created.json()["task_id"]
        assert _fields(load(task_id)) == EXPECTED
        source = client.get(f"/api/tasks/{task_id}/replay").json()
        assert source["available"] is True
        replay = client.post(
            f"/api/tasks/{task_id}/replay",
            json={"operation_id": "two", "type": "site-audit", "source": source["source"]},
        )
        assert _fields(load(replay.json()["task_id"])) == EXPECTED

        refused = client.post("/api/tasks", json={**body, "operation_id": "three", "input": {}})
        assert (refused.status_code, refused.json()["detail"]) == (
            422,
            {"code": "task_creation_invalid"},
        )

        # A graph member can't be restartable; it gets the title and the key.
        node = {"key": "docs", "type": "site-audit", "input": {"site": "docs"}}
        graph = client.post("/api/task-graphs", json={"operation_id": "g1", "nodes": [node]})
        assert graph.status_code == 200, graph.text
        member = load(graph.json()["task_ids"]["docs"])
        assert _fields(member) == ("Site audit", "audit-docs", False, None)
        invalid = client.post(
            "/api/task-graphs", json={"operation_id": "g2", "nodes": [{**node, "input": {}}]}
        )
        assert (invalid.status_code, invalid.json()["detail"]) == (
            422,
            {"code": "task_graph_input_invalid"},
        )


def test_a_stored_task_whose_input_cannot_make_the_key_is_not_offered_for_replay() -> None:
    from fastapi.testclient import TestClient

    from cayu.server import ServerConfig, create_server

    store = InMemoryTaskStore()
    app = CayuApp(task_store=store, enable_logging=False)
    app.register_task_type(AUDIT)
    asyncio.run(store.create_task(TaskCreate(task_id="by-hand", type="site-audit")))
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        offer = client.get("/api/tasks/by-hand/replay").json()
    assert (offer["available"], offer["unavailable_reason"]) == (False, "input_invalid")
