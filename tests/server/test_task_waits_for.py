"""A waiting task names the task it waits for: on the server, to a member and in the CLI."""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi import FastAPI
from fastapi.testclient import TestClient
from tests.core.test_resource_execution_access import Policy
from tests.server.server_test_support import _LOCAL_SERVER_CONFIG

from cayu import CayuApp
from cayu.cli import main
from cayu.server import create_server
from cayu.server.resource_access import create_resource_router
from cayu.storage import SQLiteTaskStore
from cayu.tasks._concurrency_keys import session_concurrency_key
from cayu.tasks.creation import TaskCreate
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.queries import TaskQuery
from cayu.tasks.store import TaskStore
from cayu.vaults.redaction import SecretRedactor

_KEY = session_concurrency_key("session")


async def _queue(store: TaskStore, *, first_labels: dict[str, str] | None = None) -> None:
    for name, queue, labels in (
        ("first", "other-queue", first_labels or {"organization": "acme"}),
        ("second", "queue", {"organization": "acme"}),
    ):
        await store.create_task(
            TaskCreate(task_id=name, type=queue, concurrency_key=_KEY, labels=labels)
        )


def test_the_task_detail_names_what_it_waits_for() -> None:
    store = InMemoryTaskStore()
    asyncio.run(_queue(store))
    client = TestClient(create_server(CayuApp(task_store=store), config=_LOCAL_SERVER_CONFIG))

    assert client.get("/api/tasks/first").json()["waits_for"] is None
    assert client.get("/api/tasks/second").json()["waits_for"] == {
        "id": "first",
        "type": "other-queue",
        "status": "pending",
        "worker_id": None,
    }

    assert asyncio.run(store.claim_task("worker-a", TaskQuery(type="other-queue"))) is not None
    waits_for = client.get("/api/tasks/second").json()["waits_for"]
    assert (waits_for["status"], waits_for["worker_id"]) == ("claimed", "worker-a")


def test_a_secret_in_what_it_names_is_hidden() -> None:
    store = InMemoryTaskStore()
    asyncio.run(_queue(store))
    app = CayuApp(task_store=store, secret_redactor=SecretRedactor("other-queue"))
    client = TestClient(create_server(app, config=_LOCAL_SERVER_CONFIG))

    waits_for = client.get("/api/tasks/second").json()["waits_for"]
    assert waits_for["id"] == "first"
    assert "other-queue" not in waits_for["type"]


@pytest.mark.parametrize("organization", ["acme", "other"])
def test_a_member_is_only_told_of_a_task_they_may_read(organization) -> None:
    app = CayuApp(resource_access_policy=Policy(), task_store=InMemoryTaskStore())
    asyncio.run(_queue(app.task_store, first_labels={"organization": organization}))

    async def authenticate(_request):
        return "alice"

    server = FastAPI()
    server.include_router(create_resource_router(app, authenticate=authenticate))
    client = TestClient(server)

    answer = client.get("/resources/tasks/second/blocking")
    assert answer.status_code == 200
    if organization == "acme":
        assert answer.json()["id"] == "first"
    else:
        assert answer.json() is None
        # The same answer as for a task that doesn't exist.
        assert client.get("/resources/tasks/first/blocking").status_code == 404
    assert client.get("/resources/tasks/missing/blocking").status_code == 404


def test_task_show_says_it(tmp_path, capsys) -> None:
    path = tmp_path / "tasks.sqlite"

    async def seed() -> None:
        store = SQLiteTaskStore(path)
        try:
            await _queue(store)
            assert await store.claim_task("worker-a", TaskQuery(type="other-queue")) is not None
        finally:
            await store.close()

    asyncio.run(seed())

    assert main(["task", "show", "second", "--sqlite", str(path)]) == 0
    printed = capsys.readouterr().out
    assert "Waits for: task first, claimed by worker worker-a, in queue other-queue" in printed
    assert main(["task", "show", "first", "--sqlite", str(path)]) == 0
    assert "Waits for" not in capsys.readouterr().out
    assert main(["task", "show", "second", "--sqlite", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["task"]["waits_for"] == {
        "id": "first",
        "type": "other-queue",
        "status": "claimed",
        "worker_id": "worker-a",
    }
