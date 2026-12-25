"""`cayu task delete` through a running server and an Agent, and the route it calls."""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from cayu import CayuApp
from cayu.cli import main
from cayu.server import ServerConfig, create_server
from cayu.tasks import InMemoryTaskStepStore, InMemoryTaskStore, TaskCreate

SERVER = ("--server-url", "http://127.0.0.1:8000")


@pytest.fixture
def served(monkeypatch):
    from cayu.cli import _cloud_agent_api
    from cayu.cli._cloud_agent_api import CayuApi

    store = InMemoryTaskStore()
    steps = InMemoryTaskStepStore()

    async def seed() -> None:
        for task_id in ("done-1", "done-2", "queued"):
            await store.create_task(
                TaskCreate(type="report", task_id=task_id, retry_key=f"key-{task_id}")
            )
            await steps.save_step(task_id, "one", {})
        await store.cancel_task("done-1")
        await store.cancel_task("done-2")

    asyncio.run(seed())
    app = CayuApp(task_store=store, task_step_store=steps, enable_logging=False)
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        original = CayuApi.__init__

        def through_test_client(self, base_url, *args, **kwargs):
            kwargs["http"] = client
            original(self, "http://testserver", *args, **kwargs)

        monkeypatch.setattr(CayuApi, "__init__", through_test_client)
        monkeypatch.setattr(
            _cloud_agent_api,
            "open_cloud_agent_api",
            lambda application, **kwargs: CayuApi("http://cloud.invalid"),
        )
        yield client, store, steps


def _delete(capsys, *arguments: str, code: int = 0) -> dict:
    assert main(["task", "delete", *arguments, "--json"]) == code
    return json.loads(capsys.readouterr().out)


def test_delete_through_a_server_and_an_agent(served, capsys) -> None:
    _client, store, steps = served
    result = _delete(capsys, "done-1", *SERVER)["result"]
    assert result == {"task_id": "done-1", "deleted_task_ids": ["done-1"]}
    assert asyncio.run(store.load_task("done-1")) is None
    assert asyncio.run(steps.load_step("done-1", "one")) is None
    assert asyncio.run(store.load_task_retry_key("key-done-1")) is not None

    _delete(capsys, "done-2", "--application", "invoices", "--allow-repeat")
    assert asyncio.run(store.load_task_retry_key("key-done-2")) is None

    assert _delete(capsys, "done-1", *SERVER, code=1)["error"]["status_code"] == 404
    refused = _delete(capsys, "queued", *SERVER, code=1)["error"]
    assert refused["status_code"] == 409 and "hasn't finished" in refused["detail"]
    assert asyncio.run(steps.load_step("queued", "one")) is not None


def test_the_route_answers_as_documented(served) -> None:
    client, _store, _steps = served
    assert client.post("/api/tasks/none/delete").status_code == 404
    assert client.post("/api/tasks/queued/delete").status_code == 409
    assert client.post("/api/tasks/done-1/delete", json={"force": True}).status_code == 422
    done = client.post("/api/tasks/done-1/delete")
    assert done.json() == {"id": "done-1", "deleted_task_ids": ["done-1"]}
