"""A task's saved steps read through the API and `cayu task steps`."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any, cast

import pytest

from cayu import CayuApp
from cayu.cli import main
from cayu.tasks.creation import TaskCreate
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.step_reading import read_task_steps
from cayu.tasks.steps import InMemoryTaskStepStore, TaskStepStore, task_steps
from cayu.vaults import SecretRedactor

_SECRET = "sk-proj-" + "made-up-" + "A" * 40
_DAILY = "reports/daily@20260105T090000Z"


async def _save(store: TaskStepStore) -> str:
    """Two results, a finished claim and one whose effect is unknown; returns its token."""

    await store.save_step("review-1", "trial/1", {"score": 0.5, "error": "rate limited"})
    await store.save_step("review-1", "login", {"note": f"used {_SECRET}"})
    steps = task_steps(store, "review-1")
    await steps.act_once("send", lambda claim: {"id": "mail-1"}, data={"to": "a@example.com"})
    await steps.begin("refund", data={"key": _SECRET})
    claim = await steps.begin("pay", data={"amount": 3})
    assert claim is not None
    return claim.token


def test_a_page_lists_sizes_and_claims_but_no_results() -> None:
    async def scenario() -> None:
        store = InMemoryTaskStepStore()
        token = await _save(store)
        page = await read_task_steps(store, "review-1")
        results = {item.step: item.result_bytes for item in page.steps if item.claim is None}
        assert set(results) == {"login", "send", "trial/1"}
        assert results["send"] == len(b'{"id":"mail-1"}')
        claims = {item.step: item.claim for item in page.steps if item.claim is not None}
        assert claims["pay"].token == token and claims["pay"].data == {"amount": 3}
        assert {step: claim.result_saved for step, claim in claims.items()} == {
            "pay": False,
            "refund": False,
            "send": True,
        }
        assert page.next_after is None

        # Paging visits each stored step once, and a claim still finds a result off its page.
        seen, after = [], None
        while True:
            part = await read_task_steps(store, "review-1", after=after, limit=1)
            seen.extend(part.steps)
            after = part.next_after
            if after is None:
                break
        assert tuple(seen) == page.steps

    asyncio.run(scenario())


def test_a_claim_name_without_a_claim_record_is_listed_as_saved() -> None:
    async def scenario() -> None:
        store = InMemoryTaskStepStore()
        await store.save_step("review-1", "cayu:claim:odd", "text")
        [item] = (await read_task_steps(store, "review-1")).steps
        assert (item.step, item.claim, item.result_bytes) == ("cayu:claim:odd", None, 6)

    asyncio.run(scenario())


def test_the_task_api_serves_steps() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from cayu.cli._cloud_agent_api import CayuApi, CayuApiNotFound
    from cayu.cli._task_readers import ApiTaskReader
    from cayu.server import ServerConfig, create_server

    steps = InMemoryTaskStepStore()
    tasks = InMemoryTaskStore()
    app = CayuApp(
        enable_logging=False,
        task_store=tasks,
        task_step_store=steps,
        secret_redactor=SecretRedactor(_SECRET),
    )

    async def seed() -> str:
        for task_id in ("review-1", "quiet", _DAILY, "leaky"):
            await tasks.create_task(TaskCreate(task_id=task_id, type="review"))
        await steps.save_step("no-task", "left", 1)
        await steps.save_step(_DAILY, "send", 1)
        await steps.save_step("leaky", f"get {_SECRET}", 1)
        return await _save(steps)

    token = asyncio.run(seed())
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        body = client.get("/api/task-steps?task_id=review-1").json()
        assert _SECRET not in json.dumps(body)
        assert [item["claim"]["token"] for item in body["steps"] if item["step"] == "pay"] == [
            token
        ]
        one = client.get("/api/task-steps/result?task_id=review-1&step=trial%2F1")
        assert one.json()["result"] == {"score": 0.5, "error": "rate limited"}
        secret = client.get("/api/task-steps/result?task_id=review-1&step=login")
        assert secret.status_code == 200 and _SECRET not in secret.text
        assert client.get("/api/task-steps/result?task_id=review-1&step=missing").status_code == 404
        assert client.get("/api/task-steps?task_id=quiet").json()["steps"] == []
        for path in ("?task_id=no-task", "/result?task_id=no-task&step=left"):
            assert client.get(f"/api/task-steps{path}").status_code == 404
        assert client.get("/api/task-steps?task_id=review-1&limit=1001").status_code == 422
        reader = ApiTaskReader(CayuApi("http://testserver/", http=cast("Any", client)), source={})
        first = asyncio.run(reader.task_steps("review-1", limit=2))
        rest = asyncio.run(reader.task_steps("review-1", after=first["next_after"]))
        assert [*first["steps"], *rest["steps"]] == body["steps"]
        found: Any = asyncio.run(reader.task_step("review-1", "trial/1"))
        assert found["result"]["score"] == 0.5
        assert asyncio.run(reader.task_step("review-1", "missing")) is None

        with pytest.raises(ValueError, match="Task not found: no-task"):
            asyncio.run(reader.task_steps("no-task"))
        # The id of a series' occurrence can hold a slash.
        daily = asyncio.run(reader.task_steps(_DAILY))
        assert [item["step"] for item in daily["steps"]] == ["send"]
        sent: Any = asyncio.run(reader.task_step(_DAILY, "send"))
        assert sent["result"] == 1
        # A name with a secret in it can't be shown, nor masked and still be found.
        for path in ("", "/result"):
            query = {"task_id": "leaky", "step": f"get {_SECRET}"}
            refused = client.get(f"/api/task-steps{path}", params=query)
            assert refused.status_code == 409 and _SECRET not in refused.text

    bare = CayuApp(enable_logging=False, task_store=tasks)
    with TestClient(create_server(bare, config=ServerConfig.local_development())) as client:
        for path in ("?task_id=review-1", "/result?task_id=review-1&step=trial%2F1"):
            answer = client.get(f"/api/task-steps{path}")
            assert answer.status_code == 404
            assert answer.json()["detail"] == "Task step store is not configured."
        reader = ApiTaskReader(CayuApi("http://testserver/", http=cast("Any", client)), source={})
        for read in (reader.task_steps("review-1"), reader.task_step("review-1", "login")):
            with pytest.raises(CayuApiNotFound, match="step store is not configured"):
                asyncio.run(read)


@pytest.fixture
def database(tmp_path: Path) -> Path:
    from cayu.storage import SQLiteTaskStepStore, SQLiteTaskStore

    path = tmp_path / "cayu.db"

    async def seed() -> None:
        tasks, steps = SQLiteTaskStore(path), SQLiteTaskStepStore(path)
        try:
            await tasks.create_task(TaskCreate(task_id="review-1", type="review"))
            await _save(steps)
        finally:
            await steps.close()
            await tasks.close()

    asyncio.run(seed())
    return path


def test_task_steps_reads_a_local_store(database: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def run(*arguments: str, code: int = 0) -> str:
        assert main(["task", "steps", "review-1", "--sqlite", str(database), *arguments]) == code
        captured = capsys.readouterr()
        return captured.out if code == 0 else captured.err

    table = run()
    assert _SECRET not in table
    assert "trial/1" in table and "result_bytes" in table
    assert "Claims" in table and '{"amount": 3}' in table
    listed = json.loads(run("--json"))
    assert _SECRET not in json.dumps(listed)
    [pay] = [item for item in listed["steps"] if item["step"] == "pay"]
    assert pay["claim"]["result_saved"] is False
    assert pay["claim"]["token"] in table

    assert "rate limited" in run("--step", "trial/1")
    assert run("--step", "trial/1", "--field", "error", "--raw") == "rate limited\n"
    assert json.loads(run("--step", "trial/1", "--json"))["step"]["result"]["score"] == 0.5
    assert _SECRET not in run("--step", "login")
    assert _SECRET not in run("--step", "login", "--field", "note")

    page = json.loads(run("--limit", "2", "--json"))
    assert f"--after {page['next_after']}" in run("--limit", "2")
    rest = json.loads(run("--after", page["next_after"], "--json"))
    assert [*page["steps"], *rest["steps"]] == listed["steps"]

    assert "saved no step 'missing'" in run("--step", "missing", code=1)
    assert "Step 'trial/1' has no field other: the result has no 'other'" in run(
        "--step", "trial/1", "--field", "other", code=1
    )
    assert "add --step NAME" in run("--field", "error", code=2)
    assert "leave it out with --step" in run("--step", "login", "--after", "a", code=2)


def test_task_steps_names_a_missing_task(
    database: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["task", "steps", "other", "--sqlite", str(database)]) == 1
    assert "Task not found: other" in capsys.readouterr().err


def test_reading_steps_writes_nothing(database: Path, tmp_path: Path) -> None:
    from cayu.cli._task_readers import SQLiteStepReader

    with sqlite3.connect(database) as connection:
        connection.execute("PRAGMA journal_mode=DELETE")
    database.chmod(0o444)
    try:
        page = asyncio.run(read_task_steps(SQLiteStepReader(database), "review-1"))
        assert len(page.steps) == 6
    finally:
        database.chmod(0o644)
    # A database from before steps were kept has none.
    empty = tmp_path / "empty.db"
    sqlite3.connect(empty).close()
    assert asyncio.run(SQLiteStepReader(empty).list_step_sizes("review-1")) == []
    assert asyncio.run(SQLiteStepReader(empty).load_step("review-1", "login")) is None


def test_task_steps_reads_postgres(
    migrated_postgres_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    from cayu.storage import PostgresTaskStepStore, PostgresTaskStore

    async def seed() -> None:
        tasks = PostgresTaskStore(migrated_postgres_url)
        steps = PostgresTaskStepStore(migrated_postgres_url)
        try:
            await tasks.create_task(TaskCreate(task_id="review-1", type="review"))
            await _save(steps)
        finally:
            await steps.close()
            await tasks.close()

    asyncio.run(seed())
    arguments = ["task", "steps", "review-1", "--postgres", migrated_postgres_url]
    assert main([*arguments, "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["steps"]) == 6
    assert main([*arguments, "--step", "trial/1", "--field", "score"]) == 0
    assert capsys.readouterr().out == "0.5\n"


def test_an_agent_reads_another_agents_steps_with_the_login() -> None:
    from cayu.storage.agent_readers import _CloudTaskReader

    class Login:
        async def task_steps(self, task_id: str, *, after: str | None, limit: int):
            return {"task_id": task_id, "after": after, "limit": limit}

        async def task_step(self, task_id: str, step: str):
            return {"task_id": task_id, "step": step}

    reader = _CloudTaskReader(cast("Any", object()), cast("Any", Login()), source={})
    assert asyncio.run(reader.task_steps("a", after="b", limit=3)) == {
        "task_id": "a",
        "after": "b",
        "limit": 3,
    }
    assert asyncio.run(reader.task_step("a", "b")) == {"task_id": "a", "step": "b"}
