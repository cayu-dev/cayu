"""`cayu session close` ends a waiting session locally or on a Cloud Agent."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from tests.cli.test_session_cli_cloud import _FakeCloud
from tests.core.test_external_wait_hosting import (
    WORKER,
    RegistrarPolicy,
    _delivery,
    _drain,
    _reserve,
)
from tests.core.test_external_waits_in_tasks import _session_id
from tests.core.test_external_waits_in_tasks_edges import _park as _park_task
from tests.server.test_server_inbox import _app, _respond

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, SessionStatus
from cayu.cli import main
from cayu.cli._cloud_agent_api import CayuApi, CayuApiError
from cayu.evals import ScriptedModelProvider
from cayu.providers.base import ModelStreamEvent
from cayu.server import ServerConfig, create_server
from cayu.server.auth import BasicAuth
from cayu.sessions.external_waits import ExternalWaitScope
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore
from cayu.tools.user_input import UserInputTool

_DATABASE_ENV = "CAYU_TEST_SESSION_CLOSE_DB"
_TASKS_ENV = "CAYU_TEST_SESSION_CLOSE_TASKS_DB"


def build_app():
    """The project factory `--target` names; it opens the test's store."""

    return _app(session_store=SQLiteSessionStore(os.environ[_DATABASE_ENV]))


def build_app_after_a_provider_change():
    """The same Agent after it moved to another provider."""

    app = CayuApp(session_store=SQLiteSessionStore(os.environ[_DATABASE_ENV]), enable_logging=False)
    app.register_provider(ScriptedModelProvider(name="replacement", response_factory=_respond))
    app.register_agent(AgentSpec(name="asker", model="ask"), tools=[UserInputTool()])
    return app


def build_app_with_tasks():
    """An application that runs `root`, with the task store the test names, if any."""

    tasks = os.environ.get(_TASKS_ENV)
    app = CayuApp(
        session_store=SQLiteSessionStore(os.environ[_DATABASE_ENV]),
        task_store=None if tasks is None else SQLiteTaskStore(tasks),
        enable_logging=False,
    )
    app.register_provider(ScriptedModelProvider([]), default=True)
    app.register_agent(AgentSpec(name="root", model="model"))
    return app


def _seed(database: Path, session_id: str, agent: str) -> None:
    async def run() -> None:
        app = _app(session_store=SQLiteSessionStore(database))
        try:
            async for _event in app.run(
                RunRequest(
                    agent_name=agent, session_id=session_id, messages=[Message.text("user", "go")]
                )
            ):
                pass
        finally:
            await app.aclose()

    asyncio.run(run())


def _status_and_failure(database: Path, session_id: str):
    async def read():
        store = SQLiteSessionStore(database)
        try:
            session = await store.load(session_id)
            events = await store.load_events(session_id)
        finally:
            await store.close()
        failed = [event for event in events if event.type is EventType.SESSION_FAILED]
        return session.status, failed

    return asyncio.run(read())


@pytest.fixture
def cloud_agent(tmp_path: Path, monkeypatch):
    database = tmp_path / "cayu.db"
    _seed(database, "waiting", "asker")
    monkeypatch.setattr("cayu.cli.cloud.cloud_client", lambda **_: _FakeCloud())
    server = create_server(
        _app(session_store=SQLiteSessionStore(database)),
        config=ServerConfig.protected(BasicAuth(username="operator", password="s3cret-password")),
    )
    with TestClient(server, base_url="http://127.0.0.1") as client:
        monkeypatch.setattr(client, "close", lambda: None)
        monkeypatch.setattr("cayu.cli._cloud_agent_api.httpx.Client", lambda **_: client)
        yield database


def test_close_on_a_cloud_agent_fails_the_waiting_session(cloud_agent, capsys) -> None:
    argv = ["session", "close", "waiting", "--application", "bug-hunter-agent"]
    assert main([*argv, "--reason", "Stranded by an old release.", "--json"]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert (answer["closed"], answer["where"], answer["status"]) == (True, "cloud", "failed")
    assert "closed" in answer["actions"]
    status, [failed] = _status_and_failure(cloud_agent, "waiting")
    assert status is SessionStatus.FAILED
    assert failed.payload["closed"] is True
    assert failed.payload["metadata"]["reason"] == "Stranded by an old release."
    assert failed.payload["metadata"]["resolved_by"]["subject"] == "operator"

    # A finished session is refused with the Agent's reason.
    assert (
        main(
            [
                "session",
                "close",
                "missing",
                "--application",
                "bug-hunter-agent",
                "--reason",
                "x",
                "--json",
            ]
        )
        == 1
    )
    refused = json.loads(capsys.readouterr().out)
    assert refused["error"]["code"] == "SESSION_CLOSE_FAILED"
    assert "not found" in refused["error"]["message"].lower()


def test_a_close_with_no_answer_points_back_to_the_same_agent(
    cloud_agent, monkeypatch, capsys
) -> None:
    def lost(*_args, **_kwargs):
        raise CayuApiError("outcome_unknown", "The server did not confirm the mutation.")

    monkeypatch.setattr(CayuApi, "mutate", lost)
    named = ["--application", "bug-hunter-agent", "--context", "my ctx.json"]
    named += ["--organization", "org_named"]

    assert main(["session", "close", "waiting", *named, "--reason", "Stranded.", "--json"]) == 1

    message = json.loads(capsys.readouterr().out)["error"]["message"]
    assert f"`{shlex.join(['cayu', 'session', 'show', 'waiting', *named])}`" in message


def test_close_in_the_project_application_records_the_local_user(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    database = tmp_path / "local.db"
    _seed(database, "local-waiting", "approver")
    monkeypatch.setenv(_DATABASE_ENV, str(database))
    target = "tests.cli.test_session_close_cli:build_app"
    argv = ["session", "close", "local-waiting", "--target", target, "--as", "local:ops"]
    assert main([*argv, "--reason", "Nobody will approve this.", "--table"]) == 0
    assert "Closed session local-waiting; it is failed." in capsys.readouterr().out
    status, [failed] = _status_and_failure(database, "local-waiting")
    assert status is SessionStatus.FAILED
    assert failed.payload["metadata"]["resolved_by"]["subject"] == "local:ops"
    assert "approval_id" in failed.payload

    # Closing it again replays; a blank reason and a Cloud-only option are refused.
    assert main([*argv, "--reason", "Nobody will approve this.", "--json"]) == 0
    capsys.readouterr()
    assert main([*argv, "--reason", " ", "--json"]) == 1
    assert "blank" in json.loads(capsys.readouterr().out)["error"]["message"]
    local_with_context = ["session", "close", "local-waiting", "--context", "c.json"]
    assert main([*local_with_context, "--reason", "x", "--json"]) == 1
    assert "--application" in json.loads(capsys.readouterr().out)["error"]["message"]


def test_close_in_the_project_application_needs_no_longer_the_sessions_provider(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    database = tmp_path / "moved.db"
    _seed(database, "moved", "asker")
    monkeypatch.setenv(_DATABASE_ENV, str(database))
    target = "tests.cli.test_session_close_cli:build_app_after_a_provider_change"
    argv = ["session", "close", "moved", "--target", target, "--reason", "Moved providers."]
    assert main([*argv, "--json"]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert (answer["closed"], answer["status"]) == (True, "failed")
    status, [failed] = _status_and_failure(database, "moved")
    assert status is SessionStatus.FAILED
    assert failed.payload["closed"] is True


def test_close_ends_an_external_wait_that_the_project_does_not_host(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Its worker hosts the waits; the application that the command builds hosts none."""

    database = tmp_path / "local.db"
    scope = ExternalWaitScope(application_scope="video", generation=1)

    async def hosted(use):
        sessions, tasks = SQLiteSessionStore(database), SQLiteTaskStore(tmp_path / "tasks.db")
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.text_delta("Submitted."),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ]
            ]
        )
        app = CayuApp(session_store=sessions, task_store=tasks, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="asker", model="plain"))
        hosting = app.host_external_waits(
            access_policy=RegistrarPolicy(), context=WORKER, scopes={scope: ("renderer",)}
        )
        try:
            return await use(app, hosting, provider)
        finally:
            await app.aclose()
            await hosting.aclose()
            await tasks.close()
            await sessions.close()

    async def park(app, hosting, provider):
        correlation, registration = await _reserve(hosting, scope)
        await hosting.register(registration, context=WORKER)
        await hosting.run_to_wait(
            RunRequest(
                agent_name="asker",
                session_id="rendering",
                messages=[Message.text("user", "The render was submitted.")],
            ),
            registration,
            context=WORKER,
        )
        assert len(provider.requests) == 1
        return correlation, registration

    correlation, registration = asyncio.run(hosted(park))
    monkeypatch.setenv(_DATABASE_ENV, str(database))
    argv = ["session", "close", "rendering", "--reason", "Not needed any more.", "--json"]
    assert main([*argv, "--target", "tests.cli.test_session_close_cli:build_app"]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert (answer["closed"], answer["status"]) == (True, "failed")

    async def deliver_late(app, hosting, provider):
        wait = await hosting.waits.inspect(correlation, context=WORKER)
        assert (wait.outcome.kind, wait.handoff) == ("cancelled", "excluded")
        receipt = await hosting.deliver(_delivery(correlation), context=WORKER)
        assert receipt.disposition == "settled"
        await hosting.adapter.service_wait(registration, context=WORKER)
        await _drain(app)
        assert provider.requests == []

    asyncio.run(hosted(deliver_late))
    status, [_failed] = _status_and_failure(database, "rendering")
    assert status is SessionStatus.FAILED


def test_close_of_a_session_that_waits_inside_a_task(tmp_path: Path, monkeypatch, capsys) -> None:
    """It takes the store that has the task, and a task that has ended."""

    database, tasks = tmp_path / "local.db", tmp_path / "tasks.db"
    scope = ExternalWaitScope(application_scope="video", generation=1)

    async def hosted(use):
        store, task_store = SQLiteSessionStore(database), SQLiteTaskStore(tasks)
        app = CayuApp(session_store=store, task_store=task_store, enable_logging=False)
        app.register_provider(
            ScriptedModelProvider(
                [
                    [
                        ModelStreamEvent.text_delta("Submitted."),
                        ModelStreamEvent.completed({"finish_reason": "stop"}),
                    ]
                ]
            ),
            default=True,
        )
        app.register_agent(AgentSpec(name="root", model="model"))
        hosting = app.host_external_waits(
            access_policy=RegistrarPolicy(), context=WORKER, scopes={scope: ("renderer",)}
        )
        try:
            return await use(app, hosting)
        finally:
            await app.aclose()
            await hosting.aclose()
            await task_store.close()
            await store.close()

    async def park(app, hosting):
        job, correlation, _, _ = await _park_task(app, hosting, scope)
        return job, correlation

    async def read(app, hosting):
        return await hosting.waits.inspect(correlation, context=WORKER)

    async def cancel(app, hosting):
        await app.task_store.cancel_task(job)

    job, correlation = asyncio.run(hosted(park))
    monkeypatch.setenv(_DATABASE_ENV, str(database))
    target = "tests.cli.test_session_close_cli:build_app_with_tasks"
    argv = ["session", "close", _session_id(job), "--target", target, "--json"]

    def close(task_database):
        if task_database is None:
            monkeypatch.delenv(_TASKS_ENV, raising=False)
        else:
            monkeypatch.setenv(_TASKS_ENV, str(task_database))
        code = main([*argv, "--reason", "Not needed any more."])
        return code, json.loads(capsys.readouterr().out)

    for elsewhere in (None, tmp_path / "other-tasks.db"):
        code, refused = close(elsewhere)
        assert code == 1
        assert f"task {job}" in refused["error"]["message"]
        assert "cancel the task" in refused["error"]["message"]
    code, refused = close(tasks)
    assert code == 1 and "cayu task cancel" in refused["error"]["message"]
    wait = asyncio.run(hosted(read))
    assert (wait.outcome, wait.handoff) == (None, "pending")

    asyncio.run(hosted(cancel))
    code, closed = close(tasks)
    assert (code, closed["closed"], closed["status"]) == (0, True, "failed")
    wait = asyncio.run(hosted(read))
    assert (wait.outcome.kind, wait.handoff) == ("cancelled", "excluded")
