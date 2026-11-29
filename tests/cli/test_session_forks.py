"""`compare_session_forks`, `CayuApp.compare_session_forks` and `cayu session forks`."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from tests.core.test_completion_verifier_adapters import _contract
from tests.server.server_test_support import UsageProvider

from cayu import AgentSpec, CayuApp, Message, ResumeRequest, RunRequest
from cayu.cli import main
from cayu.server import ServerConfig, create_server
from cayu.server.auth import BasicAuth
from cayu.sessions import ForkSessionRequest, compare_session_forks, fork_comparison
from cayu.sessions.fork_comparison import workspace_delta_from_payloads
from cayu.storage import SQLiteSessionStore
from cayu.tasks import InMemoryTaskStore, TaskCreate
from cayu.vaults.redaction import SecretRedactor


async def _seed(path: Path) -> None:
    app = CayuApp(session_store=SQLiteSessionStore(path), enable_logging=False)
    app.register_provider(UsageProvider(), default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))
    try:
        async for _ in app.run(
            RunRequest(
                agent_name="assistant",
                session_id="source",
                messages=[Message.text("user", "hello")],
            )
        ):
            pass
        for fork_id, cursor in (("fork-b", None), ("fork-a", 1)):
            async for _ in app.fork_session(
                ForkSessionRequest(
                    source_session_id="source",
                    session_id=fork_id,
                    transcript_cursor=cursor,
                    copy_checkpoint=cursor is None,
                )
            ):
                pass
        async for _ in app.resume(
            ResumeRequest(session_id="fork-a", messages=[Message.text("user", "again")])
        ):
            pass
        # A fork of a fork is compared from its own source.
        async for _ in app.fork_session(
            ForkSessionRequest(source_session_id="fork-a", session_id="fork-a-1")
        ):
            pass
        comparison = await app.compare_session_forks("source")
        assert [row.session_id for row in comparison.forks] == ["fork-b", "fork-a"]
    finally:
        await app.aclose()


@pytest.fixture
def database(tmp_path: Path) -> Path:
    path = tmp_path / "cayu.db"
    asyncio.run(_seed(path))
    return path


def test_compares_direct_forks_from_the_store(database: Path) -> None:
    async def read():
        store = SQLiteSessionStore(database)
        try:
            return await compare_session_forks(store, "source")
        finally:
            await store.close()

    comparison = asyncio.run(read())
    assert comparison.source_session_id == "source"
    assert comparison.complete
    unrun, ran = comparison.forks
    assert (unrun.session_id, unrun.transcript_cursor, unrun.copy_checkpoint) == (
        "fork-b",
        None,
        True,
    )
    assert unrun.activity.model_calls == 0
    assert (ran.session_id, ran.transcript_cursor, ran.copy_checkpoint) == ("fork-a", 1, False)
    assert ran.status.value == "completed"
    assert ran.activity.model_calls == 1
    assert ran.activity.usage.input_tokens == 10
    for row in comparison.forks:
        assert row.workspace_lineage is not None
        assert row.workspace_lineage.status.value == "unproven"
        assert row.workspace_delta.status == "none_recorded"


def test_cli_prints_forks_as_json_and_table(database: Path, capsys) -> None:
    assert main(["session", "forks", "source", "--sqlite", str(database), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [row["session_id"] for row in payload["forks"]] == ["fork-b", "fork-a"]
    assert payload["forks"][1]["activity"]["usage"]["input_tokens"] == "10"
    assert payload["price_book"]["source"] == "bundled"
    assert main(["session", "forks", "source", "--sqlite", str(database), "--limit", "1"]) == 0
    table = capsys.readouterr().out
    assert "fork-b" in table and "fork-a" not in table and "none_recorded" in table
    assert main(["session", "forks", "missing", "--sqlite", str(database)]) == 1


def test_server_serves_the_same_comparison_as_the_store(database: Path, capsys, monkeypatch):
    cayu_app = CayuApp(session_store=SQLiteSessionStore(database), enable_logging=False)
    server = create_server(
        cayu_app,
        config=ServerConfig.protected(BasicAuth(username="operator", password="s3cret-pass")),
    )
    monkeypatch.setenv("CAYU_API_AUTHORIZATION", "Basic b3BlcmF0b3I6czNjcmV0LXBhc3M=")
    with TestClient(server, base_url="http://127.0.0.1") as client:
        seen: list = []
        client.event_hooks["request"].append(seen.append)
        monkeypatch.setattr(client, "close", lambda: None)
        monkeypatch.setattr("cayu.cli._cloud_agent_api.httpx.Client", lambda **_: client)
        outputs = []
        for target in (["--sqlite", str(database)], ["--server-url", "http://127.0.0.1/"]):
            assert main(["session", "forks", "source", *target, "--json"]) == 0
            outputs.append(json.loads(capsys.readouterr().out))
        assert outputs[0] == outputs[1]
        assert any(request.url.path == "/api/sessions/source/forks" for request in seen)
        assert main(["session", "forks", "missing", "--server-url", "http://127.0.0.1/"]) == 1
        captured = capsys.readouterr()
        assert "Session not found: missing" in captured.out + captured.err
        response = client.post(
            "/api/sessions/source/forks",
            json={"limit": 1},
            auth=("operator", "s3cret-pass"),
        )
        assert response.status_code == 200
        body = response.json()
        assert [row["session_id"] for row in body["forks"]] == ["fork-b"]
        assert body["complete"] is False
        monkeypatch.setattr(cayu_app, "_secret_redactor", SecretRedactor(["fake"]))
        redacted = client.post(
            "/api/sessions/source/forks", json={}, auth=("operator", "s3cret-pass")
        ).json()["forks"][1]
        assert (redacted["provider_name"], redacted["model"]) == (
            "[REDACTED_SECRET]",
            "[REDACTED_SECRET]-model",
        )
        assert (redacted["status"], redacted["session_id"]) == ("completed", "fork-a")


def test_an_unknown_public_alias_answers_404() -> None:
    from fastapi import APIRouter, FastAPI

    from cayu.runtime.public_authority import PublicSessionAliasNotFound
    from cayu.server._session_call_routes import register_session_forks_route

    async def compare(*_args, **_kwargs):
        raise PublicSessionAliasNotFound("Public session_id alias was not found.")

    router = APIRouter()
    register_session_forks_route(router, protected=[], compare=compare, redact=lambda v: v)
    app = FastAPI()
    app.include_router(router)
    response = TestClient(app).post("/sessions/alias/forks", json={})
    assert (response.status_code, response.json()) == (404, {"detail": "Session not found"})


def _window(status: str, paths: list[dict], confidence: str = "exclusive_tool") -> dict:
    return {"status": status, "paths": paths, "attribution": {"confidence": confidence}}


def test_workspace_delta_merges_windows_and_says_when_evidence_is_partial() -> None:
    recorded = workspace_delta_from_payloads(
        [
            _window("changed", [{"path": "b.txt", "change": "added"}]),
            _window("changed", [{"path": "b.txt", "change": "modified"}]),
            _window("no_change", []),
        ]
    )
    assert recorded.status == "recorded"
    assert recorded.exclusive_attribution
    assert [(item.path, item.change) for item in recorded.paths] == [("b.txt", "modified")]
    partial = workspace_delta_from_payloads(
        [
            _window("changed", [{"path": "a.txt", "change": "added"}], "concurrent_ambiguity"),
            _window("truncated", []),
            _window("changed", [{"path": "../escape", "change": "added"}]),
        ]
    )
    assert (partial.status, partial.windows, partial.incomplete_windows) == ("incomplete", 3, 2)
    assert not partial.exclusive_attribution
    assert partial.total_paths == 1
    many = workspace_delta_from_payloads(
        [_window("changed", [{"path": f"f{i:03}", "change": "added"} for i in range(150)])]
    )
    assert (many.total_paths, len(many.paths), many.truncated) == (150, 100, True)


def test_a_window_whose_paths_are_in_a_manifest_artifact_is_incomplete() -> None:
    # The shape a mutation event takes when its delta is too large to list inline.
    payload = {
        "status": "changed",
        "paths": [],
        "total_paths": 40,
        "manifest_artifact_id": "art_" + "0" * 32,
        "manifest_artifact_sha256": "0" * 64,
        "manifest_artifact_size_bytes": 4096,
        "attribution": {"confidence": "exclusive_tool", "writer_isolation": "exclusive"},
    }
    delta = workspace_delta_from_payloads([payload])
    assert (delta.status, delta.incomplete_windows, delta.total_paths) == ("incomplete", 1, 0)


def test_more_windows_than_are_read_make_the_delta_incomplete(monkeypatch) -> None:
    monkeypatch.setattr(fork_comparison, "MAX_WORKSPACE_WINDOWS", 4)
    monkeypatch.setattr(fork_comparison, "_PAGE", 2)

    class Store:
        async def query_events(self, query):
            start = query.after_sequence or 0
            return [
                SimpleNamespace(sequence=n, event=SimpleNamespace(payload=_window("no_change", [])))
                for n in range(start + 1, min(start + query.limit, 5) + 1)
            ]

    delta = asyncio.run(fork_comparison._workspace_delta(Store(), "fork"))
    assert (delta.status, delta.windows) == ("incomplete", 4)


class _DecidedTaskStore(InMemoryTaskStore):
    """Answers the verified-work reads with one recorded decision per decided task."""

    def __init__(self, decided: dict[str, str]) -> None:
        super().__init__()
        self.decided = decided

    async def load_latest_work_attempt_admission(self, task_id):
        if task_id not in self.decided:
            return None
        return SimpleNamespace(attempt_id=f"attempt-{task_id}")

    async def load_completion_proposal_for_attempt(self, attempt_id):
        return SimpleNamespace(proposal_id=attempt_id.removeprefix("attempt-"))

    async def load_completion_decision_for_proposal(self, proposal_id):
        return SimpleNamespace(
            attempt_id=f"attempt-{proposal_id}",
            decision_id=f"decision-{proposal_id}",
            verdict=self.decided[proposal_id],
            verifier=SimpleNamespace(verifier_id="example-verifier"),
            decided_at=datetime(2026, 1, 2, tzinfo=UTC),
        )


class _NoVerifiedWorkStore(InMemoryTaskStore):
    supports_verified_work_contracts = False

    async def load_latest_work_attempt_admission(self, task_id):
        raise NotImplementedError("This TaskStore does not support verified-task discovery.")


async def _verified_task(tasks: InMemoryTaskStore, session_id: str) -> str:
    contract = _contract()
    await tasks.publish_work_contract(contract)
    created = await tasks.create_task(
        TaskCreate(type="verified", session_id=session_id, work_contract=contract.reference())
    )
    return created.id


def test_verification_reports_decisions_and_says_when_none_or_unavailable(
    database: Path, monkeypatch
) -> None:
    async def read():
        store = SQLiteSessionStore(database)
        decided = _DecidedTaskStore({})
        decided.decided[await _verified_task(decided, "fork-a")] = "rejected"
        await _verified_task(decided, "fork-a")
        await decided.create_task(TaskCreate(type="plain", session_id="fork-b"))
        unsupported = _NoVerifiedWorkStore()
        await _verified_task(unsupported, "fork-a")
        try:
            return (
                await compare_session_forks(store, "source", task_store=decided),
                await compare_session_forks(store, "source", task_store=unsupported),
                await compare_session_forks(store, "source"),
            )
        finally:
            await store.close()

    monkeypatch.setattr(fork_comparison, "MAX_VERIFIED_TASKS", 1)
    with_decisions, unsupported, without_store = asyncio.run(read())
    unrun, ran = with_decisions.forks
    assert with_decisions.source_verification.status == "none_recorded"
    assert (unrun.verification.status, unrun.verification.undecided_tasks) == ("none_recorded", 0)
    assert ran.verification.status == "recorded" and ran.verification.truncated
    (decision,) = ran.verification.decisions
    assert (decision.verdict.value, decision.verifier_id) == ("rejected", "example-verifier")
    assert decision.decision_id == f"decision-{decision.task_id}"
    for comparison in (unsupported, without_store):
        assert comparison.source_verification.status == "unavailable"
        assert {row.verification.status for row in comparison.forks} == {"unavailable"}


def test_server_and_cli_show_verification(database: Path, capsys, monkeypatch) -> None:
    tasks = _DecidedTaskStore({})
    task_id = asyncio.run(_verified_task(tasks, "fork-a"))
    tasks.decided[task_id] = "accepted"
    cayu_app = CayuApp(
        session_store=SQLiteSessionStore(database), task_store=tasks, enable_logging=False
    )
    server = create_server(
        cayu_app,
        config=ServerConfig.protected(BasicAuth(username="operator", password="s3cret-pass")),
    )
    monkeypatch.setenv("CAYU_API_AUTHORIZATION", "Basic b3BlcmF0b3I6czNjcmV0LXBhc3M=")
    with TestClient(server, base_url="http://127.0.0.1") as client:
        monkeypatch.setattr(client, "close", lambda: None)
        monkeypatch.setattr("cayu.cli._cloud_agent_api.httpx.Client", lambda **_: client)
        monkeypatch.setattr(cayu_app, "_secret_redactor", SecretRedactor(["accepted"]))
        body = client.post(
            "/api/sessions/source/forks", json={}, auth=("operator", "s3cret-pass")
        ).json()
        assert body["source_verification"]["status"] == "none_recorded"
        verification = body["forks"][1]["verification"]
        assert verification["status"] == "recorded"
        assert verification["decisions"][0]["verdict"] == "accepted"
        target = ["--server-url", "http://127.0.0.1/", "--table"]
        assert main(["session", "forks", "source", *target]) == 0
        assert "1 accepted" in capsys.readouterr().out
