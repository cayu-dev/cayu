"""`GET /api/fenced-tasks` and `POST /api/fenced-tasks/settle`, and `cayu task fenced`."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")

import httpx

from cayu import CayuApp
from cayu.server import ServerConfig, create_server
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import cloud_worker_exits as exits_module
from cayu.tasks.cloud_worker_exits import WorkerExit, WorkerExitRecord, worker_id_for_run
from cayu.tasks.creation import TaskCreate
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import TaskStatus

ARN_OLD = "arn:aws:ecs:region:account:task/agents/old"
ARN_LIVE = "arn:aws:ecs:region:account:task/agents/live"


class _Clock:
    def __init__(self) -> None:
        self.value = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=1)

    def __call__(self) -> datetime:
        return self.value


async def _fenced_store(path: Path, *, reclaim: bool = True) -> SQLiteTaskStore:
    clock = _Clock()
    store = SQLiteTaskStore(path, ownership_clock=clock)
    expiries = []
    for task_id, worker_id in (
        ("lost", worker_id_for_run("jobs", ARN_OLD)),
        ("live", worker_id_for_run("jobs", ARN_LIVE)),
        ("plain", "jobs"),
    ):
        await store.create_task(TaskCreate(task_id=task_id, type="scan"))
        claimed = await store.claim_task(worker_id, TaskQuery(type="scan"), lease_seconds=30)
        assert claimed is not None and claimed.lease_expires_at is not None
        await store.mark_claimed_task_execution_started(
            task_id, worker_id, claimed.lease_expires_at
        )
        expiries.append(claimed.lease_expires_at)
    clock.value = max(expiries) + timedelta(seconds=1)
    if reclaim:
        await store.reclaim_expired(query=TaskQuery(type="scan"))
    return store


def _stub_record(monkeypatch: pytest.MonkeyPatch, record: WorkerExitRecord | None) -> None:
    async def read(environ=None, *, transport=None):
        if record is None:
            raise exits_module.WorkerExitsUnsupported("CAYU_WORKER_EXITS_URL is not set.")
        return record

    monkeypatch.setattr(exits_module, "read_cloud_worker_exits", read)


def test_routes_list_and_settle_from_cloud_exits(tmp_path, monkeypatch):
    _stub_record(monkeypatch, WorkerExitRecord(exits=(WorkerExit(ARN_OLD, "stopped"),)))

    async def scenario():
        store = await _fenced_store(tmp_path / "tasks.sqlite")
        app = CayuApp(task_store=store, enable_logging=False)
        server = create_server(app, config=ServerConfig.local_development())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server), base_url="http://test"
        ) as client:
            listed = await client.get("/api/fenced-tasks")
            assert listed.status_code == 200, listed.text
            body = listed.json()
            assert body["worker_exits"] == "read" and body["truncated"] is False
            assert {task["id"]: task["worker_run_stopped"] for task in body["tasks"]} == {
                "lost": True,
                "live": False,
                "plain": None,
            }
            assert {task["id"]: task["settleable"] for task in body["tasks"]} == {
                "lost": True,
                "live": False,
                "plain": False,
            }
            settled = await client.post("/api/fenced-tasks/settle")
            assert settled.status_code == 200, settled.text
            assert [task["id"] for task in settled.json()["settled"]] == ["lost"]
            again = (await client.get("/api/fenced-tasks")).json()
            assert sorted(task["id"] for task in again["tasks"]) == ["live", "plain"]
        await store.close()

    asyncio.run(scenario())


def test_routes_say_when_cloud_records_no_exits(tmp_path, monkeypatch):
    _stub_record(monkeypatch, None)

    async def scenario():
        store = await _fenced_store(tmp_path / "tasks.sqlite")
        app = CayuApp(task_store=store, enable_logging=False)
        server = create_server(app, config=ServerConfig.local_development())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server), base_url="http://test"
        ) as client:
            body = (await client.get("/api/fenced-tasks")).json()
            assert body["worker_exits"] == "unsupported"
            assert "CAYU_WORKER_EXITS_URL" in body["worker_exits_message"]
            assert {task["worker_run_stopped"] for task in body["tasks"]} == {None}
            settled = (await client.post("/api/fenced-tasks/settle")).json()
            assert settled["settled"] == [] and settled["worker_exits"] == "unsupported"
        await store.close()

    asyncio.run(scenario())


def test_cli_lists_and_settles_a_local_store(tmp_path, monkeypatch, capsys):
    from cayu.cli import main

    _stub_record(monkeypatch, WorkerExitRecord(exits=(WorkerExit(ARN_OLD, "stopped"),)))
    path = tmp_path / "tasks.sqlite"

    async def prepare():
        await (await _fenced_store(path)).close()

    asyncio.run(prepare())
    assert main(["task", "fenced", "--sqlite", str(path), "--format", "json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert {task["id"] for task in listed["tasks"]} == {"lost", "live", "plain"}
    assert {task["id"]: task["worker_run_stopped"] for task in listed["tasks"]}["lost"] is True
    # Settling needs the Agent's own view of Cloud's record.
    assert main(["task", "fenced", "--sqlite", str(path), "--settle"]) == 1
    assert "--application" in capsys.readouterr().err


def test_fenced_warning_names_the_commands():
    from cayu.cli._cloud_task_health import fenced_tasks_warning

    warning = fenced_tasks_warning(
        {"task_health": {"fenced_after_worker_loss": 1, "complete": True}}, "invoices"
    )
    assert warning is not None
    assert "cayu task fenced --application invoices" in warning
    assert "--settle" in warning


def test_settle_records_fences_no_worker_recorded_yet(tmp_path, monkeypatch):
    _stub_record(monkeypatch, WorkerExitRecord(exits=(WorkerExit(ARN_OLD, "stopped"),)))

    async def scenario():
        # The leases expired, but no worker has reclaimed them: no fence is recorded.
        store = await _fenced_store(tmp_path / "tasks.sqlite", reclaim=False)
        app = CayuApp(task_store=store, enable_logging=False)
        server = create_server(app, config=ServerConfig.local_development())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server), base_url="http://test"
        ) as client:
            settled = await client.post("/api/fenced-tasks/settle")
            assert [task["id"] for task in settled.json()["settled"]] == ["lost"]
        await store.close()

    asyncio.run(scenario())


def test_a_retry_series_task_is_stopped_but_not_settleable():
    from cayu.tasks.cloud_worker_exits import _report_item
    from cayu.tasks.records import Task

    task = Task.model_construct(
        id="series-1",
        type="scan",
        status=TaskStatus.CLAIMED,
        worker_id="jobs",
        lease_expires_at=None,
        session_id=None,
        retry_series="series",
    )
    item = _report_item(task, True, (), restarts=True)
    assert item["worker_run_stopped"] is True and item["settleable"] is False


def _declaring(worker_id: str, *, types=("scan",), at: datetime | None = None):
    from cayu.tasks.single_worker import SingleWorkerDeclaration, SingleWorkerScope

    return SingleWorkerDeclaration(
        scope=SingleWorkerScope(types=types),
        worker_id=worker_id,
        reconcile_abandoned_after_s=60,
        restart_abandoned=True,
        max_restarts=2,
        declared_at=at or datetime.now(UTC) - timedelta(days=1),
    )


def test_a_declared_single_worker_settles_what_cloud_cannot_prove(tmp_path, monkeypatch, capsys):
    """The report says so, and when, instead of calling the task stuck; `--settle` leaves it."""
    from cayu.cli import main

    _stub_record(monkeypatch, WorkerExitRecord(exits=(WorkerExit(ARN_OLD, "stopped"),)))
    path = tmp_path / "tasks.sqlite"

    async def scenario():
        store = await _fenced_store(path)
        # The latest declaration is the lost worker's own: it wrote it when it started.
        await store.save_single_worker_declaration(_declaring(worker_id_for_run("jobs", ARN_LIVE)))
        app = CayuApp(task_store=store, enable_logging=False)
        server = create_server(app, config=ServerConfig.local_development())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server), base_url="http://test"
        ) as client:
            body = (await client.get("/api/fenced-tasks")).json()
            assert body["single_workers"] == "read"
            by_id = {task["id"]: task for task in body["tasks"]}
            assert by_id["lost"]["settles_by"] == "cloud_exit_record"
            assert by_id["lost"]["settles_at"] is None
            for name in ("live", "plain"):
                task = by_id[name]
                assert (task["settles_by"], task["settleable"]) == ("single_worker", True)
                expiry = datetime.fromisoformat(task["lease_expires_at"])
                assert datetime.fromisoformat(task["settles_at"]) == expiry + timedelta(seconds=60)
                # Not created with restartable=True.
                assert task["settles_as"] == "cancel"
            settled = (await client.post("/api/fenced-tasks/settle")).json()
            assert [task["id"] for task in settled["settled"]] == ["lost"]
            assert {(task["id"], task["settles_by"]) for task in settled["waiting"]} == {
                ("live", "single_worker"),
                ("plain", "single_worker"),
            }
        await store.close()

    asyncio.run(scenario())
    assert main(["task", "fenced", "--sqlite", str(path)]) == 0
    printed = capsys.readouterr().out
    assert "2 tasks will be settled by the Agent's own worker" in printed
    assert "person" not in printed


@pytest.mark.parametrize(
    ("declaration", "expected"),
    [
        (None, "person"),
        (_declaring("jobs-2"), "single_worker"),
        # Another scope, and a worker id every run reuses: it never settles its own.
        (_declaring("jobs-2", types=("other",)), "person"),
        (_declaring("jobs", at=datetime(2100, 1, 1, tzinfo=UTC)), "person"),
        # Its own declaration, from before it claimed the task: the next run has another id.
        (_declaring("jobs"), "single_worker"),
    ],
)
def test_only_a_worker_that_will_settle_a_task_is_named(
    tmp_path, monkeypatch, declaration, expected
):
    _stub_record(monkeypatch, None)

    async def scenario():
        store = await _fenced_store(tmp_path / "tasks.sqlite")
        if declaration is not None:
            await store.save_single_worker_declaration(declaration)
        report = await exits_module.fenced_tasks_report(store)
        (plain,) = [task for task in report["tasks"] if task["id"] == "plain"]
        assert plain["settles_by"] == expected
        assert plain["settleable"] is (expected != "person")
        await store.close()

    asyncio.run(scenario())


def test_a_later_run_under_the_same_id_never_settles_the_task_even_before_its_lease_ends():
    """It started within the lost claim's lease, as a restarted process does."""
    from cayu.tasks.records import Task

    started = datetime(2026, 1, 1, tzinfo=UTC)
    task = Task.model_construct(
        type="scan",
        worker_id="jobs",
        session_id=None,
        retry_series=None,
        work_contract=None,
        parent_task_id=None,
        assigned_agent_name=None,
        started_at=started,
        lease_expires_at=started + timedelta(seconds=300),
    )
    restarted = _declaring("jobs", at=started + timedelta(seconds=30))
    assert restarted.settles_at(task) is None
    assert _declaring("jobs-2", at=started + timedelta(seconds=30)).settles_at(task) is not None


def test_a_session_attached_task_is_left_to_session_recovery():
    from cayu.cli.task import _fenced_next_steps
    from cayu.tasks.cloud_worker_exits import _report_item
    from cayu.tasks.records import Task

    task = Task.model_construct(
        id="one",
        type="scan",
        status=TaskStatus.CLAIMED,
        worker_id="jobs-1",
        lease_expires_at=datetime.now(UTC),
        session_id="session-1",
        retry_series=None,
    )
    item = _report_item(task, True, [_declaring("jobs-2")], restarts=True)
    assert (item["settles_by"], item["settleable"]) == ("session_recovery", False)
    (line,) = _fenced_next_steps({"tasks": [item], "single_workers": "read"}, settle=False)
    assert "attached to a session" in line


def test_settles_as_says_restart_until_the_restarts_are_used():
    from cayu.tasks.cloud_worker_exits import _settles_as
    from cayu.tasks.records import Task

    def outcome(**changes):
        values = {
            "id": "one",
            "type": "scan",
            "status": TaskStatus.CLAIMED,
            "status_reason": "cancellation_requested",
            "status_payload": {"error": {"code": "task_worker_lease_expired_after_dispatch"}},
            "worker_id": "jobs-1",
            "lease_expires_at": datetime.now(UTC),
            "restartable": True,
        }
        return _settles_as(Task.model_construct(**(values | changes)), True, 2)

    assert outcome() == "restart"
    assert outcome(max_restarts=0) == "cancel"
    assert outcome(restartable=False) == "cancel"
    # Someone asked to cancel it: that stands.
    assert outcome(status_payload={"error": {"code": "cancelled"}}) == "cancel"


def test_the_cli_reads_a_server_that_predates_settles_by():
    from cayu.cli.task import _fenced_next_steps

    lines = _fenced_next_steps(
        {"tasks": [{"settleable": True}, {"settleable": False}]}, settle=False
    )
    assert "can be settled now" in lines[0]
    assert "waiting for a person" in lines[1] and "can't say" in lines[1]


async def _attempt(app, store, task, kind):
    from tests.core.test_local_execution_attempts import _receipt, _settlement, _start

    from cayu.runtime import (
        LocalExecutionAttemptEffectOutcome,
        LocalExecutionAttemptRequest,
        build_local_execution_attempt_authority,
    )

    authority = build_local_execution_attempt_authority(
        app=app,
        task=task,
        worker_id=task.worker_id,
        request=LocalExecutionAttemptRequest(effect_lineage_id="effect", argv=("example",)),
    )
    record = await store.prepare_local_execution_attempt(authority)
    if kind == "prepared":
        return record
    start = _start(authority, root=True)
    record = await store.start_local_execution_attempt(start)
    if kind == "running":
        return record
    outcome = (
        LocalExecutionAttemptEffectOutcome.SUCCEEDED
        if kind == "clear"
        else LocalExecutionAttemptEffectOutcome.OUTCOME_UNKNOWN
    )
    record = await store.settle_local_execution_attempt(
        _settlement(authority, _receipt(start, outcome=outcome))
    )
    assert record.containment_settled and record.retry_admissible == (kind == "clear")
    return record


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_fenced_reports_check_execution_before_promising_recovery(
    request, backend, sqlite_resources, monkeypatch
):
    from tests.core.test_local_execution_attempts import _receipt, _settlement
    from tests.core.test_task_cloud_worker_exits import _started_claim

    from cayu.cli.task import _fenced_next_steps
    from cayu.tasks import InMemoryTaskStore

    _stub_record(monkeypatch, WorkerExitRecord(exits=(WorkerExit(ARN_OLD, "stopped"),)))
    dsn = request.getfixturevalue("postgres_test_dsn") if backend == "postgres" else None
    old = worker_id_for_run("jobs", ARN_OLD)
    lost = "task_worker_lease_expired_after_dispatch"
    cases = [
        # A stopped worker and a covering declaration must both yield to the attempt.
        ("unknown", old, True, "unknown", "task_deferral_execution_fenced"),
        ("lost", old, True, "unknown", lost),
        ("single", "plain", True, "prepared", "operator"),
        ("running", worker_id_for_run("jobs", ARN_LIVE), True, "running", "operator"),
        # Reclamation of an unfenced claim checks attempts even for ordinary tasks.
        ("bare", old, False, "unknown", None),
        ("ordinary", old, False, "unknown", "operator"),
        ("clear", old, True, "clear", "operator"),
        ("restart", old, True, None, None),
    ]
    blocked = {"unknown", "lost", "single", "running", "bare"}

    async def exercise(store, clock):
        async with CayuApp(task_store=store, enable_logging=False) as app:
            attempts = {}
            for name, owner, restartable, kind, code in cases:
                task = await _started_claim(store, name, owner, restartable=restartable)
                if kind:
                    attempts[name] = await _attempt(app, store, task, kind)
                if code:
                    await store.request_claimed_task_cancellation(
                        name, owner, error={"code": code}, claim_generation=task.claim_generation
                    )
            await store.save_single_worker_declaration(_declaring("replacement"))
            if backend == "postgres":
                async with store._pool.connection() as conn:
                    await conn.execute("UPDATE cayu_tasks SET lease_expires_at = clock_timestamp()")
                    await conn.commit()
            else:
                clock.value += timedelta(hours=1)
            before = {name: await store.load_task(name) for name, *_ in cases}
            server = create_server(app, config=ServerConfig.local_development())
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server), base_url="http://test"
            ) as client:
                listed = await client.get("/api/fenced-tasks")
                assert listed.status_code == 200
                body = listed.json()
                rows = {row["id"]: row for row in body["tasks"]}
                assert {name: await store.load_task(name) for name in before} == before
                assert {name for name, row in rows.items() if not row["settleable"]} == blocked
                for name in blocked:
                    row = rows[name]
                    assert row["worker_run_stopped"] is {"single": None, "running": False}.get(
                        name, True
                    )
                    assert row["settles_by"] == "person"
                    assert row["settles_at"] is row["settles_as"] is None
                assert "3 tasks can be settled now" in _fenced_next_steps(body, settle=False)[0]
                for first in (True, False):
                    response = await client.post("/api/fenced-tasks/settle")
                    assert response.status_code == 200
                    result = response.json()
                    assert {r["id"]: r["settles_as"] for r in result["settled"]} == (
                        {"ordinary": "cancel", "clear": "cancel", "restart": "restart"}
                        if first
                        else {}
                    )
                    assert {r["id"]: r for r in result["waiting"]} == {
                        name: rows[name] for name in blocked
                    }
                    [advice] = _fenced_next_steps(result, settle=True)
                    assert "waiting for a person" in advice and "external effects" in advice
                    assert "--settle" not in advice and "will be settled" not in advice
                for name in blocked:
                    assert await store.load_task(name) == before[name]
                for record in attempts.values():
                    assert (
                        await store.load_local_execution_attempt(record.authority.attempt_id)
                        == record
                    )

                # A fresh report can trust the declaration again after a positive receipt.
                running = attempts["running"]
                await store.settle_local_execution_attempt(
                    _settlement(running.authority, _receipt(running.start))
                )
                _stub_record(monkeypatch, None)
                fresh = (await client.get("/api/fenced-tasks")).json()
                by_id = {row["id"]: row for row in fresh["tasks"]}
                assert by_id["running"]["settles_by"] == "single_worker"
                assert by_id["running"]["settles_at"] is not None
                assert by_id["unknown"]["settles_by"] == "person"

    async def scenario():
        clock = _Clock()
        clock.value = datetime.now(UTC)
        async with sqlite_resources as resources:
            if backend == "memory":
                await exercise(InMemoryTaskStore(ownership_clock=clock), clock)
            elif backend == "sqlite":
                store = resources.own(SQLiteTaskStore(resources.path(), ownership_clock=clock))
                await exercise(store, clock)
            else:
                from cayu.storage.migrations import SchemaMode
                from cayu.storage.tasks_postgres import PostgresTaskStore

                store = PostgresTaskStore(dsn, schema_mode=SchemaMode.CREATE)
                try:
                    await exercise(store, clock)
                finally:
                    await store.close()

    asyncio.run(scenario())


def test_execution_check_is_bounded_and_respects_store_support(monkeypatch):
    from tests.core.test_task_cloud_worker_exits import _started_claim

    from cayu.tasks import InMemoryTaskStore, TaskStore

    _stub_record(monkeypatch, WorkerExitRecord(exits=(WorkerExit(ARN_OLD, "stopped"),)))
    monkeypatch.setattr(exits_module, "FENCED_TASKS_REPORT_MAX", 2)
    calls = []

    class CustomStore(InMemoryTaskStore):
        async def _local_execution_blocked_task_ids(self, task_ids):
            calls.append(list(task_ids))
            return await TaskStore._local_execution_blocked_task_ids(self, task_ids)

    async def scenario():
        clock = _Clock()
        store = CustomStore(clock=clock, ownership_clock=clock)
        owner = worker_id_for_run("jobs", ARN_OLD)
        assert (await exits_module.fenced_tasks_report(store))["tasks"] == []
        for name in ("first", "ordinary", "extra"):
            task = await _started_claim(store, name, owner, restartable=name != "ordinary")
            await store.request_claimed_task_cancellation(
                name, owner, error={"code": "operator"}, claim_generation=task.claim_generation
            )
            clock.value += timedelta(seconds=1)
        clock.value += timedelta(hours=1)
        report = await exits_module.fenced_tasks_report(store)
        assert report["truncated"] and calls == [["first"]]
        assert [row["settles_by"] for row in report["tasks"]] == ["person", "cloud_exit_record"]
        store.supports_local_execution_attempts = False
        report = await exits_module.fenced_tasks_report(store)
        assert all(row["settleable"] for row in report["tasks"])

        async def failed_read(task_ids):
            raise ConnectionError("attempts unavailable")

        store.supports_local_execution_attempts = True
        monkeypatch.setattr(store, "_local_execution_blocked_task_ids", failed_read)
        with pytest.raises(ConnectionError, match="attempts unavailable"):
            await exits_module.fenced_tasks_report(store)

    asyncio.run(scenario())


def test_inspect_checks_local_effects_before_recommending_reconciliation(capsys):
    from tests.core.test_task_cloud_worker_exits import _started_claim

    from cayu.cli.inspect import _inspect_fenced_tasks
    from cayu.tasks import InMemoryTaskStore

    async def prepare():
        clock = _Clock()
        store = InMemoryTaskStore(clock=clock, ownership_clock=clock)
        async with CayuApp(task_store=store, enable_logging=False) as app:
            for name in ("recorded", "bare", "running"):
                task = await _started_claim(store, name, "owner", restartable=True)
                await _attempt(app, store, task, "running" if name == "running" else "unknown")
                if name == "recorded":
                    await store.request_claimed_task_cancellation(
                        name,
                        "owner",
                        error={"code": "operator"},
                        claim_generation=task.claim_generation,
                    )
        clock.value += timedelta(hours=1)
        return store

    store = asyncio.run(prepare())
    assert _inspect_fenced_tasks(CayuApp(task_store=store), "json", ()) == 0
    rows = json.loads(capsys.readouterr().out)["fenced_tasks"]
    advice = {row["task_id"]: row["settle"] for row in rows}
    request = "request_claimed_task_cancellation"
    reconcile = "reconcile_abandoned_task_cancellation"
    assert request not in advice["recorded"] and "reclamation" not in advice["recorded"]
    for name in ("bare", "running"):
        step = advice[name]
        assert "reclamation only if" in step and "retry-admissible receipt" in step
        assert "terminal unknown outcome cannot be replaced" in step
        assert step.index(request) < step.index(reconcile)
        assert "worker_id" in step and "claim_generation" in step and "operator reason" in step
        assert "Stop if the claim changes" in step
    assert _inspect_fenced_tasks(CayuApp(task_store=store), "table", ()) == 0
    text = capsys.readouterr().out
    for step in advice.values():
        assert step in text and "external effects" in step
        assert "old worker and command can no longer act" in step
        assert reconcile in step and "evidence for the same claim" in step
    assert "restart_abandoned_task" not in text
