"""Settling fenced tasks from Cayu Cloud's worker exit record."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import cloud_worker_exits as exits_module
from cayu.tasks.cloud_worker_exits import (
    CLOUD_WORKER_EXIT_VALIDATOR_ID,
    WorkerExit,
    WorkerExitRecord,
    WorkerExitsUnavailable,
    WorkerExitsUnsupported,
    cloud_worker_exit_settler,
    cloud_worker_id,
    exited_run_references,
    read_cloud_worker_exits,
    reconcile_tasks_of_exited_workers,
    worker_id_for_run,
)
from cayu.tasks.creation import TaskCreate
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import Task, TaskStatus
from cayu.tasks.store import TaskStore

LEASE_SECONDS = 30
ARN_OLD = "arn:aws:ecs:region:account:task/agents/old"
ARN_LIVE = "arn:aws:ecs:region:account:task/agents/live"
MARKER = "0123456789abcdef0123456789abcdef"
EXITS_URL = "https://cloud.example.test/v1/agent-worker/exits"
STOPPED_AT = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _fresh_process_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(exits_module, "_process_reference", None)
    monkeypatch.setattr(exits_module, "_process_reference_read", False)


class _Clock:
    def __init__(self) -> None:
        self.value = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=1)

    def __call__(self) -> datetime:
        return self.value


async def _started_claim(store: TaskStore, task_id: str, worker_id: str, **create) -> Task:
    await store.create_task(TaskCreate(task_id=task_id, type="scan", **create))
    claimed = await store.claim_task(worker_id, TaskQuery(type="scan"), lease_seconds=LEASE_SECONDS)
    assert claimed is not None and claimed.id == task_id
    assert claimed.lease_expires_at is not None
    return await store.mark_claimed_task_execution_started(
        task_id, worker_id, claimed.lease_expires_at
    )


def _record(*entries: WorkerExit) -> WorkerExitRecord:
    return WorkerExitRecord(exits=entries)


def test_settles_only_tasks_of_runs_cloud_recorded_stopped(tmp_path: Path) -> None:
    async def scenario() -> None:
        clock = _Clock()
        store = SQLiteTaskStore(tmp_path / "tasks.db", ownership_clock=clock)
        old = worker_id_for_run("jobs", ARN_OLD)
        k8s = worker_id_for_run("jobs", f"cayu-worker-run:{MARKER}")
        started = [
            await _started_claim(store, "ecs-old", old),
            await _started_claim(store, "k8s-old", k8s),
            await _started_claim(store, "still-running", worker_id_for_run("jobs", ARN_LIVE)),
            await _started_claim(store, "plain-id", "jobs"),
            await _started_claim(store, "gone-run", worker_id_for_run("jobs", "arn:aws:x")),
            await _started_claim(store, "restartable", old, restartable=True),
        ]
        clock.value = max(t.lease_expires_at for t in started) + timedelta(seconds=1)  # type: ignore[type-var]
        assert await store.reclaim_expired(query=TaskQuery(type="scan")) == []

        record = _record(
            WorkerExit(ARN_OLD, "stopped", stopped_at=STOPPED_AT, reason="OOMKilled"),
            WorkerExit("containerd://abc", "stopped", stopped_at=STOPPED_AT, run_marker=MARKER),
            WorkerExit(ARN_LIVE, "stopping"),
            WorkerExit("arn:aws:x", "gone"),
        )
        settled = await reconcile_tasks_of_exited_workers(store, record, settlement="restart")
        by_id = {task.id: task for task in settled}
        assert sorted(by_id) == ["ecs-old", "k8s-old", "restartable"]
        assert by_id["ecs-old"].status is TaskStatus.CANCELLED
        assert by_id["restartable"].status is TaskStatus.PENDING
        payload = by_id["ecs-old"].status_payload
        assert payload is not None
        evidence = payload["cancellation_reconciliation"]["evidence"]
        assert evidence["validator_id"] == CLOUD_WORKER_EXIT_VALIDATOR_ID
        assert evidence["evidence_id"].startswith(
            f"cloud-worker-stopped-at:{STOPPED_AT.isoformat()}:lease-expired-at:"
        )
        fenced = TaskQuery(fenced_after_worker_loss=True)
        assert sorted(t.id for t in await store.list_tasks(fenced)) == [
            "gone-run",
            "plain-id",
            "still-running",
        ]
        # "gone" proves nothing unless the caller accepts it.
        [gone] = await reconcile_tasks_of_exited_workers(store, record, accept_gone=True)
        assert gone.id == "gone-run"
        await store.close()

    asyncio.run(scenario())


def test_exited_references_and_worker_ids() -> None:
    record = _record(
        WorkerExit(ARN_OLD, "stopped"),
        WorkerExit("containerd://abc", "stopped", run_marker=MARKER),
        WorkerExit(ARN_LIVE, "stopping"),
        WorkerExit("arn:aws:x", "gone"),
    )
    assert exited_run_references(record) == {
        ARN_OLD,
        "containerd://abc",
        f"cayu-worker-run:{MARKER}",
    }
    assert "arn:aws:x" in exited_run_references(record, accept_gone=True)
    assert worker_id_for_run("jobs", None) == "jobs"
    assert worker_id_for_run("jobs", ARN_OLD) != worker_id_for_run("jobs", ARN_LIVE)
    assert ARN_OLD not in worker_id_for_run("jobs", ARN_OLD)
    with pytest.raises(ValueError):
        worker_id_for_run("a@cloud-run:b", ARN_OLD)


def test_cloud_worker_id_reads_the_ecs_task_arn_once() -> None:
    calls: list[str] = []

    def metadata(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, json={"TaskARN": ARN_OLD})

    environ = {
        "ECS_CONTAINER_METADATA_URI_V4": "http://169.254.170.2/v4/abc",
        "CAYU_WORKER_EXITS_URL": EXITS_URL,
    }
    transport = httpx.MockTransport(metadata)
    first = asyncio.run(cloud_worker_id("jobs", environ, transport=transport))
    second = asyncio.run(cloud_worker_id("timers", environ, transport=transport))
    assert first == worker_id_for_run("jobs", ARN_OLD)
    assert second == worker_id_for_run("timers", ARN_OLD)
    assert calls == ["http://169.254.170.2/v4/abc/task"]


def test_cloud_worker_id_writes_a_kubernetes_run_marker(tmp_path: Path) -> None:
    log = tmp_path / "termination-log"
    log.write_text("", encoding="utf-8")
    environ = {"KUBERNETES_SERVICE_HOST": "10.0.0.1", "CAYU_WORKER_EXITS_URL": EXITS_URL}
    worker_id = asyncio.run(cloud_worker_id("jobs", environ, termination_log=log))
    written = log.read_text(encoding="utf-8")
    assert written.startswith("cayu-worker-run:") and len(written) == len("cayu-worker-run:") + 32
    assert worker_id == worker_id_for_run("jobs", written)

    # Another process of the same container run reuses the marker instead of replacing it.
    exits_module._process_reference_read = False
    again = asyncio.run(cloud_worker_id("jobs", environ, termination_log=log))
    assert again == worker_id
    assert log.read_text(encoding="utf-8") == written


def test_kubernetes_outside_cayu_cloud_leaves_the_termination_log_alone(tmp_path: Path) -> None:
    log = tmp_path / "termination-log"
    log.write_text("", encoding="utf-8")
    environ = {"KUBERNETES_SERVICE_HOST": "10.0.0.1"}
    assert asyncio.run(cloud_worker_id("jobs", environ, termination_log=log)) == "jobs"
    assert log.read_text(encoding="utf-8") == ""


def test_cloud_worker_id_outside_cloud_is_the_name(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    assert asyncio.run(cloud_worker_id("jobs", {}, termination_log=missing)) == "jobs"


def test_read_cloud_worker_exits() -> None:
    seen: list[httpx.Request] = []
    body = {
        "application_id": "invoices",
        "looked_at": "2026-01-02T03:05:00Z",
        "exits": [
            {
                "instance": ARN_OLD,
                "state": "stopped",
                "stopped_at": "2026-01-02T03:04:05+00:00",
                "reason": "OOMKilled",
                "exit_code": 137,
            },
            {"instance": "containerd://abc", "state": "stopped", "run_marker": MARKER},
            {"instance": "containerd://def", "state": "stopped", "run_marker": "not-hex"},
        ],
    }

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=body)

    environ = {"CAYU_WORKER_EXITS_URL": EXITS_URL, "CAYU_ATTENTION_HANDOFF_TOKEN": "agent-token"}
    record = asyncio.run(read_cloud_worker_exits(environ, transport=httpx.MockTransport(handle)))
    assert seen[0].headers["authorization"] == "Bearer agent-token"
    assert record.looked_at == datetime(2026, 1, 2, 3, 5, tzinfo=UTC)
    assert record.exits[0] == WorkerExit(
        ARN_OLD, "stopped", stopped_at=STOPPED_AT, reason="OOMKilled", exit_code=137
    )
    assert record.exits[1].run_marker == MARKER
    assert record.exits[2].run_marker is None

    with pytest.raises(WorkerExitsUnsupported):
        asyncio.run(read_cloud_worker_exits({}))
    not_served = httpx.MockTransport(lambda request: httpx.Response(404))
    with pytest.raises(WorkerExitsUnsupported):
        asyncio.run(read_cloud_worker_exits(environ, transport=not_served))
    refused = httpx.MockTransport(lambda request: httpx.Response(401, json={}))
    with pytest.raises(WorkerExitsUnavailable) as raised:
        asyncio.run(read_cloud_worker_exits(environ, transport=refused))
    assert "agent-token" not in str(raised.value)


def test_settler_is_on_only_where_cloud_binds_the_record(tmp_path: Path) -> None:
    store = SQLiteTaskStore(tmp_path / "tasks.db")
    bound = {"CAYU_WORKER_EXITS_URL": EXITS_URL}
    assert cloud_worker_exit_settler(store, environ={}) is None
    assert cloud_worker_exit_settler(store, environ=bound) is not None
    opted_out = {**bound, "CAYU_WORKER_CLOUD_EXIT_SETTLEMENT": "0"}
    assert cloud_worker_exit_settler(store, environ=opted_out) is None
    assert cloud_worker_exit_settler(store, enabled=False, environ=bound) is None
    # Asked for outside Cloud: it turns itself off after one look.
    settler = cloud_worker_exit_settler(store, enabled=True, environ={})
    assert settler is not None
    assert asyncio.run(settler.run()) == []
    assert not settler.active
    asyncio.run(store.close())


def test_task_worker_settles_from_cloud_exits_on_its_cadence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cayu.applications import CayuApp
    from cayu.tasks.worker import run_task_worker

    async def scenario() -> None:
        clock = _Clock()
        store = SQLiteTaskStore(tmp_path / "tasks.db", ownership_clock=clock)
        old = await _started_claim(store, "lost", worker_id_for_run("jobs", ARN_OLD))
        assert old.lease_expires_at is not None
        clock.value = old.lease_expires_at + timedelta(seconds=1)
        record = _record(WorkerExit(ARN_OLD, "stopped", stopped_at=STOPPED_AT))

        async def read(environ=None, *, transport=None):
            return record

        monkeypatch.setenv("CAYU_WORKER_EXITS_URL", EXITS_URL)
        monkeypatch.delenv("CAYU_WORKER_CLOUD_EXIT_SETTLEMENT", raising=False)
        monkeypatch.setattr(exits_module, "read_cloud_worker_exits", read)
        app = CayuApp(task_store=store, enable_logging=False)
        stop = asyncio.Event()

        async def handler(_app, task, _worker_id) -> None:
            raise AssertionError(f"{task.id} should not be claimed")

        async def watch() -> None:
            while True:
                task = await store.load_task("lost")
                if task is not None and task.status is TaskStatus.CANCELLED:
                    stop.set()
                    return
                await asyncio.sleep(0.02)

        watcher = asyncio.create_task(watch())
        await asyncio.wait_for(
            run_task_worker(
                app,
                store,
                handler,
                worker_id=worker_id_for_run("jobs", ARN_LIVE),
                query=TaskQuery(type="scan"),
                poll_interval_s=0.02,
                reclaim_every_s=0.02,
                recover_interrupted_handoffs=False,
                # A cap is accepted for Cloud settlement without single-worker recovery.
                max_abandoned_restarts=5,
                stop=stop,
            ),
            timeout=10,
        )
        await watcher
        await app.aclose()
        await store.close()

    asyncio.run(scenario())


def test_settler_uses_the_worker_restart_cap_and_limit_callback(tmp_path: Path) -> None:
    async def scenario() -> None:
        clock = _Clock()
        store = SQLiteTaskStore(tmp_path / "tasks.db", ownership_clock=clock)
        lost = await _started_claim(
            store, "lost", worker_id_for_run("jobs", ARN_OLD), restartable=True
        )
        assert lost.lease_expires_at is not None
        clock.value = lost.lease_expires_at + timedelta(seconds=1)
        await store.reclaim_expired(query=TaskQuery(type="scan"))
        record = _record(WorkerExit(ARN_OLD, "stopped", stopped_at=STOPPED_AT))
        reached: list[str] = []

        async def read(environ=None, *, transport=None):
            return record

        settler = cloud_worker_exit_settler(
            store,
            enabled=True,
            environ={"CAYU_WORKER_EXITS_URL": EXITS_URL},
            max_restarts=0,
            on_restart_limit_reached=lambda task: reached.append(task.id),
        )
        assert settler is not None
        original = exits_module.read_cloud_worker_exits
        exits_module.read_cloud_worker_exits = read  # ty: ignore[invalid-assignment]
        try:
            [settled] = await settler.run()
        finally:
            exits_module.read_cloud_worker_exits = original
        # A cap of 0 cancels at once instead of restarting, and the callback hears of it.
        assert settled.status is TaskStatus.CANCELLED
        assert reached == ["lost"]
        assert not settler.last_run_failed
        await store.close()

    asyncio.run(scenario())


def test_settler_reports_a_failed_read(tmp_path: Path) -> None:
    store = SQLiteTaskStore(tmp_path / "tasks.db")
    failing = httpx.MockTransport(lambda request: httpx.Response(503, json={}))
    settler = cloud_worker_exit_settler(
        store,
        enabled=True,
        environ={"CAYU_WORKER_EXITS_URL": EXITS_URL, "CAYU_ATTENTION_HANDOFF_TOKEN": "t"},
        transport=failing,
    )
    assert settler is not None
    assert asyncio.run(settler.run()) == []
    assert settler.last_run_failed and settler.active
    asyncio.run(store.close())


def test_a_restart_cap_needs_restart_or_cloud_settlement() -> None:
    from cayu.tasks.abandoned import restart_abandoned_from_environment

    with pytest.raises(ValueError, match="Cayu Cloud"):
        restart_abandoned_from_environment(False, 5, reconcile_abandoned_after_s=None)
    _, cap = restart_abandoned_from_environment(
        False, 5, reconcile_abandoned_after_s=None, cloud_exit_settlement=True
    )
    assert cap == 5


def test_a_run_whose_pod_cloud_found_deleted_is_settled_and_a_plain_gone_one_is_not(
    tmp_path: Path,
) -> None:
    def gone(marker: str, **fields) -> WorkerExit:
        return WorkerExit(f"containerd://{marker[0]}", "gone", run_marker=marker, **fields)

    proven, unproven = "a" * 32, "b" * 32

    async def scenario() -> None:
        clock = _Clock()
        store = SQLiteTaskStore(tmp_path / "tasks.db", ownership_clock=clock)
        for task_id, marker in (("proven", proven), ("unproven", unproven)):
            await _started_claim(
                store,
                task_id,
                worker_id_for_run("jobs", f"cayu-worker-run:{marker}"),
                restartable=True,
            )
        clock.value += timedelta(seconds=LEASE_SECONDS + 1)
        await store.reclaim_expired(query=TaskQuery(type="scan"))
        record = _record(
            gone(proven, stop_requested_at=STOPPED_AT, ended_by="pod_deleted"),
            # Cloud asked it to stop too, but nothing shows that it did.
            gone(unproven, stop_requested_at=STOPPED_AT),
        )
        (settled,) = await reconcile_tasks_of_exited_workers(store, record, settlement="restart")
        assert (settled.id, settled.status) == ("proven", TaskStatus.PENDING)
        (restart,) = settled.restart_history
        assert (
            f"cloud-worker-pod-deleted:stop-requested-at:{STOPPED_AT.isoformat()}"
            in restart.evidence_id
        )
        await store.close()

    asyncio.run(scenario())


def test_a_kubernetes_run_tells_cloud_its_marker_and_pod_once(tmp_path: Path, caplog) -> None:
    import json

    log = tmp_path / "termination-log"
    environ = {
        "KUBERNETES_SERVICE_HOST": "10.0.0.1",
        "CAYU_WORKER_EXITS_URL": EXITS_URL,
        "CAYU_ATTENTION_HANDOFF_TOKEN": "agent-token",
        "HOSTNAME": "jobs-worker-1",
    }

    def start(answer: int | Exception, **changes) -> list[httpx.Request]:
        seen: list[httpx.Request] = []

        def cloud(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            if isinstance(answer, Exception):
                raise answer
            return httpx.Response(answer)

        log.write_text("", encoding="utf-8")
        exits_module._process_reference_read = False
        for name in ("jobs", "timers"):
            worker_id = asyncio.run(
                cloud_worker_id(
                    name,
                    environ | changes,
                    termination_log=log,
                    transport=httpx.MockTransport(cloud),
                )
            )
            # Whatever Cloud answers, the worker has its id.
            assert worker_id == worker_id_for_run(name, log.read_text(encoding="utf-8"))
        return seen

    (request,) = start(204)
    assert (request.method, str(request.url)) == (
        "POST",
        "https://cloud.example.test/v1/agent-worker/run",
    )
    assert request.headers["authorization"] == "Bearer agent-token"
    assert json.loads(request.content) == {
        "run_marker": log.read_text(encoding="utf-8").removeprefix("cayu-worker-run:"),
        "instance": "jobs-worker-1",
    }
    # Another process of the same container run reads the marker, and has nothing to report.
    exits_module._process_reference_read = False

    def refuse(request: httpx.Request) -> httpx.Response:
        raise AssertionError("already reported")

    asyncio.run(
        cloud_worker_id("jobs", environ, termination_log=log, transport=httpx.MockTransport(refuse))
    )
    assert caplog.text == ""
    # A Cloud that predates the report says nothing worth a warning.
    assert len(start(404)) == 1
    assert caplog.text == ""
    assert start(204, HOSTNAME="") == []
    assert len(start(503)) == 1
    assert "HTTP 503" in caplog.text
    start(httpx.ConnectError("down"))
    assert "ConnectError" in caplog.text
    assert "agent-token" not in caplog.text


def test_a_stop_the_platform_asked_for_uses_none_of_the_tasks_restarts(tmp_path: Path) -> None:
    from cayu.tasks.restart import abandoned_restarts_used

    async def scenario() -> None:
        clock = _Clock()
        store = SQLiteTaskStore(tmp_path / "tasks.db", ownership_clock=clock)
        await store.create_task(
            TaskCreate(task_id="long", type="scan", restartable=True, max_restarts=1)
        )

        async def lose(run: str, *, stopped: bool) -> Task:
            worker_id = worker_id_for_run("jobs", run)
            claimed = await store.claim_task(
                worker_id, TaskQuery(type="scan"), lease_seconds=LEASE_SECONDS
            )
            assert claimed is not None and claimed.lease_expires_at is not None
            await store.mark_claimed_task_execution_started(
                "long", worker_id, claimed.lease_expires_at
            )
            clock.value += timedelta(seconds=LEASE_SECONDS + 1)
            await store.reclaim_expired(query=TaskQuery(type="scan"))
            entry = WorkerExit(
                run,
                "stopped",
                stopped_at=STOPPED_AT,
                stop_requested_at=STOPPED_AT if stopped else None,
            )
            (settled,) = await reconcile_tasks_of_exited_workers(
                store, _record(entry), settlement="restart"
            )
            return settled

        for number in range(3):
            task = await lose(f"deploy-{number}", stopped=True)
            assert (task.status, abandoned_restarts_used(task)) == (TaskStatus.PENDING, 0)
        task = await lose("crash", stopped=False)
        assert (task.status, abandoned_restarts_used(task)) == (TaskStatus.PENDING, 1)
        assert len(task.restart_history) == task.restart_count == 4
        # A deploy still restarts it; the next crash is one too many.
        task = await lose("deploy", stopped=True)
        assert task.status is TaskStatus.PENDING
        assert (await lose("crash-again", stopped=False)).status is TaskStatus.CANCELLED
        await store.close()

    asyncio.run(scenario())


def test_a_task_that_allows_no_restart_gets_none_after_a_stop_either() -> None:
    from cayu.tasks.restart import abandoned_restart_allowed, restarts_after_stop

    def task(**fields) -> Task:
        values = {
            "id": "one",
            "restart_history": (),
            "interrupted_handoff_id": None,
            "session_id": None,
            "status": TaskStatus.CLAIMED,
            "status_reason": None,
            "status_payload": None,
            "worker_id": "jobs-1",
            "lease_expires_at": STOPPED_AT,
        }
        return Task.model_construct(**(values | fields))

    assert restarts_after_stop(task(restartable=True, max_restarts=None))
    assert not restarts_after_stop(task(restartable=True, max_restarts=0))
    assert not restarts_after_stop(task(restartable=False, max_restarts=None))
    # One attached to a session can't be restarted once its claim is lost, and one someone
    # asked to cancel never is.
    assert not restarts_after_stop(task(restartable=True, max_restarts=None, session_id="s"))
    cancelled = {
        "status_reason": "cancellation_requested",
        "status_payload": {"error": {"code": "cancelled"}},
    }
    assert not restarts_after_stop(task(restartable=True, max_restarts=None, **cancelled))
    none = task(restartable=True, max_restarts=0)
    assert not abandoned_restart_allowed(none, default=2, planned=True)


def test_the_single_task_restart_honours_a_recorded_stop_and_repeats(
    tmp_path: Path, caplog
) -> None:
    from cayu.tasks.abandoned import FencedTaskMonitor, reconcile_abandoned_tasks
    from cayu.tasks.restart import abandoned_restarts_used, restart_abandoned_task
    from cayu.tasks.worker_stops import TaskWorkerStop

    async def scenario() -> None:
        clock = _Clock()
        store = SQLiteTaskStore(tmp_path / "tasks.db", ownership_clock=clock)

        async def lose(task_id: str, worker_id: str, *, stopped: bool) -> None:
            claimed = await store.claim_task(
                worker_id, TaskQuery(type="scan"), lease_seconds=LEASE_SECONDS
            )
            assert claimed is not None and claimed.id == task_id
            assert claimed.lease_expires_at is not None
            await store.mark_claimed_task_execution_started(
                task_id, worker_id, claimed.lease_expires_at
            )
            if stopped:
                await store.save_task_worker_stop(
                    TaskWorkerStop(
                        task_id=task_id,
                        worker_id=worker_id,
                        claim_generation=claimed.claim_generation,
                        requested_at=clock.value,
                    )
                )
            clock.value += timedelta(seconds=LEASE_SECONDS + 1)
            await store.reclaim_expired(query=TaskQuery(type="scan"))

        async def restart(evidence_id: str) -> Task:
            return await restart_abandoned_task(
                store,
                "long",
                validator_id="service.exits",
                validator_version="1",
                evidence_id=evidence_id,
            )

        await store.create_task(
            TaskCreate(task_id="long", type="scan", restartable=True, max_restarts=1)
        )
        await lose("long", "one", stopped=False)
        assert abandoned_restarts_used(await restart("process-exit:1")) == 1
        # Its one counted restart is used, and its worker was asked to stop.
        await lose("long", "two", stopped=True)
        monitor = FencedTaskMonitor(
            store,
            worker_id="three",
            query=None,
            reconcile_abandoned_after_s=3600,
            settlement="restart",
        )
        await monitor.scan()
        assert "uses none of its restarts" in caplog.text
        restarted = await restart("process-exit:2")
        assert (restarted.status, abandoned_restarts_used(restarted)) == (TaskStatus.PENDING, 1)
        assert restarted.restart_history[-1].evidence_id == "planned-stop:process-exit:2"
        assert await store.load_task_worker_stops(["long"]) == []
        # The same evidence again changes nothing.
        assert await restart("process-exit:2") == restarted

        # Cancelling says what it always said.
        await lose("long", "three", stopped=True)
        (cancelled,) = await reconcile_abandoned_tasks(
            store, live_worker_ids=(), validator_id="service.exits", validator_version="1"
        )
        assert cancelled.status_payload is not None
        reconciliation = cancelled.status_payload["cancellation_reconciliation"]
        assert reconciliation["evidence"]["evidence_id"].startswith("lease-expired-at:")
        await store.close()

    asyncio.run(scenario())
