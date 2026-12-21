"""`cayu task series skip`: cancel one occurrence with its schedule revision; the series goes on."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from cayu.cli import main
from cayu.cli._task_series import _LocalSeriesStore, _skip
from cayu.storage import SQLiteTaskStore
from cayu.storage.migrations import SchemaMode
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskRecurrence,
    TaskSeries,
    occurrence_task_id,
)
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import TaskStatus
from cayu.tasks.store import TaskStore

# Tomorrow's occurrence of a daily series, so the one queued is not due yet.
START = datetime.now(UTC).replace(microsecond=0) + timedelta(days=1)
DAY = timedelta(days=1)


def _series(series_id: str) -> TaskSeries:
    return TaskSeries(
        series_id=series_id,
        recurrence=TaskRecurrence(every_seconds=86400, start_at=START),
        task=TaskCreate(type=f"report-{series_id}"),
    )


def _store(backend: str, tmp_path: Path, request: pytest.FixtureRequest) -> TaskStore:
    if backend == "memory":
        return InMemoryTaskStore()
    if backend == "sqlite":
        return SQLiteTaskStore(tmp_path / "tasks.db")
    from cayu.storage import PostgresTaskStore

    dsn = request.getfixturevalue("postgres_dsn")
    return PostgresTaskStore(dsn, schema_mode=SchemaMode.MIGRATE)


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_a_skipped_occurrence_queues_the_next_and_its_time_stays_used(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    async def scenario() -> None:
        raw = _store(backend, tmp_path, request)
        store = _LocalSeriesStore(raw)
        series = _series(f"weekly-{backend}")
        try:
            await raw.save_task_series(series)
            first = occurrence_task_id(series.series_id, START)
            skipped = await _skip(store, series.series_id, None)
            assert (skipped["task_id"], skipped["outcome"]) == (first, "cancelled")
            second = occurrence_task_id(series.series_id, START + DAY)
            assert skipped["state"].next_task_id == second
            cancelled = await raw.load_task(first)
            assert cancelled is not None and cancelled.status is TaskStatus.CANCELLED
            # Unlike a withdrawn occurrence, a skipped one used up its time: saving the
            # series again with requeue keeps the next one and never queues it again.
            again = await raw.save_task_series(series, requeue=True)
            assert again.next_task_id == second
            assert await raw.load_task(f"{first}-2") is None
            # Skipping it again reads it as done, without a second cancellation.
            repeated = await _skip(store, series.series_id, first)
            assert repeated["outcome"] == "already_cancelled"
            assert repeated["state"].next_task_id == second
        finally:
            close = getattr(raw, "close", None)
            if close is not None:
                await close()

    asyncio.run(scenario())


def test_a_running_occurrence_is_asked_to_stop() -> None:
    async def scenario() -> None:
        raw = InMemoryTaskStore()
        store = _LocalSeriesStore(raw)
        series = TaskSeries(
            series_id="hourly",
            recurrence=TaskRecurrence(
                every_seconds=3600,
                start_at=datetime.now(UTC).replace(microsecond=0) - timedelta(seconds=5),
            ),
            task=TaskCreate(type="report-hourly"),
        )
        state = await raw.save_task_series(series)
        claimed = await raw.claim_task("worker", TaskQuery(type="report-hourly"))
        assert claimed is not None and claimed.id == state.next_task_id
        skipped = await _skip(store, "hourly", None)
        assert skipped["outcome"] == "stopping"
        assert (await _skip(store, "hourly", None))["outcome"] == "already_stopping"
        # It keeps its worker until the handler stops; the series still names it.
        current = await raw.load_task(claimed.id)
        assert current is not None and current.worker_id == "worker"
        assert (await raw.load_task_series("hourly")).next_task_id == claimed.id

    asyncio.run(scenario())


def test_a_stale_revision_reads_as_a_change_to_run_again() -> None:
    async def scenario() -> None:
        raw = InMemoryTaskStore()
        state = await raw.save_task_series(_series("daily"))
        assert state.next_task_id is not None
        with pytest.raises(ValueError, match="changed while it was being skipped"):
            await _LocalSeriesStore(raw).cancel_occurrence(
                state.next_task_id, operation_id="task-series-skip-r9", expected_revision=9
            )

    asyncio.run(scenario())


@pytest.fixture
def database(tmp_path: Path) -> Path:
    path = tmp_path / "cayu.db"

    async def seed() -> None:
        store = SQLiteTaskStore(path)
        try:
            await store.save_task_series(_series("daily"))
            await store.save_task_series(_series("other"))
        finally:
            await store.close()

    asyncio.run(seed())
    return path


def _json(capsys: pytest.CaptureFixture[str], *arguments: str, code: int = 0) -> dict:
    assert main(["task", "series", *arguments, "--json"]) == code
    return json.loads(capsys.readouterr().out)


def test_skip_on_a_local_store(database: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = ("--sqlite", str(database))
    first = occurrence_task_id("daily", START)
    skipped = _json(capsys, "skip", "daily", *db)
    assert (skipped["task_id"], skipped["outcome"]) == (first, "cancelled")
    assert skipped["series"]["next_task_id"] == occurrence_task_id("daily", START + DAY)

    assert main(["task", "series", "skip", "daily", *db]) == 0
    out = capsys.readouterr().out
    second = occurrence_task_id("daily", START + DAY)
    assert f"Skipped occurrence {second}." in out
    assert f"Next occurrence: {occurrence_task_id('daily', START + 2 * DAY)}" in out

    other = occurrence_task_id("other", START)
    refused = _json(capsys, "skip", "daily", "--task", other, *db, code=1)
    assert "isn't an occurrence of series daily" in refused["error"]["message"]
    assert "No task series nope" in _json(capsys, "skip", "nope", *db, code=1)["error"]["message"]
    missing = _json(capsys, "skip", "daily", "--task", "daily@none", *db, code=1)
    assert "No task daily@none" in missing["error"]["message"]


def test_skip_on_a_paused_series_queues_nothing_until_it_resumes(
    database: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = ("--sqlite", str(database))
    _json(capsys, "pause", "daily", *db)
    assert main(["task", "series", "skip", "daily", *db]) == 0
    assert "is paused; resuming it queues the next occurrence" in capsys.readouterr().out
    resumed = _json(capsys, "resume", "daily", *db)["series"]
    assert resumed["next_task_id"] == occurrence_task_id("daily", START + DAY)


def test_through_a_server_and_a_cloud_agent(monkeypatch, capsys) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from cayu import CayuApp
    from cayu.cli import _cloud_agent_api
    from cayu.cli._cloud_agent_api import CayuApi
    from cayu.server import ServerConfig, create_server

    store = InMemoryTaskStore()
    asyncio.run(store.save_task_series(_series("daily")))
    app = CayuApp(task_store=store, enable_logging=False)
    server = ("--server-url", "http://127.0.0.1:8000")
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
        first = occurrence_task_id("daily", START)
        # Plain `cayu task cancel` is refused for a managed schedule, and says what to use.
        assert main(["task", "cancel", first, *server]) == 1
        assert "cayu task series skip SERIES_ID" in capsys.readouterr().err

        skipped = _json(capsys, "skip", "daily", "--application", "reports")
        assert skipped["source"]["kind"] == "cayu_cloud"
        assert (skipped["task_id"], skipped["outcome"]) == (first, "cancelled")
        second = occurrence_task_id("daily", START + DAY)
        assert skipped["series"]["next_task_id"] == second
        again = _json(capsys, "skip", "daily", "--task", first, *server)
        assert again["outcome"] == "already_cancelled"
        assert _json(capsys, "skip", "daily", *server)["task_id"] == second
        missing = _json(capsys, "skip", "daily", "--task", "daily@none", *server, code=1)
        assert "No task daily@none" in missing["error"]["message"]


def test_a_series_id_with_a_slash_through_a_server(monkeypatch, capsys) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from cayu import CayuApp
    from cayu.cli._cloud_agent_api import CayuApi
    from cayu.server import ServerConfig, create_server

    store = InMemoryTaskStore()
    asyncio.run(store.save_task_series(_series("reports/daily")))
    app = CayuApp(task_store=store, enable_logging=False)
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        original = CayuApi.__init__

        def through_test_client(self, base_url, *args, **kwargs):
            kwargs["http"] = client
            original(self, "http://testserver", *args, **kwargs)

        monkeypatch.setattr(CayuApi, "__init__", through_test_client)
        server = ("--server-url", "http://127.0.0.1:8000")
        skipped = _json(capsys, "skip", "reports/daily", *server)
        assert skipped["task_id"] == occurrence_task_id("reports/daily", START)
        assert skipped["outcome"] == "cancelled" and skipped["series_read"] is True


class _LostAnswer:
    """An agent that commits the cancellation and loses its answer, then can't be read."""

    def __init__(self, store: InMemoryTaskStore, *, cancel_fails: bool) -> None:
        self.local = _LocalSeriesStore(store)
        self.cancel_fails = cancel_fails
        self.series_reads = 0

    async def load_task_series(self, series_id):
        from cayu.cli._cloud_agent_api import CayuApiError

        self.series_reads += 1
        if self.series_reads > 1:
            raise CayuApiError("unreachable", "The agent could not be reached.")
        return await self.local.load_task_series(series_id)

    async def load_occurrence(self, task_id):
        return await self.local.load_occurrence(task_id)

    async def cancel_occurrence(self, task_id, **kwargs):
        from cayu.cli._cloud_agent_api import CayuApiError

        kind = await self.local.cancel_occurrence(task_id, **kwargs)
        if self.cancel_fails:
            raise CayuApiError("outcome_unknown", "The server did not confirm the mutation.")
        return kind


def test_a_lost_answer_names_the_occurrence_so_a_rerun_skips_no_other() -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        await store.save_task_series(_series("daily"))
        first = occurrence_task_id("daily", START)
        lost = _LostAnswer(store, cancel_fails=True)
        with pytest.raises(ValueError, match=f"--task {first}"):
            await _skip(lost, "daily", None)
        # The rerun the message names finds this occurrence cancelled, and the next one
        # stays queued.
        again = await _skip(_LocalSeriesStore(store), "daily", first)
        assert again["outcome"] == "already_cancelled"
        second = await store.load_task(occurrence_task_id("daily", START + DAY))
        assert second is not None and second.status is TaskStatus.PENDING

    asyncio.run(scenario())


def test_a_series_that_cant_be_read_after_the_skip_keeps_the_skip() -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        await store.save_task_series(_series("daily"))
        skipped = await _skip(_LostAnswer(store, cancel_fails=False), "daily", None)
        assert skipped["outcome"] == "cancelled"
        assert skipped["series_read"] is False and skipped["state"] is None
        cancelled = await store.load_task(skipped["task_id"])
        assert cancelled is not None and cancelled.status is TaskStatus.CANCELLED

    asyncio.run(scenario())


def test_an_occurrence_fenced_after_worker_loss_is_not_reported_skipped() -> None:
    async def scenario() -> None:
        now = [datetime.now(UTC).replace(microsecond=0)]
        store = InMemoryTaskStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
        series = TaskSeries(
            series_id="hourly",
            recurrence=TaskRecurrence(every_seconds=3600, start_at=now[0] - timedelta(seconds=5)),
            task=TaskCreate(type="report-hourly", restartable=True),
        )
        await store.save_task_series(series)
        claimed = await store.claim_task(
            "worker", TaskQuery(type="report-hourly"), lease_seconds=30
        )
        assert claimed is not None
        await store.mark_claimed_task_execution_started(
            claimed.id,
            "worker",
            claimed.lease_expires_at,
            claim_generation=claimed.claim_generation,
        )
        now[0] += timedelta(seconds=60)
        await store.reclaim_expired()
        with pytest.raises(ValueError, match="fenced after its worker was lost"):
            await _skip(_LocalSeriesStore(store), "hourly", claimed.id)

    asyncio.run(scenario())
