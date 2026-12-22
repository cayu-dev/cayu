"""`cayu worker` hands a restartable task back when it is asked to stop."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks.creation import TaskCreate
from cayu.tasks.records import Task, TaskStatus
from cayu.tasks.restart import abandoned_restarts_used

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")

_PROJECT = """import asyncio
import os
from pathlib import Path

from cayu import CayuApp
from cayu.storage import SQLiteTaskStepStore
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    complete_managed_task,
    run_task_worker_until_idle,
    task_steps,
)


def build_app():
    return CayuApp(
        task_store=SQLiteTaskStore("tasks.db"),
        task_step_store=SQLiteTaskStepStore("tasks.db"),
        enable_logging=False,
    )


async def handle(app, task, worker_id):
    steps = task_steps(app.task_step_store, task)
    run = os.environ["RUN"]
    saved = await steps.run("first", lambda: {"by": run})
    Path(f"started-{run}").write_text("ready")
    while run == "one":
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            if os.environ.get("STUBBORN") != "1":
                if cleanup := float(os.environ.get("CLEANUP", "0")):
                    # Joining a subprocess, say: past the handler's own time limit.
                    await asyncio.sleep(cleanup)
                    Path("cleaned-up").write_text("done")
                raise
    await complete_managed_task(
        app.task_store, task, worker_id, {"first": saved["by"], "finished": run}
    )


async def work(app, stop):
    # `stop` isn't passed on: a stopping process claims nothing more all the same.
    return await run_task_worker_until_idle(
        app,
        app.task_store,
        handle,
        worker_id=f"jobs-{os.environ['RUN']}",
        lease_seconds=int(os.environ.get("LEASE", "300")),
        reconcile_abandoned_after_s=0,
        restart_abandoned=True,
        execution_timeout_s=float(os.environ["LIMIT"]) if "LIMIT" in os.environ else None,
    )
"""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "hand_back.py").write_text(_PROJECT, encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        '[tool.cayu]\nfactory = "hand_back:build_app"\n'
        '[tool.cayu.workers]\nwork = "hand_back:work"\n',
        encoding="utf-8",
    )
    return tmp_path


def _worker(project: Path, run: str, *, grace: str = "20", **environment: str):
    return subprocess.Popen(
        [
            *(sys.executable, "-m", "cayu", "worker", "work", "--until-idle"),
            *("--processes", "1", "--shutdown-grace-seconds", grace),
        ],
        cwd=project,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(item for item in sys.path if item),
            "RUN": run,
            **environment,
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _store(project: Path, action):
    async def run():
        store = SQLiteTaskStore(project / "tasks.db")
        try:
            return await action(store)
        finally:
            await store.close()

    return asyncio.run(run())


def _create(project: Path, **fields) -> None:
    async def create(store: SQLiteTaskStore) -> None:
        await store.create_task(TaskCreate(task_id="long", type="work", **fields))

    _store(project, create)


def _task(project: Path) -> Task:
    async def load(store: SQLiteTaskStore) -> Task:
        task = await store.load_task("long")
        assert task is not None
        return task

    return _store(project, load)


def _stop_once_started(process: subprocess.Popen, project: Path, run: str) -> tuple[float, str]:
    deadline = time.monotonic() + 40
    while not (project / f"started-{run}").exists():
        if process.poll() is not None or time.monotonic() >= deadline:
            process.kill()
            raise AssertionError(process.communicate(timeout=5))
        time.sleep(0.02)
    process.send_signal(signal.SIGTERM)
    asked = time.monotonic()
    _, stderr = process.communicate(timeout=30)
    return time.monotonic() - asked, stderr


def _finish(project: Path, run: str) -> dict:
    process = _worker(project, run)
    stdout, stderr = process.communicate(timeout=60)
    assert process.returncode == 0, stderr
    assert json.loads(stdout.splitlines()[-1])["idle"] is True
    return _task(project).result or {}


def test_a_long_restartable_task_goes_back_to_the_queue_at_once(project: Path) -> None:
    _create(project, restartable=True)
    process = _worker(project, "one")
    took, stderr = _stop_once_started(process, project, "one")
    assert process.returncode == 143, stderr
    # Well within the 20-second grace it would otherwise have waited out.
    assert took < 10
    task = _task(project)
    assert (task.status, task.worker_id) == (TaskStatus.PENDING, None)
    assert (task.restart_count, task.restart_history) == (1, ())

    async def stops(store: SQLiteTaskStore):
        return await store.load_task_worker_stops(["long"])

    assert _store(project, stops) == []
    # The next worker goes on from the saved step.
    assert _finish(project, "two") == {"first": "one", "finished": "two"}


def test_the_handlers_time_limit_never_cuts_its_cleanup_short(project: Path) -> None:
    _create(project, restartable=True)
    process = _worker(project, "one", LIMIT="3", CLEANUP="4")
    took, stderr = _stop_once_started(process, project, "one")
    assert process.returncode == 143, stderr
    assert took >= 4
    assert (project / "cleaned-up").exists()
    assert _task(project).status is TaskStatus.PENDING


def test_a_handler_that_outlasts_the_grace_uses_none_of_its_restarts(project: Path) -> None:
    _create(project, restartable=True, max_restarts=1)
    process = _worker(project, "one", grace="1", STUBBORN="1", LEASE="3")
    _, stderr = _stop_once_started(process, project, "one")
    assert process.returncode == 124, stderr
    held = _task(project)
    assert (held.status, held.worker_id) == (TaskStatus.CLAIMED, "jobs-one")
    assert held.lease_expires_at is not None
    time.sleep(max((held.lease_expires_at - datetime.now(UTC)) / timedelta(seconds=1), 0) + 0.2)
    assert _finish(project, "two") == {"first": "one", "finished": "two"}
    task = _task(project)
    (restart,) = task.restart_history
    assert restart.evidence_id.startswith("planned-stop:lease-expired-at:")
    assert abandoned_restarts_used(task) == 0


def test_a_task_that_isnt_restartable_keeps_the_whole_grace(project: Path) -> None:
    _create(project)
    process = _worker(project, "one", grace="1")
    took, stderr = _stop_once_started(process, project, "one")
    assert process.returncode == 124, stderr
    assert took >= 1
    assert _task(project).status is TaskStatus.CLAIMED
