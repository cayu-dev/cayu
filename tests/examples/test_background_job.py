"""One local check, one completion turn, no duplicate after SQLite reopen."""

import asyncio
import json
import runpy
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from cayu.runtime import local_execution_parent_death_containment_platform_candidate
from cayu.runtime.local_execution_attempts import LocalExecutionAttemptUnavailable
from cayu.storage import SQLiteTaskStore

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "standing_agent" / "background_job.py"
CHECK_TIMEOUT = 90


pytestmark = [
    pytest.mark.process,
    pytest.mark.skipif(
        not local_execution_parent_death_containment_platform_candidate(),
        reason="The example requires Linux process-tree containment.",
    ),
]


@pytest.mark.parametrize("streaming", [False, True])
def test_background_job(tmp_path, streaming):
    options = ["--stream-timeout", str(CHECK_TIMEOUT)] if streaming else []

    def invoke():
        result = subprocess.run(
            [sys.executable, "-B", str(EXAMPLE), str(tmp_path / "state"), *options],
            cwd=tmp_path,
            env={"PYTHONPATH": str(ROOT / "src"), "TMPDIR": str(tmp_path)},
            capture_output=True,
            text=True,
            timeout=2 * CHECK_TIMEOUT if streaming else CHECK_TIMEOUT,
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    first = invoke()
    assert first["status"] == "completed"
    assert first["delivery"] == "accepted"
    job = first["job_id"]
    original = first["turns"]["start"]["proof"]
    update = first["turns"][job]
    assert original["session_instance_id"] and original["completion_event_id"]
    assert update["proof"]["completion_event_id"]
    assert update["proof"]["event_id"] == job
    assert update["proof"]["session_instance_id"] == original["session_instance_id"]
    assert update["proof"]["completion_event_id"] != original["completion_event_id"]
    assert '"exit_code": 7' in update["text"]
    live = [turn for key, turn in first["turns"].items() if key not in ("start", job)]
    assert len(live) == (2 if streaming else 0)
    # Only the child that observed the acknowledgement after both turns can exit 7.
    previous = original
    for turn in sorted(live, key=lambda t: t["proof"]["admitted_run_epoch"]):
        proof = turn["proof"]
        assert '"checking"' in turn["text"]
        assert proof["session_instance_id"] == original["session_instance_id"]
        assert previous["released_run_epoch"] < proof["admitted_run_epoch"]
        previous = proof
    assert previous["released_run_epoch"] < update["proof"]["admitted_run_epoch"]
    assert invoke() == first


def test_overflow_drains_both_pipes_and_reports_gap_before_exit(tmp_path, monkeypatch, capsys):
    run = runpy.run_path(str(EXAMPLE))["run"]
    # Exceed the pipe capacity on both streams after the allowed prefix.
    monkeypatch.setitem(
        run.__globals__,
        "STREAM_CHECK",
        """
import sys
print("checking", flush=True)
sys.stdout.write("x" * 2_000_000)
sys.stderr.write("y" * 2_000_000)
raise SystemExit(7)
""",
    )
    asyncio.run(run(tmp_path / "state", stream_timeout=CHECK_TIMEOUT))
    result = json.loads(capsys.readouterr().out)
    assert result["delivery"] == "accepted"
    opening, line, gap, final = sorted(
        result["turns"].values(), key=lambda t: t["proof"]["admitted_run_epoch"]
    )
    assert opening["proof"]["event_id"] == "start"
    assert '"checking"' in line["text"]
    assert "Output gap" in gap["text"]
    assert final["proof"]["event_id"] == result["job_id"]
    assert '"exit_code": 7' in final["text"]
    assert "xxxxx" not in str(result) and "yyyyy" not in str(result)


@pytest.mark.parametrize("status", ["cancelled", "failed"])
def test_stop_before_preparation(tmp_path, monkeypatch, capsys, status):
    example = runpy.run_path(str(EXAMPLE))
    store = example["JobStore"]
    prepare = store.prepare_local_execution_attempt
    starts = []

    async def stop(self, authority):
        await self.cancel_task(authority.task_id)
        return await prepare(self, authority)

    async def unavailable(self, **kwargs):
        raise LocalExecutionAttemptUnavailable("Preflight failed")

    async def unexpected_start(self, start):
        starts.append(start)
        raise AssertionError("Unexpected launch")

    if status == "failed":
        monkeypatch.setattr(example["LocalExecutionAttemptCoordinator"], "run", unavailable)
    else:
        monkeypatch.setattr(store, "prepare_local_execution_attempt", stop)
    monkeypatch.setattr(store, "start_local_execution_attempt", unexpected_start)
    asyncio.run(example["run"](tmp_path / "state"))
    result = json.loads(capsys.readouterr().out)
    assert not starts
    assert result["status"] == status and result["delivery"] == "accepted"
    assert f'"status": "{status}"' in result["turns"][result["job_id"]]["text"]
    asyncio.run(example["run"](tmp_path / "state"))
    assert json.loads(capsys.readouterr().out) == result
    assert not starts


def test_restart_both_standing_turns(tmp_path, monkeypatch, capsys):
    example = runpy.run_path(str(EXAMPLE))
    run = example["run"]
    worker = example["run_task_worker_until_idle"]
    lost = []

    async def interrupt_once(app, store, handler, *, query, **kwargs):
        past = datetime.now(UTC) - timedelta(hours=1)
        for task in await store.list_tasks(query):
            if task.restartable and task.id not in lost:
                # Lose each standing worker after start but before the delivery election.
                peer = SQLiteTaskStore(store.path, ownership_clock=lambda: past)
                try:
                    claim = await peer.claim_task("lost", query)
                    assert claim is not None and claim.id == task.id
                    await peer.mark_claimed_task_execution_started(
                        task.id, "lost", claim_generation=claim.claim_generation
                    )
                    lost.append(task.id)
                    return 0
                finally:
                    await peer.close()
        return await worker(app, store, handler, query=query, **kwargs)

    monkeypatch.setitem(run.__globals__, "run_task_worker_until_idle", interrupt_once)

    def invoke():
        asyncio.run(run(tmp_path / "state"))
        return json.loads(capsys.readouterr().out)

    opening = invoke()
    assert opening["job_id"] is None and opening["turns"]["start"]["status"] == "claimed"
    accepted = invoke()
    job = accepted["job_id"]
    assert accepted["delivery"] == "accepted" and accepted["turns"][job]["proof"] is None
    result = invoke()
    assert len(lost) == 2 and result["job_id"] == job
    assert result["turns"]["start"] == accepted["turns"]["start"]
    assert (
        result["turns"][job]["proof"]["session_instance_id"]
        == (result["turns"]["start"]["proof"]["session_instance_id"])
    )
    assert '"exit_code": 7' in result["turns"][job]["text"]
    assert invoke() == result
