"""An approved call whose continuation fails, and whose worker is lost right after.

``failed`` is stored and nothing else: the sweep has to publish the approval's own
failure and to let go of the sandbox that the worker had bound.
"""

from __future__ import annotations

import json
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

MODULE = "tests.core._run_once_process"
LEASE = 2
ENDS = ["session.interrupted", "session.failed"]

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Kills and freezes a worker.")


def _start(folder: Path, do: str, **options) -> subprocess.Popen:
    options = {
        "folder": str(folder),
        "session": "s",
        "do": do,
        "plan": "approve",
        "attempts": 1,
        "lease_seconds": LEASE,
        "sandbox": True,
        **options,
    }
    return subprocess.Popen(
        [sys.executable, "-m", MODULE, json.dumps(options)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _end(process: subprocess.Popen, code: int = 0) -> dict:
    try:
        answer, errors = process.communicate(timeout=100)
    finally:
        process.kill()
    assert process.returncode == code, errors
    return json.loads(answer) if answer else {}


def _sandboxes(folder: Path) -> int:
    return sum(bool(file.read_text()) for file in (folder / "containers").glob("*"))


def _removals(folder: Path) -> list[str]:
    log = folder / "removals"
    return log.read_text().split() if log.exists() else []


def _swept(folder: Path) -> str:
    """The sessions that the last sweep took up."""

    return (folder / "swept").read_text()


def _pause(folder: Path, **options) -> None:
    paused = _end(_start(folder, "ask", **options))
    assert (paused["status"], paused["pending"]) == ("interrupted", ["tool_approval"])


def _hold_at_failed(folder: Path, **options) -> subprocess.Popen:
    worker = _start(folder, "approve", holds_at="failed", **options)
    ends = time.monotonic() + 100
    while not (folder / "holding").exists():
        assert worker.poll() is None and time.monotonic() < ends
        time.sleep(0.05)
    return worker


def _freeze(folder: Path, worker: subprocess.Popen) -> None:
    """Stop ``worker`` between two writes: inside one, it would keep the store's lock."""

    ends = time.monotonic() + 60
    while True:
        worker.send_signal(signal.SIGSTOP)
        time.sleep(0.1)
        store = sqlite3.connect(folder / "sessions.db", timeout=0, isolation_level=None)
        try:
            store.execute("BEGIN IMMEDIATE")
            store.execute("ROLLBACK")
            return
        except sqlite3.OperationalError:
            worker.send_signal(signal.SIGCONT)
            assert time.monotonic() < ends
            time.sleep(0.05)
        finally:
            store.close()


def _finished(folder: Path, seen: dict, *, removed: int = 1) -> None:
    assert seen["first"] == "failed"
    assert [end[0] for end in seen["ends"]] == ENDS
    assert (_sandboxes(folder), len(_removals(folder))) == (0, removed)
    # The model isn't asked again.
    assert seen["calls"] == 1


@pytest.mark.parametrize("sandbox", [True, False])
@pytest.mark.parametrize("point", ["failed", "session.failed"])
def test_the_sweep_finishes_a_failure_that_only_its_status_tells(
    tmp_path, sandbox: bool, point: str
) -> None:
    _pause(tmp_path, sandbox=sandbox)
    assert _sandboxes(tmp_path) == sandbox
    _end(_start(tmp_path, "approve", sandbox=sandbox, dies_at=point), 9)
    # The sandbox goes before the session's own event is stored.
    assert _sandboxes(tmp_path) == (sandbox and point == "failed")
    time.sleep(LEASE + 0.2)

    swept = _end(_start(tmp_path, "sweep", sandbox=sandbox))
    _finished(tmp_path, swept, removed=int(sandbox))
    assert _swept(tmp_path) == "s"
    # The finished run is released, so the next sweep leaves it alone.
    again = _end(_start(tmp_path, "sweep", sandbox=sandbox))
    _finished(tmp_path, again, removed=int(sandbox))
    assert _swept(tmp_path) == ""


@pytest.mark.parametrize("sandbox", [True, False])
def test_a_live_worker_keeps_its_failure(tmp_path, sandbox: bool) -> None:
    _pause(tmp_path, sandbox=sandbox)
    worker = _hold_at_failed(tmp_path, sandbox=sandbox)
    try:
        time.sleep(LEASE + 0.2)
        swept = _end(_start(tmp_path, "sweep", sandbox=sandbox))
        assert (swept["first"], _swept(tmp_path)) == ("failed", "")
        assert [end[0] for end in swept["ends"]] == ENDS[:1]
        assert (_sandboxes(tmp_path), _removals(tmp_path)) == (sandbox, [])
    finally:
        (tmp_path / "release").touch()
        worker.communicate(timeout=100)
    time.sleep(LEASE + 0.2)
    _finished(tmp_path, _end(_start(tmp_path, "sweep", sandbox=sandbox)), removed=int(sandbox))
    if not sandbox:
        # The worker released the session itself.
        assert worker.returncode == 0
        assert _swept(tmp_path) == ""
    # A released session is left alone.
    _finished(tmp_path, _end(_start(tmp_path, "sweep", sandbox=sandbox)), removed=int(sandbox))
    assert _swept(tmp_path) == ""


def test_a_worker_that_comes_back_late_adds_nothing(tmp_path) -> None:
    _pause(tmp_path)
    worker = _hold_at_failed(tmp_path)
    try:
        _freeze(tmp_path, worker)
        time.sleep(LEASE + 0.2)
        _finished(tmp_path, _end(_start(tmp_path, "sweep")))
    finally:
        (tmp_path / "release").touch()
        worker.send_signal(signal.SIGCONT)
        worker.communicate(timeout=100)
    seen = _end(_start(tmp_path, "sweep"))
    _finished(tmp_path, seen)
    assert _swept(tmp_path) == ""


def test_two_sweeps_at_once_finish_it_once(tmp_path) -> None:
    _pause(tmp_path)
    _end(_start(tmp_path, "approve", dies_at="failed"), 9)
    time.sleep(LEASE + 0.2)

    sweeps = [_start(tmp_path, "sweep") for _ in range(2)]
    for sweep in sweeps:
        _end(sweep)
    seen = _end(_start(tmp_path, "sweep"))
    _finished(tmp_path, seen)
    assert _swept(tmp_path) == ""
