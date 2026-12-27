"""A stopped worker's group is judged by what can still run in it."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from cayu.runtime import _process_workers
from cayu.runtime._process_workers import ProcessWorkerCommand, supervise_process_workers

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="Linux tells which process of a group can still run"
)

#: Far longer than a stop takes, so a test that uses it up fails on its time.
_LONG_GRACE_S = 60.0

# The worker leaves a member in its process group, then exits. The member's parent
# is a holder outside the group that never reaps it, as a container's main process
# may never do. Without a holder, the supervisor's side adopts the member.
_WORKER = """
import os, signal, sys, time
from pathlib import Path

holder, member_ignores_stop, waits_for_stop, code = (int(value) for value in sys.argv[1:])

def publish(name, pid):
    Path(name + ".tmp").write_text(str(pid))
    Path(name + ".tmp").replace(name)

def run_member():
    if member_ignores_stop:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    publish("member", os.getpid())
    time.sleep(120)
    os._exit(0)

def stop(*_):
    # Outlive the member: the group then has only this unreaped leader to run.
    time.sleep(0.5)
    os._exit(code)

if waits_for_stop:
    signal.signal(signal.SIGTERM, stop)
if os.fork() == 0:
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if not holder:
        run_member()
    if os.fork() == 0:
        run_member()
    os.setsid()
    publish("holder", os.getpid())
    time.sleep(120)
    os._exit(0)
while not (Path("member").exists() and (not holder or Path("holder").exists())):
    time.sleep(0.01)
publish("ready", os.getpid())
if waits_for_stop:
    time.sleep(120)
os._exit(code)
"""


@pytest.fixture
def root(tmp_path):
    yield tmp_path
    for name in ("member", "holder"):
        with contextlib.suppress(FileNotFoundError, ProcessLookupError):
            os.kill(int((tmp_path / name).read_text()), signal.SIGKILL)


def _state(root: Path) -> str:
    stat = Path(f"/proc/{int((root / 'member').read_text())}/stat").read_text()
    return stat.rsplit(") ", 1)[1].split()[0]


def _wait_until_stopped(root: Path) -> None:
    deadline = time.monotonic() + 30
    while _state(root) != "Z":
        assert time.monotonic() < deadline
        time.sleep(0.01)


def _supervise(
    root: Path,
    *,
    grace: float,
    holder: bool = True,
    member_ignores_stop: bool = False,
    waits_for_stop: bool = False,
    code: int = 0,
):
    async def run():
        stop = asyncio.Event()
        arguments = (holder, member_ignores_stop, waits_for_stop, code)
        command = ProcessWorkerCommand(
            (sys.executable, "-c", _WORKER, *(str(int(value)) for value in arguments)),
            root,
            os.environ.copy(),
        )
        supervised = asyncio.create_task(
            supervise_process_workers(
                [command], shutdown_grace_seconds=grace, stop=stop, handle_signals=False
            )
        )
        async with asyncio.timeout(_LONG_GRACE_S / 2):
            while not (root / "ready").exists():
                assert not supervised.done()
                await asyncio.sleep(0.01)
            if waits_for_stop:
                stop.set()
            started = time.monotonic()
            # Raises when the grace of a stopped group is used up.
            outcome = await supervised
        return outcome, time.monotonic() - started

    return asyncio.run(run())


@pytest.mark.parametrize("code", [0, 3])
def test_a_zombie_nobody_reaps_does_not_hold_up_a_worker_that_exited(root, code):
    outcome, _elapsed = _supervise(root, grace=_LONG_GRACE_S, code=code)
    assert _state(root) == "Z"
    assert outcome.child_exit_codes == (code,)
    assert outcome.exit_code == code
    assert not outcome.forced_shutdown


@pytest.mark.parametrize("code", [0, 3])
def test_the_status_of_a_worker_that_exits_during_the_stop_is_kept(root, code):
    outcome, _elapsed = _supervise(root, grace=_LONG_GRACE_S, waits_for_stop=True, code=code)
    assert _state(root) == "Z"
    # A status that something else collected is reported as 255.
    assert outcome.child_exit_codes == (code,)
    assert not outcome.forced_shutdown


def test_a_member_that_still_runs_uses_the_grace_and_is_killed(root, monkeypatch):
    walks = []
    original = _process_workers._group_can_execute
    monkeypatch.setattr(
        _process_workers, "_group_can_execute", lambda group: walks.append(group) or original(group)
    )
    outcome, elapsed = _supervise(root, grace=1.0, member_ignores_stop=True)
    assert elapsed >= 0.9
    assert outcome.child_exit_codes == (0,)
    assert (outcome.exit_code, outcome.forced_shutdown) == (124, True)
    _wait_until_stopped(root)
    # Each walk waits as long as all before it: 0.02 s doubles to 1 s in six
    # steps, then one at the end.
    assert 1 <= len(walks) <= 8


def _miss_the_member(monkeypatch, walks: int) -> None:
    """Let the first walks overlook the member, as one started during the walk is."""
    original = _process_workers._group_can_execute
    seen = []

    def look(group):
        seen.append(group)
        return len(seen) > walks and original(group)

    monkeypatch.setattr(_process_workers, "_group_can_execute", look)


def test_a_member_that_one_walk_missed_still_uses_the_grace(root, monkeypatch):
    _miss_the_member(monkeypatch, 1)
    outcome, elapsed = _supervise(root, grace=1.0, member_ignores_stop=True)
    assert elapsed >= 0.9
    assert (outcome.exit_code, outcome.forced_shutdown) == (124, True)


def test_a_member_that_every_walk_missed_does_not_outlive_the_shutdown(root, monkeypatch):
    _miss_the_member(monkeypatch, 2)
    _supervise(root, grace=_LONG_GRACE_S, member_ignores_stop=True)
    _wait_until_stopped(root)


def test_an_empty_group_is_not_signalled(root, monkeypatch):
    signalled = []
    original = os.killpg

    def record(group, number):
        if number:
            signalled.append((group, number))
        original(group, number)

    monkeypatch.setattr(_process_workers.os, "killpg", record)

    async def run():
        command = ProcessWorkerCommand((sys.executable, "-c", ""), root, os.environ.copy())
        return await supervise_process_workers(
            [command], shutdown_grace_seconds=_LONG_GRACE_S, handle_signals=False
        )

    assert asyncio.run(run()).exit_code == 0
    assert signalled == []


def test_a_supervisor_that_adopts_the_member_reaps_it(root):
    script = textwrap.dedent(
        """
        import ctypes, json, sys
        from pathlib import Path

        PR_SET_CHILD_SUBREAPER = 36
        assert ctypes.CDLL(None).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0
        sys.path.insert(0, sys.argv[1])
        from tests.cli.test_process_worker_group_exit import _LONG_GRACE_S, _supervise

        outcome, _elapsed = _supervise(Path.cwd(), grace=_LONG_GRACE_S, holder=False)
        print(json.dumps([outcome.exit_code, outcome.child_exit_codes, outcome.forced_shutdown]))
        """
    )
    repository = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-c", script, str(repository)],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=_LONG_GRACE_S,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [0, [0], False]
    with pytest.raises(ProcessLookupError):
        os.kill(int((root / "member").read_text()), 0)
