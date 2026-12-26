"""A killed command's group is judged by what can still run, not by one early look."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
import time
from pathlib import Path

import pytest

from cayu.runners import ExecCommand, LocalRunner, _process_groups
from cayu.runners import _subprocess as subprocess_module

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX process group evidence")
linux_only = pytest.mark.skipif(sys.platform != "linux", reason="reads Linux process states")

# The command starts a holder, which starts a member and then leaves the group.
# The member stays in the command's group, with a parent that reaps it only when
# told to, as a container's main process may never do. Neither holds a pipe of
# the command, so only the group check can notice them.
_COMMAND = """
import os, signal, time
from pathlib import Path

def publish(name, pid):
    Path(name + ".tmp").write_text(str(pid))
    Path(name + ".tmp").replace(name)

if os.fork() == 0:
    null = os.open(os.devnull, os.O_RDWR)
    for descriptor in (0, 1, 2):
        os.dup2(null, descriptor)
    member = os.fork()
    if member == 0:
        for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(number, signal.SIG_IGN)
        publish("member", os.getpid())
        time.sleep(120)
        os._exit(0)
    os.setsid()
    publish("holder", os.getpid())
    while not Path("reap").exists():
        time.sleep(0.01)
    os.waitpid(member, 0)
    time.sleep(120)
time.sleep(120)
"""


def _state(pid: int) -> str:
    return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[0]


async def _cancel_command(root: Path) -> tuple[str, float]:
    """Cancel the command once its whole tree runs; return the cleanup status and time."""
    runner = LocalRunner(root, inherit_env=False)
    task = asyncio.create_task(runner.exec(ExecCommand.process(sys.executable, "-c", _COMMAND)))
    try:
        async with asyncio.timeout(30):
            while not ((root / "member").exists() and (root / "holder").exists()):
                assert not task.done()
                await asyncio.sleep(0.01)
        started = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        return caught.value.artifacts[0]["status"], time.monotonic() - started
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await runner.close()


@pytest.fixture
def root(tmp_path):
    yield tmp_path
    _kill_tree(tmp_path)


def _kill_tree(root: Path) -> None:
    for name in ("member", "holder"):
        with contextlib.suppress(FileNotFoundError, ProcessLookupError):
            os.kill(int((root / name).read_text()), signal.SIGKILL)


def _spare_the_member(monkeypatch) -> None:
    """Kill the leader only, so a real process of the group outlives the kill."""

    async def kill_leader(process, *, process_group):
        process.kill()
        return True

    monkeypatch.setattr(subprocess_module, "_kill_process", kill_leader)


def _after_first_sighting(monkeypatch, action) -> None:
    """Run ``action`` once, right after the group was first seen to exist."""
    original = subprocess_module._group_exists
    seen = []

    def observed(group):
        exists = original(group)
        if exists and not seen:
            seen.append(group)
            action()
        return exists

    monkeypatch.setattr(subprocess_module, "_group_exists", observed)


@linux_only
def test_zombie_that_nobody_reaps_is_stopped(root):
    status, _elapsed = asyncio.run(_cancel_command(root))
    assert _state(int((root / "member").read_text())) == "Z"
    assert status == "completed"


@linux_only
def test_zombie_is_stopped_when_the_leader_used_up_the_time(root, monkeypatch):
    original = subprocess_module._await_process_exit

    async def slow_exit(wait_task):
        await original(wait_task)
        await asyncio.sleep(subprocess_module._DRAIN_AFTER_KILL_S * used)

    monkeypatch.setattr(subprocess_module, "_await_process_exit", slow_exit)
    # More than half leaves no time after the first pause; more than all, not even that.
    for used in (0.6, 1.1):
        attempt = root / str(used)
        attempt.mkdir()
        try:
            status, _elapsed = asyncio.run(_cancel_command(attempt))
            assert _state(int((attempt / "member").read_text())) == "Z"
            assert status == "completed"
        finally:
            _kill_tree(attempt)


def test_member_that_exits_after_the_first_look_is_stopped(root, monkeypatch):
    _spare_the_member(monkeypatch)

    def exit_late():
        (root / "reap").touch()
        os.kill(int((root / "member").read_text()), signal.SIGKILL)

    _after_first_sighting(monkeypatch, exit_late)
    status, _elapsed = asyncio.run(_cancel_command(root))
    assert status == "completed"


def test_late_reaping_is_seen_without_process_states(root, monkeypatch):
    monkeypatch.setattr(_process_groups.sys, "platform", "darwin")
    _after_first_sighting(monkeypatch, (root / "reap").touch)
    status, _elapsed = asyncio.run(_cancel_command(root))
    assert status == "completed"


def test_unreaped_zombie_stays_unconfirmed_without_process_states(root, monkeypatch):
    monkeypatch.setattr(_process_groups.sys, "platform", "darwin")
    monkeypatch.setattr(subprocess_module, "_DRAIN_AFTER_KILL_S", 0.5)
    status, _elapsed = asyncio.run(_cancel_command(root))
    assert status == "failed"


def test_member_that_survives_is_reported_after_the_cleanup_time(root, monkeypatch):
    _spare_the_member(monkeypatch)
    looks = []
    original = subprocess_module._group_exists
    monkeypatch.setattr(
        subprocess_module, "_group_exists", lambda group: looks.append(group) or original(group)
    )
    status, elapsed = asyncio.run(_cancel_command(root))
    os.kill(int((root / "member").read_text()), 0)
    assert status == "failed"
    assert elapsed >= subprocess_module._DRAIN_AFTER_KILL_S
    # Each pause doubles the wait so far, so even a first pause of a
    # millisecond reaches the whole time within a dozen looks.
    assert len(looks) <= 14


def test_empty_group_is_looked_at_once(tmp_path, monkeypatch):
    looks = []
    original = subprocess_module._group_exists
    monkeypatch.setattr(
        subprocess_module, "_group_exists", lambda group: looks.append(group) or original(group)
    )
    monkeypatch.setattr(
        subprocess_module, "_group_can_execute", lambda group: pytest.fail("read the process table")
    )

    async def run():
        runner = LocalRunner(tmp_path, inherit_env=False)
        result = await runner.exec(
            ExecCommand.process(sys.executable, "-c", "import time; time.sleep(120)"), timeout_s=1
        )
        await runner.close()
        return result

    result = asyncio.run(run())
    assert result.artifacts[0]["status"] == "completed"
    assert len(looks) == 1


@pytest.mark.parametrize(
    ("processes", "can_execute"),
    [
        pytest.param({1: ("S", 1, 1), 50: ("Z", 7, 1)}, False, id="only-a-zombie"),
        pytest.param({1: ("S", 1, 1), 50: ("Z", 7, 2)}, True, id="zombie-with-a-live-thread"),
        pytest.param({1: ("S", 1, 1), 50: ("Z", 7, 1), 51: ("D", 7, 1)}, True, id="still-exiting"),
        pytest.param({1: ("S", 1, 1)}, True, id="no-member-listed"),
        pytest.param({50: ("Z", 7, 1)}, True, id="other-users-hidden"),
        pytest.param(
            {1: ("S", 1, 1), 50: ("Z", 7, 1), 51: (None, 1, 1)}, False, id="another-unreadable"
        ),
        pytest.param(
            {1: ("S", 1, 1), 50: ("Z", 7, 1), 51: (None, 7, 1)}, True, id="a-member-unreadable"
        ),
    ],
)
def test_process_table_reading(tmp_path, monkeypatch, processes, can_execute):
    for pid, (state, group, threads) in processes.items():
        entry = tmp_path / "proc" / str(pid)
        entry.mkdir(parents=True)
        if state is None:
            (entry / "stat").write_bytes(b"")
            continue
        zeros = " ".join(["0"] * 14)
        # A name is cut at 15 bytes, which may be in the middle of a character.
        name = "a ) ééééééé".encode()[:15]
        fields = f") {state} 1 {group} {zeros} {threads} 0\n".encode()
        (entry / "stat").write_bytes(f"{pid} (".encode() + name + fields)
    monkeypatch.setattr(_process_groups.sys, "platform", "linux")
    monkeypatch.setattr(_process_groups, "Path", lambda path: tmp_path / path.lstrip("/"))
    monkeypatch.setattr(_process_groups.os, "getpgid", lambda pid: processes[pid][1])
    assert _process_groups._group_can_execute(7) is can_execute
