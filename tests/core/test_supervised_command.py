"""A file says which local commands have stopped, with everything that they started."""

import asyncio
import fcntl
import gc
import itertools
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from cayu.runners import ExecCommand, LocalRunner, _subprocess
from cayu.runners._supervised_command import (
    CommandNotes,
    CommandSupervisorLost,
    SupervisedCommand,
    command_notes,
)

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Needs a child subreaper.")

# It leaves the command's group and session, keeps no descriptor and no environment.
ESCAPES = """
import os, subprocess, sys, time
code = '''
import os, time
os.closerange(0, 256)
open("grandchild", "w").write(str(os.getpid()))
while True:
    open("written", "a").write(".")
    time.sleep(0.02)
'''
subprocess.Popen([sys.executable, "-c", code], start_new_session=True, env={})
while not os.path.exists("grandchild") or not open("grandchild").read():
    time.sleep(0.01)
"""


class Notes:
    def __init__(self, path):
        self.path, numbers = path, itertools.count(1)
        self.file = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
        fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def start():
            number = next(numbers)
            os.write(self.file, f"+{number}\n".encode())
            return f"-{number}"

        self.notes = CommandNotes(self.file, start)

    def read(self):
        return self.path.read_text().split()


def _is_free(path):
    descriptor = os.open(path, os.O_RDWR)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(descriptor)


def _until(condition):
    end = time.monotonic() + 60
    while not condition():
        assert time.monotonic() < end
        time.sleep(0.02)


def _runs(folder):
    """Whether the grandchild runs."""

    try:
        pid = int((folder / "grandchild").read_text())
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] not in "ZX"
    except (FileNotFoundError, ValueError):
        return False


@pytest.fixture
def notes(tmp_path):
    (tmp_path / "work").mkdir()
    held = Notes(tmp_path / "notes")
    token = command_notes.set(held.notes)
    yield held
    command_notes.reset(token)
    os.close(held.file)


def _run(tmp_path, *argv, **options):
    command = ExecCommand.process(*argv)
    return asyncio.run(LocalRunner(tmp_path / "work").exec(command, **options))


def test_a_command_runs_as_without_a_supervisor(tmp_path, notes):
    code = """
        import os, sys
        assert os.getsid(0) == os.getpgrp() == os.getpid()
        print(sys.stdin.read(), os.environ["GIVEN"], os.getcwd(), sorted(os.listdir("/proc/self/fd")))
        print("problem", file=sys.stderr)
        sys.exit(7)
    """
    argv = sys.executable, "-c", textwrap.dedent(code)
    result = _run(tmp_path, *argv, stdin="said", env={"GIVEN": "value"})
    token = command_notes.set(None)
    try:
        assert result == _run(tmp_path, *argv, stdin="said", env={"GIVEN": "value"})
    finally:
        command_notes.reset(token)
    assert result.exit_code == 7 and result.stdout.startswith("said value")
    assert notes.read() == ["+1", "-1"]


@pytest.mark.parametrize(
    ("argv", "exit_code"),
    [
        (("missing-program",), 127),
        (("./not-executable",), 126),
        (("sh", "-c", "kill -9 $$"), -signal.SIGKILL),
        (("sh", "-c", "kill -SEGV $$"), -signal.SIGSEGV),
    ],
)
def test_it_ends_as_its_command_does(tmp_path, notes, argv, exit_code):
    (tmp_path / "work" / "not-executable").write_text("")
    assert _run(tmp_path, *argv).exit_code == exit_code
    assert notes.read() == ["+1", "-1"]
    assert os.listdir(tmp_path / "work") == ["not-executable"]


@pytest.mark.parametrize("ends", ["by itself", "timeout", "cancelled"])
def test_nothing_of_a_command_is_left_when_its_end_is_noted(tmp_path, notes, ends):
    work = tmp_path / "work"

    async def scenario():
        code = ESCAPES if ends == "by itself" else ESCAPES + "time.sleep(600)"
        call = LocalRunner(work).exec(
            ExecCommand.process(sys.executable, "-c", code),
            timeout_s=5 if ends == "timeout" else None,
        )
        if ends != "cancelled":
            result = await call
            assert result.timed_out is (ends == "timeout")
            return
        task = asyncio.create_task(call)
        await asyncio.to_thread(_until, lambda: _runs(work))
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert (work / "written").exists() and not _runs(work)
    assert notes.read() == ["+1", "-1"]


def test_a_command_that_was_never_admitted_did_not_run(tmp_path, notes, monkeypatch):
    work = tmp_path / "work"

    async def cancelled_while_it_starts():
        task = asyncio.create_task(LocalRunner(work).exec(ExecCommand.process("touch", "ran")))
        while not notes.read():
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    admit = SupervisedCommand.admit
    monkeypatch.setattr(SupervisedCommand, "admit", lambda _self: pytest.fail("Admitted."))
    asyncio.run(cancelled_while_it_starts())
    assert set(notes.read()) == {"+1", "-1"}

    monkeypatch.setattr(SupervisedCommand, "admit", admit)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "missing"))
    _run(tmp_path, "touch", "ran")
    assert set(notes.read()) == {"+1", "-1", "+2", "-2"}
    assert os.listdir(work) == []


def test_a_slow_end_is_still_noted_after_the_call_gave_up(tmp_path, notes, monkeypatch):
    work, copies = tmp_path / "work", []
    stop = SupervisedCommand.stop

    def stop_beside_a_copy(self):
        # As a process that was forked from this one would hold it.
        copies.append(os.dup(self._write))
        stop(self)

    monkeypatch.setattr(SupervisedCommand, "stop", stop_beside_a_copy)
    monkeypatch.setattr(_subprocess, "_DRAIN_AFTER_KILL_S", 0)

    async def scenario():
        code = ESCAPES + "time.sleep(600)"
        task = asyncio.create_task(
            LocalRunner(work).exec(ExecCommand.process(sys.executable, "-c", code))
        )
        await asyncio.to_thread(_until, lambda: _runs(work))
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.to_thread(_until, lambda: notes.read() == ["+1", "-1"])

    try:
        asyncio.run(scenario())
        assert not _runs(work)
    finally:
        for copy in copies:
            os.close(copy)


def test_a_worker_that_closes_its_loop_does_not_end_the_supervisor(tmp_path, notes, monkeypatch):
    """asyncio kills a child whose transport is collected, as at the end of a program."""

    work, supervisors = tmp_path / "work", []
    monkeypatch.setattr(_subprocess, "_DRAIN_AFTER_KILL_S", 0)

    async def scenario():
        code = ESCAPES + "time.sleep(600)"
        task = asyncio.create_task(
            LocalRunner(work).exec(ExecCommand.process(sys.executable, "-c", code))
        )
        await asyncio.to_thread(_until, lambda: _runs(work))
        supervisors.append(_supervisor(os.getpid()))
        # Stopped, it stands for one that needs long to end the command.
        os.kill(supervisors[0], signal.SIGSTOP)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    try:
        asyncio.run(scenario())
        gc.collect()
        os.kill(supervisors[0], signal.SIGCONT)
        _until(lambda: notes.read() == ["+1", "-1"] or not Path(f"/proc/{supervisors[0]}").exists())
        assert notes.read() == ["+1", "-1"] and not _runs(work)
    finally:
        if _runs(work):
            os.kill(_grandchild(work), signal.SIGKILL)


def test_a_supervisor_lost_before_it_started_the_command_leaves_no_note(
    tmp_path, notes, monkeypatch
):
    admit = SupervisedCommand.admit

    def lose(self):
        supervisor = _supervisor(os.getpid())
        os.kill(supervisor, signal.SIGKILL)
        admit(self)

    monkeypatch.setattr(SupervisedCommand, "admit", lose)
    with pytest.raises(CommandSupervisorLost):
        _run(tmp_path, "touch", "ran")
    assert notes.read() == ["+1"]


def test_a_lost_supervisor_leaves_no_note(tmp_path, notes):
    work = tmp_path / "work"

    async def scenario():
        code = ESCAPES + "time.sleep(600)"
        runner = LocalRunner(work)
        task = asyncio.create_task(runner.exec(ExecCommand.process(sys.executable, "-c", code)))
        await asyncio.to_thread(_until, lambda: _runs(work))
        supervisor = _supervisor(os.getpid())
        [command] = [pid for pid in _children(supervisor) if pid != _grandchild(work)]
        os.kill(supervisor, signal.SIGKILL)
        os.kill(command, signal.SIGKILL)
        with pytest.raises(CommandSupervisorLost):
            await task
        # What it still runs could write beside the next command.
        with pytest.raises(RuntimeError, match="could not be confirmed"):
            await runner.exec(ExecCommand.process("true"))

    try:
        asyncio.run(scenario())
        assert _runs(work) and notes.read() == ["+1"]
    finally:
        os.kill(_grandchild(work), signal.SIGKILL)


def _children(pid):
    return [int(child) for child in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]


def _supervisor(worker):
    # Other tests can have left children of this process.
    [supervisor] = [
        pid
        for pid in _children(worker)
        if b"_command_supervisor.py" in Path(f"/proc/{pid}/cmdline").read_bytes()
    ]
    return supervisor


def _grandchild(work):
    return int((work / "grandchild").read_text())


@pytest.mark.parametrize("lost", ["worker", "worker with a fork", "worker and supervisor"])
def test_a_lost_workers_commands_are_ended_and_then_the_file_is_free(tmp_path, lost):
    work, path = tmp_path / "work", tmp_path / "notes"
    work.mkdir()
    code = f"""
        import asyncio, os, sys, time
        from pathlib import Path
        from cayu.runners import ExecCommand, LocalRunner
        from cayu.runners._supervised_command import SupervisedCommand, command_notes
        from tests.core.test_supervised_command import ESCAPES, Notes
        command_notes.set(Notes(Path({str(path)!r})).notes)
        command = ExecCommand.process(sys.executable, "-c", ESCAPES + "time.sleep(600)")
        if {lost == "worker with a fork"}:
            # It holds a copy of every descriptor that the worker has when the command runs.
            admit = SupervisedCommand.admit
            def admit_and_fork(self):
                admit(self)
                if (copy := os.fork()) == 0:
                    time.sleep(600)
                Path({str(tmp_path / "fork")!r}).write_text(str(copy))
            SupervisedCommand.admit = admit_and_fork
        asyncio.run(LocalRunner(Path({str(work)!r})).exec(command))
    """
    worker = subprocess.Popen([sys.executable, "-c", textwrap.dedent(code)])
    grandchild = None
    try:
        _until(lambda: _runs(work))
        grandchild = _grandchild(work)
        assert not _is_free(path)
        supervisor = _supervisor(worker.pid)
        # Stopped, it can't act on the worker's end before it is killed as well.
        os.kill(supervisor, signal.SIGSTOP)
        worker.kill()
        worker.wait()
        assert _runs(work) and not _is_free(path)
        if lost != "worker and supervisor":
            os.kill(supervisor, signal.SIGCONT)
            _until(lambda: path.read_text().split() == ["+1", "-1"])
            assert not _runs(work)
        else:
            os.kill(supervisor, signal.SIGKILL)
            _until(lambda: _is_free(path))
            # The lock alone would say that the workspace is free.
            assert _runs(work)
            assert path.read_text().split() == ["+1"]
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()
        if grandchild is not None and _runs(work):
            os.kill(grandchild, signal.SIGKILL)
        if (tmp_path / "fork").exists():
            os.kill(int((tmp_path / "fork").read_text()), signal.SIGKILL)
