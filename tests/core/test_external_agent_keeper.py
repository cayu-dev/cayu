"""The keeper: a vendor CLI that goes on while no controller is connected."""

from __future__ import annotations

import fcntl
import io
import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from itertools import combinations
from pathlib import Path
from typing import Any

import pytest

if os.name != "posix":
    pytest.skip("the keeper is POSIX only", allow_module_level=True)

from cayu.external_agents import _keeper

_LINUX = sys.platform == "linux"
_NONCE = "n" * 64

# Holds ``cli.alive`` while it lives, and a program it started holds ``tool.alive``. A lock says
# that a process is gone without trusting its id, and also when nobody has reaped it.
_CLI = """\
import fcntl, json, os, subprocess, sys, time

def hold(name):
    file = open(name, "w")
    fcntl.flock(file, fcntl.LOCK_EX)
    return file

if sys.argv[1:] == ["tool"]:
    held = hold("tool.alive")
    print("ready", flush=True)
    time.sleep(600)

held = hold("cli.alive")
tool = subprocess.Popen([sys.executable, __file__, "tool"], stdout=subprocess.PIPE)
tool.stdout.readline()
with open("pids.new", "w") as file:
    json.dump({"cli": os.getpid(), "guard": os.getppid(), "tool": tool.pid,
               "names": sorted(os.environ)}, file)
os.replace("pids.new", "pids")

def send(message):
    print(json.dumps(message), flush=True)

for line in sys.stdin:
    message = json.loads(line)
    with open("got", "a") as file:
        file.write(message["type"] + "\\n")
    if message["type"] == "control_request":
        send({"type": "control_response", "response": {"request_id": message["request_id"]}})
    elif message["type"] == "user":
        for reply in message["replies"]:
            send(reply)
    elif message["type"] == "print":
        print("x" * message["size"], flush=True)
    elif message["type"] == "exit":
        sys.exit(message["code"])
if "deaf" in sys.argv:
    time.sleep(600)
"""


def _eventually(check: Callable[[], Any]) -> Any:
    # A generous wait for a loaded machine; it only runs out when the test fails.
    limit = time.monotonic() + 60
    while not (found := check()):
        assert time.monotonic() < limit, "It didn't happen."
        time.sleep(0.02)
    return found


def _parent(pid: int) -> int:
    if _LINUX:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[1])
    return int(subprocess.check_output(["ps", "-o", "ppid=", "-p", str(pid)]))


class _Run:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.directory = root / "run"
        self.directory.mkdir(mode=0o700)
        self.work = root / "work"
        self.work.mkdir()
        self.script = root / "cli.py"
        self.script.write_text(_CLI)
        self.programs: list[subprocess.Popen[bytes]] = []
        self.describe()

    def describe(self, *, lasts: float = 600.0, protocol: str = _keeper.PROTOCOL) -> None:
        (self.directory / "run.json").write_text(
            json.dumps(
                {
                    "cli": sys.executable,
                    "nonce": _NONCE,
                    "protocol": protocol,
                    "blocked": ["KEEPER_TEST_SECRET"],
                    "expires_at": time.time() + lasts,
                }
            )
        )

    def command(self, name: str, epoch: int, *arguments: str) -> list[str]:
        program = [sys.executable, "-I", _keeper.__file__]
        return [*program, str(self.directory), name, str(epoch), *arguments]

    def stand_in(
        self,
        name: str,
        epoch: int,
        *,
        deaf: bool = False,
        env: dict[str, str] | None = None,
        preexec_fn: Callable[[], None] | None = None,
    ) -> Any:
        arguments = [str(self.script), *(["deaf"] if deaf else [])] if name == "start" else []
        program = subprocess.Popen(
            self.command(name, epoch, *arguments),
            cwd=self.work,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            preexec_fn=preexec_fn,
        )
        self.programs.append(program)
        return program

    def start(self, **options: Any) -> tuple[Any, dict[str, Any]]:
        program = self.stand_in("start", 1, **options)
        return program, self.pids()

    def pids(self) -> dict[str, Any]:
        _eventually((self.work / "pids").exists)
        pids = json.loads((self.work / "pids").read_text())
        return {**pids, "keeper": _parent(pids["guard"])}

    def ask(self, name: str, epoch: int = 9) -> int:
        return subprocess.run(
            self.command(name, epoch), cwd=self.work, capture_output=True, timeout=60
        ).returncode

    def alive(self, name: str) -> bool:
        try:
            with (self.work / f"{name}.alive").open("r+") as file:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except FileNotFoundError:
            return False
        except BlockingIOError:
            return True
        return False

    def gone(self, name: str) -> None:
        _eventually(lambda: not self.alive(name))

    def got(self) -> list[str]:
        file = self.work / "got"
        return file.read_text().split() if file.exists() else []

    def ending(self) -> bytes | None:
        with (self.directory / "log").open("rb") as log:
            return _keeper.ending(log)


@pytest.fixture
def run(tmp_path: Path) -> Iterator[_Run]:
    kept = _Run(tmp_path)
    yield kept
    for program in kept.programs:
        program.kill()
        program.communicate()
    if (kept.directory / "control").exists():
        kept.ask("stop", 2**31)
    for name in ("cli", "tool"):
        if kept.alive(name):  # Its lock is held, so the id is still its own.
            with suppress(ProcessLookupError):  # Unless it ended just now.
                os.kill(json.loads((kept.work / "pids").read_text())[name], signal.SIGKILL)
            kept.gone(name)


def _say(program: Any, **message: Any) -> None:
    program.stdin.write(json.dumps(message).encode() + b"\n")
    program.stdin.flush()


def _hear(program: Any) -> dict[str, Any]:
    return json.loads(program.stdout.readline())


def _open(program: Any, asked: str, subtype: str = "initialize") -> None:
    _say(program, type="control_request", request_id=asked, request={"subtype": subtype})


def _answer(program: Any, asked: str) -> None:
    _say(program, type="control_response", response={"request_id": asked})


_PARTS = ("keeper", "guard", "cli", "controller")


@pytest.mark.parametrize(
    "killed", [parts for size in range(1, 5) for parts in combinations(_PARTS, size)], ids="+".join
)
def test_whatever_is_killed_the_cli_ends_unless_only_its_controller_went(
    run: _Run, killed: tuple[str, ...]
) -> None:
    # Only Linux can end a CLI that ignores its closed stdin when both watchers are gone.
    controller, pids = run.start(deaf=_LINUX)
    pids["controller"] = controller.pid
    # Stopped first, so that none of them can react to another's death.
    for sent in (signal.SIGSTOP, signal.SIGKILL):
        for part in killed:
            # A stopped CLI still ends with its guard, on Linux.
            with suppress(ProcessLookupError):
                os.kill(pids[part], sent)

    if killed == ("controller",):
        controller.wait()
        successor = run.stand_in("join", 2)
        _say(successor, type="user", replies=[{"type": "assistant"}])
        assert _hear(successor) == {"type": "assistant"}
        assert run.alive("cli") and run.alive("tool")
        assert run.ask("stop", 2) == 0
        assert not run.alive("cli") and not run.alive("tool")
        return

    run.gone("cli")
    if {"keeper", "guard"} <= set(killed):
        # The known limit: nobody is left who could end what the CLI had started.
        assert run.alive("tool")
    else:
        run.gone("tool")
    expected = _keeper.LOST if "keeper" in killed else _keeper.KILLED
    if "controller" not in killed:
        assert controller.wait(60) == expected
    assert run.stand_in("join", 2).wait(60) == expected
    assert run.ending() == (None if "keeper" in killed else b"137")
    assert run.ask("find") == (_keeper.LOST if "keeper" in killed else 0)
    assert run.ask("stop") == 0


def test_a_run_starts_its_cli_once(run: _Run) -> None:
    _, pids = run.start()
    assert run.stand_in("start", 2).wait(60) not in (0, _keeper.LOST)
    assert run.alive("cli")
    assert run.ask("stop") == 0
    (run.directory / "control").unlink()
    assert run.stand_in("start", 3).wait(60) != 0
    assert json.loads((run.work / "pids").read_text())["cli"] == pids["cli"]


def test_a_stopped_run_can_no_longer_start(run: _Run) -> None:
    assert run.ask("stop") == 0
    assert run.stand_in("start", 1).wait(60) != 0
    assert not (run.work / "cli.alive").exists()


def test_stop_waits_for_a_keeper_that_does_not_listen_yet(
    run: _Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A socket's path has to be short.
    monkeypatch.chdir(run.directory)
    with (run.directory / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stopping = subprocess.Popen(run.command("stop", 1))
        run.programs.append(stopping)
        with pytest.raises(subprocess.TimeoutExpired):
            stopping.wait(1)
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind("control")
            listener.listen()
            connection, _ = listener.accept()
            with connection:
                connection.sendall(_NONCE.encode())
                assert json.loads(connection.recv(1000)) == {"epoch": 1, "stop": True}
    assert stopping.wait(60) == 0


@pytest.mark.parametrize("connected", [True, False])
def test_the_deadline_ends_the_cli_with_or_without_a_controller(run: _Run, connected: bool) -> None:
    run.describe(lasts=5)
    controller, _ = run.start(deaf=True)
    if not connected:
        controller.kill()
    run.gone("cli")
    run.gone("tool")
    if connected:
        assert controller.wait(60) == _keeper.KILLED
    assert run.stand_in("join", 2).wait(60) == _keeper.KILLED
    assert run.ending() == _keeper.DEADLINE


def test_a_newer_controller_displaces_an_older_one(run: _Run) -> None:
    first, _ = run.start()
    second = run.stand_in("join", 2)
    assert first.wait(60) == _keeper.DISPLACED
    assert run.ask("stop", 1) == _keeper.DISPLACED
    for epoch in (1, 2):
        assert run.stand_in("join", epoch).wait(60) == _keeper.DISPLACED
    _say(second, type="user", replies=[{"type": "assistant"}])
    assert _hear(second) == {"type": "assistant"}
    assert run.ask("stop", 2) == 0
    assert second.wait(60) == _keeper.KILLED


_ASK = {"type": "control_request", "request_id": "ask"}


def test_a_displaced_controller_hears_nothing_said_to_the_next_one(run: _Run) -> None:
    first, _ = run.start()
    _say(first, type="user", replies=[{"type": "assistant"}])
    assert _hear(first) == {"type": "assistant"}
    os.kill(first.pid, signal.SIGSTOP)
    second = run.stand_in("join", 2)
    _say(second, type="user", replies=[{"type": "assistant"}])
    assert _hear(second) == {"type": "assistant"}
    _say(second, type="user", replies=[_ASK])
    assert _hear(second) == _ASK
    _say(second, type="exit", code=0)
    assert second.wait(60) == 0
    # It reads on only now that the log holds the next controller's request and the end.
    os.kill(first.pid, signal.SIGCONT)
    assert first.stdout.read() == b""
    assert first.wait(60) == _keeper.DISPLACED


def test_a_request_a_slow_controller_had_not_heard_goes_only_to_the_next_one(run: _Run) -> None:
    first, _ = run.start()
    # More than a pipe holds, so the stand-in is in the middle of a write when it's displaced.
    long = {"type": "assistant", "text": "x" * 1_000_000}
    _say(first, type="user", replies=[long, _ASK])
    _eventually(lambda: b'"ask"}\n' in (run.directory / "log").read_bytes()[-100:])
    second = run.stand_in("join", 2)
    _say(second, type="user", replies=[long, _ASK])
    assert [_hear(second), _hear(second)] == [long, _ASK]
    assert json.loads(first.stdout.read()) == long
    assert first.wait(60) == _keeper.DISPLACED


def test_nothing_is_asked_when_nobody_is_left_to_answer(run: _Run) -> None:
    first, pids = run.start()
    _say(first, type="user", replies=[{"type": "assistant"}, _ASK])
    assert [_hear(first), _hear(first)] == [{"type": "assistant"}, _ASK]
    os.kill(pids["keeper"], signal.SIGKILL)
    assert first.wait(60) == _keeper.LOST
    second = run.stand_in("join", 2)
    _say(second, type="user", replies=[{"type": "assistant"}, _ASK])
    assert _hear(second) == {"type": "assistant"}
    assert second.stdout.read() == b""
    assert second.wait(60) == _keeper.LOST


@pytest.mark.parametrize("command", ["start", "join"])
def test_a_run_of_another_protocol_is_refused(run: _Run, command: str) -> None:
    if command == "join":
        run.start()
    run.describe(protocol="codex-app-server")
    program = run.stand_in(command, 2)
    output, _ = program.communicate(b'{"method": "turn/start", "id": 1}\n', timeout=60)
    assert output == b"" and program.returncode == _keeper.UNREADABLE
    assert run.got() == []
    assert run.alive("cli") is (command == "join")


@pytest.mark.parametrize("differs", ["request", "prompt"])
def test_a_controller_that_opens_differently_is_refused(run: _Run, differs: str) -> None:
    first, _ = run.start()
    _open(first, "open-1")
    _say(first, type="user", message="hello", replies=[{"type": "assistant"}])
    assert _hear(first)["response"] == {"request_id": "open-1"}
    assert _hear(first) == {"type": "assistant"}
    first.kill()
    second = run.stand_in("join", 2)
    _open(second, "open-2", "interrupt" if differs == "request" else "initialize")
    if differs == "prompt":
        _say(second, type="user", message="something else", replies=[])
    assert second.wait(60) == _keeper.UNREADABLE
    assert run.alive("cli") and run.got() == ["control_request", "user"]


@pytest.mark.parametrize("command", ["join", "find"])
def test_a_run_that_never_started_is_lost(run: _Run, command: str) -> None:
    assert run.ask(command) == _keeper.LOST


def test_another_listener_at_the_socket_is_not_taken_for_the_keeper(
    run: _Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(run.directory)
    run.start()
    assert run.ask("stop") == 0
    # The log of a run whose keeper was killed.
    (run.directory / "log").write_bytes(_keeper.HEADER)
    (run.directory / "control").unlink()
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind("control")
        listener.listen()
        for name, expected in (("join", _keeper.LOST), ("stop", 0)):
            program = run.stand_in(name, 2)
            connection, _ = listener.accept()
            with connection:
                connection.sendall(b"m" * len(_NONCE))
                # It's told nothing.
                assert connection.recv(1000) == b""
            assert program.wait(60) == expected


def _limited(size: int) -> Callable[[], None]:
    import resource

    return lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (size, size))


@pytest.mark.parametrize(
    "message",
    [{"type": "print", "size": 20_000}, {"type": "user", "replies": [], "text": "x" * 20_000}],
    ids=["output", "prompt"],
)
def test_what_cannot_be_logged_ends_the_run(run: _Run, message: dict[str, Any]) -> None:
    controller, _ = run.start(deaf=True, preexec_fn=_limited(8192))
    _say(controller, **message)
    assert controller.wait(60) == _keeper.LOST
    run.gone("cli")
    run.gone("tool")
    # A line the log doesn't hold never reached the CLI.
    assert run.got() == ["print"] * (message["type"] == "print")
    assert run.stand_in("join", 2).wait(60) == _keeper.LOST


def test_a_run_whose_log_cannot_be_opened_starts_nothing(run: _Run) -> None:
    controller = run.stand_in("start", 1, preexec_fn=_limited(4))
    assert controller.wait(60) not in (0, _keeper.LOST)
    assert not (run.work / "cli.alive").exists()
    assert run.stand_in("join", 2).wait(60) == _keeper.LOST
    assert run.ask("stop") == 0


def test_a_later_controller_hears_everything_and_repeats_nothing(run: _Run) -> None:
    asks = [{"type": "control_request", "request_id": f"ask{n}"} for n in (1, 2, 3)]
    cancelled = {"type": "control_cancel_request", "request_id": "ask3"}
    prompt = {"type": "user", "replies": [{"type": "assistant"}, *asks, cancelled]}

    first, _ = run.start()
    _open(first, "open-1")
    assert _hear(first)["response"] == {"request_id": "open-1"}
    _say(first, **prompt)
    assert [_hear(first) for _ in range(5)] == prompt["replies"]
    _answer(first, "ask1")
    # A request that the next controller doesn't make.
    _open(first, "later-1", "interrupt")
    assert _hear(first)["response"] == {"request_id": "later-1"}
    first.kill()

    second = run.stand_in("join", 2)
    _open(second, "open-2")
    _say(second, **prompt)
    assert _hear(second)["response"] == {"request_id": "open-2"}
    assert [_hear(second) for _ in range(3)] == [{"type": "assistant"}, asks[1], cancelled]
    _answer(second, "ask2")
    _say(second, type="exit", code=7)
    # Nor does it hear the answer to the request it didn't make.
    assert second.stdout.read() == b""
    assert second.wait(60) == 7
    assert run.got() == [
        "control_request",
        "user",
        "control_response",
        "control_request",
        "control_response",
        "exit",
    ]

    # The CLI has ended, so nothing it asked can be answered any more.
    third = run.stand_in("join", 3)
    _open(third, "open-3")
    _say(third, **prompt)
    assert _hear(third)["response"] == {"request_id": "open-3"}
    assert [_hear(third) for _ in range(2)] == [{"type": "assistant"}, cancelled]
    assert third.wait(60) == 7


def test_an_ended_cli_asks_a_later_controller_nothing(run: _Run) -> None:
    first, _ = run.start()
    _say(first, type="user", replies=[_ASK])
    assert _hear(first) == _ASK
    _say(first, type="exit", code=0)
    assert first.wait(60) == 0
    second = run.stand_in("join", 2)
    _say(second, type="user", replies=[_ASK])
    assert second.stdout.read() == b""
    assert second.wait(60) == 0


def test_a_later_controller_hears_the_answer_only_after_its_own_prompt(run: _Run) -> None:
    prompt = {"type": "user", "replies": [{"type": "assistant"}]}
    first, _ = run.start()
    _open(first, "open-1")
    _say(first, **prompt)
    _say(first, type="exit", code=0)
    assert first.wait(60) == 0

    second = run.stand_in("join", 2)
    _open(second, "open-2")
    assert _hear(second)["response"] == {"request_id": "open-2"}
    # An SDK sends its prompt now, and fails when the program has ended already.
    with pytest.raises(subprocess.TimeoutExpired):
        second.wait(1)
    _say(second, **prompt)
    assert _hear(second) == {"type": "assistant"}
    assert second.wait(60) == 0


def test_the_cli_does_not_get_blocked_variables(run: _Run) -> None:
    given = {**os.environ, "KEEPER_TEST_SECRET": "x", "KEEPER_TEST_PLAIN": "x"}
    _, pids = run.start(env=given)
    assert "KEEPER_TEST_PLAIN" in pids["names"]
    assert "KEEPER_TEST_SECRET" not in pids["names"]


@pytest.mark.skipif(not _LINUX, reason="only Linux lets a test adopt orphans without reaping them")
def test_an_unreaped_member_does_not_keep_the_run_open(run: _Run) -> None:
    # What a container's first process does when it reaps nobody.
    adopt = (
        "import ctypes, subprocess, sys\n"
        "ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)\n"
        "sys.exit(subprocess.run(sys.argv[1:]).returncode)\n"
    )
    program = subprocess.Popen(
        [sys.executable, "-c", adopt, *run.command("start", 1, str(run.script))],
        cwd=run.work,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    run.programs.append(program)
    run.pids()
    _say(program, type="exit", code=5)
    assert program.wait(60) == 5
    assert run.ask("stop") == 0


def test_a_torn_last_frame_is_left_unread_until_it_is_whole() -> None:
    whole = _keeper.HEADER + _keeper.FRAME.pack(_keeper.SAID, 3) + b"abc"
    last = _keeper.FRAME.pack(_keeper.END, 1) + b"0"
    for size in range(len(last)):
        log = io.BytesIO(whole + last[:size])
        assert list(_keeper.frames(log)) == [(_keeper.SAID, b"abc")]
        log.seek(0, os.SEEK_END)
        log.write(last[size:])
        log.seek(len(whole))
        assert list(_keeper.frames(log)) == [(_keeper.END, b"0")]
    for size in range(len(_keeper.HEADER)):
        assert list(_keeper.frames(io.BytesIO(_keeper.HEADER[:size]))) == []


@pytest.mark.parametrize("command", ["join", "stop", "find"])
def test_the_log_of_another_version_is_refused(run: _Run, command: str) -> None:
    run.start()
    log = run.directory / "log"
    ours = log.read_bytes()
    # As a newer keeper would have left it, cut off in the middle of a frame.
    log.write_bytes(b"cayu keeper 2\n<\0\0")
    assert run.stand_in(command, 2).wait(60) == _keeper.UNREADABLE
    assert run.alive("cli")
    log.write_bytes(ours)


@pytest.mark.parametrize("ending", ["", "/"])
def test_a_link_to_the_run_directory_is_refused(run: _Run, ending: str) -> None:
    (run.root / "link").symlink_to(run.directory)
    with pytest.raises(_keeper.UnreadableRun):
        _keeper.enter(f"{run.root / 'link'}{ending}")


@pytest.mark.parametrize("mode", [0o750, 0o701, 0o777])
def test_a_directory_others_can_enter_is_refused(run: _Run, mode: int) -> None:
    run.directory.chmod(mode)
    assert run.stand_in("start", 1).wait(60) == _keeper.UNREADABLE
    assert not (run.directory / "log").exists()
    run.directory.chmod(0o700)


def test_a_directory_of_another_user_is_refused(run: _Run, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "geteuid", lambda: run.directory.stat().st_uid + 1)
    with pytest.raises(_keeper.UnreadableRun):
        _keeper.enter(str(run.directory))
