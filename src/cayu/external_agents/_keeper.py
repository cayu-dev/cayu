"""Keep a vendor CLI running while no controller is connected.

This file is run by path with ``python -I``, so it can't count on importing ``cayu``. It is
the program an SDK starts in place of the CLI (the stand-in), and, forked from the first
stand-in into a session of its own, the keeper:

    controller --stdio--> stand-in --socket--> keeper --stdio--> CLI
                                                 `----- guard --' (the CLI's group)

The keeper owns the CLI's stdin and stdout. It writes everything said in either direction
to ``log`` before passing it on, answers one stand-in at a time, and stops the CLI's process
group at the run's deadline. The guard leads that group and ends it when the keeper is gone.

A stand-in for a later controller tells its SDK everything again from ``log`` and then goes
on live. The log says where that controller took over: an earlier stand-in stops there, and
passes on no request from the CLI once its own connection is closed. Only a line it had begun
to write can still reach the earlier SDK. The replay has to know the CLI's protocol, so a run
that isn't Claude Code's is refused, Codex's too.

Nothing here trusts a saved process id: the keeper signals only a child it hasn't
reaped, and ``lock`` is free only when neither a keeper nor a guard is left.

The CLI ends with its keeper or its guard, whichever is killed. If both are killed at the
same moment, Linux still ends the CLI itself, but not the programs it had started. Other
systems only close its stdin.
"""

import ctypes
import errno
import fcntl
import json
import os
import runpy
import selectors
import signal
import socket
import struct
import sys
import threading
import time
from collections import deque
from contextlib import suppress
from itertools import takewhile
from pathlib import Path

# Loaded now, because an upgrade may replace the file while the CLI runs.
_group_alive = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "runners" / "_process_groups.py")
)["_group_alive"]

# The number stands for the log's frames, ``run.json`` and what is said over ``control``.
HEADER = b"cayu keeper 1\n"
FRAME = struct.Struct(">cI")
# The epoch of a controller that takes over, a whole line for the CLI, bytes from the CLI,
# and how the CLI ended.
TAKEN, SAID, HEARD, END = b"t", b"<", b">", b"x"
# What ``run.json`` has to name: the messages of Claude Code's stream-json mode.
PROTOCOL = "claude-stream-json"
DEADLINE = b"deadline"
KILLED = 128 + signal.SIGKILL
LOST = 125
DISPLACED = 3
UNREADABLE = 4
_PR_SET_PDEATHSIG = 1
# epoll takes a wait in milliseconds as a C int, so it can't wait longer than this.
_LONGEST_WAIT = (2**31 - 1) // 1000


class UnreadableRun(Exception):
    """The run's directory isn't private, or another version of this file wrote it."""


class Displaced(Exception):
    """A later controller has the run. No exit status of a CLI says this."""


def enter(directory):
    """Make the run directory the current one, if only this user can have written it."""

    try:
        # With a slash at its end, a link would be followed.
        opened = os.open(directory.rstrip("/"), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.ENOTDIR):
            raise UnreadableRun("The run directory is a link or not a directory.") from None
        raise
    try:
        found = os.fstat(opened)
        if found.st_uid != os.geteuid() or found.st_mode & 0o077:
            raise UnreadableRun("The run directory isn't private to this user.")
        os.fchdir(opened)
    finally:
        os.close(opened)


def frames(log):
    """The complete frames from the file's position on; a torn last one is left unread."""

    if log.tell() == 0:
        header = log.read(len(HEADER))
        if header != HEADER:
            log.seek(0)
            if HEADER.startswith(header):
                return  # Nothing was started, or its first write was cut short.
            raise UnreadableRun("Another version of Cayu wrote this run's log.")
    while True:
        start = log.tell()
        head = log.read(FRAME.size)
        if len(head) == FRAME.size:
            kind, size = FRAME.unpack(head)
            body = log.read(size)
            if len(body) == size:
                yield kind, body
                continue
        log.seek(start)
        return


def connect(nonce):
    """A connection to this run's keeper, or None. The caller stands in the run directory."""

    connection = socket.socket(socket.AF_UNIX)
    greeting = b""
    try:
        connection.connect("control")
        while len(greeting) < len(nonce) and (piece := connection.recv(len(nonce))):
            greeting += piece
    except OSError:
        greeting = b""
    if greeting != nonce:
        connection.close()
        return None
    return connection


def _guard(libc, command, environment, cwd, stdin, stdout, status, hold, unused):
    """Lead the CLI's process group, report the CLI's exit, and end the group."""

    try:
        os.setsid()
        guard = os.getpid()
        for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(number, signal.SIG_IGN)
        os.write(status, b"R")
        cli = os.fork()
        if cli == 0:
            for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(number, signal.SIG_DFL)
            for number in (signal.SIGPIPE, signal.SIGXFSZ):  # Python ignores these.
                signal.signal(number, signal.SIG_DFL)
            if libc is not None:
                libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
                if os.getppid() != guard:
                    os._exit(KILLED)
            os.dup2(stdin, 0)
            os.dup2(stdout, 1)
            os.chdir(cwd)
            os.execve(command[0], command, environment)
        for descriptor in (0, 1, 2, stdin, stdout, *unused):
            os.close(descriptor)

        def report():
            code = os.waitstatus_to_exitcode(os.waitpid(cli, 0)[1])
            os.write(status, str(code if code >= 0 else 128 - code).encode())

        threading.Thread(target=report, daemon=True).start()
        # Nothing is written here: the read ends when the keeper does.
        os.read(hold, 1)
        os.killpg(os.getpgrp(), signal.SIGKILL)
    finally:
        os._exit(127)


class _Keeper:
    def __init__(self, run, listener, log, command, environment, cwd):
        self.nonce = run["nonce"].encode()
        self.expires_at = run["expires_at"]
        self.expires = time.monotonic() + self.expires_at - time.time()
        self.log = log
        self.epoch = -1
        self.controller = None
        self.received = {}
        self.unsent = b""
        self.ended = None
        stdin, self.stdin = os.pipe()
        self.stdout, stdout = os.pipe()
        self.status, status = os.pipe()
        hold, self.hold = os.pipe()
        theirs = (stdin, stdout, status, hold)
        ours = (self.stdin, self.stdout, self.status, self.hold, log, listener.fileno())
        libc = ctypes.CDLL(None) if sys.platform == "linux" else None
        self.guard = os.fork()
        if self.guard == 0:
            _guard(libc, command, environment, cwd, *theirs, ours)
        for descriptor in theirs:
            os.close(descriptor)
        # From here on the guard's process group exists.
        os.read(self.status, 1)
        os.set_blocking(self.stdin, False)
        self.ready = selectors.DefaultSelector()
        self.ready.register(listener, selectors.EVENT_READ, self.accept)
        self.ready.register(self.stdout, selectors.EVENT_READ, self.hear)
        self.ready.register(self.status, selectors.EVENT_READ, self.exited)

    def record(self, kind, body):
        data = FRAME.pack(kind, len(body)) + body
        while data:
            data = data[os.write(self.log, data) :]

    def remaining(self):
        return min(self.expires - time.monotonic(), self.expires_at - time.time())

    def serve(self):
        try:
            while self.ended is None:
                events = self.ready.select(min(max(self.remaining(), 0), _LONGEST_WAIT))
                if self.remaining() <= 0:
                    self.ended = DEADLINE
                    break
                for key, _ in events:
                    # An earlier event of this round can have dropped this connection.
                    if key.data != self.receive or key.fileobj in self.received:
                        key.data(key.fileobj)
        finally:
            self.stop_group()
        os.set_blocking(self.stdout, False)
        try:
            while data := os.read(self.stdout, 65536):
                self.record(HEARD, data)
        except BlockingIOError:
            pass  # Something that left the group still holds the pipe.
        self.record(END, self.ended)

    def stop_group(self):
        # The guard isn't reaped yet, so its id can't name another group.
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(self.guard, signal.SIGKILL)
        os.waitpid(self.guard, 0)
        while _group_alive(self.guard):
            time.sleep(0.02)

    def exited(self, status):
        self.ended = os.read(status, 16) or str(KILLED).encode()

    def hear(self, stdout):
        data = os.read(stdout, 65536)
        if not data:
            self.ready.unregister(stdout)
            return
        self.record(HEARD, data)
        if self.controller is not None:
            try:
                # Only a wake-up: the stand-in reads the log, so a slow one never holds up
                # the CLI and nothing piles up here. A full buffer already holds one.
                self.controller.send(b".", socket.MSG_DONTWAIT)
            except BlockingIOError:
                pass
            except OSError:
                self.drop(self.controller)

    def accept(self, listener):
        connection, _ = listener.accept()
        try:
            connection.sendall(self.nonce)
        except OSError:
            connection.close()
            return
        self.received[connection] = b""
        self.ready.register(connection, selectors.EVENT_READ, self.receive)

    def drop(self, connection):
        if self.received.pop(connection, None) is not None:
            self.ready.unregister(connection)
        if self.controller is connection:
            self.controller = None
        connection.close()

    def receive(self, connection):
        try:
            data = connection.recv(65536)
        except OSError:
            data = b""
        if not data:
            # What it hadn't finished saying is dropped: the CLI only ever gets whole lines.
            self.drop(connection)
            return
        *lines, self.received[connection] = (self.received[connection] + data).split(b"\n")
        for line in lines:
            if connection is self.controller:
                self.record(SAID, line + b"\n")
                self.unsent += line + b"\n"
            else:
                try:
                    welcome = self.greet(connection, line)
                except OSError:
                    welcome = False
                if not welcome:
                    self.drop(connection)
                    return
        self.send()

    def greet(self, connection, line):
        """Let a newer controller take over, and only the current one stop the CLI."""

        try:
            request = json.loads(line)
            epoch, stop = int(request["epoch"]), request["stop"]
        except (ValueError, KeyError, TypeError):
            return False
        if epoch < self.epoch or (epoch == self.epoch and not stop):
            connection.sendall(b"-")
            return False
        if stop:
            self.ended = str(KILLED).encode()
            return True
        self.epoch = epoch
        self.record(TAKEN, str(epoch).encode())
        if self.controller is not None:
            self.drop(self.controller)
        self.controller = connection
        connection.sendall(b"+")
        return True

    def send(self, _=None):
        try:
            while self.unsent:
                self.unsent = self.unsent[os.write(self.stdin, self.unsent) :]
        except BlockingIOError:
            pass
        except OSError as error:
            if error.errno != errno.EPIPE:
                raise
            self.unsent = b""
        waiting = self.stdin in self.ready.get_map()
        if self.unsent and not waiting:
            self.ready.register(self.stdin, selectors.EVENT_WRITE, self.send)
        elif waiting and not self.unsent:
            self.ready.unregister(self.stdin)


def start(run, arguments, cwd):
    """Fork this run's keeper. A run has one: a second start fails on ``lock`` or ``log``."""

    lock = os.open("lock", os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    log = os.open("log", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o600)
    listener = socket.socket(socket.AF_UNIX)
    listener.bind("control")
    listener.listen()
    if os.write(log, HEADER) != len(HEADER):
        raise OSError(errno.ENOSPC, "The run's log can't be written.")
    child = os.fork()
    if child == 0:
        try:
            os.setsid()
            if os.fork():
                os._exit(0)
            null = os.open(os.devnull, os.O_RDWR)
            for descriptor in (0, 1, 2):
                os.dup2(null, descriptor)
            blocked = set(run["blocked"])
            environment = {key: value for key, value in os.environ.items() if key not in blocked}
            command = [run["cli"], *arguments]
            _Keeper(run, listener, log, command, environment, cwd).serve()
        finally:
            os._exit(1)
    for descriptor in (lock, log):
        os.close(descriptor)
    listener.close()
    os.waitpid(child, 0)


class _StandIn:
    """Speak to the SDK as the CLI would, first from the log and then live."""

    def __init__(self, connection, epoch):
        self.connection = connection
        self.epoch = epoch
        self.known = threading.Condition()
        self.renamed = {}
        with open("log", "rb") as log:
            before = list(takewhile(lambda frame: not self.displaced(*frame), frames(log)))
        said = [_message(body) or {} for kind, body in before if kind == SAID]
        self.over = connection is None or any(kind == END for kind, _ in before)
        kinds = [m.get("type") for m in said]
        self.prompts = deque(m.get("message") for m in said if m.get("type") == "user")
        self.unreplayed = len(self.prompts)
        opening = kinds.index("user") if self.prompts else len(said)
        requests = [
            (at < opening, m["request_id"], m["request"]["subtype"])
            for at, m in enumerate(said)
            if m.get("type") == "control_request"
        ]
        # The SDK opens with the same requests each time, under new ids. This one never made
        # the later requests, so their answers aren't for it.
        self.asked = deque((asked, subtype) for opens, asked, subtype in requests if opens)
        self.opened = frozenset(asked for asked, _ in self.asked)
        self.foreign = frozenset(asked for opens, asked, _ in requests if not opens)
        # What the CLI asked and was answered, or no longer waits for, isn't asked again.
        self.settled = {
            m["response"]["request_id"] for m in said if m.get("type") == "control_response"
        }
        heard = b"".join(body for kind, body in before if kind == HEARD)
        for line in heard.split(b"\n"):
            message = _message(line) if b'"control_cancel_request"' in line else None
            if message and message.get("type") == "control_cancel_request":
                self.settled.add(message.get("request_id"))

    def displaced(self, kind, body):
        return kind == TAKEN and int(body) > self.epoch

    def answerable(self):
        """Whether an answer from this SDK can still reach the CLI."""

        try:
            # The wake-ups read here are for frames that `speak` hasn't come to yet.
            while not self.over:
                self.over = not self.connection.recv(65536, socket.MSG_DONTWAIT)
        except BlockingIOError:
            return True
        except OSError:
            self.over = True
        return False

    def listen(self):
        """Pass the SDK's lines on, except those an earlier controller has sent already."""

        for line in sys.stdin.buffer:
            if not line.endswith(b"\n"):
                break
            if self.asked or self.prompts:
                message = _message(line) or {}
                if message.get("type") == "control_request" and self.asked:
                    asked, subtype = self.asked.popleft()
                    if message["request"]["subtype"] != subtype:
                        self.refuse()
                    with self.known:
                        self.renamed[asked] = message["request_id"]
                        self.known.notify()
                    continue
                if message.get("type") == "user" and self.prompts:
                    if message.get("message") != self.prompts[0]:
                        self.refuse()
                    with self.known:
                        self.prompts.popleft()
                        self.known.notify()
                    continue
            if self.connection is not None:
                try:
                    self.connection.sendall(line)
                except OSError:
                    continue  # The CLI has ended; `speak` says how.
        # The controller is done or dead. Either way the keeper has the CLI.
        os._exit(0)

    def refuse(self):
        sys.stderr.write("This controller opens the run differently from the first one.\n")
        sys.stderr.flush()
        os._exit(UNREADABLE)

    def translate(self, line):
        message = (_message(line) if b'"control_re' in line else None) or {}
        kind = message.get("type")
        asked = message["response"]["request_id"] if kind == "control_response" else None
        if asked in self.foreign:
            return b""
        if asked in self.opened:
            with self.known:
                self.known.wait_for(lambda: asked in self.renamed)
            message["response"]["request_id"] = self.renamed[asked]
            return json.dumps(message).encode() + b"\n"
        self.await_prompts()
        if kind == "control_request":
            if message["request_id"] in self.settled:
                return b""
            # Checked only once a slow SDK has taken everything before it.
            sys.stdout.buffer.flush()
            return line if self.answerable() else b""
        return line

    def await_prompts(self):
        """Wait until this SDK has sent the prompts that the log holds up to here.

        What the CLI says next answers them, except to the opening requests, which an SDK
        waits for before its prompt. Told of the CLI's end first, it would fail to send it.
        """

        if len(self.prompts) > self.unreplayed:
            sys.stdout.buffer.flush()
            with self.known:
                self.known.wait_for(lambda: len(self.prompts) <= self.unreplayed)

    def speak(self, *, reads=False):
        output = sys.stdout.buffer
        connection = self.connection
        partial = b""
        with open("log", "rb") as log:
            while True:
                for kind, body in frames(log):
                    if self.displaced(kind, body):
                        raise Displaced
                    if kind == SAID:
                        if self.unreplayed and (_message(body) or {}).get("type") == "user":
                            self.unreplayed -= 1
                    elif kind == HEARD:
                        *lines, partial = (partial + body).split(b"\n")
                        for line in lines:
                            output.write(self.translate(line + b"\n"))
                        output.flush()
                    elif kind == END:
                        self.await_prompts()
                        output.write(partial)
                        output.flush()
                        return KILLED if body == DEADLINE else int(body)
                if reads:
                    # All there is. The CLI goes on, so this is no failure to tell the SDK of.
                    self.await_prompts()
                    return 0
                if connection is None:
                    return LOST
                try:
                    if not connection.recv(65536):
                        connection = None
                except OSError:
                    connection = None


def _message(line):
    try:
        message = json.loads(line)
    except ValueError:
        return None
    return message if isinstance(message, dict) else None


def is_result(line):
    """Whether the CLI ends its answer with this line. What it does after it changes nothing."""

    return b'"result"' in line and (_message(line) or {}).get("type") == "result"


def _hello(connection, epoch, *, stop):
    connection.sendall(json.dumps({"epoch": epoch, "stop": stop}).encode() + b"\n")


def stand_in(run, epoch):
    connection = connect(run["nonce"].encode())
    if connection is not None:
        try:
            _hello(connection, epoch, stop=False)
            welcome = connection.recv(1)
        except OSError:
            welcome = b""
        if welcome == b"-":
            raise Displaced
        if not welcome:
            connection = None  # The keeper has ended meanwhile; the log says how.
    return _speak(connection, epoch)


def _speak(connection, epoch, *, reads=False):
    client = _StandIn(connection, epoch)
    threading.Thread(target=client.listen, daemon=True).start()
    return client.speak(reads=reads)


def stop(run, epoch):
    """End the run's processes and return once none is left; see DISPLACED."""

    lock = os.open("lock", os.O_RDWR | os.O_CREAT, 0o600)
    while True:
        connection = connect(run["nonce"].encode())
        if connection is not None:
            answer = b""
            try:
                _hello(connection, epoch, stop=True)
                answer = connection.recv(1)
            except OSError:
                pass  # It ended by itself meanwhile.
            if answer == b"-":
                return DISPLACED
        try:
            # Free once the keeper and the guard are gone, however they went.
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            # A guard still ending the group, or a keeper about to listen: ask again.
            time.sleep(0.02)
    # A stand-in that comes only now must not start the CLI.
    os.close(os.open("log", os.O_WRONLY | os.O_CREAT, 0o600))
    return 0


def joined(epoch):
    """The file that a later controller's stand-in makes when it runs."""

    return f"joined-{epoch}"


def was_read(epoch):
    """The file that says that a stand-in has passed on all that the log held."""

    return f"read-{epoch}"


def ending(log):
    """How the CLI ended, or None while it runs or when nobody could write it down."""

    return next((body for kind, body in frames(log) if kind == END), None)


def main():
    cwd = os.getcwd()
    directory, command, epoch, *arguments = sys.argv[1:]
    enter(directory)
    if command != "start":
        try:
            with open("log", "rb") as log:
                next(frames(log), None)
        except FileNotFoundError:
            if command != "stop":
                return LOST  # Nothing was started.
    with open("run.json", encoding="utf-8") as file:
        run = json.load(file)
    if command == "stop":
        return stop(run, int(epoch))
    if command == "find":
        with open("log", "rb") as log:
            if ending(log) or connect(run["nonce"].encode()):
                return 0
            # It may have ended in between: a keeper writes how before it is gone.
            return 0 if ending(log) else LOST
    if run["protocol"] != PROTOCOL:
        raise UnreadableRun("Only a run of Claude Code can be kept.")
    if command == "read":
        # Only what the log holds now. The keeper and the CLI don't hear of it.
        code = _speak(None, int(epoch), reads=True)
        os.close(os.open(was_read(epoch), os.O_WRONLY | os.O_CREAT, 0o600))
        return code
    if command == "start":
        start(run, arguments, cwd)
    else:
        # From here on the run's end is this controller's to settle.
        os.close(os.open(joined(epoch), os.O_WRONLY | os.O_CREAT, 0o600))
    return stand_in(run, int(epoch))


if __name__ == "__main__":
    try:
        result = main()
    except UnreadableRun as error:
        print(error, file=sys.stderr)
        result = UNREADABLE
    except Displaced:
        result = DISPLACED
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(result)
