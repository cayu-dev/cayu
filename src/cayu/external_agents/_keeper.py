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
import hmac
import json
import os
import runpy
import selectors
import signal
import socket
import stat
import struct
import sys
import threading
import time
from collections import deque
from contextlib import suppress
from itertools import takewhile
from pathlib import Path


def _standalone_group_alive(group):
    while True:
        try:
            pid, _status = os.waitpid(-group, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == 0:
            break
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    if sys.platform != "linux":
        return True
    try:
        entries = {entry.name for entry in Path("/proc").iterdir() if entry.name.isdecimal()}
        if "1" not in entries:
            return True
        found = False
        for entry in entries:
            try:
                if os.getpgid(int(entry)) != group:
                    continue
                stat_bytes = Path(f"/proc/{entry}/stat").read_bytes()
            except (FileNotFoundError, ProcessLookupError):
                continue
            fields = stat_bytes.rsplit(b") ", 1)[1].split()
            found = True
            if fields[0] not in {b"Z", b"X"} or int(fields[17]) > 1:
                return True
        return not found
    except (OSError, ValueError, IndexError):
        return True


# Loaded now, because an upgrade may replace the file while the CLI runs.
# When deployed standalone inside a sandbox, fall back to the built-in probe.
_PROCESS_GROUPS = Path(__file__).resolve().parents[1] / "runners" / "_process_groups.py"
_group_alive = (
    runpy.run_path(str(_PROCESS_GROUPS))["_group_alive"]
    if _PROCESS_GROUPS.is_file()
    else _standalone_group_alive
)

# The number stands for the log's frames, ``run.json`` and what is said over ``control``.
HEADER = b"cayu keeper 1\n"
FRAME = struct.Struct(">cI")
# Signed in-sandbox keeper log format: each frame carries a sequence number and a
# hash-chained HMAC-SHA256 tag verified on the host.
SIGNED_HEADER = b"cayu keeper 2\n"
SIGNED_FRAME = struct.Struct(">cQI32s")
# The epoch of a controller that takes over, a whole line for the CLI, bytes from the CLI,
# and how the CLI ended.
TAKEN, SAID, HEARD, END = b"t", b"<", b">", b"x"
_VALID_KINDS = frozenset({TAKEN, SAID, HEARD, END})
_MAX_SIGNED_FRAME_SIZES = {
    TAKEN: 64,
    END: 64,
    HEARD: 65536,
    SAID: 16 * 1024 * 1024,
}
# What ``run.json`` has to name: the messages of Claude Code's stream-json mode.
PROTOCOL = "claude-stream-json"
DEADLINE = b"deadline"
KILLED = 128 + signal.SIGKILL
LOST = 125
DISPLACED = 3
UNREADABLE = 4
_PR_SET_PDEATHSIG = 1
_PR_SET_DUMPABLE = 4
_PR_SET_CHILD_SUBREAPER = 36
# epoll takes a wait in milliseconds as a C int, so it can't wait longer than this.
_LONGEST_WAIT = (2**31 - 1) // 1000
_MAX_SANDBOX_CONFIG_BYTES = 1024 * 1024
_RELAY_FRAME = struct.Struct(">cI")
_SANDBOX_COMMANDS = frozenset(
    {
        "sandbox-serve-daemon",
        "sandbox-serve-foreground",
        "sandbox-relay-join",
        "sandbox-relay-read",
        "sandbox-find",
        "sandbox-stop",
    }
)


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


def initial_chain_mac(mac_key, nonce):
    """Initial HMAC chain state bound to the signed log header and run nonce."""

    return hmac.new(mac_key, SIGNED_HEADER + nonce, "sha256").digest()


def frame_mac(mac_key, prev_mac, seq, kind, body):
    """Hash-chained HMAC-SHA256 over prev_mac || seq || kind || len || body."""

    return hmac.new(
        mac_key,
        prev_mac + struct.pack(">QcI", seq, kind, len(body)) + body,
        "sha256",
    ).digest()


class SignedFrameVerifier:
    """Strict incremental verifier for hash-chained signed keeper logs."""

    def __init__(self, mac_key, nonce):
        self.mac_key = mac_key
        self.prev_mac = initial_chain_mac(mac_key, nonce)
        self.seq = 0
        self.header_seen = False
        self.saw_end = False
        self._buffer = bytearray()

    def feed(self, chunk):
        if not chunk:
            return []
        self._buffer.extend(chunk)
        verified = []
        offset = 0
        buf = self._buffer
        if not self.header_seen:
            if len(buf) < len(SIGNED_HEADER):
                if not SIGNED_HEADER.startswith(buf):
                    raise UnreadableRun("Keeper log header is invalid.")
                return []
            if bytes(buf[: len(SIGNED_HEADER)]) != SIGNED_HEADER:
                raise UnreadableRun("Another version of Cayu wrote this run's log.")
            self.header_seen = True
            offset = len(SIGNED_HEADER)
        while len(buf) - offset >= SIGNED_FRAME.size:
            if self.saw_end:
                raise UnreadableRun("Unexpected data after signed END frame.")
            kind, seq, size, tag = SIGNED_FRAME.unpack_from(buf, offset)
            if kind not in _VALID_KINDS:
                raise UnreadableRun("Unknown frame kind in keeper log.")
            if seq != self.seq:
                raise UnreadableRun("Keeper log frame sequence mismatch.")
            if size > _MAX_SIGNED_FRAME_SIZES[kind]:
                raise UnreadableRun("Keeper log frame exceeds maximum allowed size.")
            end = offset + SIGNED_FRAME.size + size
            if end > len(buf):
                break
            body = bytes(buf[offset + SIGNED_FRAME.size : end])
            expected = frame_mac(self.mac_key, self.prev_mac, seq, kind, body)
            if not hmac.compare_digest(tag, expected):
                raise UnreadableRun("Keeper log authentication failed.")
            self.prev_mac = tag
            self.seq += 1
            if kind == END:
                self.saw_end = True
            verified.append((kind, body))
            offset = end
        if offset:
            del buf[:offset]
        if self.saw_end and buf:
            raise UnreadableRun("Unexpected trailing data after signed END frame.")
        return verified

    def finish(self):
        if self._buffer:
            raise UnreadableRun("Truncated frame in keeper log.")


def verify_signed_log(data, mac_key, nonce, *, allow_empty=False):
    """Verify a complete signed keeper log buffer and return its authenticated frames."""

    if not data:
        if allow_empty:
            return []
        raise UnreadableRun("Keeper log is empty.")
    verifier = SignedFrameVerifier(mac_key, nonce)
    parsed = verifier.feed(data)
    verifier.finish()
    return parsed


def _harden_process():
    """Harden an in-sandbox keeper process against /proc inspection and orphan escapes.

    On shared-UID sandboxes (such as brokered gVisor sandboxes), protecting the
    in-memory ``mac_key`` against same-UID CLI processes relies on the kernel
    enforcing ``PR_SET_DUMPABLE=0`` and dropping ``CAP_SYS_PTRACE``.
    """

    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL(None)
        libc.prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0)
        libc.prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
    except (OSError, AttributeError):
        pass


def _drop_privileges(uid, gid):
    """Drop supplementary groups, gid, and uid when running privileged."""

    dropping_uid = uid is not None and os.geteuid() != uid
    dropping_gid = gid is not None and os.getegid() != gid
    if (dropping_uid or dropping_gid) and os.geteuid() == 0:
        os.setgroups([])
    if dropping_gid:
        os.setgid(gid)
    if dropping_uid:
        os.setuid(uid)


def _guard(
    libc,
    command,
    environment,
    cwd,
    stdin,
    stdout,
    status,
    hold,
    unused,
    uid=None,
    gid=None,
    home_dir=None,
):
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
            _drop_privileges(uid, gid)
            # Set after dropping privileges: setuid clears pdeath_signal on Linux.
            if libc is not None:
                libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
                if os.getppid() != guard:
                    os._exit(KILLED)
            if home_dir:
                os.makedirs(home_dir, exist_ok=True)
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
    def __init__(
        self,
        run,
        listener,
        log,
        command,
        environment,
        cwd,
        *,
        mac_key=None,
        uid=None,
        gid=None,
        home_dir=None,
        extra_close=(),
    ):
        self.nonce = run["nonce"].encode()
        self.mac_key = mac_key
        self.seq = 0
        self.prev_mac = None if mac_key is None else initial_chain_mac(mac_key, self.nonce)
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
        ours = (
            self.stdin,
            self.stdout,
            self.status,
            self.hold,
            log,
            listener.fileno(),
            *extra_close,
        )
        libc = ctypes.CDLL(None) if sys.platform == "linux" else None
        self.guard = os.fork()
        if self.guard == 0:
            _guard(
                libc,
                command,
                environment,
                cwd,
                *theirs,
                ours,
                uid=uid,
                gid=gid,
                home_dir=home_dir,
            )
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
        if self.mac_key is not None:
            tag = frame_mac(self.mac_key, self.prev_mac, self.seq, kind, body)
            self.prev_mac = tag
            data = SIGNED_FRAME.pack(kind, self.seq, len(body), tag) + body
            self.seq += 1
        else:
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


def _read_sandbox_config():
    raw = sys.stdin.buffer.readline(_MAX_SANDBOX_CONFIG_BYTES + 1)
    if not raw or len(raw) > _MAX_SANDBOX_CONFIG_BYTES or not raw.endswith(b"\n"):
        raise UnreadableRun("Invalid sandbox keeper configuration on stdin.")
    parsed = json.loads(raw.decode("utf-8"))
    del raw
    if not isinstance(parsed, dict):
        raise UnreadableRun("Sandbox keeper configuration must be a JSON object.")
    return parsed


def _write_all(fd, data):
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def _write_relay_frame(kind, payload=b""):
    _write_all(1, _RELAY_FRAME.pack(kind, len(payload)) + payload)


def _read_exact_stream(stream, size):
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            return None
        data.extend(chunk)
    return bytes(data)


def _ensure_private_directory(directory):
    """Create ``directory`` (if missing) and enforce 0700 without following symlinks."""

    target = directory.rstrip("/")
    try:
        os.mkdir(target, 0o700)
    except FileNotFoundError:
        parent = os.path.dirname(target)
        if parent:
            os.makedirs(parent, mode=0o700, exist_ok=True)
        with suppress(FileExistsError):
            os.mkdir(target, 0o700)
    except FileExistsError:
        pass
    try:
        opened = os.open(target, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.ENOTDIR):
            raise UnreadableRun("The run directory is a link or not a directory.") from None
        raise
    try:
        found = os.fstat(opened)
        if found.st_uid != os.geteuid():
            raise UnreadableRun("The run directory isn't private to this user.")
        os.fchmod(opened, 0o700)
    finally:
        os.close(opened)


def _open_regular_log():
    """Open ``log`` without following symlinks or blocking on FIFOs, verifying it is regular."""

    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open("log", flags)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise UnreadableRun("The run log is a symbolic link.") from None
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise UnreadableRun("The run log is not a regular file.")
        os.set_blocking(fd, True)
    except BaseException:
        os.close(fd)
        raise
    return os.fdopen(fd, "rb")


def _sandbox_serve(directory, *, daemon):
    _harden_process()
    initial_cwd = os.getcwd()
    for number in (signal.SIGHUP, signal.SIGPIPE):
        signal.signal(number, signal.SIG_IGN)
    config = _read_sandbox_config()
    if config.get("protocol") != PROTOCOL:
        raise UnreadableRun("Only a run of Claude Code can be kept.")
    mac_key = bytes.fromhex(config["mac_key"])
    if len(mac_key) != 32:
        raise UnreadableRun("Sandbox keeper requires a 32-byte MAC key.")
    nonce = config["nonce"]
    if not isinstance(nonce, str) or not nonce:
        raise UnreadableRun("Sandbox keeper requires a non-empty nonce.")
    _ensure_private_directory(directory)
    enter(directory)
    lock = os.open("lock", os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    log = os.open("log", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o600)
    listener = socket.socket(socket.AF_UNIX)
    listener.bind("control")
    listener.listen()
    if os.write(log, SIGNED_HEADER) != len(SIGNED_HEADER):
        raise OSError(errno.ENOSPC, "The run's log can't be written.")
    command = [config["cli"], *config.get("argv", ())]
    cwd = config.get("cwd") or initial_cwd
    uid = config.get("uid")
    gid = config.get("gid")
    home_dir = config.get("home")
    if "env" in config and config["env"] is not None:
        if config.get("inherit_env"):
            environment = dict(os.environ)
            environment.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
            environment.update({str(k): str(v) for k, v in config["env"].items()})
        else:
            environment = {str(k): str(v) for k, v in config["env"].items()}
        overlay = config.get("env_overlay")
        if isinstance(overlay, dict):
            environment.update({str(k): str(v) for k, v in overlay.items()})
    else:
        blocked = set(config.get("blocked", ()))
        environment = {key: value for key, value in os.environ.items() if key not in blocked}
    run = {"nonce": nonce, "expires_at": float(config["expires_at"])}
    del config
    if daemon:
        ready_read, ready_write = os.pipe()
        child = os.fork()
        if child == 0:
            try:
                os.close(ready_read)
                os.setsid()
                if os.fork():
                    os._exit(0)
                _harden_process()
                # Redirect stdio before spawning _Keeper so neither the guard nor CLI
                # inherits the caller's exec stdout/stderr pipes.
                null = os.open(os.devnull, os.O_RDWR)
                for descriptor in (0, 1, 2):
                    os.dup2(null, descriptor)
                os.close(null)
                keeper = _Keeper(
                    run,
                    listener,
                    log,
                    command,
                    environment,
                    cwd,
                    mac_key=mac_key,
                    uid=uid,
                    gid=gid,
                    home_dir=home_dir,
                    extra_close=(ready_write,),
                )
                os.write(ready_write, b"R")
                os.close(ready_write)
                keeper.serve()
            finally:
                os._exit(1)
        os.close(ready_write)
        for descriptor in (lock, log):
            os.close(descriptor)
        listener.close()
        os.waitpid(child, 0)
        ready = os.read(ready_read, 1)
        os.close(ready_read)
        if ready != b"R":
            return 1
        _write_all(1, b"READY\n")
        return 0
    # Save fd 1 (O_CLOEXEC) for the one-line readiness signal, then redirect 0/1/2 to
    # /dev/null BEFORE constructing _Keeper so the CLI never inherits caller pipes.
    ready_fd = os.dup(1)
    null = os.open(os.devnull, os.O_RDWR)
    for descriptor in (0, 1, 2):
        os.dup2(null, descriptor)
    os.close(null)
    try:
        keeper = _Keeper(
            run,
            listener,
            log,
            command,
            environment,
            cwd,
            mac_key=mac_key,
            uid=uid,
            gid=gid,
            home_dir=home_dir,
            extra_close=(ready_fd,),
        )
        _write_all(ready_fd, b"READY\n")
    finally:
        os.close(ready_fd)
    keeper.serve()
    return 0


def _sandbox_relay_join(directory):
    config = _read_sandbox_config()
    nonce = config["nonce"].encode()
    epoch = int(config["epoch"])
    try:
        enter(directory)
        log = _open_regular_log()
    except FileNotFoundError:
        return LOST
    with log:
        connection = connect(nonce)
        welcome = b""
        if connection is not None:
            try:
                _hello(connection, epoch, stop=False)
                welcome = connection.recv(1)
            except OSError:
                welcome = b""
            if welcome == b"-":
                connection.close()
                _write_relay_frame(b"S", b"-")
                return DISPLACED
            if not welcome:
                connection.close()
                connection = None
        _write_relay_frame(b"S", welcome or b"0")

        def forward_stdin():
            stream = sys.stdin.buffer
            while True:
                head = _read_exact_stream(stream, _RELAY_FRAME.size)
                if head is None:
                    os._exit(0)
                kind, size = _RELAY_FRAME.unpack(head)
                payload = _read_exact_stream(stream, size) if size else b""
                if payload is None:
                    os._exit(0)
                if kind == b"Q":
                    os._exit(0)
                if kind == b"I":
                    conn = connection
                    if conn is not None:
                        try:
                            conn.sendall(payload)
                        except OSError:
                            continue

        threading.Thread(target=forward_stdin, daemon=True).start()
        while chunk := log.read(65536):
            _write_relay_frame(b"L", chunk)
        _write_relay_frame(b"B")
        while True:
            if connection is None:
                _write_relay_frame(b"E")
                return 0
            try:
                if not connection.recv(65536):
                    connection.close()
                    connection = None
            except OSError:
                if connection is not None:
                    with suppress(OSError):
                        connection.close()
                connection = None
            while chunk := log.read(65536):
                _write_relay_frame(b"L", chunk)


def _sandbox_relay_read(directory):
    try:
        enter(directory)
        with _open_regular_log() as log:
            while chunk := log.read(65536):
                _write_all(1, chunk)
    except FileNotFoundError:
        return LOST
    return 0


def _sandbox_lock_held():
    try:
        fd = os.open("lock", os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return False
    finally:
        os.close(fd)
    return False


def _sandbox_find(directory):
    config = _read_sandbox_config()
    nonce = config["nonce"].encode()
    try:
        enter(directory)
    except FileNotFoundError:
        return LOST
    connection = connect(nonce)
    alive = connection is not None
    if connection is not None:
        connection.close()
    if not alive:
        alive = _sandbox_lock_held()
    try:
        log = _open_regular_log()
    except FileNotFoundError:
        _write_all(1, b"A" if alive else b"D")
        return 0
    with log:
        _write_all(1, b"A" if alive else b"D")
        while chunk := log.read(65536):
            _write_all(1, chunk)
    return 0


def _sandbox_stop(directory):
    config = _read_sandbox_config()
    try:
        enter(directory)
    except FileNotFoundError:
        return 0
    return stop({"nonce": config["nonce"]}, int(config["epoch"]))


def main():
    cwd = os.getcwd()
    if len(sys.argv) >= 3 and sys.argv[2] in _SANDBOX_COMMANDS:
        directory, command = sys.argv[1], sys.argv[2]
        if command == "sandbox-serve-daemon":
            return _sandbox_serve(directory, daemon=True)
        if command == "sandbox-serve-foreground":
            return _sandbox_serve(directory, daemon=False)
        if command == "sandbox-relay-join":
            return _sandbox_relay_join(directory)
        if command == "sandbox-relay-read":
            return _sandbox_relay_read(directory)
        if command == "sandbox-find":
            return _sandbox_find(directory)
        return _sandbox_stop(directory)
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
