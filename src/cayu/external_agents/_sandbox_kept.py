"""Sandbox-hosted kept external-agent runs backed by durable session-store records.

Runs started with ``keep=True`` on ``docker_agent_launch`` or ``runner_agent_launch``
place the keeper inside the sandbox and store the immutable sandbox locator,
32-byte HMAC signing key, settings digest, deadline, and monotonic controller
epoch in ``SessionStore`` (``cayu_kept_external_runs``). A replacement
controller container with no shared local disk can fence, verify, rejoin,
recover, inspect, or drop the run using only the shared store and sandbox host.
"""

from __future__ import annotations

import asyncio
import hmac
import inspect
import io
import json
import logging
import math
import os
import secrets
import shutil
import struct
import sys
import tarfile
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Hashable, Mapping, Sequence
from contextlib import ExitStack, asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import takewhile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from cayu._task_wait import cancel_and_join
from cayu.budgets.base import BudgetLimit
from cayu.deadlines import ExecutionDeadline
from cayu.environments._cleanup_handoff import (
    KeptTeardowns,
    KeptTeardownStillRunning,
    keep_cleanup_owners,
)
from cayu.external_agents import _keeper
from cayu.external_agents._cleanup import close_external_guest
from cayu.external_agents._guest_login import GuestLogin
from cayu.external_agents._kept import (
    _ENDED,
    STOP_TIMEOUT_S,
    CliEnd,
    KeptRun,
    RunLog,
    _checks,
)
from cayu.external_agents.base import (
    ExternalAgentContext,
    ExternalAgentError,
    ExternalAgentLaunch,
)
from cayu.runners.base import (
    ExecCommand,
    Runner,
    RunnerInteractiveProcess,
    RunnerInteractiveProcessCapability,
)
from cayu.runners.docker import DockerRunner
from cayu.sessions.records import Session
from cayu.sessions.store import SessionStore
from cayu.storage._kept_external_run_schema import StoredKeptExternalRun
from cayu.vaults.redaction import SecretRedactor

if TYPE_CHECKING:
    from cayu.sandbox_broker.client import SandboxBrokerClient
    from cayu.sandbox_broker.lease import SandboxLeaseKeeper
    from cayu.sandbox_broker.runner import BrokeredSandboxRunner
    from cayu.tools.base import RunnerHandle

_LOGGER = logging.getLogger(__name__)
_KEEPER_SOURCE = Path(_keeper.__file__).read_bytes()
_KEPT_TEARDOWNS = KeptTeardowns()

DOCKER_BACKEND = "docker"
BROKERED_SANDBOX_BACKEND = "brokered_sandbox"
SIDECAR_RUNNER_BACKEND = "sidecar_runner"
GENERIC_RUNNER_BACKEND = "runner"

DOCKER_KEEPER_DIR = "/run/cayu-keeper"
DOCKER_LABEL_SESSION = "io.cayu.kept-run-session"
DOCKER_LABEL_INSTANCE = "io.cayu.kept-run-instance"
DOCKER_LABEL_EXPIRES_AT = "io.cayu.kept-run-expires-at"

_SHIM_HELLO_TIMEOUT_S = 30.0
_KEEPER_READY_TIMEOUT_S = 30.0
_DOCKER_CMD_TIMEOUT_S = 30.0
_MAX_RELAY_FRAME_BYTES = 16 * 1024 * 1024
_RELAY_FRAME = struct.Struct(">cI")

# Tiny Python installer piped to `docker exec -i --user 0:0 ... python3 -I -c ... <dir>`
# so the keeper script is staged into a root-owned 0700 directory without following symlinks
# or touching argv/env.
_DOCKER_INSTALL_KEEPER_SCRIPT = (
    "import os, sys\n"
    "d = sys.argv[1].rstrip('/')\n"
    "try:\n"
    "    os.mkdir(d, 0o700)\n"
    "except FileExistsError:\n"
    "    pass\n"
    "dfd = os.open(d, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)\n"
    "try:\n"
    "    if os.fstat(dfd).st_uid != os.geteuid():\n"
    "        sys.exit(125)\n"
    "    os.fchmod(dfd, 0o700)\n"
    "finally:\n"
    "    os.close(dfd)\n"
    "data = sys.stdin.buffer.read()\n"
    "p = os.path.join(d, 'keeper.py')\n"
    "fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)\n"
    "with os.fdopen(fd, 'wb') as f:\n"
    "    f.write(data)\n"
    "    f.flush()\n"
    "    os.fsync(f.fileno())\n"
)

# Loader run as the foreground keeper command inside BrokeredSandboxRunner / SidecarProtocolRunner.
# Reads `<script_len>\n<keeper.py bytes><meta_len>\n<meta json bytes>` strictly via unbuffered
# `os.read(0, ...)` without ever reading the trailing config line or creating a pipe, leaving
# fd 0 positioned at the config line so `keeper.py` reads `mac_key` + `nonce` ONLY AFTER
# `PR_SET_DUMPABLE=0` and without hitting Linux's 64 KiB pipe buffer limit.
_RUNNER_KEEPER_LOADER_SCRIPT = (
    "import base64, json, os, sys\n"
    "def _read_line():\n"
    "    out = bytearray()\n"
    "    while True:\n"
    "        ch = os.read(0, 1)\n"
    "        if not ch:\n"
    "            sys.exit(125)\n"
    "        if ch == b'\\n':\n"
    "            return bytes(out)\n"
    "        out.extend(ch)\n"
    "def _read_exact(n):\n"
    "    out = bytearray()\n"
    "    while len(out) < n:\n"
    "        chunk = os.read(0, n - len(out))\n"
    "        if not chunk:\n"
    "            sys.exit(125)\n"
    "        out.extend(chunk)\n"
    "    return bytes(out)\n"
    "d = sys.argv[1].rstrip('/')\n"
    "try:\n"
    "    os.mkdir(d, 0o700)\n"
    "except FileExistsError:\n"
    "    pass\n"
    "dfd = os.open(d, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)\n"
    "try:\n"
    "    if os.fstat(dfd).st_uid != os.geteuid():\n"
    "        sys.exit(125)\n"
    "    os.fchmod(dfd, 0o700)\n"
    "finally:\n"
    "    os.close(dfd)\n"
    "script_len = int(_read_line().strip())\n"
    "script = _read_exact(script_len)\n"
    "keeper_path = os.path.join(d, 'keeper.py')\n"
    "tmp_path = os.path.join(d, f'.keeper.{os.getpid()}.tmp')\n"
    "fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)\n"
    "with os.fdopen(fd, 'wb') as f:\n"
    "    f.write(script)\n"
    "    f.flush()\n"
    "    os.fsync(f.fileno())\n"
    "os.replace(tmp_path, keeper_path)\n"
    "meta_len = int(_read_line().strip())\n"
    "meta = json.loads(_read_exact(meta_len).decode('utf-8'))\n"
    "home = meta.get('home')\n"
    "if home:\n"
    "    os.makedirs(home, mode=0o700, exist_ok=True)\n"
    "for rel, b64 in meta.get('login_files', {}).items():\n"
    "    target = os.path.join(home, rel)\n"
    "    os.makedirs(os.path.dirname(target), mode=0o700, exist_ok=True)\n"
    "    lfd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)\n"
    "    with os.fdopen(lfd, 'wb') as lf:\n"
    "        lf.write(base64.b64decode(b64))\n"
    "os.execv(sys.executable, [sys.executable, '-I', keeper_path, d, 'sandbox-serve-foreground'])\n"
)

_MISSING_KEEPER_RC = 124
_RUNNER_STOP_KEEPER_SCRIPT = (
    "import os, sys\n"
    "d = sys.argv[1]\n"
    "p = os.path.join(d, 'keeper.py')\n"
    "if not os.path.isfile(p):\n"
    "    sys.exit(124)\n"
    "os.execv(sys.executable, [sys.executable, '-I', p, d, 'sandbox-stop'])\n"
)


def _shim_frame(kind: bytes, payload: bytes = b"") -> bytes:
    return kind + struct.pack(">I", len(payload)) + payload


async def _read_shim_frame(reader: asyncio.StreamReader) -> tuple[bytes, bytes]:
    header = await reader.readexactly(5)
    (size,) = struct.unpack(">I", header[1:])
    if size > 4 * 1024 * 1024:
        raise ValueError("External CLI stand-in frame is too large.")
    return header[:1], await reader.readexactly(size)


def _relay_frame(kind: bytes, payload: bytes = b"") -> bytes:
    return _RELAY_FRAME.pack(kind, len(payload)) + payload


def require_reconnectable_runner(runner: Any) -> None:
    """Reject runners whose egress adapter does not support cross-container reconnect."""

    current = runner
    for _ in range(8):
        if current is None:
            return
        if getattr(current, "supports_reconnect", None) is False:
            raise ExternalAgentError(
                "Keeping a run in a sandbox requires a reconnectable egress adapter "
                "(supports_reconnect=True)."
            )
        for attr in ("_adapter", "egress_adapter"):
            adapter = getattr(current, attr, None)
            if adapter is None or isinstance(adapter, str):
                continue
            if not getattr(adapter, "supports_reconnect", False):
                raise ExternalAgentError(
                    "Keeping a run in a sandbox requires a reconnectable egress adapter "
                    "(supports_reconnect=True)."
                )
        nxt = getattr(current, "_runner", None)
        if nxt is None or nxt is current:
            return
        current = nxt


def _runner_env_overlay(runner: Any) -> dict[str, str]:
    """Collect enforced runner environment overlays from inner to outer wrappers."""

    chain: list[Any] = []
    current = runner
    for _ in range(8):
        if current is None:
            break
        chain.append(current)
        nxt = getattr(current, "_runner", None)
        if nxt is None or nxt is current:
            break
        current = nxt
    merged: dict[str, str] = {}
    for item in reversed(chain):
        for attr in ("env_overlay", "_env_overlay"):
            overlay = getattr(item, attr, None)
            if isinstance(overlay, Mapping):
                for key, value in overlay.items():
                    if isinstance(key, str) and isinstance(value, str):
                        merged[key] = value
    return merged


def unwrap_runner(runner: Any) -> Any:
    """Return the innermost concrete runner beneath wrappers such as _EgressManagedRunner."""

    current = runner
    for _ in range(8):
        nxt = getattr(current, "_runner", None)
        if nxt is None or nxt is current:
            return current
        current = nxt
    return current


def _classify_runner_backend(runner: Any) -> str:
    from cayu.runners._sidecar_runner import SidecarProtocolRunner
    from cayu.sandbox_broker.runner import BrokeredSandboxRunner

    inner = unwrap_runner(runner)
    if isinstance(inner, BrokeredSandboxRunner):
        return BROKERED_SANDBOX_BACKEND
    if isinstance(inner, SidecarProtocolRunner):
        return SIDECAR_RUNNER_BACKEND
    return GENERIC_RUNNER_BACKEND


def _verify_signed_snapshot(raw: bytes, mac_key: bytes, nonce: bytes) -> list[tuple[bytes, bytes]]:
    """Verify every complete frame in a signed log snapshot, ignoring an unfinished tail."""

    if not raw:
        return []
    verifier = _keeper.SignedFrameVerifier(mac_key, nonce)
    return verifier.feed(raw)


def parse_signed_run_log(raw: bytes, mac_key: bytes, nonce: bytes) -> RunLog:
    """Strictly verify complete frames in a signed keeper log and summarize its state."""

    try:
        verified = _verify_signed_snapshot(raw, mac_key, nonce)
    except _keeper.UnreadableRun as error:
        raise ValueError(str(error)) from None
    held, partial = RunLog(), b""
    for kind, body in verified:
        if kind == _keeper.SAID and held.prompt is None:
            said = json.loads(body)
            if said.get("type") == "user":
                held.prompt = said["message"]["content"]
        elif kind == _keeper.HEARD:
            *lines, partial = (partial + body).split(b"\n")
            held.answered = held.answered or any(map(_keeper.is_result, lines))
        elif kind == _keeper.END:
            held.ended = {
                _keeper.DEADLINE: CliEnd.DEADLINE,
                str(_keeper.KILLED).encode(): CliEnd.KILLED,
            }.get(body, CliEnd.ITSELF)
    return held


@dataclass(frozen=True)
class SandboxRunRecord:
    """Parsed durable record for one sandbox-kept external-agent run."""

    stored: StoredKeptExternalRun
    nonce: str
    mac_key: bytes
    checks: Mapping[str, str]
    deadline: ExecutionDeadline
    budget_limits: tuple[BudgetLimit, ...]
    login_home: str | None = None

    @property
    def session_id(self) -> str:
        return self.stored.session_id

    @property
    def instance_id(self) -> str:
        return self.stored.instance_id

    @property
    def backend(self) -> str:
        return self.stored.backend

    @property
    def locator(self) -> Mapping[str, Any]:
        return self.stored.locator

    @property
    def controller_epoch(self) -> int:
        return self.stored.controller_epoch

    def differences(self, settings: Mapping[str, Any], redactor: SecretRedactor) -> list[str]:
        now = _checks(self.nonce, settings, redactor)
        return sorted(
            name for name in {*now, *self.checks} if now.get(name) != self.checks.get(name)
        )

    def parse_log(self, raw: bytes | None) -> RunLog:
        if not raw:
            return RunLog()
        return parse_signed_run_log(raw, self.mac_key, self.nonce.encode("utf-8"))

    def __repr__(self) -> str:
        return f"SandboxRunRecord(stored={self.stored!r})"


def parse_stored_sandbox_run(
    stored: StoredKeptExternalRun, session: Session | None = None
) -> SandboxRunRecord:
    """Validate and decode a ``StoredKeptExternalRun`` row."""

    if session is not None and stored.instance_id != session.instance_id:
        raise ValueError("The kept run belongs to another session of this name.")
    rec = stored.record
    if rec.get("protocol") != _keeper.PROTOCOL:
        raise ValueError("Only a run of Claude Code can be kept.")
    nonce = rec.get("nonce")
    mac_hex = rec.get("mac_key")
    if not isinstance(nonce, str) or not nonce:
        raise ValueError("The kept run record is missing its nonce.")
    if not isinstance(mac_hex, str) or len(mac_hex) != 64:
        raise ValueError("The kept run record is missing a valid signing key.")
    try:
        mac_key = bytes.fromhex(mac_hex)
    except ValueError:
        raise ValueError("The kept run record has an invalid signing key.") from None
    checks = rec.get("checks")
    if not isinstance(checks, dict):
        raise ValueError("The kept run record is missing its settings checks.")
    deadline = ExecutionDeadline.model_validate(rec["deadline"])
    budget_limits = tuple(
        BudgetLimit.model_validate(limit) for limit in rec.get("budget_limits", ())
    )
    login_home = rec.get("login_home") or stored.locator.get("login_home")
    if login_home is not None and not isinstance(login_home, str):
        login_home = None
    return SandboxRunRecord(
        stored=stored,
        nonce=nonce,
        mac_key=mac_key,
        checks=checks,
        deadline=deadline,
        budget_limits=budget_limits,
        login_home=login_home,
    )


async def delete_stored_run_after_end(store: SessionStore, session: Session) -> None:
    """Delete a durable kept-run record once the store confirms its session has ended."""

    current = await store.load(session.id)
    if (
        current is not None
        and current.instance_id == session.instance_id
        and current.status in _ENDED
    ):
        await store.delete_kept_external_run(session.id, instance_id=session.instance_id)


# ---------------------------------------------------------------------------
# Host-side verified stand-in bridging _SHIM_SOURCE <-> sandbox relay
# ---------------------------------------------------------------------------


class _RelayStream:
    """Abstract async byte/frame channel to an in-sandbox ``sandbox-relay-join``."""

    async def read_frame(self) -> tuple[bytes, bytes] | None:
        raise NotImplementedError

    async def send_input(self, line: bytes) -> None:
        raise NotImplementedError

    async def send_quit(self) -> None:
        raise NotImplementedError

    async def close(self) -> None:
        raise NotImplementedError


class _SubprocessRelayStream(_RelayStream):
    """Relay stream backed by an asyncio subprocess (e.g. ``docker exec -i``)."""

    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self._process = process
        self._write_lock = asyncio.Lock()

    async def read_frame(self) -> tuple[bytes, bytes] | None:
        assert self._process.stdout is not None
        try:
            head = await self._process.stdout.readexactly(_RELAY_FRAME.size)
        except asyncio.IncompleteReadError:
            return None
        kind, size = _RELAY_FRAME.unpack(head)
        if size > _MAX_RELAY_FRAME_BYTES:
            raise _keeper.UnreadableRun("Sandbox relay frame exceeds maximum size.")
        if size == 0:
            return kind, b""
        try:
            payload = await self._process.stdout.readexactly(size)
        except asyncio.IncompleteReadError:
            return None
        return kind, payload

    async def send_input(self, line: bytes) -> None:
        assert self._process.stdin is not None
        async with self._write_lock:
            self._process.stdin.write(_relay_frame(b"I", line))
            await self._process.stdin.drain()

    async def send_quit(self) -> None:
        if self._process.stdin is None or self._process.stdin.is_closing():
            return
        with suppress(OSError, ConnectionError):
            async with self._write_lock:
                self._process.stdin.write(_relay_frame(b"Q"))
                await self._process.stdin.drain()
                self._process.stdin.close()

    async def close(self) -> None:
        await self.send_quit()
        if self._process.returncode is None:
            with suppress(ProcessLookupError):
                self._process.kill()
            with suppress(Exception):
                await asyncio.wait_for(self._process.wait(), timeout=5.0)


class _InteractiveProcessRelayStream(_RelayStream):
    """Relay stream backed by a ``RunnerInteractiveProcess``."""

    def __init__(self, process: RunnerInteractiveProcess) -> None:
        self._process = process
        self._buffer = bytearray()
        self._eof = False

    async def _read_exact(self, size: int) -> bytes | None:
        while len(self._buffer) < size:
            if self._eof:
                return None
            chunk = await self._process.read()
            if not chunk:
                self._eof = True
                return None
            self._buffer.extend(chunk)
        result = bytes(self._buffer[:size])
        del self._buffer[:size]
        return result

    async def read_frame(self) -> tuple[bytes, bytes] | None:
        head = await self._read_exact(_RELAY_FRAME.size)
        if head is None:
            return None
        kind, size = _RELAY_FRAME.unpack(head)
        if size > _MAX_RELAY_FRAME_BYTES:
            raise _keeper.UnreadableRun("Sandbox relay frame exceeds maximum size.")
        if size == 0:
            return kind, b""
        payload = await self._read_exact(size)
        if payload is None:
            return None
        return kind, payload

    async def send_input(self, line: bytes) -> None:
        await self._process.write(_relay_frame(b"I", line))

    async def send_quit(self) -> None:
        with suppress(Exception):
            await self._process.write(_relay_frame(b"Q"))
        with suppress(Exception):
            await self._process.close_stdin()

    async def close(self) -> None:
        await self.send_quit()
        with suppress(Exception):
            await self._process.close()


class _HostVerifiedStandIn:
    """Async host-side stand-in with strict HMAC-SHA256 verification of all keeper frames.

    Mirrors ``_keeper._StandIn`` so Claude Code's opening requests and user prompts
    replay cleanly on rejoin while verifying every frame's cryptographic chain on the host.
    """

    def __init__(
        self,
        *,
        initial_frames: Sequence[tuple[bytes, bytes]],
        epoch: int,
        relay: _RelayStream | None,
        relay_live: bool,
        on_prompted: Callable[[], None] | None = None,
    ) -> None:
        self.epoch = epoch
        self.relay = relay
        self.relay_live = relay_live
        self.on_prompted = on_prompted
        self.known = asyncio.Condition()
        self.renamed: dict[str, str] = {}
        self.refused = False
        before = list(takewhile(lambda frame: not self.displaced(*frame), initial_frames))
        said = [_keeper._message(body) or {} for kind, body in before if kind == _keeper.SAID]
        self.over = (not relay_live) or any(kind == _keeper.END for kind, _ in before)
        kinds = [m.get("type") for m in said]
        self.prompts: deque[Any] = deque(m.get("message") for m in said if m.get("type") == "user")
        if self.prompts and self.on_prompted is not None:
            self.on_prompted()
        self.unreplayed = len(self.prompts)
        opening = kinds.index("user") if self.prompts else len(said)
        requests = [
            (at < opening, m["request_id"], m["request"]["subtype"])
            for at, m in enumerate(said)
            if m.get("type") == "control_request"
        ]
        self.asked: deque[tuple[str, str]] = deque(
            (asked, subtype) for opens, asked, subtype in requests if opens
        )
        self.opened = frozenset(asked for asked, _ in self.asked)
        self.foreign = frozenset(asked for opens, asked, _ in requests if not opens)
        self.settled: set[str] = {
            m["response"]["request_id"] for m in said if m.get("type") == "control_response"
        }
        heard = b"".join(body for kind, body in before if kind == _keeper.HEARD)
        for line in heard.split(b"\n"):
            message = _keeper._message(line) if b'"control_cancel_request"' in line else None
            if message and message.get("type") == "control_cancel_request":
                req_id = message.get("request_id")
                if isinstance(req_id, str):
                    self.settled.add(req_id)

    def displaced(self, kind: bytes, body: bytes) -> bool:
        return kind == _keeper.TAKEN and int(body) > self.epoch

    async def listen(self, sdk_reader: asyncio.StreamReader) -> None:
        buf = b""
        while True:
            try:
                kind, payload = await _read_shim_frame(sdk_reader)
            except (asyncio.IncompleteReadError, ConnectionError, OSError):
                return
            if kind == b"e":
                return
            if kind != b"i":
                raise ValueError("Unexpected external CLI stand-in frame.")
            buf += payload
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line += b"\n"
                if self.asked or self.prompts:
                    message = _keeper._message(line) or {}
                    if message.get("type") == "control_request" and self.asked:
                        asked, subtype = self.asked.popleft()
                        if message.get("request", {}).get("subtype") != subtype:
                            self.refused = True
                            async with self.known:
                                self.known.notify_all()
                            return
                        async with self.known:
                            self.renamed[asked] = message["request_id"]
                            self.known.notify_all()
                        continue
                    if message.get("type") == "user" and self.prompts:
                        if message.get("message") != self.prompts[0]:
                            self.refused = True
                            async with self.known:
                                self.known.notify_all()
                            return
                        async with self.known:
                            self.prompts.popleft()
                            self.known.notify_all()
                        continue
                if self.relay is not None and self.relay_live:
                    try:
                        await self.relay.send_input(line)
                    except (OSError, ConnectionError, BrokenPipeError):
                        self.over = True
                        self.relay_live = False
                    else:
                        if self.on_prompted is not None:
                            msg = _keeper._message(line) or {}
                            if msg.get("type") == "user":
                                self.on_prompted()

    async def _await_prompts(self) -> None:
        if len(self.prompts) > self.unreplayed:
            async with self.known:
                await self.known.wait_for(
                    lambda: self.refused or len(self.prompts) <= self.unreplayed
                )
            if self.refused:
                raise _keeper.UnreadableRun(
                    "This controller opens the run differently from the first one."
                )

    async def _translate(self, line: bytes, writer: asyncio.StreamWriter) -> bytes:
        message = (_keeper._message(line) if b'"control_re' in line else None) or {}
        kind = message.get("type")
        asked = message["response"]["request_id"] if kind == "control_response" else None
        if asked in self.foreign:
            return b""
        if asked in self.opened:
            async with self.known:
                await self.known.wait_for(lambda: self.refused or asked in self.renamed)
            if self.refused:
                raise _keeper.UnreadableRun(
                    "This controller opens the run differently from the first one."
                )
            message["response"]["request_id"] = self.renamed[asked]
            return json.dumps(message).encode("utf-8") + b"\n"
        await self._await_prompts()
        if kind == "control_request":
            if message["request_id"] in self.settled:
                return b""
            await writer.drain()
            return line if (not self.over and self.relay_live) else b""
        return line

    async def speak(
        self,
        *,
        initial_frames: Sequence[tuple[bytes, bytes]],
        verifier: _keeper.SignedFrameVerifier | None,
        writer: asyncio.StreamWriter,
        reads: bool,
    ) -> int:
        partial = b""

        async def handle_frame(kind: bytes, body: bytes) -> int | None:
            nonlocal partial
            if self.displaced(kind, body):
                raise _keeper.Displaced
            if kind == _keeper.SAID:
                msg = _keeper._message(body) or {}
                if msg.get("type") == "user":
                    if self.on_prompted is not None:
                        self.on_prompted()
                    if self.unreplayed:
                        self.unreplayed -= 1
            elif kind == _keeper.HEARD:
                *lines, partial = (partial + body).split(b"\n")
                for line in lines:
                    translated = await self._translate(line + b"\n", writer)
                    if translated:
                        writer.write(_shim_frame(b"o", translated))
                await writer.drain()
            elif kind == _keeper.END:
                self.over = True
                self.relay_live = False
                await self._await_prompts()
                if partial:
                    writer.write(_shim_frame(b"o", partial))
                    await writer.drain()
                    partial = b""
                return _keeper.KILLED if body == _keeper.DEADLINE else int(body)
            return None

        for kind, body in initial_frames:
            code = await handle_frame(kind, body)
            if code is not None:
                return code
        if reads:
            await self._await_prompts()
            return 0
        if self.relay is None or verifier is None:
            return _keeper.LOST
        while True:
            frame = await self.relay.read_frame()
            if frame is None:
                self.over = True
                self.relay_live = False
                verifier.finish()
                return _keeper.LOST
            rkind, rpayload = frame
            if rkind == b"L":
                for kind, body in verifier.feed(rpayload):
                    code = await handle_frame(kind, body)
                    if code is not None:
                        return code
            elif rkind == b"E":
                self.over = True
                self.relay_live = False
                verifier.finish()
                return _keeper.LOST
            else:
                raise _keeper.UnreadableRun("Unexpected frame from sandbox keeper relay.")


async def _serve_verified_stand_in(
    *,
    sdk_reader: asyncio.StreamReader,
    sdk_writer: asyncio.StreamWriter,
    mac_key: bytes,
    nonce: bytes,
    epoch: int,
    reads: bool,
    read_log: Callable[[], Awaitable[bytes | None]] | None = None,
    open_relay: Callable[[], Awaitable[_RelayStream]] | None = None,
    on_joined: Callable[[], None] | None = None,
    on_was_read: Callable[[], None] | None = None,
    on_prompted: Callable[[], None] | None = None,
) -> int:
    """Run one host-verified stand-in session and write its exit code to ``sdk_writer``."""

    relay: _RelayStream | None = None
    status = _keeper.LOST
    try:
        if reads:
            assert read_log is not None
            raw = await read_log()
            if raw is None:
                status = _keeper.LOST
            else:
                verified = _verify_signed_snapshot(raw, mac_key, nonce)
                stand_in = _HostVerifiedStandIn(
                    initial_frames=verified,
                    epoch=epoch,
                    relay=None,
                    relay_live=False,
                    on_prompted=on_prompted,
                )
                listen_task = asyncio.create_task(stand_in.listen(sdk_reader))
                speak_task = asyncio.create_task(
                    stand_in.speak(
                        initial_frames=verified,
                        verifier=None,
                        writer=sdk_writer,
                        reads=True,
                    )
                )
                try:
                    done, _ = await asyncio.wait(
                        (listen_task, speak_task), return_when=asyncio.FIRST_COMPLETED
                    )
                    if speak_task in done:
                        status = speak_task.result()
                    else:
                        # SDK closed stdin; finish replaying log.
                        status = await speak_task
                finally:
                    for pending in (listen_task, speak_task):
                        pending.cancel()
                    await asyncio.gather(listen_task, speak_task, return_exceptions=True)
                if not stand_in.refused and on_was_read is not None:
                    on_was_read()
        else:
            assert open_relay is not None
            relay = await open_relay()
            first = await relay.read_frame()
            if first is None:
                status = _keeper.LOST
            elif first[0] != b"S":
                raise _keeper.UnreadableRun("Sandbox keeper relay missing initial status frame.")
            elif first[1] == b"-":
                status = _keeper.DISPLACED
            else:
                relay_live = first[1] == b"+"
                verifier = _keeper.SignedFrameVerifier(mac_key, nonce)
                initial_frames: list[tuple[bytes, bytes]] = []
                reached_live = False
                while True:
                    frame = await relay.read_frame()
                    if frame is None:
                        verifier.finish()
                        break
                    rkind, rpayload = frame
                    if rkind == b"L":
                        initial_frames.extend(verifier.feed(rpayload))
                    elif rkind == b"B":
                        reached_live = True
                        break
                    elif rkind == b"E":
                        verifier.finish()
                        break
                    else:
                        raise _keeper.UnreadableRun("Unexpected frame in sandbox keeper snapshot.")
                if on_joined is not None:
                    on_joined()
                stand_in = _HostVerifiedStandIn(
                    initial_frames=initial_frames,
                    epoch=epoch,
                    relay=relay if reached_live else None,
                    relay_live=relay_live and reached_live,
                    on_prompted=on_prompted,
                )
                listen_task = asyncio.create_task(stand_in.listen(sdk_reader))
                speak_task = asyncio.create_task(
                    stand_in.speak(
                        initial_frames=initial_frames,
                        verifier=verifier if reached_live else None,
                        writer=sdk_writer,
                        reads=False,
                    )
                )
                try:
                    done, _ = await asyncio.wait(
                        (listen_task, speak_task), return_when=asyncio.FIRST_COMPLETED
                    )
                    # If SDK closed stdin first, detach cleanly without stopping the keeper.
                    status = speak_task.result() if speak_task in done else 0
                finally:
                    for pending in (listen_task, speak_task):
                        pending.cancel()
                    await asyncio.gather(listen_task, speak_task, return_exceptions=True)
    except _keeper.Displaced:
        status = _keeper.DISPLACED
    except _keeper.UnreadableRun:
        status = _keeper.UNREADABLE
    finally:
        if relay is not None:
            await relay.close()
        with suppress(OSError, ConnectionError):
            sdk_writer.write(_shim_frame(b"x", struct.pack(">i", status)))
            await sdk_writer.drain()
    return status


# ---------------------------------------------------------------------------
# Docker sandbox helpers & DockerSandboxKeep
# ---------------------------------------------------------------------------


async def _run_docker_exec(
    docker_path: str,
    args: Sequence[str],
    *,
    stdin_bytes: bytes | None = None,
    timeout_s: float = _DOCKER_CMD_TIMEOUT_S,
) -> tuple[int, bytes, bytes]:
    process = await asyncio.create_subprocess_exec(
        docker_path,
        *args,
        stdin=asyncio.subprocess.PIPE if stdin_bytes is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(timeout_s):
            stdout, stderr = await process.communicate(stdin_bytes)
        return process.returncode or 0, stdout, stderr
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
            with suppress(Exception):
                await asyncio.wait_for(process.wait(), timeout=5.0)


def _docker_container_missing(stderr: bytes) -> bool:
    detail = stderr.decode("utf-8", errors="replace").lower()
    return "no such object" in detail or "no such container" in detail


async def docker_inspect_container(docker_path: str, container_id: str) -> dict[str, Any] | None:
    rc, stdout, stderr = await _run_docker_exec(docker_path, ["inspect", container_id])
    if rc != 0:
        if _docker_container_missing(stderr):
            return None
        raise ExternalAgentError("Failed to inspect the kept Docker container.")
    try:
        parsed = json.loads(stdout.decode("utf-8"))
    except ValueError as error:
        raise ExternalAgentError("Docker returned invalid container inspection output.") from error
    if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
        return parsed[0]
    raise ExternalAgentError("Docker returned unexpected container inspection output.")


async def docker_verify_container(
    docker_path: str,
    locator: Mapping[str, Any],
    *,
    session_id: str,
    instance_id: str,
) -> dict[str, Any] | None:
    """Inspect a kept Docker container by immutable ID and verify its configuration."""

    container_id = locator.get("container_id")
    if not isinstance(container_id, str) or not container_id:
        raise ValueError("The kept Docker run is missing its container_id.")
    info = await docker_inspect_container(docker_path, container_id)
    if info is None:
        return None
    if info.get("Id") != container_id:
        raise ValueError("Docker container identity mismatch.")
    expected_image_id = locator.get("image_id")
    if not isinstance(expected_image_id, str) or not expected_image_id:
        raise ValueError("The kept Docker run is missing its image_id.")
    if info.get("Image") != expected_image_id:
        raise ValueError("Docker container image identity no longer matches the kept run.")
    labels = (info.get("Config") or {}).get("Labels") or {}
    if (
        labels.get(DOCKER_LABEL_SESSION) != session_id
        or labels.get(DOCKER_LABEL_INSTANCE) != instance_id
    ):
        raise ValueError("Docker container labels do not match the kept session.")
    network = locator.get("network")
    networks = (info.get("NetworkSettings") or {}).get("Networks") or {}
    if not isinstance(network, str) or not network or set(networks) != {network}:
        raise ValueError("Docker container is no longer attached to the kept run's network.")
    workspace = locator.get("workspace")
    workspace_ro = bool(locator.get("workspace_read_only", False))
    mounts = info.get("Mounts") or []
    matched_mount = any(
        m.get("Type") == "bind"
        and m.get("Source") == workspace
        and m.get("Destination") == workspace
        and bool(m.get("RW", True)) == (not workspace_ro)
        for m in mounts
    )
    if workspace and not matched_mount:
        raise ValueError("Docker container workspace mount no longer matches the kept run.")
    return info


async def _docker_read_log_cp(docker_path: str, container_id: str, keeper_dir: str) -> bytes | None:
    rc, stdout, _ = await _run_docker_exec(
        docker_path, ["cp", f"{container_id}:{keeper_dir}/log", "-"]
    )
    if rc != 0 or not stdout:
        return None
    try:
        with tarfile.open(fileobj=io.BytesIO(stdout), mode="r:*") as archive:
            for member in archive.getmembers():
                if member.isfile():
                    extracted = archive.extractfile(member)
                    return None if extracted is None else extracted.read()
    except tarfile.TarError:
        return None
    return None


async def docker_find_kept_run(
    docker_path: str,
    record: SandboxRunRecord,
) -> tuple[bool, bytes | None]:
    """Probe a kept Docker container: returns ``(keeper_alive, raw_log_bytes_or_None)``."""

    info = await docker_verify_container(
        docker_path,
        record.locator,
        session_id=record.session_id,
        instance_id=record.instance_id,
    )
    if info is None:
        return False, None
    container_id = str(record.locator["container_id"])
    keeper_dir = str(record.locator.get("keeper_dir") or DOCKER_KEEPER_DIR)
    running = bool((info.get("State") or {}).get("Running"))
    if not running:
        return False, await _docker_read_log_cp(docker_path, container_id, keeper_dir)
    payload = (json.dumps({"nonce": record.nonce}) + "\n").encode("utf-8")
    rc, stdout, _ = await _run_docker_exec(
        docker_path,
        [
            "exec",
            "-i",
            "--user",
            "0:0",
            container_id,
            "python3",
            "-I",
            f"{keeper_dir}/keeper.py",
            keeper_dir,
            "sandbox-find",
        ],
        stdin_bytes=payload,
    )
    if rc == _keeper.LOST:
        return False, None
    if rc != 0 or not stdout:
        # Container may have exited right as we ran exec; fall back to `docker cp`.
        refreshed = await docker_inspect_container(docker_path, container_id)
        if refreshed is not None and not (refreshed.get("State") or {}).get("Running"):
            return False, await _docker_read_log_cp(docker_path, container_id, keeper_dir)
        raise ExternalAgentError("Failed to inspect the kept Docker container's keeper.")
    alive = stdout[:1] == b"A"
    raw_log = stdout[1:] or None
    return alive, raw_log


async def docker_read_kept_log(
    docker_path: str,
    record: SandboxRunRecord,
) -> bytes | None:
    _, raw_log = await docker_find_kept_run(docker_path, record)
    return raw_log


async def docker_stop_kept_run(
    docker_path: str,
    record: SandboxRunRecord,
    epoch: int,
    *,
    timeout_s: float = STOP_TIMEOUT_S,
    remove_container: bool = True,
) -> int:
    """Stop the keeper in a Docker container and optionally remove the container."""

    container_id = str(record.locator["container_id"])
    keeper_dir = str(record.locator.get("keeper_dir") or DOCKER_KEEPER_DIR)
    info = await docker_verify_container(
        docker_path,
        record.locator,
        session_id=record.session_id,
        instance_id=record.instance_id,
    )
    if info is None:
        return 0
    running = bool((info.get("State") or {}).get("Running"))
    rc = 0
    if running:
        payload = (json.dumps({"nonce": record.nonce, "epoch": epoch}) + "\n").encode("utf-8")
        rc, _, _ = await _run_docker_exec(
            docker_path,
            [
                "exec",
                "-i",
                "--user",
                "0:0",
                container_id,
                "python3",
                "-I",
                f"{keeper_dir}/keeper.py",
                keeper_dir,
                "sandbox-stop",
            ],
            stdin_bytes=payload,
            timeout_s=max(timeout_s, 1.0),
        )
        if rc == _keeper.DISPLACED:
            return _keeper.DISPLACED
        if rc != 0:
            # If the container stopped concurrently, treat as stopped; otherwise fail.
            refreshed = await docker_inspect_container(docker_path, container_id)
            if refreshed is not None and (refreshed.get("State") or {}).get("Running"):
                return rc
            rc = 0
    if remove_container:
        rm_rc, _, _ = await _run_docker_exec(docker_path, ["rm", "-f", container_id])
        if rm_rc != 0:
            refreshed = await docker_inspect_container(docker_path, container_id)
            if refreshed is not None:
                raise ExternalAgentError("The kept Docker container could not be removed.")
    return rc


async def _docker_install_and_check_python(
    docker_path: str, container_id: str, keeper_dir: str
) -> None:
    rc, _, _ = await _run_docker_exec(
        docker_path,
        [
            "exec",
            "-i",
            "--user",
            "0:0",
            container_id,
            "python3",
            "-I",
            "-c",
            _DOCKER_INSTALL_KEEPER_SCRIPT,
            keeper_dir,
        ],
        stdin_bytes=_KEEPER_SOURCE,
    )
    if rc != 0:
        raise ExternalAgentError(
            "docker_agent_launch(..., keep=True) requires python3 in the container image."
        )


async def _docker_start_keeper_daemon(
    docker_path: str, container_id: str, keeper_dir: str, config: Mapping[str, Any]
) -> None:
    payload = (json.dumps(dict(config)) + "\n").encode("utf-8")
    rc, stdout, _ = await _run_docker_exec(
        docker_path,
        [
            "exec",
            "-i",
            "--user",
            "0:0",
            container_id,
            "python3",
            "-I",
            f"{keeper_dir}/keeper.py",
            keeper_dir,
            "sandbox-serve-daemon",
        ],
        stdin_bytes=payload,
        timeout_s=_KEEPER_READY_TIMEOUT_S,
    )
    if rc != 0 or stdout.strip() != b"READY":
        raise ExternalAgentError("Failed to start the in-container keeper daemon.")


async def _docker_open_relay_join(
    docker_path: str, container_id: str, keeper_dir: str, nonce: str, epoch: int
) -> _SubprocessRelayStream:
    process = await asyncio.create_subprocess_exec(
        docker_path,
        "exec",
        "-i",
        "--user",
        "0:0",
        container_id,
        "python3",
        "-I",
        f"{keeper_dir}/keeper.py",
        keeper_dir,
        "sandbox-relay-join",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    assert process.stdin is not None
    process.stdin.write((json.dumps({"nonce": nonce, "epoch": epoch}) + "\n").encode("utf-8"))
    await process.stdin.drain()
    return _SubprocessRelayStream(process)


class SandboxKeepBase:
    """Common interface for sandbox-hosted kept runs (Docker or interactive runners)."""

    is_sandbox: bool = True

    def __init__(self, *, close_timeout_s: float, on_stop: bool) -> None:
        self.close_timeout_s = close_timeout_s
        self.on_stop = on_stop
        self.kept: KeptRun | None = None
        self.record: SandboxRunRecord | None = None
        self.epoch: int = 0
        self._joined: bool = False
        self._was_read: bool = False
        self._prompted: bool = False
        self._active_tasks: set[asyncio.Task[Any]] = set()
        self._servers: list[asyncio.AbstractServer] = []
        self._temp_stacks: list[ExitStack] = []
        self._closed_started: bool = False

    @property
    def joined(self) -> bool:
        return self._joined

    @property
    def was_read(self) -> bool:
        return self._was_read

    @property
    def was_prompted(self) -> bool:
        return self._prompted

    def _mark_joined(self) -> None:
        self._joined = True

    def _mark_was_read(self) -> None:
        self._was_read = True

    def _mark_prompted(self) -> None:
        self._prompted = True

    async def _create_shim_server(
        self,
        *,
        on_connect: Callable[
            [list[str], asyncio.StreamReader, asyncio.StreamWriter], Awaitable[int]
        ],
    ) -> tuple[str, str]:
        """Start a private host Unix socket server and return ``(shim_executable, host_dir)``."""

        from cayu.external_agents.environment import _SHIM_SOURCE

        token = secrets.token_hex(32)
        stack = ExitStack()
        directory = stack.enter_context(
            TemporaryDirectory(prefix="cayu-kept-", dir="/tmp" if os.path.isdir("/tmp") else None)
        )
        socket_path = os.path.join(directory, "s")

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            task = asyncio.current_task()
            assert task is not None
            self._active_tasks.add(task)
            try:
                async with asyncio.timeout(_SHIM_HELLO_TIMEOUT_S):
                    kind, payload = await _read_shim_frame(reader)
                hello = json.loads(payload) if kind == b"h" else None
                if (
                    not isinstance(hello, dict)
                    or type(hello.get("token")) is not str
                    or not hmac.compare_digest(hello["token"], token)
                    or type(hello.get("argv")) is not list
                    or any(type(argument) is not str for argument in hello["argv"])
                ):
                    return
                await on_connect(hello["argv"], reader, writer)
            except BaseException as error:
                if not isinstance(error, Exception):
                    raise
                with suppress(OSError, ConnectionError):
                    writer.write(_shim_frame(b"x", struct.pack(">i", _keeper.LOST)))
                    await writer.drain()
            finally:
                self._active_tasks.discard(task)
                writer.close()

        server = await asyncio.start_unix_server(handle, path=socket_path)
        os.chmod(socket_path, 0o600)
        shim = Path(directory) / "cli"
        shim.write_text(
            f"#!{sys.executable} -I\n" + _SHIM_SOURCE.format(socket_path=socket_path, token=token),
            encoding="utf-8",
        )
        shim.chmod(0o700)
        self._servers.append(server)
        self._temp_stacks.append(stack)
        return str(shim), directory

    async def _close_host_shims(self) -> None:
        for server in self._servers:
            server.close()
        pending = tuple(self._active_tasks)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        for server in self._servers:
            with suppress(Exception):
                await server.wait_closed()
        self._servers.clear()
        for stack in self._temp_stacks:
            with suppress(Exception):
                stack.close()
        self._temp_stacks.clear()

    async def begin(self, context: ExternalAgentContext, settings: Mapping[str, Any]) -> str:
        raise NotImplementedError

    async def find(self, record: SandboxRunRecord) -> tuple[bool, bytes | None]:
        raise NotImplementedError

    async def read_log(self, record: SandboxRunRecord) -> bytes | None:
        raise NotImplementedError

    async def stop_run(
        self,
        record: SandboxRunRecord,
        epoch: int,
        *,
        timeout_s: float | None = None,
        remove_container: bool = False,
    ) -> int:
        raise NotImplementedError

    async def discard_resources(self) -> None:
        return None

    async def release_resources(self) -> None:
        await self._close_host_shims()

    async def verify_rejoin(self, record: SandboxRunRecord) -> None:
        raise NotImplementedError

    @asynccontextmanager
    async def rejoin_launch(
        self, kept: KeptRun, record: SandboxRunRecord, *, reading: bool
    ) -> AsyncIterator[ExternalAgentLaunch]:
        raise NotImplementedError
        yield  # pragma: no cover

    async def close(self) -> None:
        raise NotImplementedError


class DockerSandboxKeep(SandboxKeepBase):
    """Lifecycle controller for a kept run hosted inside a Docker container."""

    def __init__(
        self,
        *,
        docker_path: str,
        image: str,
        cli: str,
        workspace: Path,
        network: str,
        environment: Mapping[str, str],
        allocation_identity: str | None,
        workspace_read_only: bool,
        close_timeout_s: float,
        on_stop: bool,
    ) -> None:
        super().__init__(close_timeout_s=close_timeout_s, on_stop=on_stop)
        self.docker_path = docker_path
        self.image = image
        self.cli = cli
        self.workspace = workspace
        self.network = network
        self.environment = dict(environment)
        self.allocation_identity = allocation_identity
        self.workspace_read_only = workspace_read_only
        self._container_id: str | None = None
        self._keeper_started: bool = False

    async def begin(self, context: ExternalAgentContext, settings: Mapping[str, Any]) -> str:
        kept = context.kept
        if kept is None:
            raise ExternalAgentError("keep=True needs a run started by run_external_agent.")
        if kept.uses_gateway():
            raise ExternalAgentError("keep=True doesn't support ExternalAgentGateway grants.")
        store = kept.session_store
        if store is None:
            raise ExternalAgentError("keep=True requires a SessionStore.")
        session = kept.session
        expires_at = context.execution_deadline.expires_at
        if expires_at is None:
            raise ExternalAgentError("keep=True requires an execution deadline.")
        remaining = context.execution_deadline.remaining_seconds()
        if remaining is None or remaining <= 0:
            raise ExternalAgentError("Execution deadline has already passed.")

        # Container PID 1 outlives the keeper's deadline by close_timeout_s so the keeper
        # finishes killing the CLI group and writing END before the container stops itself.
        grace_s = max(self.close_timeout_s, STOP_TIMEOUT_S)
        container_ttl_s = max(1, math.ceil(remaining + grace_s))
        labels = {
            DOCKER_LABEL_SESSION: session.id,
            DOCKER_LABEL_INSTANCE: session.instance_id,
            DOCKER_LABEL_EXPIRES_AT: str(int(expires_at.timestamp())),
        }
        container_name = f"cayu-external-{uuid4().hex}"
        runner = await DockerRunner.create(
            container_name,
            image=self.image,
            mount_path=str(self.workspace),
            mount_read_only=self.workspace_read_only,
            network=self.network,
            docker_path=self.docker_path,
            replace=False,
            close_action="remove",
            allocation_identity=self.allocation_identity,
            _labels=labels,
            _sleep_seconds=container_ttl_s,
        )
        container_id = runner.container_id
        if container_id is None:
            await close_external_guest(runner.close)
            raise RuntimeError("Docker did not return an immutable container identity.")
        saved = False
        try:
            info = await docker_inspect_container(self.docker_path, container_id)
            image_id = "" if info is None else str(info.get("Image") or "")
            if not image_id:
                raise RuntimeError("Docker did not return the container's image digest.")
            await _docker_install_and_check_python(
                self.docker_path, container_id, DOCKER_KEEPER_DIR
            )
            stat_info = self.workspace.stat()
            nonce = secrets.token_hex(32)
            mac_key_hex = secrets.token_hex(32)
            owner_token = secrets.token_hex(16)
            locator: dict[str, Any] = {
                "container_id": container_id,
                "container_name": container_name,
                "image": self.image,
                "image_id": image_id,
                "network": self.network,
                "workspace": str(self.workspace),
                "workspace_read_only": self.workspace_read_only,
                "uid": stat_info.st_uid,
                "gid": stat_info.st_gid,
                "keeper_dir": DOCKER_KEEPER_DIR,
            }
            if self.allocation_identity is not None:
                locator["allocation_identity"] = self.allocation_identity
            record_data: dict[str, Any] = {
                "protocol": _keeper.PROTOCOL,
                "nonce": nonce,
                "mac_key": mac_key_hex,
                "checks": _checks(nonce, settings, kept.redactor()),
                "deadline": context.execution_deadline.model_dump(mode="json"),
                "budget_limits": [limit.model_dump(mode="json") for limit in kept.budget_limits],
            }
            stored = StoredKeptExternalRun(
                session_id=session.id,
                instance_id=session.instance_id,
                backend=DOCKER_BACKEND,
                locator=locator,
                record=record_data,
                controller_epoch=session.run_epoch,
                owner_token=owner_token,
                created_at=datetime.now(UTC),
                expires_at=expires_at.astimezone(UTC),
            )
            await store.save_kept_external_run(stored)
            saved = True
            parsed = parse_stored_sandbox_run(stored, session)
            self.kept = kept
            self.record = parsed
            self.epoch = stored.controller_epoch
            self._container_id = container_id
            kept.started_by_sandbox = self
            kept.sandbox_record = parsed
            kept.is_durable_kept = True

            async def on_connect(
                argv: list[str],
                reader: asyncio.StreamReader,
                writer: asyncio.StreamWriter,
            ) -> int:
                if not self._keeper_started:
                    guest_env = {
                        "PATH": "/usr/local/bin:/usr/bin:/bin",
                        "HOME": "/tmp/cayu-agent",
                        **self.environment,
                    }
                    await _docker_start_keeper_daemon(
                        self.docker_path,
                        container_id,
                        DOCKER_KEEPER_DIR,
                        {
                            "protocol": _keeper.PROTOCOL,
                            "nonce": parsed.nonce,
                            "mac_key": mac_key_hex,
                            "expires_at": expires_at.timestamp(),
                            "cli": self.cli,
                            "argv": argv,
                            "cwd": str(self.workspace),
                            "env": guest_env,
                            "uid": stat_info.st_uid,
                            "gid": stat_info.st_gid,
                            "home": "/tmp/cayu-agent",
                        },
                    )
                    self._keeper_started = True
                return await _serve_verified_stand_in(
                    sdk_reader=reader,
                    sdk_writer=writer,
                    mac_key=parsed.mac_key,
                    nonce=parsed.nonce.encode("utf-8"),
                    epoch=self.epoch,
                    reads=False,
                    open_relay=lambda: _docker_open_relay_join(
                        self.docker_path,
                        container_id,
                        DOCKER_KEEPER_DIR,
                        parsed.nonce,
                        self.epoch,
                    ),
                    on_joined=self._mark_joined,
                    on_prompted=self._mark_prompted,
                )

            shim, _ = await self._create_shim_server(on_connect=on_connect)
            return shim
        except BaseException:
            if saved:
                with suppress(Exception):
                    await store.delete_kept_external_run(
                        session.id, instance_id=session.instance_id
                    )
                self.record = None
                self._container_id = None
                kept.started_by_sandbox = None
                kept.sandbox_record = None
                kept.is_durable_kept = False
            with suppress(Exception):
                await _run_docker_exec(self.docker_path, ["rm", "-f", container_id])
            raise

    async def verify_rejoin(self, record: SandboxRunRecord) -> None:
        if record.backend != DOCKER_BACKEND:
            raise ValueError("The adapter's launcher is Docker, not the kept run's backend.")
        loc = record.locator
        if (
            loc.get("image") != self.image
            or loc.get("network") != self.network
            or loc.get("workspace") != str(self.workspace)
            or bool(loc.get("workspace_read_only", False)) != self.workspace_read_only
        ):
            raise ValueError(
                "The adapter's Docker launcher does not match the kept run's container settings."
            )
        await docker_verify_container(
            self.docker_path,
            loc,
            session_id=record.session_id,
            instance_id=record.instance_id,
        )

    async def find(self, record: SandboxRunRecord) -> tuple[bool, bytes | None]:
        return await docker_find_kept_run(self.docker_path, record)

    async def read_log(self, record: SandboxRunRecord) -> bytes | None:
        return await docker_read_kept_log(self.docker_path, record)

    async def stop_run(
        self,
        record: SandboxRunRecord,
        epoch: int,
        *,
        timeout_s: float | None = None,
        remove_container: bool = False,
    ) -> int:
        return await docker_stop_kept_run(
            self.docker_path,
            record,
            epoch,
            timeout_s=self.close_timeout_s if timeout_s is None else timeout_s,
            remove_container=remove_container,
        )

    async def discard_resources(self) -> None:
        container_id = self._container_id or (
            None if self.record is None else self.record.locator.get("container_id")
        )
        if not isinstance(container_id, str) or not container_id:
            return
        rm_rc, _, _ = await _run_docker_exec(self.docker_path, ["rm", "-f", container_id])
        if rm_rc != 0:
            refreshed = await docker_inspect_container(self.docker_path, container_id)
            if refreshed is not None:
                raise ExternalAgentError("The kept Docker container could not be removed.")
        self._container_id = None

    @asynccontextmanager
    async def rejoin_launch(
        self, kept: KeptRun, record: SandboxRunRecord, *, reading: bool
    ) -> AsyncIterator[ExternalAgentLaunch]:
        self.kept = kept
        self.record = record
        self.epoch = record.controller_epoch
        container_id = str(record.locator["container_id"])
        keeper_dir = str(record.locator.get("keeper_dir") or DOCKER_KEEPER_DIR)
        self._container_id = container_id
        if reading:
            self._was_read = False

        async def on_connect(
            _argv: list[str],
            reader: asyncio.StreamReader,
            writer: asyncio.StreamWriter,
        ) -> int:
            if reading:
                return await _serve_verified_stand_in(
                    sdk_reader=reader,
                    sdk_writer=writer,
                    mac_key=record.mac_key,
                    nonce=record.nonce.encode("utf-8"),
                    epoch=self.epoch,
                    reads=True,
                    read_log=lambda: docker_read_kept_log(self.docker_path, record),
                    on_was_read=self._mark_was_read,
                    on_prompted=self._mark_prompted,
                )
            info = await docker_inspect_container(self.docker_path, container_id)
            running = info is not None and bool((info.get("State") or {}).get("Running"))
            if not running:
                # Container already exited (e.g. deadline passed); replay verified log from `docker cp`.
                self._mark_joined()
                raw = await _docker_read_log_cp(self.docker_path, container_id, keeper_dir)
                if raw is None:
                    with suppress(OSError, ConnectionError):
                        writer.write(_shim_frame(b"x", struct.pack(">i", _keeper.LOST)))
                        await writer.drain()
                    return _keeper.LOST
                listen_task: asyncio.Task[None] | None = None
                speak_task: asyncio.Task[int] | None = None
                try:
                    verified = _keeper.verify_signed_log(
                        raw, record.mac_key, record.nonce.encode("utf-8"), allow_empty=True
                    )
                    stand_in = _HostVerifiedStandIn(
                        initial_frames=verified,
                        epoch=self.epoch,
                        relay=None,
                        relay_live=False,
                        on_prompted=self._mark_prompted,
                    )
                    listen_task = asyncio.create_task(stand_in.listen(reader))
                    speak_task = asyncio.create_task(
                        stand_in.speak(
                            initial_frames=verified,
                            verifier=None,
                            writer=writer,
                            reads=False,
                        )
                    )
                    done, _ = await asyncio.wait(
                        (listen_task, speak_task), return_when=asyncio.FIRST_COMPLETED
                    )
                    code = speak_task.result() if speak_task in done else await speak_task
                except _keeper.Displaced:
                    code = _keeper.DISPLACED
                except _keeper.UnreadableRun:
                    code = _keeper.UNREADABLE
                finally:
                    for pending in (listen_task, speak_task):
                        if pending is not None:
                            pending.cancel()
                    pending_tasks = [t for t in (listen_task, speak_task) if t is not None]
                    if pending_tasks:
                        await asyncio.gather(*pending_tasks, return_exceptions=True)
                with suppress(OSError, ConnectionError):
                    writer.write(_shim_frame(b"x", struct.pack(">i", code)))
                    await writer.drain()
                return code
            return await _serve_verified_stand_in(
                sdk_reader=reader,
                sdk_writer=writer,
                mac_key=record.mac_key,
                nonce=record.nonce.encode("utf-8"),
                epoch=self.epoch,
                reads=False,
                open_relay=lambda: _docker_open_relay_join(
                    self.docker_path,
                    container_id,
                    keeper_dir,
                    record.nonce,
                    self.epoch,
                ),
                on_joined=self._mark_joined,
                on_prompted=self._mark_prompted,
            )

        shim, directory = await self._create_shim_server(on_connect=on_connect)

        async def close() -> None:
            await self._close_host_shims()
            if not reading and self.joined:
                await self.close()

        try:
            yield ExternalAgentLaunch(
                shim,
                str(self.workspace),
                close,
                {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": directory},
            )
        finally:
            await close_external_guest(close)

    async def close(self) -> None:
        await self._close_host_shims()
        if self.record is None or self._container_id is None:
            return
        if self.kept is not None and self.kept.leave():
            return
        ended = await self.stop_run(
            self.record, self.epoch, timeout_s=self.close_timeout_s, remove_container=False
        )
        if ended == _keeper.DISPLACED:
            if self.kept is not None:
                self.kept.is_durable_kept = False
            self._container_id = None
        elif ended != 0:
            raise RuntimeError("The kept CLI was not confirmed stopped.")


# ---------------------------------------------------------------------------
# Runner sandbox helpers & RunnerSandboxKeep (BrokeredSandboxRunner + SidecarProtocolRunner)
# ---------------------------------------------------------------------------


async def _open_interactive_with_optional_command_id(
    capability: RunnerInteractiveProcessCapability,
    command: ExecCommand,
    *,
    cwd: str | None,
    env: dict[str, str],
    timeout_s: int | None,
    command_id: str | None = None,
) -> RunnerInteractiveProcess:
    params = inspect.signature(capability.open_interactive_process).parameters
    if command_id is not None and "command_id" in params:
        open_fn: Any = capability.open_interactive_process
        return await open_fn(command, cwd=cwd, env=env, timeout_s=timeout_s, command_id=command_id)
    return await capability.open_interactive_process(command, cwd=cwd, env=env, timeout_s=timeout_s)


async def _runner_exec_one_shot(
    capability: RunnerInteractiveProcessCapability,
    command: ExecCommand,
    *,
    cwd: str | None = None,
    env: Mapping[str, str] | None = None,
    stdin_bytes: bytes | None = None,
    timeout_s: int = 30,
) -> tuple[int, bytes]:
    process = await capability.open_interactive_process(
        command, cwd=cwd, env=dict(env or {}), timeout_s=timeout_s
    )
    try:
        if stdin_bytes is not None:
            await process.write(stdin_bytes)
        await process.close_stdin()
        chunks: list[bytes] = []
        while chunk := await process.read():
            chunks.append(chunk)
        code = await process.wait()
        return code, b"".join(chunks)
    finally:
        with suppress(Exception):
            await process.close()


async def runner_find_kept_run(
    capability: RunnerInteractiveProcessCapability,
    record: SandboxRunRecord,
) -> tuple[bool, bytes | None]:
    keeper_dir = str(record.locator["keeper_dir"])
    payload = (json.dumps({"nonce": record.nonce}) + "\n").encode("utf-8")
    rc, stdout = await _runner_exec_one_shot(
        capability,
        ExecCommand.process("python3", "-I", f"{keeper_dir}/keeper.py", keeper_dir, "sandbox-find"),
        stdin_bytes=payload,
        timeout_s=30,
    )
    if rc == _keeper.LOST:
        return False, None
    if rc != 0 or not stdout:
        return False, None
    return stdout[:1] == b"A", (stdout[1:] or None)


async def runner_read_kept_log(
    capability: RunnerInteractiveProcessCapability,
    record: SandboxRunRecord,
) -> bytes | None:
    _, raw_log = await runner_find_kept_run(capability, record)
    return raw_log


async def _close_owned_runner(owned_runner: Any, key: Hashable) -> None:
    """Close an attached runner while preserving any handed-off cleanup settlement tasks."""

    bucket = _KEPT_TEARDOWNS.bucket(key)
    try:
        await owned_runner.close()
    except Exception as exc:
        keep_cleanup_owners(exc, into=bucket)
        _LOGGER.warning("Closing reattached sandbox runner failed (%s).", type(exc).__name__)
    with suppress(KeptTeardownStillRunning):
        await _KEPT_TEARDOWNS.await_settled(key)


_SIDECAR_TERMINAL_STATES = frozenset({"completed", "cancelled", "failed", "released", "not_found"})


def _sidecar_keeper_ready(alive: bool, raw_log: bytes | None) -> bool:
    """Return whether a sidecar keeper has staged its signed log and is ready to join.

    Requires ``SIGNED_HEADER`` in ``log`` while the keeper is alive, or at least one
    signed frame past ``SIGNED_HEADER`` if a fast CLI already exited; prevents racing
    between ``flock`` and ``log``/``control`` creation or mistaking a dead keeper that
    crashed right after writing ``SIGNED_HEADER`` for ready.
    """

    header_len = len(_keeper.SIGNED_HEADER)
    return raw_log is not None and (
        (alive and len(raw_log) >= header_len) or len(raw_log) > header_len
    )


def _clamp_runner_timeout(
    runner: Any,
    computed_timeout: int,
    *,
    explicit_timeout: int | None,
) -> int:
    """Bound a runner command timeout against explicit limits and brokered sandbox lifetime.

    When ``explicit_timeout`` is given, it passes through unchanged (bounded only by
    ``computed_timeout``) so an explicit ``timeout_s`` exceeding a brokered sandbox's
    remaining lifetime still fails with ``ValueError``.
    """

    if explicit_timeout is not None:
        return min(explicit_timeout, computed_timeout)
    inner = unwrap_runner(runner)
    from cayu.sandbox_broker.runner import (
        _LIFETIME_CLOCK_MARGIN_SECONDS,
        BrokeredSandboxRunner,
    )

    if isinstance(inner, BrokeredSandboxRunner):
        remaining_lifetime = inner._remaining_lifetime_seconds()
        if remaining_lifetime is not None:
            safe_lifetime = max(1, remaining_lifetime - _LIFETIME_CLOCK_MARGIN_SECONDS)
            return min(computed_timeout, safe_lifetime)
    return computed_timeout


async def _confirm_brokered_command_stopped(
    inner: Any,
    keeper_cmd: str,
    *,
    timeout_s: float,
) -> bool:
    """Cancel ``keeper_cmd`` in a brokered sandbox and wait until the broker reports it finished."""

    from cayu.sandbox_broker.client import (
        SandboxBrokerError,
        SandboxNotFoundError,
        SandboxNotReadyError,
    )

    try:
        cmd = await inner.broker.cancel_command(inner.sandbox_id, keeper_cmd)
    except (SandboxNotFoundError, SandboxNotReadyError):
        return True
    except SandboxBrokerError as error:
        return error.status == 404 or error.code == "command_not_found"
    if cmd.finished:
        return True
    deadline = asyncio.get_running_loop().time() + max(timeout_s, 1.0)
    while asyncio.get_running_loop().time() < deadline:
        try:
            cmd = await inner.broker.get_command(inner.sandbox_id, keeper_cmd, wait_seconds=1)
        except (SandboxNotFoundError, SandboxNotReadyError):
            return True
        except SandboxBrokerError as error:
            return error.status == 404 or error.code == "command_not_found"
        if cmd.finished:
            return True
        await asyncio.sleep(0.05)
    return False


async def _confirm_sidecar_command_stopped(
    inner: Any,
    keeper_cmd: str,
    *,
    timeout_s: float,
) -> bool:
    """Cancel ``keeper_cmd`` on a sidecar runner and confirm a terminal command state."""

    if getattr(inner, "_endpoint_transport", None) is not None:
        deadline = asyncio.get_running_loop().time() + max(timeout_s, 0.0)
        try:
            response = await inner._endpoint_cancel(keeper_cmd)
        except Exception:
            return False
        if isinstance(response, Mapping) and response.get("state") in _SIDECAR_TERMINAL_STATES:
            return True
        while asyncio.get_running_loop().time() < deadline:
            try:
                response = await inner._endpoint_get(keeper_cmd)
            except Exception:
                return False
            if isinstance(response, Mapping) and response.get("state") in _SIDECAR_TERMINAL_STATES:
                return True
            await asyncio.sleep(0.05)
        return False

    if keeper_cmd not in getattr(inner, "carried_commands", ()):
        return True
    resume_task = asyncio.create_task(inner.resume_exec(keeper_cmd))
    await asyncio.sleep(0)
    if not resume_task.done():
        resume_task.cancel()
    try:
        await resume_task
    except asyncio.CancelledError as cancellation:
        artifacts = getattr(cancellation, "artifacts", None)
        return not (
            isinstance(artifacts, list)
            and any(
                isinstance(item, Mapping) and item.get("status") not in {None, "completed"}
                for item in artifacts
            )
        )
    except Exception:
        return False
    return True


async def _cancel_runner_keeper_command(
    runner: Any,
    record: SandboxRunRecord,
    *,
    keeper_task: asyncio.Task[Any] | None = None,
    timeout_s: float = STOP_TIMEOUT_S,
) -> bool:
    """Cancel and confirm termination of an in-sandbox keeper command when keeper.py is absent."""

    if keeper_task is not None and not keeper_task.done():
        await cancel_and_join(keeper_task)
    if runner is None:
        return True
    inner = unwrap_runner(runner)
    keeper_cmd = record.locator.get("keeper_command_id")
    if not isinstance(keeper_cmd, str) or not keeper_cmd:
        return True
    from cayu.runners._sidecar_runner import SidecarProtocolRunner
    from cayu.sandbox_broker.runner import BrokeredSandboxRunner

    if isinstance(inner, BrokeredSandboxRunner):
        return await _confirm_brokered_command_stopped(inner, keeper_cmd, timeout_s=timeout_s)
    if isinstance(inner, SidecarProtocolRunner):
        return await _confirm_sidecar_command_stopped(inner, keeper_cmd, timeout_s=timeout_s)
    return True


async def runner_stop_kept_run(
    capability: RunnerInteractiveProcessCapability,
    record: SandboxRunRecord,
    epoch: int,
    *,
    timeout_s: float = STOP_TIMEOUT_S,
    runner: Any | None = None,
    keeper_task: asyncio.Task[Any] | None = None,
) -> int:
    keeper_dir = str(record.locator["keeper_dir"])
    payload = (json.dumps({"nonce": record.nonce, "epoch": epoch}) + "\n").encode("utf-8")
    command = ExecCommand.process("python3", "-I", "-c", _RUNNER_STOP_KEEPER_SCRIPT, keeper_dir)
    rc, _ = await _runner_exec_one_shot(
        capability,
        command,
        stdin_bytes=payload,
        timeout_s=max(1, math.ceil(timeout_s)),
    )
    if rc != _MISSING_KEEPER_RC:
        return rc
    # keeper.py does not exist yet (e.g. crash before staging completed): cancel/verify the
    # keeper command is not running, then re-check once in case keeper.py appeared concurrently.
    stopped = await _cancel_runner_keeper_command(
        runner,
        record,
        keeper_task=keeper_task,
        timeout_s=timeout_s,
    )
    if not stopped:
        return _MISSING_KEEPER_RC
    rc_after, _ = await _runner_exec_one_shot(
        capability,
        command,
        stdin_bytes=payload,
        timeout_s=max(1, math.ceil(timeout_s)),
    )
    if rc_after == _MISSING_KEEPER_RC:
        return 0
    return rc_after


async def runner_remove_login_home(
    capability: RunnerInteractiveProcessCapability,
    login_home: str | None,
) -> None:
    if not login_home:
        return
    try:
        async with asyncio.timeout(_SHIM_HELLO_TIMEOUT_S):
            rc, _ = await _runner_exec_one_shot(
                capability,
                ExecCommand.process("/bin/rm", "-rf", "--", login_home),
                timeout_s=math.ceil(_SHIM_HELLO_TIMEOUT_S),
            )
            if rc != 0:
                raise RuntimeError("The guest could not remove the login home.")
    except Exception as error:
        _LOGGER.warning(
            "A guest login may remain in the runner until it is destroyed (%s).",
            type(error).__name__,
        )


async def runner_remove_keeper_dir(
    capability: RunnerInteractiveProcessCapability,
    keeper_dir: str | None,
) -> None:
    if not keeper_dir or keeper_dir in {"/", ".", ".."}:
        return
    try:
        async with asyncio.timeout(_SHIM_HELLO_TIMEOUT_S):
            rc, _ = await _runner_exec_one_shot(
                capability,
                ExecCommand.process("/bin/rm", "-rf", "--", keeper_dir),
                timeout_s=math.ceil(_SHIM_HELLO_TIMEOUT_S),
            )
            if rc != 0:
                raise RuntimeError("The guest could not remove the keeper directory.")
    except Exception as error:
        _LOGGER.warning(
            "A keeper directory may remain in the runner until it is destroyed (%s).",
            type(error).__name__,
        )


async def _runner_open_relay_join(
    capability: RunnerInteractiveProcessCapability,
    keeper_dir: str,
    nonce: str,
    epoch: int,
    *,
    timeout_s: int,
) -> _InteractiveProcessRelayStream:
    process = await capability.open_interactive_process(
        ExecCommand.process(
            "python3", "-I", f"{keeper_dir}/keeper.py", keeper_dir, "sandbox-relay-join"
        ),
        env={},
        timeout_s=timeout_s,
    )
    try:
        await process.write((json.dumps({"nonce": nonce, "epoch": epoch}) + "\n").encode("utf-8"))
    except BaseException:
        with suppress(Exception):
            await process.close()
        raise
    return _InteractiveProcessRelayStream(process)


async def attach_brokered_sandbox_runner(
    broker: SandboxBrokerClient,
    sandbox_id: str,
) -> tuple[BrokeredSandboxRunner, SandboxLeaseKeeper]:
    """Reattach a ``BrokeredSandboxRunner`` by ``sandbox_id`` with a fresh lease keeper."""

    from cayu.sandbox_broker.client import SandboxNotReadyError
    from cayu.sandbox_broker.coding import DEFAULT_LEASE_SECONDS
    from cayu.sandbox_broker.lease import SandboxLeaseKeeper
    from cayu.sandbox_broker.runner import BrokeredSandboxRunner

    sandbox = await broker.get(sandbox_id)
    if sandbox.status != "ready":
        raise SandboxNotReadyError(f"Sandbox {sandbox_id!r} is {sandbox.status}, not ready.")
    lease_keeper = SandboxLeaseKeeper(broker, sandbox, lease_seconds=DEFAULT_LEASE_SECONDS).start()
    try:
        runner = BrokeredSandboxRunner(
            broker, sandbox, lease_keeper=lease_keeper, destroy_on_close=False
        )
    except BaseException:
        with suppress(Exception):
            await lease_keeper.stop()
        raise
    return runner, lease_keeper


class RunnerSandboxKeep(SandboxKeepBase):
    """Lifecycle controller for a kept run hosted inside an interactive ``Runner``."""

    def __init__(
        self,
        *,
        runner: Runner | RunnerHandle | None,
        sandbox_broker: SandboxBrokerClient | None,
        cli: str,
        environment: Mapping[str, str],
        cwd: str | None,
        timeout_s: int | None,
        guest_home: str,
        login: GuestLogin,
        close_timeout_s: float,
        on_stop: bool,
    ) -> None:
        super().__init__(close_timeout_s=close_timeout_s, on_stop=on_stop)
        self.runner = runner
        self.sandbox_broker = sandbox_broker
        self.cli = cli
        self.environment = dict(environment)
        self.cwd = cwd
        self.timeout_s = timeout_s
        self.guest_home = guest_home
        self.login = login
        self._keeper_process: RunnerInteractiveProcess | None = None
        self._keeper_exec_task: asyncio.Task[Any] | None = None
        self._owned_lease_keeper: SandboxLeaseKeeper | None = None
        self._borrowed_lease_runner: Any = None
        self._owned_runner: Any = None
        self._login_home: str | None = login.home
        self._keeper_dir: str | None = None

    def _capability(self, runner: Any | None = None) -> RunnerInteractiveProcessCapability:
        target = self.runner if runner is None else runner
        discover = getattr(target, "interactive_process_capability", None)
        capability = None if discover is None else discover()
        if capability is None:
            raise ValueError("The runner cannot open interactive processes.")
        return capability

    async def _ensure_runner_for_rejoin(self, record: SandboxRunRecord) -> Any:
        from cayu.runners._sidecar_runner import SidecarProtocolRunner
        from cayu.sandbox_broker.lease import SandboxLeaseKeeper
        from cayu.sandbox_broker.runner import BrokeredSandboxRunner

        if record.backend == BROKERED_SANDBOX_BACKEND:
            sandbox_id = record.locator.get("sandbox_id")
            if not isinstance(sandbox_id, str) or not sandbox_id:
                raise ValueError("The kept brokered sandbox run is missing its sandbox_id.")
            if self.runner is not None:
                inner = unwrap_runner(self.runner)
                if not isinstance(inner, BrokeredSandboxRunner):
                    raise ValueError(
                        "Rejoining a brokered sandbox run requires a BrokeredSandboxRunner."
                    )
                if inner.sandbox_id != sandbox_id:
                    raise ValueError(
                        "The supplied BrokeredSandboxRunner belongs to a different sandbox."
                    )
                if inner.lease_keeper is None:
                    from cayu.sandbox_broker.coding import DEFAULT_LEASE_SECONDS

                    self._owned_lease_keeper = SandboxLeaseKeeper(
                        inner.broker, inner.sandbox, lease_seconds=DEFAULT_LEASE_SECONDS
                    ).start()
                    inner.lease_keeper = self._owned_lease_keeper
                    self._borrowed_lease_runner = inner
                return self.runner
            if self.sandbox_broker is None:
                raise ValueError(
                    "Rejoining a brokered sandbox run requires either runner or sandbox_broker."
                )
            if self._owned_runner is None:
                runner, lease_keeper = await attach_brokered_sandbox_runner(
                    self.sandbox_broker, sandbox_id
                )
                self._owned_runner = runner
                self._owned_lease_keeper = lease_keeper
            return self._owned_runner

        if record.backend == SIDECAR_RUNNER_BACKEND:
            if self.runner is None:
                raise ValueError(
                    "Rejoining a sidecar sandbox run requires a reattached runner with "
                    "carry_commands."
                )
            inner = unwrap_runner(self.runner)
            if not isinstance(inner, SidecarProtocolRunner):
                raise ValueError(
                    "Rejoining a sidecar sandbox run requires a SidecarProtocolRunner."
                )
            expected_resource = record.locator.get("resource_id")
            if (
                isinstance(expected_resource, str)
                and expected_resource
                and getattr(inner, "_resource_id", None) != expected_resource
            ):
                raise ValueError(
                    "The supplied SidecarProtocolRunner belongs to a different sandbox."
                )
            keeper_cmd = record.locator.get("keeper_command_id")
            if not isinstance(keeper_cmd, str) or not keeper_cmd:
                raise ValueError("The kept sidecar run is missing its keeper_command_id.")
            if getattr(inner, "_owner_claimed", False):
                if keeper_cmd not in getattr(inner, "carried_commands", ()):
                    raise ValueError(
                        f"The reattached sidecar runner did not carry keeper command {keeper_cmd!r}."
                    )
            elif keeper_cmd not in getattr(inner, "_carry_requested", ()):
                raise ValueError(
                    f"Rejoining this sidecar kept run requires carry_commands=({keeper_cmd!r},) "
                    "so claiming the sidecar does not cancel the running keeper."
                )
            return self.runner

        if self.runner is None:
            raise ValueError("Rejoining this runner kept run requires the runner.")
        return self.runner

    async def begin(self, context: ExternalAgentContext, settings: Mapping[str, Any]) -> str:
        kept = context.kept
        if kept is None:
            raise ExternalAgentError("keep=True needs a run started by run_external_agent.")
        if kept.uses_gateway():
            raise ExternalAgentError("keep=True doesn't support ExternalAgentGateway grants.")
        if self.runner is None:
            raise ValueError("Starting a kept runner launch requires a runner.")
        require_reconnectable_runner(self.runner)
        capability = self._capability()
        store = kept.session_store
        if store is None:
            raise ExternalAgentError("keep=True requires a SessionStore.")
        session = kept.session
        expires_at = context.execution_deadline.expires_at
        if expires_at is None:
            raise ExternalAgentError("keep=True requires an execution deadline.")
        remaining = context.execution_deadline.remaining_seconds()
        if remaining is None or remaining <= 0:
            raise ExternalAgentError("Execution deadline has already passed.")

        backend = _classify_runner_backend(self.runner)
        inner = unwrap_runner(self.runner)
        keeper_dir = f"/tmp/cayu-keeper-{secrets.token_hex(12)}"
        keeper_command_id = (
            f"cmd-{uuid4()}"
            if backend == SIDECAR_RUNNER_BACKEND
            else f"cayu-keeper-{secrets.token_hex(12)}"
        )
        nonce = secrets.token_hex(32)
        mac_key_hex = secrets.token_hex(32)
        owner_token = secrets.token_hex(16)

        locator: dict[str, Any] = {
            "keeper_dir": keeper_dir,
            "keeper_command_id": keeper_command_id,
            "cwd": self.cwd,
            "login_home": self.login.home,
        }
        if backend == BROKERED_SANDBOX_BACKEND:
            locator["sandbox_id"] = inner.sandbox_id
        elif backend == SIDECAR_RUNNER_BACKEND:
            owner_epoch = getattr(inner, "_owner_epoch", None)
            if type(owner_epoch) is not int or owner_epoch < 1:
                raise ValueError(
                    "Keeping a run on a SidecarProtocolRunner requires a numbered owner_epoch "
                    "(>= 1) so a successor controller with a higher owner_epoch can carry the "
                    "keeper command."
                )
            locator["resource_id"] = getattr(inner, "_resource_id", None)
            locator["owner_epoch"] = owner_epoch

        record_data: dict[str, Any] = {
            "protocol": _keeper.PROTOCOL,
            "nonce": nonce,
            "mac_key": mac_key_hex,
            "checks": _checks(nonce, settings, kept.redactor()),
            "deadline": context.execution_deadline.model_dump(mode="json"),
            "budget_limits": [limit.model_dump(mode="json") for limit in kept.budget_limits],
            "login_home": self.login.home,
        }
        stored = StoredKeptExternalRun(
            session_id=session.id,
            instance_id=session.instance_id,
            backend=backend,
            locator=locator,
            record=record_data,
            controller_epoch=session.run_epoch,
            owner_token=owner_token,
            created_at=datetime.now(UTC),
            expires_at=expires_at.astimezone(UTC),
        )
        await store.save_kept_external_run(stored)
        try:
            parsed = parse_stored_sandbox_run(stored, session)
            self.kept = kept
            self.record = parsed
            self.epoch = stored.controller_epoch
            self._keeper_dir = keeper_dir
            kept.started_by_sandbox = self
            kept.sandbox_record = parsed
            kept.is_durable_kept = True

            # Encode any guest_secret_files in memory for private stdin delivery (never argv/env).
            import base64

            login_files_b64: dict[str, str] = {}
            for rel_path, content in self.login.files:
                login_files_b64[rel_path] = base64.b64encode(content.encode("utf-8")).decode(
                    "ascii"
                )

            def _remaining_timeout() -> int:
                rem = context.execution_deadline.remaining_seconds()
                base = max(1.0, 0.0 if rem is None else rem)
                grace = max(self.close_timeout_s, STOP_TIMEOUT_S)
                computed = max(1, math.ceil(base + grace))
                return _clamp_runner_timeout(self.runner, computed, explicit_timeout=self.timeout_s)

            async def _start_sidecar_keeper(payload: bytes, command_timeout: int) -> None:
                from cayu.runners._sidecar_runner import SidecarProtocolRunner

                assert isinstance(inner, SidecarProtocolRunner)
                exec_task = asyncio.create_task(
                    inner.exec(
                        ExecCommand.process(
                            "python3", "-I", "-c", _RUNNER_KEEPER_LOADER_SCRIPT, keeper_dir
                        ),
                        cwd=self.cwd,
                        env={},
                        timeout_s=command_timeout,
                        stdin=payload.decode("utf-8"),
                        command_id=keeper_command_id,
                    )
                )
                self._keeper_exec_task = exec_task
                try:
                    async with asyncio.timeout(_KEEPER_READY_TIMEOUT_S):
                        while True:
                            alive, raw_log = await runner_find_kept_run(capability, parsed)
                            if _sidecar_keeper_ready(alive, raw_log):
                                return
                            if exec_task.done():
                                # Re-check once in case a fast CLI finished right as the task exited.
                                alive_after, log_after = await runner_find_kept_run(
                                    capability, parsed
                                )
                                if _sidecar_keeper_ready(alive_after, log_after):
                                    return
                                if not exec_task.cancelled():
                                    with suppress(Exception):
                                        exec_task.exception()
                                raise ExternalAgentError(
                                    "Failed to start the in-sandbox keeper process."
                                )
                            await asyncio.sleep(0.05)
                except BaseException as exc:
                    self._keeper_exec_task = None
                    if not exec_task.done():
                        leaving_exc = (
                            exc
                            if isinstance(
                                exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)
                            )
                            else None
                        )
                        await cancel_and_join(exec_task, leaving=leaving_exc)
                    elif not exec_task.cancelled():
                        with suppress(Exception):
                            exec_task.exception()
                    raise

            async def on_connect(
                argv: list[str],
                reader: asyncio.StreamReader,
                writer: asyncio.StreamWriter,
            ) -> int:
                if self._keeper_process is None and self._keeper_exec_task is None:
                    command_timeout = _remaining_timeout()
                    cli_env = {
                        "HOME": self.guest_home,
                        **self.environment,
                        **self.login.environment,
                    }
                    runner_overlay = _runner_env_overlay(self.runner)
                    meta_bytes = json.dumps(
                        {"home": self.guest_home, "login_files": login_files_b64}
                    ).encode("utf-8")
                    config_line = (
                        json.dumps(
                            {
                                "protocol": _keeper.PROTOCOL,
                                "nonce": parsed.nonce,
                                "mac_key": mac_key_hex,
                                "expires_at": expires_at.timestamp(),
                                "cli": self.cli,
                                "argv": argv,
                                "cwd": None,
                                "env": cli_env,
                                "inherit_env": True,
                                "env_overlay": runner_overlay,
                                "home": self.guest_home,
                            }
                        )
                        + "\n"
                    ).encode("utf-8")
                    payload = (
                        f"{len(_KEEPER_SOURCE)}\n".encode("ascii")
                        + _KEEPER_SOURCE
                        + f"{len(meta_bytes)}\n".encode("ascii")
                        + meta_bytes
                        + config_line
                    )
                    if backend == SIDECAR_RUNNER_BACKEND:
                        await _start_sidecar_keeper(payload, command_timeout)
                    else:
                        keeper_proc = await _open_interactive_with_optional_command_id(
                            capability,
                            ExecCommand.process(
                                "python3", "-I", "-c", _RUNNER_KEEPER_LOADER_SCRIPT, keeper_dir
                            ),
                            cwd=self.cwd,
                            env={},
                            timeout_s=command_timeout,
                            command_id=keeper_command_id,
                        )
                        actual_cmd_id = getattr(keeper_proc, "command_id", None)
                        if isinstance(actual_cmd_id, str) and actual_cmd_id != keeper_command_id:
                            updated_locator = {**locator, "keeper_command_id": actual_cmd_id}
                            await store.update_kept_external_run_locator(
                                session.id,
                                instance_id=session.instance_id,
                                expected_epoch=self.epoch,
                                locator=updated_locator,
                            )
                            stored_now = await store.load_kept_external_run(session.id)
                            if stored_now is not None:
                                self.record = parse_stored_sandbox_run(stored_now, session)
                                kept.sandbox_record = self.record
                        try:
                            await keeper_proc.write(payload)
                            await keeper_proc.close_stdin()
                            buf = b""
                            async with asyncio.timeout(_KEEPER_READY_TIMEOUT_S):
                                while b"\n" not in buf:
                                    chunk = await keeper_proc.read()
                                    if not chunk:
                                        break
                                    buf += chunk
                            if buf.strip() != b"READY":
                                raise ExternalAgentError(
                                    "Failed to start the in-sandbox keeper process."
                                )
                        except BaseException:
                            with suppress(Exception):
                                await keeper_proc.close()
                            raise
                        self._keeper_process = keeper_proc
                return await _serve_verified_stand_in(
                    sdk_reader=reader,
                    sdk_writer=writer,
                    mac_key=parsed.mac_key,
                    nonce=parsed.nonce.encode("utf-8"),
                    epoch=self.epoch,
                    reads=False,
                    open_relay=lambda: _runner_open_relay_join(
                        capability,
                        keeper_dir,
                        parsed.nonce,
                        self.epoch,
                        timeout_s=_remaining_timeout(),
                    ),
                    on_joined=self._mark_joined,
                    on_prompted=self._mark_prompted,
                )

            shim, _ = await self._create_shim_server(on_connect=on_connect)
            return shim
        except BaseException:
            with suppress(Exception):
                await store.delete_kept_external_run(session.id, instance_id=session.instance_id)
            self.record = None
            kept.started_by_sandbox = None
            kept.sandbox_record = None
            kept.is_durable_kept = False
            raise

    async def verify_rejoin(self, record: SandboxRunRecord) -> None:
        if record.backend == DOCKER_BACKEND:
            raise ValueError("The adapter's launcher is a runner, not Docker.")
        runner = await self._ensure_runner_for_rejoin(record)
        require_reconnectable_runner(runner)

    async def _active_runner_for_record(self, record: SandboxRunRecord) -> Any:
        if (
            self.kept is not None
            and self.kept.started_by_sandbox is self
            and self.runner is not None
        ):
            return self.runner
        return await self._ensure_runner_for_rejoin(record)

    async def find(self, record: SandboxRunRecord) -> tuple[bool, bytes | None]:
        runner = await self._active_runner_for_record(record)
        return await runner_find_kept_run(self._capability(runner), record)

    async def read_log(self, record: SandboxRunRecord) -> bytes | None:
        runner = await self._active_runner_for_record(record)
        return await runner_read_kept_log(self._capability(runner), record)

    async def stop_run(
        self,
        record: SandboxRunRecord,
        epoch: int,
        *,
        timeout_s: float | None = None,
        remove_container: bool = False,
    ) -> int:
        del remove_container
        runner = await self._active_runner_for_record(record)
        capability = self._capability(runner)
        rc = await runner_stop_kept_run(
            capability,
            record,
            epoch,
            timeout_s=self.close_timeout_s if timeout_s is None else timeout_s,
            runner=runner,
            keeper_task=self._keeper_exec_task,
        )
        if rc == _keeper.DISPLACED:
            return _keeper.DISPLACED
        if self._keeper_exec_task is not None:
            task = self._keeper_exec_task
            self._keeper_exec_task = None
            if not task.done():
                with suppress(TimeoutError):
                    await asyncio.wait_for(asyncio.shield(task), timeout=1.0)
            if not task.done():
                await cancel_and_join(task)
            elif not task.cancelled():
                with suppress(Exception):
                    task.exception()
        if self._keeper_process is not None:
            with suppress(Exception):
                await self._keeper_process.close()
            self._keeper_process = None
        else:
            # Best-effort cancel of keeper command if reattached on a BrokeredSandboxRunner.
            inner = unwrap_runner(runner)
            from cayu.sandbox_broker.runner import BrokeredSandboxRunner

            keeper_cmd = record.locator.get("keeper_command_id")
            if isinstance(inner, BrokeredSandboxRunner) and isinstance(keeper_cmd, str):
                with suppress(Exception):
                    await inner.broker.cancel_command(inner.sandbox_id, keeper_cmd)
        return rc

    async def _stop_owned_lease_keeper(self) -> None:
        if self._owned_lease_keeper is not None:
            keeper = self._owned_lease_keeper
            borrowed = self._borrowed_lease_runner
            self._owned_lease_keeper = None
            self._borrowed_lease_runner = None
            with suppress(Exception):
                await keeper.stop()
            if borrowed is not None and borrowed.lease_keeper is keeper:
                borrowed.lease_keeper = None

    async def discard_resources(self) -> None:
        login_home = (
            self.record.login_home if self.record is not None else None
        ) or self._login_home
        keeper_dir = (
            str(self.record.locator["keeper_dir"])
            if self.record is not None and isinstance(self.record.locator.get("keeper_dir"), str)
            else self._keeper_dir
        )
        active_runner = self._owned_runner or self.runner
        if active_runner is not None and (login_home or keeper_dir):
            capability = None
            with suppress(Exception):
                capability = self._capability(active_runner)
            if capability is not None:
                if login_home:
                    with suppress(Exception):
                        await runner_remove_login_home(capability, login_home)
                if keeper_dir:
                    with suppress(Exception):
                        await runner_remove_keeper_dir(capability, keeper_dir)
        self._login_home = None
        self._keeper_dir = None
        await self.release_resources()

    async def release_resources(self) -> None:
        await self._close_host_shims()
        if self._keeper_exec_task is not None and self._keeper_exec_task.done():
            if not self._keeper_exec_task.cancelled():
                with suppress(Exception):
                    self._keeper_exec_task.exception()
            self._keeper_exec_task = None
        if self._owned_runner is not None:
            key: Hashable = getattr(self._owned_runner, "resource_key", None) or (
                (self.record.session_id, self.record.instance_id)
                if self.record is not None
                else "reattached-runner"
            )
            owned_runner = self._owned_runner
            self._owned_runner = None
            self._owned_lease_keeper = None
            self._borrowed_lease_runner = None
            await _close_owned_runner(owned_runner, key)
        else:
            await self._stop_owned_lease_keeper()

    @asynccontextmanager
    async def rejoin_launch(
        self, kept: KeptRun, record: SandboxRunRecord, *, reading: bool
    ) -> AsyncIterator[ExternalAgentLaunch]:
        runner = await self._ensure_runner_for_rejoin(record)
        capability = self._capability(runner)
        self.kept = kept
        self.record = record
        self.epoch = record.controller_epoch
        self._login_home = record.login_home
        keeper_dir = str(record.locator["keeper_dir"])
        self._keeper_dir = keeper_dir
        if reading:
            self._was_read = False

        def _join_timeout() -> int:
            rem = record.deadline.remaining_seconds()
            base = max(1.0, 0.0 if rem is None else rem)
            computed = max(1, math.ceil(base + max(self.close_timeout_s, STOP_TIMEOUT_S)))
            return _clamp_runner_timeout(runner, computed, explicit_timeout=self.timeout_s)

        async def on_connect(
            _argv: list[str],
            reader: asyncio.StreamReader,
            writer: asyncio.StreamWriter,
        ) -> int:
            if reading:
                return await _serve_verified_stand_in(
                    sdk_reader=reader,
                    sdk_writer=writer,
                    mac_key=record.mac_key,
                    nonce=record.nonce.encode("utf-8"),
                    epoch=self.epoch,
                    reads=True,
                    read_log=lambda: runner_read_kept_log(capability, record),
                    on_was_read=self._mark_was_read,
                    on_prompted=self._mark_prompted,
                )
            return await _serve_verified_stand_in(
                sdk_reader=reader,
                sdk_writer=writer,
                mac_key=record.mac_key,
                nonce=record.nonce.encode("utf-8"),
                epoch=self.epoch,
                reads=False,
                open_relay=lambda: _runner_open_relay_join(
                    capability,
                    keeper_dir,
                    record.nonce,
                    self.epoch,
                    timeout_s=_join_timeout(),
                ),
                on_joined=self._mark_joined,
                on_prompted=self._mark_prompted,
            )

        shim, directory = await self._create_shim_server(on_connect=on_connect)
        workdir = os.path.join(directory, "workspace")
        os.mkdir(workdir)

        async def close() -> None:
            await self._close_host_shims()
            if not reading and self.joined:
                await self.close()

        try:
            yield ExternalAgentLaunch(
                shim,
                workdir,
                close,
                {"PATH": "/usr/bin:/bin", "HOME": directory},
            )
        finally:
            await close_external_guest(close)

    async def close(self) -> None:
        await self._close_host_shims()
        leaving = self.kept is not None and self.kept.leave()
        if leaving:
            # Preserve keeper command AND login_home for the successor controller.
            active_runner = self._owned_runner or self.runner
            if active_runner is not None:
                inner = unwrap_runner(active_runner)
                from cayu.runners._sidecar_runner import SidecarProtocolRunner

                if isinstance(inner, SidecarProtocolRunner):
                    inner.detach_commands()
                    if self._keeper_exec_task is not None:
                        task = self._keeper_exec_task
                        self._keeper_exec_task = None
                        await cancel_and_join(task)
            await self._stop_owned_lease_keeper()
            return
        if self.record is not None:
            ended = await self.stop_run(self.record, self.epoch, timeout_s=self.close_timeout_s)
            if ended == _keeper.DISPLACED:
                if self.kept is not None:
                    self.kept.is_durable_kept = False
            elif ended != 0:
                raise RuntimeError("The kept CLI was not confirmed stopped.")
        elif self._keeper_exec_task is not None:
            task = self._keeper_exec_task
            self._keeper_exec_task = None
            await cancel_and_join(task)
        elif self._keeper_process is not None:
            with suppress(Exception):
                await self._keeper_process.close()
            self._keeper_process = None


# ---------------------------------------------------------------------------
# Generic durable sandbox helpers for recovery / list / drop
# ---------------------------------------------------------------------------


async def stop_durable_sandbox_run(
    record: SandboxRunRecord,
    epoch: int,
    *,
    close_timeout_s: float = STOP_TIMEOUT_S,
    docker_path: str | None = None,
    sandbox_broker: SandboxBrokerClient | None = None,
    runner: Runner | RunnerHandle | None = None,
) -> int:
    """Stop a durable kept sandbox run across Docker, brokered, or sidecar backends."""

    if record.backend == DOCKER_BACKEND:
        docker = docker_path or shutil.which("docker")
        if docker is None:
            raise ExternalAgentError("Docker is required to stop a kept Docker run.")
        return await docker_stop_kept_run(
            docker, record, epoch, timeout_s=close_timeout_s, remove_container=True
        )
    if record.backend == BROKERED_SANDBOX_BACKEND:
        from cayu.sandbox_broker.client import SandboxNotFoundError, SandboxNotReadyError
        from cayu.sandbox_broker.runner import BrokeredSandboxRunner

        sandbox_id = record.locator.get("sandbox_id")
        if not isinstance(sandbox_id, str) or not sandbox_id:
            raise ValueError("The kept brokered sandbox run is missing its sandbox_id.")
        owned_runner: Any = None
        try:
            target = runner
            if target is not None:
                inner_check = unwrap_runner(target)
                if not isinstance(inner_check, BrokeredSandboxRunner):
                    raise ValueError(
                        "Stopping a kept brokered sandbox run requires a BrokeredSandboxRunner."
                    )
                if inner_check.sandbox_id != sandbox_id:
                    raise ValueError(
                        "The supplied BrokeredSandboxRunner belongs to a different sandbox."
                    )
            else:
                if sandbox_broker is None:
                    raise ValueError(
                        "Stopping a kept brokered sandbox run requires runner or sandbox_broker."
                    )
                try:
                    owned_runner, _ = await attach_brokered_sandbox_runner(
                        sandbox_broker, sandbox_id
                    )
                except (SandboxNotFoundError, SandboxNotReadyError):
                    return 0
                target = owned_runner
            discover = getattr(target, "interactive_process_capability", None)
            cap = None if discover is None else discover()
            if cap is None:
                raise ExternalAgentError("The runner cannot open interactive processes.")
            try:
                rc = await runner_stop_kept_run(
                    cap, record, epoch, timeout_s=close_timeout_s, runner=target
                )
            except (SandboxNotFoundError, SandboxNotReadyError):
                return 0
            if rc == 0:
                inner = unwrap_runner(target)
                keeper_cmd = record.locator.get("keeper_command_id")
                if isinstance(keeper_cmd, str):
                    with suppress(Exception):
                        await inner.broker.cancel_command(inner.sandbox_id, keeper_cmd)
                await runner_remove_login_home(cap, record.login_home)
                keeper_dir = record.locator.get("keeper_dir")
                if isinstance(keeper_dir, str):
                    await runner_remove_keeper_dir(cap, keeper_dir)
            return rc
        finally:
            if owned_runner is not None:
                key: Hashable = getattr(owned_runner, "resource_key", None) or (
                    record.session_id,
                    record.instance_id,
                )
                await _close_owned_runner(owned_runner, key)
    if runner is None:
        raise ValueError("Stopping a kept runner run requires its runner.")
    if record.backend == SIDECAR_RUNNER_BACKEND:
        from cayu.runners._sidecar_runner import SidecarProtocolRunner

        inner_sidecar = unwrap_runner(runner)
        if not isinstance(inner_sidecar, SidecarProtocolRunner):
            raise ValueError("Stopping a kept sidecar run requires a SidecarProtocolRunner.")
        expected_resource = record.locator.get("resource_id")
        if (
            isinstance(expected_resource, str)
            and expected_resource
            and getattr(inner_sidecar, "_resource_id", None) != expected_resource
        ):
            raise ValueError("The supplied SidecarProtocolRunner belongs to a different sandbox.")
    discover = getattr(runner, "interactive_process_capability", None)
    cap = None if discover is None else discover()
    if cap is None:
        raise ExternalAgentError("The runner cannot open interactive processes.")
    rc = await runner_stop_kept_run(cap, record, epoch, timeout_s=close_timeout_s, runner=runner)
    if rc == 0:
        await runner_remove_login_home(cap, record.login_home)
        keeper_dir = record.locator.get("keeper_dir")
        if isinstance(keeper_dir, str):
            await runner_remove_keeper_dir(cap, keeper_dir)
    return rc


async def discard_durable_kept_run(
    store: SessionStore,
    session: Session,
    record: SandboxRunRecord,
    *,
    docker_path: str | None = None,
    sandbox_broker: SandboxBrokerClient | None = None,
    runner: Runner | RunnerHandle | None = None,
) -> None:
    rc = await stop_durable_sandbox_run(
        record,
        record.controller_epoch,
        docker_path=docker_path,
        sandbox_broker=sandbox_broker,
        runner=runner,
    )
    if rc != 0:
        raise ExternalAgentError("The kept CLI was not confirmed stopped.")
    await delete_stored_run_after_end(store, session)


__all__ = [
    "BROKERED_SANDBOX_BACKEND",
    "DOCKER_BACKEND",
    "DOCKER_KEEPER_DIR",
    "DOCKER_LABEL_EXPIRES_AT",
    "DOCKER_LABEL_INSTANCE",
    "DOCKER_LABEL_SESSION",
    "GENERIC_RUNNER_BACKEND",
    "SIDECAR_RUNNER_BACKEND",
    "DockerSandboxKeep",
    "RunnerSandboxKeep",
    "SandboxKeepBase",
    "SandboxRunRecord",
    "attach_brokered_sandbox_runner",
    "delete_stored_run_after_end",
    "discard_durable_kept_run",
    "docker_find_kept_run",
    "docker_inspect_container",
    "docker_read_kept_log",
    "docker_stop_kept_run",
    "docker_verify_container",
    "parse_signed_run_log",
    "parse_stored_sandbox_run",
    "require_reconnectable_runner",
    "runner_find_kept_run",
    "runner_read_kept_log",
    "runner_remove_login_home",
    "runner_stop_kept_run",
    "stop_durable_sandbox_run",
    "unwrap_runner",
]
