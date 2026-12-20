"""Process supervisor used by the Cayu Lambda MicroVM command sidecar."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import ipaddress
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Literal, Protocol, cast

if TYPE_CHECKING:
    from .watchdog import SpawnedCommands

DEFAULT_OUTPUT_LIMIT_BYTES = 1024 * 1024
# Sized for the built-in browser worker: a default session response envelope
# plus a browser-profile checkpoint, and a default upload batch on stdin.
MAX_OUTPUT_LIMIT_BYTES = 32 * 1024 * 1024
DEFAULT_CANCEL_TIMEOUT_SECONDS = 5.0
MAX_STDIN_BYTES = 24 * 1024 * 1024
READ_CHUNK_BYTES = 64 * 1024
# Interactive commands stream stdio while they run. Unread stdout is held up to
# this window; beyond it the reader stops draining the pipe, so a slow host
# applies backpressure to the guest process instead of growing sidecar memory.
INTERACTIVE_STDOUT_WINDOW_BYTES = 8 * 1024 * 1024
MAX_INTERACTIVE_STDIN_CHUNK_BYTES = 4 * 1024 * 1024
MAX_INTERACTIVE_READ_BYTES = 4 * 1024 * 1024
MAX_INTERACTIVE_WAIT_SECONDS = 20.0
# The most command IDs one owner claim may ask to carry over from earlier owners.
MAX_CARRIED_COMMANDS = 256
_INTERACTIVE_START_TIMEOUT_SECONDS = 5.0
# The first process inside an interactive command's PID namespace. It starts
# the command, reaps orphaned descendants, and exits with the command's status.
# When it exits the kernel kills every other process in the namespace, so a
# descendant that left the process group (``setsid``) still cannot outlive it.
PID_NAMESPACE_INIT = """
import os, signal, sys
argv = sys.argv[1:]
child = os.fork()
if child == 0:
    try:
        # The interpreter ignores these; the command starts with their default actions.
        for name in ("SIGPIPE", "SIGXFSZ"):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), signal.SIG_DFL)
        os.execvp(argv[0], argv)
    finally:
        os._exit(127)
for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(number, lambda *_: os.kill(child, signal.SIGKILL))
status = 127
while True:
    try:
        pid, raw = os.wait()
    except ChildProcessError:
        break
    if pid == child:
        status = os.waitstatus_to_exitcode(raw)
        break
sys.exit(status if status >= 0 else 128 - status)
"""

_TERMINAL_STATES = frozenset({"completed", "cancelled", "failed", "released"})
_PROXY_ENV_KEYS = ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy")
_AGENT_PROXY_RELAY_PORT = 18080
LIFECYCLE_ACTIONS = frozenset({"suspend", "terminate"})
# A per-session token the relay presents to the Cayu proxy before any agent
# bytes, so a listener reachable from other MicroVMs on the shared connector is
# usable only through this MicroVM's root relay. Agent commands never see it.
TRANSPORT_TOKEN_ENV = "CAYU_EGRESS_PROXY_TRANSPORT_TOKEN"
_TRANSPORT_TUNNEL_TARGET = "cayu-transport.invalid:443"
_MAX_TRANSPORT_RESPONSE_BYTES = 4096
# In Kubernetes mode commands share the pod's network, so the relay listens on
# the pod's loopback. It admits as many connections as the Cayu proxy admits
# tunnels for one sandbox; further ones are closed at once.
LOOPBACK_RELAY_HOST = "127.0.0.1"
MAX_LOOPBACK_RELAY_CONNECTIONS = 64
# The only route from the agent namespace to the Cayu control server. The
# trusted host configures one private target; the agent namespace resolves
# AGENT_CONTROL_HOSTNAME to the gateway, and TLS stays end to end.
AGENT_CONTROL_RELAY_PORT = 18443
AGENT_CONTROL_HOSTNAME = "cayu-control"
_AGENT_GATEWAY = "192.0.2.1"
DEFAULT_COMMAND_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
# The root-owned launchers that enter the agent namespace and drop identity
# (`ip`, `setpriv`) run with only this fixed environment. The dynamic loader and
# libc honor variables such as LD_PRELOAD in a root process, so the command's
# own environment is applied by `env -i` only after setpriv has dropped to the
# agent identity.
LAUNCHER_ENVIRONMENT = {"PATH": DEFAULT_COMMAND_PATH}

ExecutionProfile = Literal["agent", "trusted"]


class CommandRequestError(ValueError):
    """The command request is invalid."""


class OwnerSupersededError(RuntimeError):
    """A command was submitted by an owner that a later claim has fenced."""


class StaleOwnerEpochError(RuntimeError):
    """A claim carries an epoch below the highest accepted owner epoch."""


class OwnerLifecycleLeasedError(RuntimeError):
    """The current owner holds a lifecycle lease; no claim or command is admitted."""


@dataclass(frozen=True)
class _LifecycleLease:
    action: str
    generation: int


class OwnerFence:
    """Single current host owner of this MicroVM's command execution.

    Each claim is a random host-held secret; only its digest is kept here. A
    new claim supersedes every earlier one, and the caller must cancel the
    earlier owner's commands. Re-presenting the current claim is idempotent.

    Command admission and lifecycle leases hold the fence's lock while they
    check the owner, so neither can interleave with a takeover. A lifecycle
    lease lets the current owner call the provider's suspend or terminate
    without a successor claiming the MicroVM between the check and the call.

    A lease never expires by time: an accepted provider request is not proven
    finished by any elapsed interval. It ends only on authoritative evidence:
    the owner releasing it after its single attempt was refused or definitively
    rejected, or the guest hook for the leased action (``settle_lifecycle``).
    Until then no claim or command is admitted, so a host that dies while
    holding a lease blocks takeover of this MicroVM until it ends (at the
    latest at its maximum duration) or the allocation reap terminates it.

    A claim may ask to carry the earlier owner's commands over instead of
    cancelling them (``carry``). The fence grants that only to a claim that
    supersedes a numbered owner with an ``owner_epoch`` strictly above every
    epoch accepted before it, so a delayed, equal or unordered claim never
    takes work over; ``carrying`` reports the grant while holding the fence.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._generation = 0
        self._highest_owner_epoch: int | None = None
        self._digest: bytes | None = None
        self._lease: _LifecycleLease | None = None
        self._pending_supersede: Callable[[], None] | None = None
        # The generation whose claim was granted a carry-over, if the current one was.
        self._carry_generation: int | None = None
        # Whether the current owner's own claim carried an epoch.
        self._owner_numbered = False

    def claim(
        self,
        claim_id: object,
        *,
        on_supersede: Callable[[], None] | None = None,
        owner_epoch: object = None,
        carry: bool = False,
        on_carry: Callable[[int], object] | None = None,
    ) -> tuple[int, bool]:
        """Return the current generation and whether this claim superseded another.

        ``on_supersede`` runs under the fence's lock after the swap, before any
        command of the new owner can be admitted. If it fails, its exact
        callback remains mandatory and neither owner has authority. A retry
        settles it before completing that claim or advancing another claim.

        ``carry`` asks for the earlier owner's commands; it needs an
        ``owner_epoch``, and is granted only when this claim supersedes an
        owner that claimed with an epoch of its own, and its epoch is strictly
        above every epoch accepted so far.
        A granted claim calls ``on_carry`` with its generation under the lock,
        right after the swap, so no earlier owner can act on what it moves.
        """

        if owner_epoch is not None and (type(owner_epoch) is not int or owner_epoch < 0):
            raise CommandRequestError("owner_epoch must be a nonnegative integer or null")
        if type(carry) is not bool:
            raise CommandRequestError("carry must be a boolean")
        if carry and owner_epoch is None:
            raise CommandRequestError("carrying commands requires an owner_epoch")
        digest = _claim_digest(claim_id)
        with self._lock:
            if (
                owner_epoch is not None
                and self._highest_owner_epoch is not None
                and owner_epoch < self._highest_owner_epoch
            ):
                raise StaleOwnerEpochError("owner epoch is older than an accepted claim")
            same_claim = self._digest is not None and hmac.compare_digest(self._digest, digest)
            if same_claim and owner_epoch is not None:
                self._highest_owner_epoch = owner_epoch
                self._owner_numbered = True
            if self._pending_supersede is not None:
                self._pending_supersede()
                self._pending_supersede = None
                if same_claim:
                    # The route must still cancel commands of earlier owners.
                    return self._generation, True
            if same_claim:
                return self._generation, False
            if self._lease is not None:
                raise OwnerLifecycleLeasedError(
                    "the current MicroVM owner is suspending or terminating it"
                )
            superseded = self._digest is not None
            previous_epoch = self._highest_owner_epoch
            previous_numbered = self._owner_numbered
            if owner_epoch is not None:
                self._highest_owner_epoch = owner_epoch
            self._owner_numbered = owner_epoch is not None
            self._generation += 1
            self._digest = digest
            # Only from an owner that claimed with an epoch of its own, and only by an epoch
            # strictly above every one accepted: never merely equal or unordered.
            granted = (
                carry
                and superseded
                and previous_numbered
                and previous_epoch is not None
                and type(owner_epoch) is int
                and owner_epoch > previous_epoch
            )
            self._carry_generation = self._generation if granted else None
            if granted and on_carry is not None:
                on_carry(self._generation)
            if superseded and on_supersede is not None:
                self._pending_supersede = on_supersede
                self._pending_supersede()
                self._pending_supersede = None
            return self._generation, superseded

    def reset(self) -> None:
        """Forget the current owner, as a sidecar restart would: every host must claim again.

        The next claim does not supersede anyone, but as any claim after the
        first it still cancels every earlier owner's commands.
        """

        with self._lock:
            self._digest = None
            self._carry_generation = None
            self._owner_numbered = False

    def is_current(self, claim_id: object) -> bool:
        try:
            digest = _claim_digest(claim_id)
        except CommandRequestError:
            return False
        with self._lock:
            return self._is_current_locked(digest)

    @contextlib.contextmanager
    def admitted(self, claim_id: object) -> Iterator[int]:
        """Hold the fence while the caller registers work for the current owner.

        Yields the owner's generation. A takeover waits until the block exits,
        so work registered here is visible to the takeover's cancellation.
        """

        try:
            digest: bytes | None = _claim_digest(claim_id)
        except CommandRequestError:
            digest = None
        with self._lock:
            if digest is None or not self._is_current_locked(digest):
                raise OwnerSupersededError("command owner is not the current MicroVM owner")
            if self._lease is not None:
                raise OwnerLifecycleLeasedError("the MicroVM owner is suspending or terminating it")
            yield self._generation

    def require(self, claim_id: object) -> int:
        with self.admitted(claim_id) as generation:
            return generation

    def current_generation(self, claim_id: object) -> int | None:
        """The generation of ``claim_id`` while it is the current owner, else None."""

        try:
            digest = _claim_digest(claim_id)
        except CommandRequestError:
            return None
        with self._lock:
            return self._generation if self._is_current_locked(digest) else None

    @contextlib.contextmanager
    def carrying(self, generation: int) -> Iterator[bool]:
        """Hold the fence and yield whether ``generation`` may take earlier owners' commands.

        True only while that generation is still the current, settled owner and
        its claim was granted a carry-over, so a newer claim can never interleave
        with the commands being moved to it.
        """

        with self._lock:
            yield (
                self._pending_supersede is None
                and self._digest is not None
                and generation == self._generation
                and self._carry_generation == generation
            )

    def acquire_lifecycle(self, claim_id: object, action: object) -> dict[str, Any]:
        """Atomically confirm the owner and block takeover until the lease ends."""

        if action not in LIFECYCLE_ACTIONS:
            raise CommandRequestError("lifecycle action must be suspend or terminate")
        digest = _claim_digest(claim_id)
        with self._lock:
            if not self._is_current_locked(digest):
                raise OwnerSupersededError("lifecycle caller is not the current MicroVM owner")
            self._lease = _LifecycleLease(action=str(action), generation=self._generation)
            return {"generation": self._generation, "action": action}

    def release_lifecycle(self, claim_id: object) -> None:
        digest = _claim_digest(claim_id)
        with self._lock:
            if not self._is_current_locked(digest):
                raise OwnerSupersededError("lifecycle caller is not the current MicroVM owner")
            self._lease = None

    def settle_lifecycle(self, hook: str) -> None:
        """Called by the guest's own lifecycle hooks: the provider has acted.

        A terminate hook settles any lease, since nothing survives it. A
        suspend or resume hook settles only a suspend lease: either proves the
        MicroVM went through suspension, and the leased attempt, which the host
        never retries, is the only suspend a fenced host can send while the
        lease is held. (A MicroVM idle policy suspends on its own; the runtime
        contract describes that limit.) A terminate lease stays held until its
        own hook.
        """

        with self._lock:
            lease = self._lease
            if lease is None:
                return
            if hook == "terminate" or (hook in {"suspend", "resume"} and lease.action == "suspend"):
                self._lease = None

    def _is_current_locked(self, digest: bytes) -> bool:
        return (
            self._pending_supersede is None
            and self._digest is not None
            and hmac.compare_digest(self._digest, digest)
        )


def _claim_digest(claim_id: object) -> bytes:
    if type(claim_id) is not str or not 32 <= len(claim_id) <= 128 or not claim_id.isascii():
        raise CommandRequestError("owner claim must be 32 to 128 ASCII characters")
    return hashlib.sha256(claim_id.encode("ascii")).digest()


class CommandConflictError(RuntimeError):
    """A command ID was reused with a different payload."""


class CommandNotFoundError(LookupError):
    """No command with this ID is known to the sidecar."""


class _TcpRelay:
    """Root-namespace TCP relay exposed only on the agent veth gateway."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        transport_token: bytes | None = None,
        listen_host: str = _AGENT_GATEWAY,
        listen_port: int | None = None,
    ) -> None:
        self.target = (host, port)
        self._transport_request = _transport_request(transport_token)
        self._listen(listen_host, listen_port)

    def _listen(self, listen_host: str, listen_port: int | None) -> None:
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind(
            (listen_host, _AGENT_PROXY_RELAY_PORT if listen_port is None else listen_port)
        )
        self._listener.listen(32)
        self._listener.settimeout(0.2)
        self.proxy_url = f"http://{listen_host}:{self._listener.getsockname()[1]}"
        self._stop = threading.Event()
        self._connections: set[socket.socket] = set()
        self._lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._accept,
            name=f"cayu-agent-relay-{self._listener.getsockname()[1]}",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        with contextlib.suppress(OSError):
            self._listener.close()
        with self._lock:
            connections = tuple(self._connections)
        for connection in connections:
            with contextlib.suppress(OSError):
                connection.close()
        self._thread.join(timeout=1)

    def _admit(self) -> tuple[tuple[str, int], bytes | None] | None:
        """The target and transport request for one accepted connection, or None to close it."""
        return self.target, self._transport_request

    def _release(self) -> None:
        """Called when an admitted connection ends."""

    def _accept(self) -> None:
        while not self._stop.is_set():
            try:
                client, _address = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            route = self._admit()
            if route is None:
                with contextlib.suppress(OSError):
                    client.close()
                continue
            threading.Thread(target=self._bridge, args=(client, *route), daemon=True).start()

    def _bridge(
        self, client: socket.socket, target: tuple[str, int], transport_request: bytes | None
    ) -> None:
        upstream: socket.socket | None = None
        try:
            upstream = socket.create_connection(target, timeout=5)
            if transport_request is not None and not _open_transport_tunnel(
                upstream, transport_request
            ):
                return
            upstream.settimeout(None)
            client.settimeout(None)
            with self._lock:
                self._connections.update((client, upstream))
            left = threading.Thread(target=_copy_socket, args=(client, upstream), daemon=True)
            right = threading.Thread(target=_copy_socket, args=(upstream, client), daemon=True)
            left.start()
            right.start()
            left.join()
            right.join()
        except OSError:
            return
        finally:
            with self._lock:
                self._connections.discard(client)
                if upstream is not None:
                    self._connections.discard(upstream)
            self._release()
            with contextlib.suppress(OSError):
                client.close()
            if upstream is not None:
                with contextlib.suppress(OSError):
                    upstream.close()


class _LoopbackRelay(_TcpRelay):
    """Kubernetes mode's agent proxy relay on the pod's loopback, held for the sidecar's life.

    Agent commands share the pod's loopback, so the supervisor binds the port
    when it starts, before any command runs, and keeps it: an agent process
    cannot take it over. Until the first ``retarget`` the relay closes every
    connection as soon as it accepts it; afterwards it relays new connections
    to the current target, presenting its transport token. Retargeting leaves
    open tunnels alone. At most ``MAX_LOOPBACK_RELAY_CONNECTIONS`` are open at
    once; a further connection is closed as soon as it is accepted.
    """

    def __init__(self) -> None:
        self._route: tuple[tuple[str, int], bytes | None] | None = None
        self._open = 0
        self._listen(LOOPBACK_RELAY_HOST, None)

    @property
    def routed(self) -> bool:
        return self._route is not None

    def retarget(self, host: str, port: int, *, transport_token: bytes) -> None:
        route = ((host, port), _transport_request(transport_token))
        with self._lock:
            self._route = route

    def _admit(self) -> tuple[tuple[str, int], bytes | None] | None:
        with self._lock:
            if self._route is None or self._open >= MAX_LOOPBACK_RELAY_CONNECTIONS:
                return None
            self._open += 1
            return self._route

    def _release(self) -> None:
        with self._lock:
            self._open -= 1


def _transport_request(transport_token: bytes | None) -> bytes | None:
    if transport_token is None:
        return None
    return (
        f"CONNECT {_TRANSPORT_TUNNEL_TARGET} HTTP/1.1\r\n"
        f"Host: {_TRANSPORT_TUNNEL_TARGET}\r\n"
        "Proxy-Authorization: Basic "
        f"{base64.b64encode(b'cayu:' + transport_token).decode('ascii')}\r\n\r\n"
    ).encode("ascii")


def _open_transport_tunnel(upstream: socket.socket, request: bytes) -> bool:
    """Authenticate this connection to the Cayu proxy before relaying agent bytes.

    The proxy answers with a bare status head and then waits, so reading up to
    the blank line never consumes tunneled data.
    """
    upstream.sendall(request)
    head = bytearray()
    while not head.endswith(b"\r\n\r\n"):
        if len(head) >= _MAX_TRANSPORT_RESPONSE_BYTES:
            return False
        chunk = upstream.recv(1)
        if not chunk:
            return False
        head.extend(chunk)
    status = head.split(b"\r\n", 1)[0].split(b" ", 2)
    return len(status) >= 2 and status[1] == b"200"


class CommandExecutionBoundary:
    """Separate ordinary agent processes from authenticated system commands.

    With ``loopback_relay`` (Kubernetes mode) commands of both profiles run as
    the agent and share this container's network: the transport token is
    removed from every command, and a command's proxy settings are relayed
    through ``LOOPBACK_RELAY_HOST`` only together with a token. The boundary
    binds that relay's port when it is created, before any command runs.
    """

    def __init__(
        self,
        *,
        agent_uid: int | None = None,
        agent_gid: int | None = None,
        agent_netns: str | None = None,
        loopback_relay: bool = False,
        relay_factory: Any | None = None,
        control_relay_factory: Any | None = None,
        init_interpreter: str = sys.executable,
    ) -> None:
        if (agent_uid is None) != (agent_gid is None):
            raise ValueError("agent_uid and agent_gid must be configured together")
        for value, name in ((agent_uid, "agent_uid"), (agent_gid, "agent_gid")):
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer")
        self.agent_uid = agent_uid
        self.agent_gid = agent_gid
        if agent_netns is not None and (
            not agent_netns or not agent_netns.replace("-", "").isalnum()
        ):
            raise ValueError("agent_netns must contain only letters, digits, and hyphens")
        self.agent_netns = agent_netns
        if loopback_relay and agent_netns is not None:
            raise ValueError("loopback_relay applies only without an agent network namespace")
        self.loopback_relay = loopback_relay
        self._relay_factory = relay_factory or _TcpRelay
        self._relay: Any | None = None
        self._relay_target: tuple[tuple[str, int], bytes | None] | None = None
        self._relay_lock = threading.Lock()
        self._control_relay_factory = control_relay_factory or _control_relay
        self._control_relay: Any | None = None
        self._control_target: tuple[str, int] | None = None
        if not init_interpreter or not os.path.isabs(init_interpreter):
            raise ValueError("init_interpreter must be an absolute path")
        self.init_interpreter = init_interpreter
        if loopback_relay:
            self._relay = _hold_loopback_relay()

    def isolates_process_tree(self, *, execution_profile: ExecutionProfile) -> bool:
        """Whether an interactive command of this profile runs in its own PID namespace."""
        return (
            execution_profile == "agent"
            and self.agent_uid is not None
            and self.agent_gid is not None
        )

    def configure_control_relay(self, host: object, port: object) -> dict[str, Any]:
        """Relay the agent namespace's control hostname to one trusted private target.

        Only the owner-fenced host calls this. The target is fixed for the
        MicroVM's current owner: repeating it is idempotent, changing it is a
        conflict, and a superseding owner claim or suspension clears it.
        """
        if self.agent_netns is None:
            raise CommandRequestError("control relay requires the agent network namespace")
        target = (_private_ipv4(host, what="control relay target"), _tcp_port(port))
        with self._relay_lock:
            if self._control_relay is None:
                self._control_relay = self._control_relay_factory(*target)
                self._control_target = target
            elif self._control_target != target:
                raise CommandConflictError("control relay target changed within one MicroVM")
        return {
            "hostname": AGENT_CONTROL_HOSTNAME,
            "port": AGENT_CONTROL_RELAY_PORT,
            "target": f"{target[0]}:{target[1]}",
        }

    def command_for(
        self,
        argv: list[str],
        environment: dict[str, str],
        *,
        execution_profile: ExecutionProfile,
        interactive: bool = False,
    ) -> tuple[list[str], dict[str, str]]:
        """Return the argv and environment the supervisor spawns for one command.

        An agent command is started through root-owned launchers. They get only
        ``LAUNCHER_ENVIRONMENT``; the command's environment is applied by
        ``env -i`` after setpriv has dropped the identity, capabilities and
        privileges, so no workload value reaches a process running as root.

        An interactive agent command also gets its own PID namespace: ``unshare``
        (still root) forks the unprivileged chain, whose last step is a small
        init that runs the command and reaps orphans. The init exits with the
        command, and the kernel then kills everything left in the namespace.
        """
        if execution_profile == "trusted" or self.agent_uid is None or self.agent_gid is None:
            return list(argv), dict(environment)
        if "=" in argv[0]:
            # env(1) would read the program as another NAME=VALUE assignment.
            raise CommandRequestError("agent command program must not contain '='")
        for key in environment:
            if "=" in key:
                raise CommandRequestError("env key must not contain '='")
        prefix = (
            ["/usr/sbin/ip", "netns", "exec", self.agent_netns]
            if self.agent_netns is not None
            else []
        )
        if interactive:
            prefix.extend(["/usr/bin/unshare", "--pid", "--fork", "--kill-child", "--"])
            argv = [self.init_interpreter, "-I", "-c", PID_NAMESPACE_INIT, *argv]
        return [
            *prefix,
            "/usr/bin/setpriv",
            f"--reuid={self.agent_uid}",
            f"--regid={self.agent_gid}",
            "--clear-groups",
            "--no-new-privs",
            "--inh-caps=-all",
            "--ambient-caps=-all",
            "--bounding-set=-all",
            "--",
            "/usr/bin/env",
            "-i",
            "--",
            *(f"{key}={value}" for key, value in environment.items()),
            *argv,
        ], dict(LAUNCHER_ENVIRONMENT)

    def environment_for(
        self,
        environment: dict[str, str],
        *,
        execution_profile: ExecutionProfile,
    ) -> dict[str, str]:
        copied = dict(environment)
        if self.loopback_relay:
            # Even a trusted command runs as the agent here, so neither profile
            # gets the token, and both reach the proxy through the relay.
            raw_token = copied.pop(TRANSPORT_TOKEN_ENV, None)
            target = _configured_proxy(copied, non_public=True)
            if target is None:
                return copied
            if raw_token is None:
                raise CommandRequestError(
                    "agent proxy requires a transport token in Kubernetes mode"
                )
            return self._relayed(copied, target, _transport_token(raw_token))
        if execution_profile == "trusted":
            return copied
        raw_token = copied.pop(TRANSPORT_TOKEN_ENV, None)
        if self.agent_netns is None:
            return copied
        target = _configured_proxy(copied)
        if target is None:
            return copied
        token = None if raw_token is None else _transport_token(raw_token)
        return self._relayed(copied, target, token)

    def _relayed(
        self, copied: dict[str, str], target: tuple[str, int], token: bytes | None
    ) -> dict[str, str]:
        relay_key = (target, token)
        with self._relay_lock:
            if isinstance(self._relay, _LoopbackRelay) and self._relay_target is None:
                self._relay.retarget(*target, transport_token=token)
                self._relay_target = relay_key
            elif self._relay is None:
                self._relay = (
                    self._relay_factory(*target)
                    if token is None
                    else self._relay_factory(*target, transport_token=token)
                )
                self._relay_target = relay_key
            elif self._relay_target != relay_key:
                raise CommandRequestError(
                    "agent proxy endpoint changed within one "
                    + ("sandbox pod" if self.loopback_relay else "MicroVM")
                )
            proxy_url = self._relay.proxy_url
        for key in _PROXY_ENV_KEYS:
            if key in copied:
                copied[key] = proxy_url
        return copied

    def close(self) -> None:
        """Forget the owner's proxy and close the relays a superseding owner must not inherit.

        The Kubernetes loopback relay keeps its port and its current target:
        carried commands keep reaching the proxy, and the next owner's first
        proxied command retargets it to that owner's proxy and token.
        """
        with self._relay_lock:
            relays = (None if self.loopback_relay else self._relay, self._control_relay)
            if not self.loopback_relay:
                self._relay = None
            self._relay_target = None
            self._control_relay = None
            self._control_target = None
        for relay in relays:
            if relay is not None:
                relay.close()


def _control_relay(host: str, port: int) -> _TcpRelay:
    return _TcpRelay(host, port, listen_port=AGENT_CONTROL_RELAY_PORT)


def _hold_loopback_relay() -> _LoopbackRelay:
    try:
        return _LoopbackRelay()
    except OSError as exc:
        raise RuntimeError(
            f"agent proxy relay cannot listen on {LOOPBACK_RELAY_HOST}:"
            f"{_AGENT_PROXY_RELAY_PORT}: {exc.strerror or exc}"
        ) from exc


def _configured_proxy(
    environment: dict[str, str], *, non_public: bool = False
) -> tuple[str, int] | None:
    configured = [environment[key] for key in _PROXY_ENV_KEYS if key in environment]
    if not configured:
        return None
    targets = {_private_http_proxy(value, non_public=non_public) for value in configured}
    if len(targets) != 1:
        raise CommandRequestError("agent proxy environment must name one private endpoint")
    return next(iter(targets))


class ProcessHandle(Protocol):
    """The part of ``subprocess.Popen`` the supervisor drives a command through."""

    stdin: IO[bytes] | None
    stdout: IO[bytes] | None
    stderr: IO[bytes] | None
    returncode: int | None

    def poll(self) -> int | None: ...

    def wait(self, timeout: float | None = None) -> int: ...


class CommandProcesses(Protocol):
    """Where a supervisor's commands run: spawn, signal, and confirm their process trees."""

    def workspace_root(self, root: str | Path) -> Path: ...

    def resolve_cwd(self, cwd: str, root: Path) -> str: ...

    def process_tree(
        self,
        execution_boundary: CommandExecutionBoundary,
        *,
        execution_profile: ExecutionProfile,
        interactive: bool,
    ) -> str: ...

    def spawn(
        self, record: _CommandRecord, argv: list[str], *, cwd: str, env: dict[str, str]
    ) -> ProcessHandle: ...

    def await_tree_init(self, record: _CommandRecord, process: ProcessHandle) -> None: ...

    def stop_group(self, record: _CommandRecord, process: ProcessHandle) -> None: ...

    def stop_tree(self, record: _CommandRecord, process: ProcessHandle) -> None: ...

    def tree_stopped(self, record: _CommandRecord, *, timeout_s: float) -> bool: ...

    def release(self, record: _CommandRecord) -> None: ...


class LocalProcesses:
    """Start and stop command processes in this container, through its own ``/proc``.

    The seam between the supervisor's command records and the processes they
    run. A supervisor whose commands run in another container replaces it with
    one that asks that container's executor to do each step. ``spawned``, when the
    sandbox watchdog runs here, is told of each command as it is spawned.
    """

    def __init__(self, *, spawned: SpawnedCommands | None = None) -> None:
        self._spawned = spawned

    def workspace_root(self, root: str | Path) -> Path:
        resolved = Path(root).resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    def resolve_cwd(self, cwd: str, root: Path) -> str:
        resolved = Path(cwd).resolve()
        if not resolved.is_relative_to(root):
            raise CommandRequestError("cwd escapes the workspace root")
        if not resolved.is_dir():
            raise CommandRequestError("cwd does not exist or is not a directory")
        return str(resolved)

    def process_tree(
        self,
        execution_boundary: CommandExecutionBoundary,
        *,
        execution_profile: ExecutionProfile,
        interactive: bool,
    ) -> str:
        return (
            "pid_namespace"
            if interactive
            and execution_boundary.isolates_process_tree(execution_profile=execution_profile)
            else "process_group"
        )

    def spawn(
        self, record: _CommandRecord, argv: list[str], *, cwd: str, env: dict[str, str]
    ) -> ProcessHandle:
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        if self._spawned is not None:
            self._spawned.add(record, process)
        return process

    def await_tree_init(self, record: _CommandRecord, process: ProcessHandle) -> None:
        record.namespace_init = _await_namespace_init(cast("subprocess.Popen[bytes]", process))

    def stop_group(self, record: _CommandRecord, process: ProcessHandle) -> None:
        del record
        _stop_process_group(cast("subprocess.Popen[bytes]", process))

    def stop_tree(self, record: _CommandRecord, process: ProcessHandle) -> None:
        _stop_interactive(record, cast("subprocess.Popen[bytes]", process))

    def tree_stopped(self, record: _CommandRecord, *, timeout_s: float) -> bool:
        return _process_tree_stopped(record, timeout_s=timeout_s)

    def release(self, record: _CommandRecord) -> None:
        """Forget a pruned command; local processes hold nothing beyond the record."""


@dataclass
class _CommandRecord:
    command_id: str
    payload_fingerprint: str | None
    owner_generation: int | None = None
    # Taken over from an earlier owner: only its current owner may cancel or release it.
    carried: bool = False
    state: str = "accepted"
    process: ProcessHandle | None = None
    cancel_requested: bool = False
    cancel_reason: str | None = None
    result: dict[str, Any] | None = None
    finished_at: float | None = None
    finished: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    interactive: _InteractiveStreams | None = None
    # "pid_namespace" when the kernel tears down every descendant with the
    # command; "process_group" when only the command's process group is signalled.
    process_tree: str = "process_group"
    namespace_init: tuple[int, str] | None = None
    # Why the sandbox watchdog ended the command: set by the watchdog where the command
    # runs, just before it signals it, or from the executor's answer (``watchdog.py``).
    ended_by: dict[str, Any] | None = None


class _InteractiveStreams:
    """Live stdio of one interactive command, addressed by byte offsets.

    Both directions are idempotent under retries. A stdin write names the
    offset it starts at, so a replayed chunk is skipped instead of written
    twice. A stdout read names the offset it wants; reading at an offset
    acknowledges every earlier byte, which is then dropped, and a lost
    response is recovered by reading the same offset again.
    """

    def __init__(self, window_bytes: int = INTERACTIVE_STDOUT_WINDOW_BYTES) -> None:
        self.window_bytes = window_bytes
        self.condition = threading.Condition()
        self.started = threading.Event()
        self.buffer = bytearray()
        self.base = 0
        self.total_bytes = 0
        self.eof = False
        self.abandoned = False
        self.stdin: Any | None = None
        self.stdin_lock = threading.Lock()
        self.stdin_offset = 0
        self.stdin_closed = False

    def attach(self, stdin: Any | None) -> None:
        self.stdin = stdin
        self.started.set()

    def add_stdout(self, chunk: bytes) -> None:
        with self.condition:
            while len(self.buffer) >= self.window_bytes and not self.abandoned:
                self.condition.wait()
            self.total_bytes += len(chunk)
            if not self.abandoned:
                self.buffer.extend(chunk)
            self.condition.notify_all()

    def finish_stdout(self) -> None:
        with self.condition:
            self.eof = True
            self.condition.notify_all()

    def abandon(self) -> None:
        """Stop holding output nobody will read and release a blocked reader."""
        with self.condition:
            self.abandoned = True
            self.buffer.clear()
            self.condition.notify_all()
        self.started.set()

    def read(self, offset: int, *, max_bytes: int, wait_s: float) -> tuple[bytes, bool]:
        with self.condition:
            if self.abandoned:
                # Cancelled or timed out: nothing more will be delivered.
                return b"", True
            end = self.base + len(self.buffer)
            if not self.base <= offset <= end:
                raise CommandRequestError("stdout offset is outside the retained window")
            del self.buffer[: offset - self.base]
            self.base = offset
            self.condition.notify_all()
            deadline = time.monotonic() + wait_s
            while not self.buffer and not self.eof and not self.abandoned:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self.condition.wait(remaining)
            if self.abandoned:
                return b"", True
            data = bytes(self.buffer[:max_bytes])
            return data, self.eof and len(data) == len(self.buffer)

    def write(self, offset: int, data: bytes, *, eof: bool) -> dict[str, Any]:
        if not self.started.wait(_INTERACTIVE_START_TIMEOUT_SECONDS):
            raise CommandRequestError("interactive command has not started")
        with self.stdin_lock:
            if offset > self.stdin_offset:
                raise CommandRequestError("stdin offset skips bytes that were never written")
            pending = data[self.stdin_offset - offset :]
            if pending and self.stdin_closed:
                return {"offset": self.stdin_offset, "closed": True}
            try:
                if pending and self.stdin is not None:
                    self.stdin.write(pending)
                    self.stdin.flush()
                self.stdin_offset += len(pending)
                if eof and not self.stdin_closed:
                    self.stdin_closed = True
                    if self.stdin is not None:
                        self.stdin.close()
            except (BrokenPipeError, ValueError, OSError):
                self.stdin_closed = True
                if self.stdin is not None:
                    # Closing discards the unwritten buffer instead of leaving
                    # it for a failing flush at garbage collection.
                    with contextlib.suppress(OSError, ValueError):
                        self.stdin.close()
            return {"offset": self.stdin_offset, "closed": self.stdin_closed}


# Room for the line that joins a kept start and end: "\n[... N bytes omitted ...]\n".
_OMITTED_MARKER_RESERVE_BYTES = 64
# The smallest limit worth splitting between a start and an end.
_MIN_TAIL_LIMIT_BYTES = 1024


class _LimitedBuffer:
    """A stream's bytes up to ``limit``: its start, or with ``keep_tail`` its start and end.

    Kept whole when it fits. Past the limit a ``keep_tail`` buffer keeps about half from
    the start and half from the end, joined by a line naming how many bytes were left out,
    all within ``limit``; a limit too small for that keeps the start alone.
    """

    def __init__(self, limit: int | None, *, keep_tail: bool = False) -> None:
        self.limit = limit
        self.content = bytearray()
        self.total_bytes = 0
        self.truncated = False
        self._tail_bytes = 0
        if keep_tail and limit is not None and limit >= _MIN_TAIL_LIMIT_BYTES:
            self._tail_bytes = (limit - _OMITTED_MARKER_RESERVE_BYTES) // 2
        self._tail = bytearray()

    def add(self, chunk: bytes) -> None:
        self.total_bytes += len(chunk)
        if self.limit is None:
            self.content.extend(chunk)
            return
        if self._tail_bytes:
            self._tail.extend(chunk)
            if len(self._tail) > self._tail_bytes:
                del self._tail[: len(self._tail) - self._tail_bytes]
        remaining = self.limit - len(self.content)
        if remaining > 0:
            self.content.extend(chunk[:remaining])
        if len(chunk) > remaining:
            self.truncated = True

    def kept(self) -> bytes:
        """What the result carries: the whole stream, its start, or its start and end."""

        if not self._tail_bytes or self.limit is None or self.total_bytes <= self.limit:
            return bytes(self.content)
        head = bytes(self.content[: self.limit - _OMITTED_MARKER_RESERVE_BYTES - self._tail_bytes])
        tail = bytes(self._tail)
        omitted = self.total_bytes - len(head) - len(tail)
        return head + f"\n[... {omitted} bytes omitted ...]\n".encode("ascii") + tail


class CommandSupervisor:
    """Own guest processes by command ID and expose idempotent lifecycle operations."""

    def __init__(
        self,
        *,
        root: str | Path = "/workspace",
        cancel_timeout_s: float = DEFAULT_CANCEL_TIMEOUT_SECONDS,
        result_ttl_s: float = 300.0,
        execution_boundary: CommandExecutionBoundary | None = None,
        processes: CommandProcesses | None = None,
    ) -> None:
        self.processes: CommandProcesses = processes or LocalProcesses()
        self.root = self.processes.workspace_root(root)
        if type(cancel_timeout_s) not in {int, float} or cancel_timeout_s <= 0:
            raise ValueError("cancel_timeout_s must be greater than zero")
        self.cancel_timeout_s = float(cancel_timeout_s)
        if type(result_ttl_s) not in {int, float} or result_ttl_s <= 0:
            raise ValueError("result_ttl_s must be greater than zero")
        self.result_ttl_s = float(result_ttl_s)
        self.execution_boundary = execution_boundary or CommandExecutionBoundary()
        self._records: dict[str, _CommandRecord] = {}
        self._lock = threading.Lock()

    def start(
        self,
        command_id: str,
        payload: dict[str, Any],
        *,
        owner_generation: int | None = None,
    ) -> dict[str, Any]:
        """Register and start one command.

        ``owner_generation`` records which owner admitted it, so a takeover
        cancels exactly the earlier owners' commands. The sidecar calls this
        inside ``OwnerFence.admitted`` so registration cannot straddle a claim.
        """

        identifier = _command_id(command_id)
        validated = _validated_payload(
            payload,
            root=self.root,
            execution_boundary=self.execution_boundary,
            processes=self.processes,
        )
        # Only a digest is retained for idempotent replays: the payload can carry
        # stdin and environment values that must not outlive the command.
        fingerprint = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self._prune()
        with self._lock:
            existing = self._records.get(identifier)
            if existing is not None:
                if existing.payload_fingerprint is None:
                    existing.payload_fingerprint = fingerprint
                    return self._snapshot(existing)
                if existing.payload_fingerprint != fingerprint:
                    raise CommandConflictError(
                        f"Command id {identifier!r} was already used with another payload"
                    )
                return self._snapshot(existing)
            record = _CommandRecord(
                command_id=identifier,
                payload_fingerprint=fingerprint,
                owner_generation=owner_generation,
            )
            if validated["interactive"]:
                record.interactive = _InteractiveStreams()
                record.process_tree = validated["process_tree"]
            self._records[identifier] = record
        threading.Thread(
            target=self._run_interactive if validated["interactive"] else self._run,
            args=(record, validated),
            name=f"cayu-command-{identifier}",
            daemon=True,
        ).start()
        accepted: dict[str, Any] = {"command_id": identifier, "state": "accepted"}
        if validated["interactive"]:
            accepted.update(interactive=True, process_tree=record.process_tree)
        return accepted

    def write_stdin(
        self, command_id: str, *, offset: object, data_base64: object, eof: object
    ) -> dict[str, Any]:
        """Write the next stdin bytes of an interactive command, idempotently by offset."""
        record = self._interactive_record(command_id)
        if type(offset) is not int or offset < 0:
            raise CommandRequestError("offset must be a non-negative integer")
        if type(data_base64) is not str:
            raise CommandRequestError("data_base64 must be a string")
        try:
            data = base64.b64decode(data_base64, validate=True)
        except ValueError as exc:
            raise CommandRequestError("data_base64 must be valid base64") from exc
        if len(data) > MAX_INTERACTIVE_STDIN_CHUNK_BYTES:
            raise CommandRequestError(
                f"stdin chunk exceeds {MAX_INTERACTIVE_STDIN_CHUNK_BYTES} bytes"
            )
        streams = cast("_InteractiveStreams", record.interactive)
        return {
            "command_id": record.command_id,
            **streams.write(offset, data, eof=_boolean(eof, "eof")),
        }

    def read_stdout(
        self, command_id: str, *, offset: object, max_bytes: object, wait_s: object
    ) -> dict[str, Any]:
        """Return stdout from ``offset``, waiting up to ``wait_s`` for new bytes."""
        record = self._interactive_record(command_id)
        if type(offset) is not int or offset < 0:
            raise CommandRequestError("offset must be a non-negative integer")
        if type(max_bytes) is not int or not 0 < max_bytes <= MAX_INTERACTIVE_READ_BYTES:
            raise CommandRequestError(
                f"max_bytes must be an integer from 1 to {MAX_INTERACTIVE_READ_BYTES}"
            )
        if (
            not isinstance(wait_s, (int, float))
            or isinstance(wait_s, bool)
            or not 0 <= wait_s <= MAX_INTERACTIVE_WAIT_SECONDS
        ):
            raise CommandRequestError(
                f"wait_s must be from 0 to {MAX_INTERACTIVE_WAIT_SECONDS:g} seconds"
            )
        streams = cast("_InteractiveStreams", record.interactive)
        data, eof = streams.read(offset, max_bytes=max_bytes, wait_s=float(wait_s))
        response: dict[str, Any] = {
            "command_id": record.command_id,
            "offset": offset,
            "data_base64": base64.b64encode(data).decode("ascii"),
            "eof": eof,
        }
        if eof:
            response["state"] = self._snapshot(record)["state"]
        return response

    def _interactive_record(self, command_id: str) -> _CommandRecord:
        identifier = _command_id(command_id)
        with self._lock:
            record = self._records.get(identifier)
        if record is None:
            raise CommandNotFoundError("command not found")
        if record.interactive is None:
            raise CommandRequestError("command is not interactive")
        return record

    def get(self, command_id: str) -> dict[str, Any]:
        identifier = _command_id(command_id)
        self._prune()
        with self._lock:
            record = self._records.get(identifier)
        if record is None:
            return {"command_id": identifier, "state": "not_found"}
        return self._snapshot(record)

    def release(self, command_id: str, *, owner_generation: int | None = None) -> dict[str, Any]:
        """Drop a delivered terminal result so its output is not retained.

        The host releases a command after it has read the terminal result. The
        record keeps only its payload digest, so a replayed start stays
        idempotent while stdout and stderr are gone. Releasing a running or
        unknown command changes nothing. A carried command is released only by
        its current owner (``owner_generation``, see ``carry``).
        """
        identifier = _command_id(command_id)
        self._prune()
        with self._lock:
            record = self._records.get(identifier)
        if record is None:
            return {"command_id": identifier, "state": "not_found"}
        with record.lock:
            _require_carried_owner(record, owner_generation)
            if record.state in _TERMINAL_STATES:
                record.state = "released"
                record.result = None
            return self._snapshot_locked(record)

    def carry(self, command_ids: list[str], *, generation: int) -> list[str]:
        """Move the listed commands of earlier owners to ``generation`` instead of cancelling them.

        The sidecar calls this inside ``OwnerFence.carrying`` for a claim the
        fence granted a carry-over, before it cancels the earlier owners' other
        commands. A command keeps running (or keeps its unread result) and from
        then on only ``generation`` may cancel or release it, or move its stdio.
        One already being cancelled, released, unknown or never admitted by an
        owner is left alone, and so is an interactive one: its stdio moves by
        offsets only its first owner knows, so it ends with that owner as
        before. Returns the listed commands ``generation`` now holds this way,
        so a repeated claim reports the same ones.
        """

        carried: list[str] = []
        with self._lock:
            records = [
                (identifier, self._records.get(identifier))
                for identifier in dict.fromkeys(command_ids)
            ]
        for identifier, record in records:
            if record is None:
                continue
            with record.lock:
                if record.owner_generation == generation and record.carried:
                    carried.append(identifier)
                    continue
                if (
                    record.owner_generation is None
                    or record.owner_generation >= generation
                    or record.interactive is not None
                    or record.cancel_requested
                    or record.state == "released"
                ):
                    continue
                record.owner_generation = generation
                record.carried = True
                carried.append(identifier)
        return carried

    def cancel(
        self,
        command_id: str,
        *,
        reason: str | None = None,
        owner_generation: int | None = None,
    ) -> dict[str, Any]:
        """Cancel one command; a carried one only for its current owner (``owner_generation``)."""

        return self._cancel(command_id, reason=reason, owner_generation=owner_generation)

    def _cancel(
        self,
        command_id: str,
        *,
        reason: str | None,
        owner_generation: int | None,
        authorized: bool = False,
        before_generation: int | None = None,
    ) -> dict[str, Any]:
        identifier = _command_id(command_id)
        self._prune()
        with self._lock:
            record = self._records.get(identifier)
            if record is None:
                record = _CommandRecord(
                    command_id=identifier,
                    payload_fingerprint=None,
                    state="cancelled",
                    cancel_requested=True,
                    result=_cancelled_result(identifier),
                    finished_at=time.monotonic(),
                )
                record.finished.set()
                self._records[identifier] = record
                return self._snapshot(record)
        with record.lock:
            if not authorized:
                _require_carried_owner(record, owner_generation)
            if before_generation is not None and (
                record.owner_generation is None or record.owner_generation >= before_generation
            ):
                # Carried to a newer owner since the takeover listed it: not that takeover's.
                return self._snapshot_locked(record)
            terminal = record.state in _TERMINAL_STATES
            if terminal and not (
                record.interactive is not None
                and record.result is not None
                and record.result.get("process_tree_stopped") is False
            ):
                return self._snapshot_locked(record)
            if not terminal:
                record.cancel_requested = True
                record.cancel_reason = reason
            process = record.process
        if record.interactive is not None:
            record.interactive.abandon()
            if process is not None:
                self.processes.stop_tree(record, process)
        elif process is not None:
            self.processes.stop_group(record, process)
        record.finished.wait(timeout=self.cancel_timeout_s)
        if terminal and process is not None and process.poll() is not None:
            stopped = self.processes.tree_stopped(record, timeout_s=self.cancel_timeout_s)
            if stopped:
                with record.lock:
                    assert record.result is not None
                    record.result["process_tree_stopped"] = True
        return self._snapshot(record)

    def cancel_all(
        self,
        *,
        reason: str | None = None,
        before_generation: int | None = None,
    ) -> None:
        """Cancel commands; ``reason`` is reported on commands it stops.

        With ``before_generation`` only commands admitted by earlier owners are
        cancelled, so a takeover never stops a newer owner's work, and the
        execution boundary is left to the takeover. Without it every command is
        cancelled and the agent proxy relay is closed.
        """
        with self._lock:
            command_ids = [
                command_id
                for command_id, record in self._records.items()
                if before_generation is None
                or (
                    record.owner_generation is not None
                    and record.owner_generation < before_generation
                )
            ]
        for command_id in command_ids:
            # The sidecar's own takeover or lifecycle hook: no owner check applies.
            self._cancel(
                command_id,
                reason=reason,
                owner_generation=None,
                authorized=True,
                before_generation=before_generation,
            )
        if before_generation is None:
            self.execution_boundary.close()

    def _run(self, record: _CommandRecord, payload: dict[str, Any]) -> None:
        keep_tail = payload["keep_output_tail"]
        stdout = _LimitedBuffer(payload["output_limit_bytes"], keep_tail=keep_tail)
        stderr = _LimitedBuffer(payload["output_limit_bytes"], keep_tail=keep_tail)
        process: ProcessHandle | None = None
        readers: list[tuple[threading.Thread, _LimitedBuffer]] = []
        # Each of the process's pipes with the thread that reads or writes it.
        pipes: list[tuple[Any, threading.Thread]] = []
        timed_out = False
        try:
            argv = payload["argv"]
            # Spawning under the record lock orders it with cancel(): a command
            # cancelled before this point never starts, and one cancelled after
            # it has a process for cancel() to stop.
            with record.lock:
                if record.cancel_requested:
                    record.state = "cancelled"
                    record.result = {
                        **_cancelled_result(record.command_id),
                        **(
                            {"cancel_reason": record.cancel_reason}
                            if record.cancel_reason is not None
                            else {}
                        ),
                    }
                    return
                process = self.processes.spawn(record, argv, cwd=payload["cwd"], env=payload["env"])
                record.process = process
                record.state = "running"

            pending_readers = [
                (
                    threading.Thread(target=_drain, args=(process.stdout, stdout), daemon=True),
                    stdout,
                ),
                (
                    threading.Thread(target=_drain, args=(process.stderr, stderr), daemon=True),
                    stderr,
                ),
            ]
            writer = threading.Thread(
                target=_feed_stdin,
                args=(process.stdin, payload["stdin"]),
                daemon=True,
            )
            pipes = [
                (process.stdout, pending_readers[0][0]),
                (process.stderr, pending_readers[1][0]),
                (process.stdin, writer),
            ]
            for reader, output in pending_readers:
                reader.start()
                # Only a successfully started thread may be joined during
                # failure cleanup; Thread.join() rejects unstarted threads.
                readers.append((reader, output))
            writer.start()
            try:
                process.wait(timeout=payload["timeout_s"])
            except subprocess.TimeoutExpired:
                timed_out = True
                self.processes.stop_group(record, process)
                process.wait(timeout=self.cancel_timeout_s)
            _join_output_readers(readers, timeout_s=self.cancel_timeout_s)
            writer.join(timeout=self.cancel_timeout_s)
            with record.lock:
                cancelled = record.cancel_requested and not timed_out
                state = "cancelled" if cancelled else "completed"
                record.state = state
                record.result = _result(
                    record.command_id,
                    state=state,
                    exit_code=process.returncode if process.returncode is not None else -9,
                    stdout=stdout,
                    stderr=stderr,
                    timed_out=timed_out,
                    cancelled=cancelled,
                    omit_truncated_output=payload["omit_truncated_output"],
                    cancel_reason=record.cancel_reason if cancelled else None,
                    ended_by=record.ended_by,
                )
        except BaseException as exc:
            if process is not None and process.poll() is None:
                self.processes.stop_group(record, process)
            _join_output_readers(readers, timeout_s=self.cancel_timeout_s)
            if not payload["omit_truncated_output"]:
                stderr.add(f"{type(exc).__name__}: {exc}\n".encode("utf-8", errors="replace"))
            with record.lock:
                cancelled = record.cancel_requested
                state = "cancelled" if cancelled else "failed"
                record.state = state
                record.result = _result(
                    record.command_id,
                    state=state,
                    exit_code=-1,
                    stdout=stdout,
                    stderr=stderr,
                    timed_out=timed_out,
                    cancelled=cancelled,
                    omit_truncated_output=payload["omit_truncated_output"],
                    error=exc,
                    cancel_reason=record.cancel_reason if cancelled else None,
                )
        finally:
            # The record outlives the command by the result TTL, so it must not
            # hold the command's pipes or process. A pipe whose thread is still
            # running (a descendant holds it open) is closed by that thread when
            # it ends. cancel() reads the process only before a terminal state.
            _close_settled_pipes(pipes)
            with record.lock:
                record.process = None
                record.finished_at = time.monotonic()
            record.finished.set()

    def _run_interactive(self, record: _CommandRecord, payload: dict[str, Any]) -> None:
        """Run one interactive command and settle it only once its tree has exited.

        Stdout is held for the host in a bounded window, stderr is drained and
        discarded (it is not a governed channel), and stdin arrives through
        ``write_stdin``. The terminal result carries no output, only whether the
        whole process tree was confirmed stopped.
        """
        streams = cast("_InteractiveStreams", record.interactive)
        stderr = _LimitedBuffer(0)
        process: ProcessHandle | None = None
        readers: list[threading.Thread] = []
        timed_out = False
        error: BaseException | None = None
        deadline = None if payload["timeout_s"] is None else time.monotonic() + payload["timeout_s"]
        try:
            with record.lock:
                if record.cancel_requested:
                    record.state = "cancelled"
                    record.result = _interactive_result(
                        record, state="cancelled", exit_code=-1, timed_out=False, stopped=True
                    )
                    return
                process = self.processes.spawn(
                    record, payload["argv"], cwd=payload["cwd"], env=payload["env"]
                )
                record.process = process
                record.state = "running"
            if record.process_tree == "pid_namespace":
                self.processes.await_tree_init(record, process)
            streams.attach(process.stdin)
            for target, args in (
                (_drain_interactive, (process.stdout, streams)),
                (_drain, (process.stderr, stderr)),
            ):
                reader = threading.Thread(target=target, args=args, daemon=True)
                reader.start()
                readers.append(reader)
            try:
                process.wait(timeout=payload["timeout_s"])
            except subprocess.TimeoutExpired:
                timed_out = True
                streams.abandon()
                self.processes.stop_tree(record, process)
                process.wait(timeout=self.cancel_timeout_s)
            # Remaining stdout belongs to the host until it reads EOF; a cancel
            # abandons it. A process tree in its own namespace has fully exited
            # here, so nothing else can hold the pipe open.
            while readers[0].is_alive():
                readers[0].join(timeout=0.2)
                if deadline is not None and time.monotonic() >= deadline:
                    timed_out = True
                if record.cancel_requested or streams.abandoned or timed_out:
                    streams.abandon()
                    readers[0].join(timeout=self.cancel_timeout_s)
                    break
            readers[1].join(timeout=self.cancel_timeout_s)
        except BaseException as exc:
            error = exc
            streams.abandon()
            if process is not None and process.poll() is None:
                self.processes.stop_tree(record, process)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=self.cancel_timeout_s)
        finally:
            streams.finish_stdout()
            if process is None:
                streams.abandon()
            stopped = process is None or (
                process.poll() is not None
                and self.processes.tree_stopped(record, timeout_s=self.cancel_timeout_s)
            )
            with record.lock:
                cancelled = record.cancel_requested and not timed_out
                state = "cancelled" if cancelled else ("failed" if error else "completed")
                exit_code = (
                    -1 if process is None or process.returncode is None else process.returncode
                )
                if record.result is None:
                    record.state = state
                    record.result = _interactive_result(
                        record,
                        state=state,
                        exit_code=exit_code,
                        timed_out=timed_out,
                        stopped=stopped,
                        stdout_bytes=streams.total_bytes,
                        stderr_bytes=stderr.total_bytes,
                        error=error,
                    )
                record.finished_at = time.monotonic()
            record.finished.set()

    def _prune(self) -> None:
        cutoff = time.monotonic() - self.result_ttl_s
        with self._lock:
            expired: list[str] = []
            for command_id, record in self._records.items():
                with record.lock:
                    # An interactive tree that was never confirmed stopped stays
                    # visible, so a later cancel cannot be answered by a tombstone.
                    unconfirmed = (
                        record.interactive is not None
                        and record.result is not None
                        and record.result.get("process_tree_stopped") is False
                    )
                    if (
                        record.finished_at is not None
                        and record.finished_at <= cutoff
                        and not unconfirmed
                    ):
                        expired.append(command_id)
            pruned = [self._records.pop(command_id) for command_id in expired]
        for record in pruned:
            self.processes.release(record)

    def _snapshot(self, record: _CommandRecord) -> dict[str, Any]:
        with record.lock:
            return self._snapshot_locked(record)

    @staticmethod
    def _snapshot_locked(record: _CommandRecord) -> dict[str, Any]:
        if record.result is not None:
            return dict(record.result)
        return {"command_id": record.command_id, "state": record.state}


def _validated_payload(
    payload: object,
    *,
    root: Path,
    execution_boundary: CommandExecutionBoundary,
    processes: CommandProcesses | None = None,
) -> dict[str, Any]:
    processes = processes or LocalProcesses()
    if type(payload) is not dict:
        raise CommandRequestError("command payload must be an object")
    request = cast("dict[str, Any]", payload)
    kind = request.get("kind")
    execution_profile = _validated_execution_profile(request.get("execution_profile", "agent"))
    if kind not in {"process", "shell"}:
        raise CommandRequestError("kind must be process or shell")
    if kind == "process":
        raw_argv = request.get("argv")
        if type(raw_argv) is not list or not raw_argv:
            raise CommandRequestError("process commands require non-empty argv")
        # An empty argument is a value the program reads; only the program needs a name.
        argv = [_string(value, "argv") for value in raw_argv]
        _nonblank_string(argv[0], "argv program")
    else:
        shell = _nonblank_string(request.get("shell"), "shell")
        argv = ["/bin/bash", "-c", shell]

    cwd = processes.resolve_cwd(_nonblank_string(request.get("cwd"), "cwd"), root)

    raw_env = request.get("env", {})
    if type(raw_env) is not dict:
        raise CommandRequestError("env must be an object")
    env: dict[str, str] = {}
    for key, value in raw_env.items():
        env[_nonblank_string(key, "env key")] = _string(value, "env value")
    interactive = _boolean(request.get("interactive", False), "interactive")
    if interactive and execution_profile != "agent":
        raise CommandRequestError("interactive commands run only in the agent profile")
    env = execution_boundary.environment_for(env, execution_profile=execution_profile)
    if "PATH" not in env:
        # Resolve programs exactly as the guest shell does. Without this the
        # launcher falls back to /bin:/usr/bin while /bin/sh (used by admission
        # probes and shell commands) also searches /usr/local, so a probe could
        # admit a program that a process command then cannot start.
        env["PATH"] = DEFAULT_COMMAND_PATH
    argv, env = execution_boundary.command_for(
        argv, env, execution_profile=execution_profile, interactive=interactive
    )

    raw_stdin = request.get("stdin_base64")
    if raw_stdin is None:
        stdin = b""
    elif type(raw_stdin) is str:
        try:
            stdin = base64.b64decode(raw_stdin, validate=True)
        except ValueError as exc:
            raise CommandRequestError("stdin_base64 must be valid base64") from exc
    else:
        raise CommandRequestError("stdin_base64 must be a string or null")
    if len(stdin) > MAX_STDIN_BYTES:
        raise CommandRequestError(f"stdin exceeds {MAX_STDIN_BYTES} bytes")
    if interactive and stdin:
        raise CommandRequestError("interactive commands receive stdin through write_stdin")

    timeout_s = request.get("timeout_s")
    if timeout_s is not None and (type(timeout_s) not in {int, float} or timeout_s <= 0):
        raise CommandRequestError("timeout_s must be null or greater than zero")
    output_limit = request.get("output_limit_bytes", DEFAULT_OUTPUT_LIMIT_BYTES)
    if output_limit is not None and (type(output_limit) is not int or output_limit <= 0):
        raise CommandRequestError("output_limit_bytes must be null or a positive integer")
    output_limit = min(
        MAX_OUTPUT_LIMIT_BYTES,
        MAX_OUTPUT_LIMIT_BYTES if output_limit is None else output_limit,
    )
    return {
        "kind": kind,
        "argv": argv,
        "cwd": cwd,
        "env": env,
        "stdin": stdin,
        "timeout_s": timeout_s,
        "output_limit_bytes": output_limit,
        "omit_truncated_output": _boolean(
            request.get("omit_truncated_output", False),
            "omit_truncated_output",
        ),
        "keep_output_tail": _boolean(
            request.get("keep_output_tail", False),
            "keep_output_tail",
        ),
        "interactive": interactive,
        "process_tree": processes.process_tree(
            execution_boundary, execution_profile=execution_profile, interactive=interactive
        ),
    }


def _private_http_proxy(value: str, *, non_public: bool = False) -> tuple[str, int]:
    try:
        parsed = urllib.parse.urlsplit(value)
        port = parsed.port
    except ValueError as exc:
        raise CommandRequestError("agent proxy URL is malformed") from exc
    if (
        parsed.scheme != "http"
        or parsed.hostname is None
        or port is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise CommandRequestError("agent proxy must be an unauthenticated HTTP origin")
    if non_public:
        return _non_public_ipv4(parsed.hostname, what="agent proxy host"), port
    return _private_ipv4(parsed.hostname, what="agent proxy host"), port


_PRIVATE_IPV4_NETWORKS = tuple(
    ipaddress.IPv4Network(network) for network in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)


def _private_ipv4(value: object, *, what: str) -> str:
    if type(value) is not str:
        raise CommandRequestError(f"{what} must be a private IPv4 literal")
    try:
        address = ipaddress.IPv4Address(value)
    except ipaddress.AddressValueError as exc:
        raise CommandRequestError(f"{what} must be a private IPv4 literal") from exc
    if not any(address in network for network in _PRIVATE_IPV4_NETWORKS):
        raise CommandRequestError(f"{what} must be a private IPv4 literal")
    return str(address)


# Kubernetes pod networks are not always RFC 1918: GKE, for one, can assign pods
# the shared address space (100.64.0.0/10), Class E (240.0.0.0/4) and other
# ranges that are not globally routable. So the loopback relay accepts any IPv4
# address that ``ipaddress`` does not call global, except the ones that never
# name another pod: this host's own addresses (the supervisor and the relay
# itself), link-local ones (instance metadata servers), multicast and broadcast.
_NON_POD_IPV4_NETWORKS = tuple(
    ipaddress.IPv4Network(network)
    for network in (
        "0.0.0.0/8",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "224.0.0.0/4",
        "255.255.255.255/32",
    )
)


def _non_public_ipv4(value: object, *, what: str) -> str:
    if type(value) is not str:
        raise CommandRequestError(f"{what} must be a non-public IPv4 literal")
    try:
        address = ipaddress.IPv4Address(value)
    except ipaddress.AddressValueError as exc:
        raise CommandRequestError(f"{what} must be a non-public IPv4 literal") from exc
    if address.is_global or any(address in network for network in _NON_POD_IPV4_NETWORKS):
        raise CommandRequestError(f"{what} must be a non-public IPv4 literal")
    return str(address)


def _tcp_port(value: object) -> int:
    if type(value) is not int or not 1 <= value <= 65535:
        raise CommandRequestError("control relay port must be an integer from 1 to 65535")
    return value


def _transport_token(value: str) -> bytes:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise CommandRequestError("agent proxy transport token is malformed")
    return value.encode("ascii")


def _validated_execution_profile(value: object) -> ExecutionProfile:
    if value not in ("agent", "trusted"):
        raise CommandRequestError("execution_profile must be agent or trusted")
    return cast("ExecutionProfile", value)


def _copy_socket(source: socket.socket, destination: socket.socket) -> None:
    try:
        while True:
            chunk = source.recv(64 * 1024)
            if not chunk:
                return
            destination.sendall(chunk)
    except OSError:
        return
    finally:
        with contextlib.suppress(OSError):
            destination.shutdown(socket.SHUT_WR)


def _drain(pipe: Any, output: _LimitedBuffer) -> None:
    if pipe is None:
        return
    try:
        while True:
            chunk = pipe.read(READ_CHUNK_BYTES)
            if not chunk:
                return
            output.add(chunk)
    except BaseException:
        # Thread failures cannot propagate back through ``Thread.join``. Mark
        # the observed bytes as an incomplete prefix so negotiated redacted
        # executions omit them instead of treating thread termination as EOF.
        output.truncated = True
    finally:
        with contextlib.suppress(OSError):
            pipe.close()


def _close_settled_pipes(pipes: list[tuple[Any, threading.Thread]]) -> None:
    """Close each pipe whose thread has ended or never started.

    Closing a pipe another thread is reading would wait for that read, so a
    running thread's pipe is left to the thread.
    """
    for pipe, thread in pipes:
        if not thread.is_alive():
            with contextlib.suppress(OSError):
                pipe.close()


def _join_output_readers(
    readers: list[tuple[threading.Thread, _LimitedBuffer]],
    *,
    timeout_s: float,
) -> None:
    for reader, output in readers:
        reader.join(timeout=timeout_s)
        if reader.is_alive():
            # A descendant can retain the pipe after the command's direct
            # process exits. The bytes observed so far are only a prefix, even
            # when they fit within the configured buffer.
            output.truncated = True


def _feed_stdin(pipe: Any, content: bytes) -> None:
    if pipe is None:
        return
    try:
        pipe.write(content)
    except BrokenPipeError:
        pass
    finally:
        with contextlib.suppress(OSError):
            pipe.close()


def _drain_interactive(pipe: Any, streams: _InteractiveStreams) -> None:
    if pipe is None:
        return
    try:
        while True:
            chunk = pipe.read1(READ_CHUNK_BYTES)
            if not chunk:
                return
            streams.add_stdout(chunk)
    except (OSError, ValueError):
        return
    finally:
        with contextlib.suppress(OSError):
            pipe.close()


def _stat_fields(pid: int, *, proc_root: str = "/proc") -> list[str] | None:
    """The fields of ``/proc/PID/stat`` after the command name, from the state on, or None
    once the process is gone. Field N of proc(5) is at index N - 3."""
    try:
        raw = Path(proc_root, str(pid), "stat").read_text(encoding="ascii", errors="replace")
    except OSError:
        return None
    # The command name is parenthesized and may itself contain spaces or ")".
    return raw[raw.rfind(")") + 2 :].split()


def _proc_stat(pid: int, *, proc_root: str = "/proc") -> tuple[str, int, str] | None:
    """Return (state, parent pid, start time) for ``pid``, or None once it is gone."""
    fields = _stat_fields(pid, proc_root=proc_root)
    if fields is None or len(fields) < 20:
        return None
    return fields[0], int(fields[1]), fields[19]


def _child_pids(parent: int, *, proc_root: str = "/proc") -> list[int]:
    children = []
    with contextlib.suppress(OSError):
        for entry in os.listdir(proc_root):
            if entry.isdigit():
                stat = _proc_stat(int(entry), proc_root=proc_root)
                if stat is not None and stat[1] == parent:
                    children.append(int(entry))
    return children


def _await_namespace_init(
    process: subprocess.Popen[bytes],
    *,
    timeout_s: float = _INTERACTIVE_START_TIMEOUT_SECONDS,
    proc_root: str = "/proc",
) -> tuple[int, str] | None:
    """Find the namespace init that ``unshare --fork`` starts, with its start time.

    The start time guards against PID reuse when the init is later checked.
    """
    deadline = time.monotonic() + timeout_s
    while process.poll() is None:
        for child in _child_pids(process.pid, proc_root=proc_root):
            stat = _proc_stat(child, proc_root=proc_root)
            if stat is not None:
                return child, stat[2]
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.005)
    return None


def _stop_interactive(record: _CommandRecord, process: subprocess.Popen[bytes]) -> None:
    """Stop an interactive command's whole tree.

    In a PID namespace, killing the namespace init makes the kernel kill every
    other process in it, and ``unshare`` exits only after reaping the init, so
    its exit proves the tree is gone. ``unshare`` itself is not signalled while
    its init is known: killing it first would only start that teardown
    asynchronously. A command without a namespace falls back to its process group.
    """
    if record.process_tree != "pid_namespace":
        _stop_process_group(process)
        return
    if record.namespace_init is None and process.poll() is None:
        record.namespace_init = _await_namespace_init(process, timeout_s=0.5)
    if record.namespace_init is None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
        return
    pid, started = record.namespace_init
    stat = _proc_stat(pid)
    if stat is not None and stat[2] == started:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)


def _process_tree_stopped(
    record: _CommandRecord, *, timeout_s: float, proc_root: str = "/proc"
) -> bool:
    """Confirm that an exited command left no descendant running.

    Only a PID namespace gives that proof: once its init has exited (it is gone
    or a zombie), the kernel has already killed and reaped every other member.
    A process group cannot prove it, because descendants may leave the group.
    """
    if record.process_tree != "pid_namespace":
        return False
    if record.namespace_init is None:
        process = record.process
        # unshare reaps its init before exiting, unless something killed unshare.
        return process is not None and process.returncode is not None and process.returncode >= 0
    pid, started = record.namespace_init
    deadline = time.monotonic() + timeout_s
    while True:
        stat = _proc_stat(pid, proc_root=proc_root)
        if stat is None or stat[2] != started or stat[0] in {"Z", "X"}:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)


def _stop_process_group(process: subprocess.Popen[bytes]) -> None:
    process_group_id = process.pid
    if not _process_group_exists(process_group_id):
        return
    try:
        os.killpg(process_group_id, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline:
        if not _process_group_exists(process_group_id):
            return
        time.sleep(0.01)
    # macOS can report EPERM for a just-disappeared process group; a live group
    # created by this supervisor has our uid, so a real descendant remains
    # signalable here.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process_group_id, signal.SIGKILL)


def _process_group_exists(process_group_id: int) -> bool:
    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _result(
    command_id: str,
    *,
    state: str,
    exit_code: int,
    stdout: _LimitedBuffer,
    stderr: _LimitedBuffer,
    timed_out: bool,
    cancelled: bool,
    omit_truncated_output: bool,
    error: BaseException | None = None,
    cancel_reason: str | None = None,
    ended_by: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "command_id": command_id,
        "state": state,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "cancelled": cancelled,
        "stdout_base64": (
            ""
            if omit_truncated_output and stdout.truncated
            else base64.b64encode(stdout.kept()).decode("ascii")
        ),
        "stderr_base64": (
            ""
            if omit_truncated_output and stderr.truncated
            else base64.b64encode(stderr.kept()).decode("ascii")
        ),
        "stdout_bytes": stdout.total_bytes,
        "stderr_bytes": stderr.total_bytes,
        "stdout_truncated": stdout.truncated,
        "stderr_truncated": stderr.truncated,
    }
    if error is not None:
        result["error_type"] = type(error).__name__
    if cancel_reason is not None:
        result["cancel_reason"] = cancel_reason
    if ended_by is not None:
        result["ended_by"] = ended_by
    return result


def _interactive_result(
    record: _CommandRecord,
    *,
    state: str,
    exit_code: int,
    timed_out: bool,
    stopped: bool,
    stdout_bytes: int = 0,
    stderr_bytes: int = 0,
    error: BaseException | None = None,
) -> dict[str, Any]:
    """Terminal state of an interactive command; its output was already streamed."""
    result: dict[str, Any] = {
        "command_id": record.command_id,
        "state": state,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "cancelled": state == "cancelled",
        "stdout_base64": "",
        "stderr_base64": "",
        "stdout_bytes": stdout_bytes,
        "stderr_bytes": stderr_bytes,
        "stdout_truncated": False,
        "stderr_truncated": False,
        "interactive": True,
        "process_tree": record.process_tree,
        "process_tree_stopped": stopped,
    }
    if error is not None:
        result["error_type"] = type(error).__name__
    if state == "cancelled" and record.cancel_reason is not None:
        result["cancel_reason"] = record.cancel_reason
    if record.ended_by is not None:
        result["ended_by"] = record.ended_by
    return result


def _require_carried_owner(record: _CommandRecord, owner_generation: int | None) -> None:
    """Refuse anyone but its current owner a carried command; others keep the open rules.

    Called with the record's lock held, the lock ``carry`` moves it under, so a
    stale owner's cancel or release either lands before the carry-over (and the
    command is not carried) or is refused after it.
    """

    if record.carried and owner_generation != record.owner_generation:
        raise OwnerSupersededError("command owner is not the current MicroVM owner")


def _cancelled_result(command_id: str) -> dict[str, Any]:
    # Nothing was ever spawned for this command, so no process tree remains.
    return {
        "command_id": command_id,
        "state": "cancelled",
        "exit_code": -1,
        "timed_out": False,
        "cancelled": True,
        "stdout_base64": "",
        "stderr_base64": "",
        "stdout_bytes": 0,
        "stderr_bytes": 0,
        "stdout_truncated": False,
        "stderr_truncated": False,
        "process_tree_stopped": True,
    }


def _command_id(value: object) -> str:
    identifier = _nonblank_string(value, "command_id")
    if len(identifier.encode("utf-8")) > 256 or any(char in identifier for char in "/\\"):
        raise CommandRequestError("command_id is invalid")
    return identifier


def _nonblank_string(value: object, field_name: str) -> str:
    if type(value) is not str or not value.strip():
        raise CommandRequestError(f"{field_name} must be a non-empty string")
    return value


def _string(value: object, field_name: str) -> str:
    if type(value) is not str:
        raise CommandRequestError(f"{field_name} must be a string")
    return value


def _boolean(value: object, field_name: str) -> bool:
    if type(value) is not bool:
        raise CommandRequestError(f"{field_name} must be a boolean")
    return value
