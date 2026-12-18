from __future__ import annotations

import asyncio
import base64
import contextlib
import datetime as _dt
import hashlib
import logging
import os
import secrets
import select
import selectors
import shutil
import socket
import ssl
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from http import HTTPStatus
from ipaddress import IPv4Address, IPv6Address, ip_address
from urllib.parse import urlsplit

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from cayu.egress import agent_broker as _agent_broker
from cayu.egress.broker import (
    CAYU_EGRESS_ERROR_HEADER,
    CapturedRequest,
    CapturedResponse,
    EgressResponseBuffer,
    TransparentEgressBroker,
    _ConnectDestinationAdmission,
    _ResponseStreamChannel,
)
from cayu.egress.destinations import normalize_egress_hostname

_ONE_DAY = _dt.timedelta(days=1)
_CA_VALIDITY = _dt.timedelta(days=825)
_LEAF_VALIDITY = _dt.timedelta(days=365)
# Request bodies are buffered for credential substitution; sized for package
# uploads and git pushes.
_MAX_REQUEST_BYTES = 128 * 1024 * 1024
_MAX_REQUEST_HEAD_BYTES = 64 * 1024
_MAX_REQUEST_LINE_BYTES = 8 * 1024
_MAX_HEADER_LINE_BYTES = 8 * 1024
_MAX_HEADER_COUNT = 100
_REQUEST_HEAD_TIMEOUT_S = 10.0
_REQUEST_BODY_TIMEOUT_S = 300.0
_TLS_HANDSHAKE_TIMEOUT_S = 10.0
_SOCKET_POLL_INTERVAL_S = 0.1
# Connections one proxy serves at once; each holds a worker thread while open.
# One more is refused. Package managers and browsers open many in parallel.
DEFAULT_EGRESS_PROXY_MAX_CONNECTIONS = 64
MAX_EGRESS_PROXY_MAX_CONNECTIONS = 512
_MAX_CERTIFICATE_CACHE_ENTRIES = 128
_CERTIFICATE_CACHE_TTL_S = 15 * 60.0
_CERTIFICATE_GENERATION_WAIT_S = 5.0
_BROKER_TIMEOUT_S = 60.0
# Forwarded requests wait for the broker's own upstream deadline plus this margin.
_BROKER_RESPONSE_MARGIN_S = 30.0
_TRANSPORT_TUNNEL_TARGET = "cayu-transport.invalid:443"
# The agent broker relay reads at most one TLS record's plaintext at a time
# (2**14 bytes, RFC 8446 section 5.1), which is all one SSL read returns.
_TLS_MAX_RECORD_PLAINTEXT_BYTES = 2**14
_AGENT_BROKER_PREAMBLE_UNIQUE_HEADERS = frozenset(
    {"proxy-authorization", _agent_broker.AGENT_BROKER_UPSTREAM_HEADER.lower()}
)
_PLAIN_HTTP_DENIAL_RESPONSE = (
    "HTTP/1.1 403 Forbidden\r\n"
    f"{CAYU_EGRESS_ERROR_HEADER}: destination_denied\r\n"
    "Content-Length: 0\r\n"
    "Connection: close\r\n"
    "\r\n"
).encode("ascii")
_CONNECT_DENIAL_RESPONSE = (
    "HTTP/1.1 403 Forbidden\r\n"
    f"{CAYU_EGRESS_ERROR_HEADER}: destination_denied\r\n"
    "Content-Length: 0\r\n"
    "Connection: close\r\n"
    "\r\n"
).encode("ascii")
_CAPACITY_EXHAUSTED_RESPONSE = (
    "HTTP/1.1 503 Service Unavailable\r\n"
    f"{CAYU_EGRESS_ERROR_HEADER}: proxy_capacity_exhausted\r\n"
    "Content-Length: 0\r\n"
    "Connection: close\r\n"
    "\r\n"
).encode("ascii")
_logger = logging.getLogger(__name__)


class _ProxyProtocolError(ValueError):
    """A fixed-diagnostic protocol rejection with no caller input attached."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


class _CertificateCapacityError(RuntimeError):
    pass


@dataclass(frozen=True)
class _CombinedStopSignal:
    first: threading.Event
    second: threading.Event

    def is_set(self) -> bool:
        return self.first.is_set() or self.second.is_set()


@dataclass(frozen=True)
class _CertificateCacheEntry:
    context: ssl.SSLContext
    expires_at: float


class SessionCertificateAuthority:
    """Per-session CA that mints leaf certs for TLS interception.

    The sandbox is configured to trust ``ca_cert_pem()``; the proxy presents a
    freshly-minted leaf for whatever host the sandbox connects to, so unmodified
    HTTPS clients complete the handshake without app changes. The CA lives only
    for the session and is discarded on ``close()``.
    """

    def __init__(self) -> None:
        self._key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self._cert = self._build_ca_cert()
        self._contexts: OrderedDict[str, _CertificateCacheEntry] = OrderedDict()
        self._tempdir = tempfile.mkdtemp(prefix="cayu-egress-ca-")
        self._lock = threading.Lock()
        self._closed = False
        self._cleanup_complete = False

    def ca_cert_pem(self) -> bytes:
        return self._cert.public_bytes(serialization.Encoding.PEM)

    def server_ssl_context(
        self,
        host: str,
        *,
        stop: threading.Event | _CombinedStopSignal | None = None,
    ) -> ssl.SSLContext:
        deadline = time.monotonic() + _CERTIFICATE_GENERATION_WAIT_S
        while True:
            if stop is not None and stop.is_set():
                raise _CertificateCapacityError("Certificate generation was stopped.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _CertificateCapacityError("Certificate generation capacity is exhausted.")
            if self._lock.acquire(timeout=min(_SOCKET_POLL_INTERVAL_S, remaining)):
                break
        try:
            if self._closed:
                raise _CertificateCapacityError("Certificate authority is closed.")
            if stop is not None and stop.is_set():
                raise _CertificateCapacityError("Certificate generation was stopped.")
            now = time.monotonic()
            self._prune_expired_contexts(now)
            cached = self._contexts.pop(host, None)
            if cached is not None:
                self._contexts[host] = cached
                return cached.context
            context = self._build_leaf_context(host)
            if stop is not None and stop.is_set():
                raise _CertificateCapacityError("Certificate generation was stopped.")
            while len(self._contexts) >= _MAX_CERTIFICATE_CACHE_ENTRIES:
                self._contexts.popitem(last=False)
            self._contexts[host] = _CertificateCacheEntry(
                context=context,
                expires_at=now + _CERTIFICATE_CACHE_TTL_S,
            )
            return context
        finally:
            self._lock.release()

    def close(self) -> None:
        with self._lock:
            if self._cleanup_complete:
                return
            self._closed = True
            self._contexts.clear()
            with contextlib.suppress(FileNotFoundError):
                shutil.rmtree(self._tempdir)
            self._cleanup_complete = True

    def _prune_expired_contexts(self, now: float) -> None:
        expired = [host for host, entry in self._contexts.items() if entry.expires_at <= now]
        for host in expired:
            self._contexts.pop(host, None)

    def _now(self) -> _dt.datetime:
        return _dt.datetime.now(_dt.UTC)

    def _build_ca_cert(self) -> x509.Certificate:
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Cayu Egress Session CA")])
        now = self._now()
        public_key = self._key.public_key()
        return (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(public_key)
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - _ONE_DAY)
            .not_valid_after(now + _CA_VALIDITY)
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(public_key), critical=False)
            .add_extension(
                x509.KeyUsage(
                    digital_signature=True,
                    key_cert_sign=True,
                    crl_sign=True,
                    key_encipherment=False,
                    content_commitment=False,
                    data_encipherment=False,
                    key_agreement=False,
                    encipher_only=False,
                    decipher_only=False,
                ),
                critical=True,
            )
            .sign(self._key, hashes.SHA256())
        )

    def _build_leaf_context(self, host: str) -> ssl.SSLContext:
        leaf_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        now = self._now()
        cert = (
            x509.CertificateBuilder()
            .subject_name(
                x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, _leaf_common_name(host))])
            )
            .issuer_name(self._cert.subject)
            .public_key(leaf_key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - _ONE_DAY)
            .not_valid_after(now + _LEAF_VALIDITY)
            .add_extension(x509.SubjectAlternativeName([x509.DNSName(host)]), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(
                x509.SubjectKeyIdentifier.from_public_key(leaf_key.public_key()), critical=False
            )
            .add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(self._key.public_key()),
                critical=False,
            )
            .sign(self._key, hashes.SHA256())
        )
        file_stem = _leaf_file_stem(host)
        certfile = os.path.join(self._tempdir, f"{file_stem}.cert.pem")
        keyfile = os.path.join(self._tempdir, f"{file_stem}.key.pem")
        try:
            _write_private(certfile, cert.public_bytes(serialization.Encoding.PEM))
            _write_private(
                keyfile,
                leaf_key.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.TraditionalOpenSSL,
                    serialization.NoEncryption(),
                ),
            )
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(certfile, keyfile)
            return context
        finally:
            with contextlib.suppress(OSError):
                os.unlink(certfile)
            with contextlib.suppress(OSError):
                os.unlink(keyfile)


# RFC 5280's upper bound for a common name (ub-common-name), which cryptography enforces.
_MAX_COMMON_NAME_CHARS = 64


def _leaf_common_name(host: str) -> str:
    """Return a subject common name for a leaf whose SAN carries ``host``.

    Clients match the DNS subject alternative name, not the common name, when a SAN is
    present (RFC 6125, section 6.4.4), so the common name only labels the certificate.
    A host over RFC 5280's bound is labelled with its first DNS label, which is at most
    63 octets (RFC 1035) and so always fits.
    """

    if len(host) <= _MAX_COMMON_NAME_CHARS:
        return host
    return host.split(".", 1)[0][:_MAX_COMMON_NAME_CHARS]


def _leaf_file_stem(host: str) -> str:
    """Return a path-safe cache filename stem for an untrusted CONNECT host."""
    return hashlib.sha256(host.encode("utf-8", "surrogatepass")).hexdigest()


def _validated_connect_target(target: str) -> tuple[str, int]:
    try:
        split = urlsplit(f"//{target}")
        port = split.port
    except ValueError as exc:
        raise ValueError("CONNECT target has an invalid port.") from exc
    host = split.hostname
    if (
        host is None
        or split.username is not None
        or split.password is not None
        or split.path
        or split.query
        or split.fragment
        or port != 443
    ):
        raise ValueError("CONNECT target must be a hostname on port 443.")
    return normalize_egress_hostname(host, field_name="CONNECT target"), port


def validate_egress_proxy_max_connections(value: object, name: str) -> int:
    """Return a valid proxy connection-slot count."""

    if type(value) is not int:
        raise TypeError(f"{name} must be an integer.")
    if not 1 <= value <= MAX_EGRESS_PROXY_MAX_CONNECTIONS:
        raise ValueError(f"{name} must be between 1 and {MAX_EGRESS_PROXY_MAX_CONNECTIONS}.")
    return value


class TransparentEgressProxyServer:
    """A threaded HTTP CONNECT proxy that terminates TLS and calls the broker.

    Runs blocking socket work on worker threads and bridges each captured
    request to the async ``broker.handle_request`` on the provided event loop,
    so the broker's async vault/upstream code runs on the main loop while the
    proxy handles raw sockets. Direct-egress blocking is the runner adapter's
    job; this server only captures and forwards what reaches it.
    """

    def __init__(
        self,
        broker: TransparentEgressBroker,
        *,
        loop: asyncio.AbstractEventLoop,
        authority: SessionCertificateAuthority | None = None,
        host: str | Sequence[str] = "127.0.0.1",
        port: int = 0,
        max_workers: int = DEFAULT_EGRESS_PROXY_MAX_CONNECTIONS,
        transport_auth_token: bytes | None = None,
        owns_authority: bool = True,
        agent_broker_listener: bool = False,
    ) -> None:
        max_workers = validate_egress_proxy_max_connections(max_workers, "max_workers")
        listen_hosts = (host,) if isinstance(host, str) else tuple(host)
        if not listen_hosts or any(not item.strip() for item in listen_hosts):
            raise ValueError("Egress proxy listen hosts must be nonblank.")
        if len(set(listen_hosts)) != len(listen_hosts):
            raise ValueError("Egress proxy listen hosts must be unique.")
        if transport_auth_token is not None:
            if type(transport_auth_token) is not bytes:
                raise TypeError("Egress proxy transport authentication token must be bytes.")
            if not transport_auth_token:
                raise ValueError("Egress proxy transport authentication token must be nonempty.")
        if type(owns_authority) is not bool:
            raise TypeError("owns_authority must be a bool.")
        if type(agent_broker_listener) is not bool:
            raise TypeError("agent_broker_listener must be a bool.")
        if agent_broker_listener and (transport_auth_token is None or len(listen_hosts) != 1):
            raise ValueError(
                "An agent broker listener needs a transport token and one listen address."
            )
        if authority is None and not owns_authority:
            raise ValueError("A non-owning proxy server requires an existing authority.")
        self._broker = broker
        self._loop = loop
        self._authority = authority or SessionCertificateAuthority()
        self._owns_authority = owns_authority
        self._hosts = listen_hosts
        self._port = port
        self._transport_auth_token = transport_auth_token
        self._sockets: list[socket.socket] = []
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._max_workers = max_workers
        # Open connections and how many may be open at once; a new connection over the
        # limit is refused. Guarded by ``_slots_lock``.
        self._slots_lock = threading.Lock()
        self._open_connections = 0
        self._connection_limit = max_workers
        self._accept_threads: list[threading.Thread] = []
        self._stop = threading.Event()
        self._connections: set[socket.socket] = set()
        self._connections_lock = threading.Lock()
        self._allowed_peer: IPv4Address | IPv6Address | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._agent_broker_listener = agent_broker_listener
        self._authenticated_transports = 0

    @property
    def is_serving(self) -> bool:
        """Whether the listener is started and not closed."""

        return bool(self._sockets) and not self._stop.is_set()

    @property
    def authenticated_transports(self) -> int:
        """How many connections have presented this listener's transport token."""

        with self._connections_lock:
            return self._authenticated_transports

    @property
    def authority(self) -> SessionCertificateAuthority:
        return self._authority

    @property
    def connection_limit(self) -> int:
        """How many connections this proxy serves at once; one more is refused."""

        with self._slots_lock:
            return self._connection_limit

    def limit_connections(self, limit: int) -> None:
        """Serve at most ``limit`` connections at once from now on, up to ``max_workers``.

        Connections already open stay open; while more are open than the new limit,
        each new one is refused as over the limit.
        """

        limit = validate_egress_proxy_max_connections(limit, "limit")
        if limit > self._max_workers:
            raise ValueError(
                f"limit must be at most this proxy's max_workers ({self._max_workers})."
            )
        with self._slots_lock:
            self._connection_limit = limit

    def _take_connection_slot(self) -> bool:
        with self._slots_lock:
            if self._open_connections >= self._connection_limit:
                return False
            self._open_connections += 1
            return True

    def _release_connection_slot(self) -> None:
        with self._slots_lock:
            self._open_connections -= 1

    @property
    def port(self) -> int:
        if not self._sockets:
            raise RuntimeError("Proxy server is not started.")
        return self._sockets[0].getsockname()[1]

    def restrict_peer(self, address: str) -> None:
        """Serve only connections whose source address is ``address`` from now on.

        New connections from any other source are closed before a byte is read
        from or written to them, and ones already accepted from elsewhere are
        interrupted. The restriction is
        set once: a second call with a different address raises. It is
        defence in depth beside ``transport_auth_token``, never a replacement:
        sandbox addresses such as pod IPs are reused.
        """

        try:
            allowed = _peer_address(address)
        except ValueError as exc:
            raise ValueError("Egress proxy peer must be an IP address literal.") from exc
        with self._connections_lock:
            if self._allowed_peer is not None and self._allowed_peer != allowed:
                raise RuntimeError("Egress proxy peer restriction is already set.")
            self._allowed_peer = allowed
            foreign = tuple(
                connection for connection in self._connections if not self._peer_allowed(connection)
            )
        for connection in foreign:
            _interrupt(connection)

    def _peer_allowed(self, connection: socket.socket) -> bool:
        allowed = self._allowed_peer
        if allowed is None:
            return True
        try:
            return _peer_address(connection.getpeername()[0]) == allowed
        except (OSError, ValueError, IndexError):
            return False

    async def start(self) -> int:
        listeners: list[socket.socket] = []
        port = self._port
        try:
            for host in self._hosts:
                listener = self._open_listener(host, port)
                listeners.append(listener)
                if port == 0:
                    port = listener.getsockname()[1]
        except BaseException:
            for listener in listeners:
                listener.close()
            raise

        self._sockets = listeners
        self._accept_threads = [
            threading.Thread(target=self._accept_loop, args=(listener,), daemon=True)
            for listener in listeners
        ]
        for thread in self._accept_threads:
            thread.start()
        return self.port

    async def close(self) -> None:
        retry_incomplete = False
        if self._close_task is not None and self._close_task.done():
            try:
                retry_incomplete = self._close_task.exception() is not None
            except asyncio.CancelledError:
                retry_incomplete = True
        if self._close_task is None or retry_incomplete:
            self._close_task = asyncio.create_task(self._close_owned_resources())
        await asyncio.shield(self._close_task)

    async def _close_owned_resources(self) -> None:
        self._stop.set()
        for listener in self._sockets:
            listener.close()
        self._sockets = []
        with self._connections_lock:
            connections = tuple(self._connections)
        for connection in connections:
            _interrupt(connection)
        errors: list[BaseException] = []
        try:
            if self._accept_threads:
                try:
                    await asyncio.gather(
                        *(asyncio.to_thread(thread.join, 5.0) for thread in self._accept_threads)
                    )
                except BaseException as exc:
                    errors.append(exc)
                self._accept_threads = []
            try:
                # Every submitted handler already owns one bounded connection
                # slot and its socket is tracked above. Let queued handlers enter
                # ``_safe_handle`` so that ownership is released by the same
                # exactly-once cleanup path as handlers that already started.
                await asyncio.to_thread(self._executor.shutdown, wait=True, cancel_futures=False)
            except BaseException as exc:
                errors.append(exc)
            try:
                await self._broker.settle_active_operations()
            except BaseException as exc:
                errors.append(exc)
        finally:
            for connection in connections:
                with contextlib.suppress(OSError):
                    connection.close()
            if self._owns_authority:
                try:
                    self._authority.close()
                except BaseException as exc:
                    errors.append(exc)
                else:
                    self._owns_authority = False
        if errors:
            raise BaseExceptionGroup("Egress proxy shutdown was incomplete.", errors)

    def adopt_authority_ownership(self, authority: SessionCertificateAuthority) -> None:
        """Take teardown ownership during an atomic fresh-path handoff."""

        if authority is not self._authority:
            raise ValueError("Proxy authority ownership can only transfer to the same CA.")
        if self._owns_authority:
            raise RuntimeError("Proxy server already owns its certificate authority.")
        self._owns_authority = True

    def relinquish_authority_ownership(self, authority: SessionCertificateAuthority) -> None:
        """Relinquish teardown ownership after a replacement server takes it."""

        if authority is not self._authority:
            raise ValueError("Proxy authority ownership can only transfer for the same CA.")
        if not self._owns_authority:
            raise RuntimeError("Proxy server does not own its certificate authority.")
        self._owns_authority = False

    @staticmethod
    def _open_listener(host: str, port: int) -> socket.socket:
        addresses = socket.getaddrinfo(
            host,
            port,
            type=socket.SOCK_STREAM,
            flags=socket.AI_PASSIVE,
        )
        if not addresses:
            raise OSError(f"No listen address resolved for {host!r}.")
        family, sock_type, protocol, _, address = addresses[0]
        listener = socket.socket(family, sock_type, protocol)
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if family == socket.AF_INET6:
                listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            listener.bind(address)
            listener.listen(128)
            listener.settimeout(0.5)
        except BaseException:
            listener.close()
            raise
        return listener

    def _accept_loop(self, listener: socket.socket) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            if not self._peer_allowed(conn):
                with contextlib.suppress(OSError):
                    conn.close()
                continue
            if not self._take_connection_slot():
                # An agent broker listener answers nothing before TLS and the token
                # check, so its operator is told instead.
                if self._agent_broker_listener:
                    _log_agent_broker_refusal("connection_limit", limit=self.connection_limit)
                with contextlib.suppress(Exception):
                    if not self._agent_broker_listener:
                        _send_all(
                            conn,
                            _CAPACITY_EXHAUSTED_RESPONSE,
                            stop=self._stop,
                            timeout_s=_SOCKET_POLL_INTERVAL_S,
                        )
                with contextlib.suppress(OSError):
                    conn.close()
                continue
            with self._connections_lock:
                if self._stop.is_set():
                    should_close = True
                    foreign = False
                else:
                    # Checked again under the lock, so a restriction set after the
                    # first check still closes this connection.
                    foreign = not self._peer_allowed(conn)
                    if not foreign:
                        self._connections.add(conn)
                    should_close = False
            if should_close or foreign:
                with contextlib.suppress(OSError):
                    conn.close()
                self._release_connection_slot()
                if should_close:
                    break
                continue
            try:
                self._executor.submit(self._safe_handle, conn)
            except BaseException:
                with self._connections_lock:
                    self._connections.discard(conn)
                with contextlib.suppress(OSError):
                    conn.close()
                self._release_connection_slot()
                if self._stop.is_set():
                    break
                raise

    def _safe_handle(self, conn: socket.socket) -> None:
        try:
            if self._agent_broker_listener:
                self._handle_agent_broker_connection(conn)
            else:
                self._handle_connection(conn)
        except _ProxyProtocolError as exc:
            if self._agent_broker_listener:
                return
            _send_protocol_rejection(conn, exc, stop=self._stop)
        except Exception:
            # A single malformed connection must never take down the proxy.
            pass
        finally:
            with self._connections_lock:
                self._connections.discard(conn)
            with contextlib.suppress(OSError):
                conn.close()
            self._release_connection_slot()

    def _replace_tracked_connection(
        self,
        previous: socket.socket,
        replacement: socket.socket,
    ) -> bool:
        """Atomically transfer shutdown ownership after TLS consumes a raw socket."""

        with self._connections_lock:
            if self._stop.is_set() or previous not in self._connections:
                accepted = False
            else:
                self._connections.remove(previous)
                self._connections.add(replacement)
                accepted = True
        if not accepted:
            _shutdown(replacement)
        return accepted

    def _discard_tracked_connection(self, connection: socket.socket) -> None:
        with self._connections_lock:
            self._connections.discard(connection)

    def _handle_agent_broker_connection(self, conn: socket.socket) -> None:
        """Serve one connection from Cayu Cloud's sandbox proxy.

        TLS for ``AGENT_BROKER_LISTENER_NAME`` from the session CA comes first,
        then the transport preamble with this listener's token and the session's
        upstream entry. Each is bounded as on every other listener: the handshake
        by ``_TLS_HANDSHAKE_TIMEOUT_S``, the preamble by ``_read_head``'s time and
        size limits. Until both pass nothing is answered: any failure closes the
        connection, and is logged with the limit or check that refused it. The
        sandbox's CONNECT then runs inside that TLS as on a plain connection.
        """

        context = self._authority.server_ssl_context(
            _agent_broker.AGENT_BROKER_LISTENER_NAME, stop=self._stop
        )
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        outer = context.wrap_socket(conn, server_side=True, do_handshake_on_connect=False)
        if not self._replace_tracked_connection(conn, outer):
            return
        try:
            try:
                _complete_tls_handshake(outer, stop=self._stop, timeout_s=_TLS_HANDSHAKE_TIMEOUT_S)
            except _ProxyProtocolError as exc:
                _log_agent_broker_refusal(exc.error_code)
                return
            except OSError:
                _log_agent_broker_refusal("tls_handshake_failed")
                return
            try:
                request_line, headers = _read_head(
                    outer,
                    stop=self._stop,
                    timeout_s=_REQUEST_HEAD_TIMEOUT_S,
                    unique=_AGENT_BROKER_PREAMBLE_UNIQUE_HEADERS,
                )
            except _ProxyProtocolError as exc:
                _log_agent_broker_refusal(exc.error_code)
                return
            except OSError:
                _log_agent_broker_refusal("preamble_read_failed")
                return
            route = self._agent_broker_route(request_line, headers)
            if route is None:
                if request_line:
                    _log_agent_broker_refusal("preamble_not_authenticated")
                return
            with self._connections_lock:
                self._authenticated_transports += 1
            _send_all(outer, b"HTTP/1.1 200 Connection Established\r\n\r\n", stop=self._stop)
            self._serve_agent_broker_tunnel(outer, route)
        finally:
            self._discard_tracked_connection(outer)
            _shutdown(outer)

    def _agent_broker_route(
        self,
        request_line: bytes,
        headers: dict[str, str],
    ) -> _agent_broker.AgentBrokerRoute | None:
        """The upstream route an authenticated preamble names, or None."""

        if not request_line or not self._transport_is_authenticated(request_line, headers):
            return None
        named = [
            value
            for key, value in headers.items()
            if key.lower() == _agent_broker.AGENT_BROKER_UPSTREAM_HEADER.lower()
        ]
        if len(named) != 1:
            return None
        assert self._transport_auth_token is not None
        try:
            return _agent_broker.AgentBrokerRoute.from_preamble(
                named[0],
                token=self._transport_auth_token,
                local_address=self._hosts[0],
            )
        except ValueError:
            return None

    def _serve_agent_broker_tunnel(
        self,
        outer: ssl.SSLSocket,
        route: _agent_broker.AgentBrokerRoute,
    ) -> None:
        """Serve the CONNECT inside an authenticated connection's TLS.

        A relay thread carries bytes between the TLS connection and one end of a
        socket pair, so the other end is served exactly as a plain connection,
        with the inner TLS the sandbox asked for. A connection that ends after
        the preamble (Cloud's probe) ends quietly.
        """

        relay_end, inner = socket.socketpair()
        with self._connections_lock:
            accepted = not self._stop.is_set()
            if accepted:
                self._connections.add(inner)
        if not accepted:
            relay_end.close()
            inner.close()
            return
        relay = threading.Thread(
            target=_relay_tunnel, args=(outer, relay_end, self._stop), daemon=True
        )
        relay.start()
        try:
            request_line, _headers = _read_head(
                inner, stop=self._stop, timeout_s=_REQUEST_HEAD_TIMEOUT_S
            )
            if not request_line:
                return
            method, target, _ = _parse_request_line(request_line)
            if method.upper() == "CONNECT":
                self._handle_connect(inner, target, route=route)
            else:
                _send_all(inner, _PLAIN_HTTP_DENIAL_RESPONSE, stop=self._stop)
        except _ProxyProtocolError as exc:
            _send_protocol_rejection(inner, exc, stop=self._stop)
        finally:
            self._discard_tracked_connection(inner)
            _shutdown(inner)
            # The relay ends once it has passed on what the handler wrote and read
            # its end: each of its waits is a poll of the stop signal, and each
            # write is bounded by _REQUEST_BODY_TIMEOUT_S, as on other listeners.
            relay.join()
            relay_end.close()

    def _handle_connection(self, conn: socket.socket) -> None:
        if self._transport_auth_token is not None:
            request_line, headers = _read_head(conn, stop=self._stop)
            if not self._transport_is_authenticated(request_line, headers):
                _logger.debug("Rejected unauthenticated egress proxy transport connection.")
                return
            _logger.debug("Accepted authenticated egress proxy transport connection.")
            _send_all(
                conn,
                b"HTTP/1.1 200 Connection Established\r\n\r\n",
                stop=self._stop,
            )
        # Read the head WITHOUT over-reading: for CONNECT, any following bytes are
        # the tunneled TLS ClientHello and must stay in the socket for wrap_socket.
        request_line, _headers = _read_head(conn, stop=self._stop)
        if not request_line:
            return
        method, target, _ = _parse_request_line(request_line)
        if method.upper() == "CONNECT":
            self._handle_connect(conn, target)
        else:
            _send_all(conn, _PLAIN_HTTP_DENIAL_RESPONSE, stop=self._stop)

    def _transport_is_authenticated(
        self,
        request_line: bytes,
        headers: dict[str, str],
    ) -> bool:
        if self._transport_auth_token is None:
            return True
        try:
            method, target, _version = request_line.decode("latin-1").split(" ", 2)
        except ValueError:
            return False
        if method.upper() != "CONNECT" or target != _TRANSPORT_TUNNEL_TARGET:
            return False
        presented = next(
            (value for key, value in headers.items() if key.lower() == "proxy-authorization"),
            "",
        )
        encoded = base64.b64encode(b"cayu:" + self._transport_auth_token).decode("ascii")
        return secrets.compare_digest(presented, f"Basic {encoded}")

    def _handle_connect(
        self,
        conn: socket.socket,
        target: str,
        *,
        route: _agent_broker.AgentBrokerRoute | None = None,
    ) -> None:
        try:
            host, port = _validated_connect_target(target)
        except ValueError:
            _send_all(conn, _CONNECT_DENIAL_RESPONSE, stop=self._stop)
            return
        admission = self._begin_connect_destination_admission(host, port)
        if admission is None:
            _send_all(conn, _CONNECT_DENIAL_RESPONSE, stop=self._stop)
            return
        try:
            admission_stop = _CombinedStopSignal(self._stop, admission.revoked)
            try:
                context = self._authority.server_ssl_context(host, stop=admission_stop)
            except _CertificateCapacityError:
                response = (
                    _CONNECT_DENIAL_RESPONSE
                    if admission.revoked.is_set()
                    else _CAPACITY_EXHAUSTED_RESPONSE
                )
                _send_all(conn, response, stop=self._stop)
                return
            if admission.revoked.is_set() or not self._connect_destination_admission_is_active(
                admission
            ):
                _send_all(conn, _CONNECT_DENIAL_RESPONSE, stop=self._stop)
                return
            _send_all(
                conn,
                b"HTTP/1.1 200 Connection Established\r\n\r\n",
                stop=self._stop,
            )
        finally:
            self._end_connect_destination_admission(admission)
        tls = context.wrap_socket(conn, server_side=True, do_handshake_on_connect=False)
        if not self._replace_tracked_connection(conn, tls):
            return
        try:
            _complete_tls_handshake(tls, stop=self._stop)
            request_line, headers = _read_head(tls, stop=self._stop)
            if not request_line:
                return
            method, path, version = _parse_request_line(request_line)
            body = _read_body(tls, headers, stop=self._stop)
            target_path, target_query = _split_request_target(path)
            captured = CapturedRequest(
                method=method,
                host=host,
                path=target_path,
                protocol="https",
                port=port,
                query=target_query,
                headers=headers,
                body=body,
            )
            is_head = method.upper() == "HEAD"
            # Chunked framing lets a truncated stream be told apart from a
            # complete one, so only HTTP/1.1 responses that carry a body stream.
            response_stream = (
                _ResponseStreamChannel(self._loop)
                if version == "HTTP/1.1" and not is_head
                else None
            )
            response, response_buffers = self._call_broker(
                captured,
                client=tls,
                response_stream=response_stream,
                route=route,
            )
            if response is None:
                return
            try:
                response_head = _serialize_response_head(response, is_head=is_head)
                _send_all(tls, response_head, stop=self._stop)
                if not is_head:
                    # A HEAD response ends with its head (RFC 9110, section 9.3.2),
                    # including a broker denial that carries a JSON body.
                    _send_all(tls, response.body, stop=self._stop)
            finally:
                # The buffered body counted against the egress budget until here,
                # including when the write fails or times out.
                del response
                _release_response_buffers(response_buffers)
        except _ProxyProtocolError as exc:
            _send_protocol_rejection(tls, exc, stop=self._stop)
        finally:
            self._discard_tracked_connection(tls)
            _shutdown(tls)

    def _begin_connect_destination_admission(
        self,
        host: str,
        port: int,
    ) -> _ConnectDestinationAdmission | None:
        future = asyncio.run_coroutine_threadsafe(
            self._broker.begin_connect_destination_admission(host=host, port=port),
            self._loop,
        )
        waited = 0.0
        while waited < _BROKER_TIMEOUT_S:
            if self._stop.is_set():
                self._settle_aborted_connect_admission(future)
                raise RuntimeError("Egress proxy is shutting down.")
            try:
                return future.result(timeout=0.25)
            except TimeoutError:
                waited += 0.25
            except Exception as exc:
                raise _ProxyProtocolError(
                    "proxy_unavailable",
                    "CONNECT admission failed.",
                ) from exc
        self._settle_aborted_connect_admission(future)
        raise _ProxyProtocolError("proxy_unavailable", "CONNECT admission timed out.")

    def _settle_aborted_connect_admission(
        self,
        future: Future[_ConnectDestinationAdmission | None],
    ) -> None:
        """Positively release an admission even if result delivery is delayed."""

        try:
            admission = future.result(timeout=_BROKER_TIMEOUT_S)
        except TimeoutError:
            future.add_done_callback(self._release_completed_connect_admission)
            return
        except Exception:
            return
        if admission is not None:
            self._end_connect_destination_admission(admission)

    def _release_completed_connect_admission(
        self,
        future: Future[_ConnectDestinationAdmission | None],
    ) -> None:
        """Schedule cleanup without blocking the broker event-loop callback thread."""

        try:
            admission = future.result()
        except Exception:
            return
        if admission is not None:
            asyncio.run_coroutine_threadsafe(
                self._broker.end_connect_destination_admission(admission),
                self._loop,
            )

    def _connect_destination_admission_is_active(
        self,
        admission: _ConnectDestinationAdmission,
    ) -> bool:
        future = asyncio.run_coroutine_threadsafe(
            self._broker.connect_destination_admission_is_active(admission),
            self._loop,
        )
        waited = 0.0
        while waited < _BROKER_TIMEOUT_S:
            if self._stop.is_set():
                future.cancel()
                raise RuntimeError("Egress proxy is shutting down.")
            try:
                return future.result(timeout=0.25)
            except TimeoutError:
                waited += 0.25
            except Exception as exc:
                raise _ProxyProtocolError(
                    "proxy_unavailable",
                    "CONNECT admission revalidation failed.",
                ) from exc
        future.cancel()
        raise _ProxyProtocolError("proxy_unavailable", "CONNECT admission timed out.")

    def _end_connect_destination_admission(
        self,
        admission: _ConnectDestinationAdmission,
    ) -> None:
        future = asyncio.run_coroutine_threadsafe(
            self._broker.end_connect_destination_admission(admission),
            self._loop,
        )
        try:
            future.result(timeout=_BROKER_TIMEOUT_S)
        except TimeoutError as exc:
            raise _ProxyProtocolError(
                "proxy_unavailable",
                "CONNECT admission release timed out.",
            ) from exc
        except Exception as exc:
            raise _ProxyProtocolError(
                "proxy_unavailable",
                "CONNECT admission release failed.",
            ) from exc

    def _call_broker(
        self,
        request: CapturedRequest,
        *,
        client: ssl.SSLSocket,
        response_stream: _ResponseStreamChannel | None = None,
        route: _agent_broker.AgentBrokerRoute | None = None,
    ) -> tuple[CapturedResponse | None, tuple[EgressResponseBuffer, ...]]:
        """Return the buffered response, or ``None`` after relaying a streamed one."""

        future, claim = _submit_broker_request(
            self._broker,
            request,
            self._loop,
            response_stream=response_stream,
            route=route,
        )
        if response_stream is not None:
            future.add_done_callback(lambda _future: response_stream.wake())
        # Poll so a concurrent close() (which sets _stop) aborts the wait quickly
        # instead of blocking the whole shutdown until the response deadline.
        response_timeout_s = max(
            _BROKER_TIMEOUT_S,
            getattr(self._broker, "upstream_total_timeout_s", 0.0) + _BROKER_RESPONSE_MARGIN_S,
        )
        deadline = time.monotonic() + response_timeout_s
        while time.monotonic() < deadline:
            if self._stop.is_set():
                _abandon_broker_request(
                    future, claim, response_stream, reason="proxy_shutting_down"
                )
                raise RuntimeError("Egress proxy is shutting down.")
            if _client_disconnected(client):
                _abandon_broker_request(future, claim, response_stream)
                raise _ProxyProtocolError(
                    "client_disconnected",
                    "Client disconnected before the broker response was available.",
                )
            if response_stream is not None and response_stream.started:
                self._relay_response_stream(
                    client,
                    response_stream,
                    future=future,
                    claim=claim,
                    deadline=deadline,
                )
                return None, ()
            try:
                if response_stream is not None:
                    if not future.done():
                        response_stream.wait(0.25)
                        continue
                    if response_stream.started:
                        # The broker started and finished the stream after the
                        # check above; relay it instead of the bare head.
                        continue
                try:
                    # Waiting for completion separately keeps an exception raised
                    # by the broker (including TimeoutError) distinct from a poll.
                    future.exception(timeout=0.25)
                except TimeoutError:
                    continue
                response = future.result()
                return response, claim.take()
            except Exception:
                self._loop.call_soon_threadsafe(
                    self._broker._record_proxy_failure, "proxy_broker_failed"
                )
                raise
        _abandon_broker_request(future, claim, response_stream, reason="proxy_broker_timeout")
        self._loop.call_soon_threadsafe(self._broker._record_proxy_failure, "proxy_broker_timeout")
        raise TimeoutError("Broker did not respond within the timeout.")

    def _relay_response_stream(
        self,
        client: ssl.SSLSocket,
        response_stream: _ResponseStreamChannel,
        *,
        future: Future[CapturedResponse],
        claim: _BrokerResponseClaim,
        deadline: float,
    ) -> None:
        """Write a streamed response to the client chunk by chunk as it arrives.

        A complete body ends with the terminal chunk. A body the broker stopped
        (byte limit, revoked authority, upstream failure) ends with the
        connection closing before that chunk, which HTTP clients report as an
        incomplete response.
        """

        abandon_reason = "client_disconnected"
        try:
            while True:
                if self._stop.is_set():
                    abandon_reason = "proxy_shutting_down"
                    raise RuntimeError("Egress proxy is shutting down.")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    abandon_reason = "proxy_broker_timeout"
                    self._loop.call_soon_threadsafe(
                        self._broker._record_proxy_failure, "proxy_broker_timeout"
                    )
                    raise TimeoutError("Broker did not finish the streamed response in time.")
                item = response_stream.get(min(0.25, remaining))
                if item is None:
                    if _client_disconnected(client):
                        raise _ProxyProtocolError(
                            "client_disconnected",
                            "Client disconnected during the streamed response.",
                        )
                    continue
                kind, payload = item
                if kind == "head":
                    assert isinstance(payload, CapturedResponse)
                    _send_all(
                        client, _serialize_response_head(payload, chunked=True), stop=self._stop
                    )
                elif kind == "data":
                    assert isinstance(payload, bytes)
                    frame = b"".join((b"%x\r\n" % len(payload), payload, b"\r\n"))
                    _send_all(client, frame, stop=self._stop)
                elif kind == "end":
                    _send_all(client, b"0\r\n\r\n", stop=self._stop)
                    return
                else:
                    return
        finally:
            # The broker finished (or is stopped here); either way the queued
            # chunks' reservation is released once nothing is left to write.
            _abandon_broker_request(future, claim, response_stream, reason=abandon_reason)


def _release_response_buffers(response_buffers: tuple[EgressResponseBuffer, ...]) -> None:
    for response_buffer in response_buffers:
        response_buffer.release()


class _BrokerResponseClaim:
    """Hand a response's buffer reservations to the worker, or release them.

    A ``run_coroutine_threadsafe`` future stays pending until the loop copies the
    task's result, so a worker can cancel it after the broker finished and the
    result is then dropped. The reservations therefore travel through this
    claim instead: the loop offers them before the coroutine returns, and
    whichever of offer and abandon comes second releases them.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._abandoned = False
        self._taken = False
        self._buffers: tuple[EgressResponseBuffer, ...] = ()

    def offer(self, buffers: tuple[EgressResponseBuffer, ...]) -> None:
        with self._lock:
            if not self._abandoned:
                self._buffers = buffers
                return
        _release_response_buffers(buffers)

    def take(self) -> tuple[EgressResponseBuffer, ...]:
        with self._lock:
            self._taken = True
            buffers, self._buffers = self._buffers, ()
            return buffers

    def abandon(self) -> None:
        with self._lock:
            self._abandoned = True
            buffers, self._buffers = ((), ()) if self._taken else (self._buffers, ())
        _release_response_buffers(buffers)


def _submit_broker_request(
    broker: TransparentEgressBroker,
    request: CapturedRequest,
    loop: asyncio.AbstractEventLoop,
    *,
    response_stream: _ResponseStreamChannel | None = None,
    route: _agent_broker.AgentBrokerRoute | None = None,
) -> tuple[Future[CapturedResponse], _BrokerResponseClaim]:
    claim = _BrokerResponseClaim()

    async def handle() -> CapturedResponse:
        # The connection's upstream route reaches every task the broker starts
        # for this request, and no other request.
        with _agent_broker.agent_broker_route(route):
            if response_stream is None:
                response, buffers = await broker._handle_request_holding_buffer(request)
            else:
                response, buffers = await broker._handle_request_holding_buffer(
                    request,
                    response_stream=response_stream,
                )
        # No await follows, so cancellation cannot separate the offer from the result.
        claim.offer(buffers)
        return response

    return asyncio.run_coroutine_threadsafe(handle(), loop), claim


def _abandon_broker_request(
    future: Future[CapturedResponse],
    claim: _BrokerResponseClaim,
    response_stream: _ResponseStreamChannel | None = None,
    *,
    reason: str = "client_disconnected",
) -> None:
    """Cancel a broker call; reservations of a result that exists are released."""

    if response_stream is not None:
        response_stream.abandon(reason)
    claim.abandon()
    future.cancel()


class DualStackLoopbackEgressProxyServer(TransparentEgressProxyServer):
    """Expose one proxy port on both host loopback address families."""

    def __init__(
        self,
        broker: TransparentEgressBroker,
        *,
        loop: asyncio.AbstractEventLoop,
        authority: SessionCertificateAuthority | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        max_workers: int = DEFAULT_EGRESS_PROXY_MAX_CONNECTIONS,
    ) -> None:
        if host != "127.0.0.1":
            raise ValueError("Dual-stack loopback proxy host must be '127.0.0.1'.")
        super().__init__(
            broker,
            loop=loop,
            authority=authority,
            host=(host, "::1"),
            port=port,
            max_workers=max_workers,
        )


def _write_private(path: str, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def _read_head(
    sock: socket.socket,
    *,
    stop: threading.Event | None = None,
    timeout_s: float = _REQUEST_HEAD_TIMEOUT_S,
    unique: frozenset[str] = frozenset(),
) -> tuple[bytes, dict[str, str]]:
    """Read request line + headers, stopping exactly at the blank line.

    Reads a byte at a time so it never consumes bytes past the header
    terminator — important for CONNECT, where the following bytes are the
    tunneled TLS ClientHello that must reach ``wrap_socket``. A header named
    in ``unique`` (lowercase) that appears more than once is malformed.
    """
    deadline = time.monotonic() + timeout_s
    buffer = bytearray()
    line = bytearray()
    line_index = 0
    header_count = 0
    while not buffer.endswith(b"\r\n\r\n"):
        byte = _recv_with_deadline(
            sock,
            1,
            stop=stop,
            deadline=deadline,
            timeout_error_code="request_head_timeout",
            timeout_message="Request head deadline exceeded.",
        )
        if not byte:
            if not buffer:
                return b"", {}
            raise _ProxyProtocolError(
                "malformed_request_head",
                "Connection closed before the request head was complete.",
            )
        buffer += byte
        line += byte
        if len(buffer) > _MAX_REQUEST_HEAD_BYTES:
            raise _ProxyProtocolError("request_head_too_large", "Request head too large.")
        if line.endswith(b"\r\n"):
            content_length = len(line) - 2
            if line_index == 0:
                if content_length > _MAX_REQUEST_LINE_BYTES:
                    raise _ProxyProtocolError(
                        "request_line_too_large",
                        "Request line too large.",
                    )
            elif content_length:
                header_count += 1
                if header_count > _MAX_HEADER_COUNT:
                    raise _ProxyProtocolError(
                        "too_many_headers",
                        "Request has too many headers.",
                    )
                if content_length > _MAX_HEADER_LINE_BYTES:
                    raise _ProxyProtocolError(
                        "header_line_too_large",
                        "Request header line too large.",
                    )
            line_index += 1
            line.clear()
        else:
            line_limit = _MAX_REQUEST_LINE_BYTES if line_index == 0 else _MAX_HEADER_LINE_BYTES
            # One extra byte is allowed only for the possible leading CR in CRLF.
            if len(line) > line_limit + int(line.endswith(b"\r")):
                error_code = (
                    "request_line_too_large" if line_index == 0 else "header_line_too_large"
                )
                raise _ProxyProtocolError(error_code, "Request head line too large.")
    head = bytes(buffer).split(b"\r\n\r\n", 1)[0]
    lines = head.split(b"\r\n")
    request_line = lines[0] if lines else b""
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if not line:
            continue
        key, separator, value = line.partition(b":")
        if not separator or not key.strip() or key[:1].isspace():
            raise _ProxyProtocolError("malformed_request_head", "Malformed request header.")
        name = key.decode("latin-1").strip()
        if name.lower() in unique and any(seen.lower() == name.lower() for seen in headers):
            raise _ProxyProtocolError("malformed_request_head", "Repeated request header.")
        headers[name] = value.decode("latin-1").strip()
    return request_line, headers


def _parse_request_line(request_line: bytes) -> tuple[str, str, str]:
    malformed = False
    try:
        method, target, version = request_line.decode("latin-1").split(" ", 2)
    except ValueError:
        malformed = True
        method = target = version = ""
    if malformed or not method or not target or version not in {"HTTP/1.0", "HTTP/1.1"}:
        raise _ProxyProtocolError("malformed_request_head", "Malformed request line.")
    return method, target, version


def _split_request_target(target: str) -> tuple[str, str]:
    """Return a request target's path and query.

    An origin-form target (RFC 9112, section 3.2.1) is a path, so ``//`` at its
    start is part of the path, as when an object key starts with ``/``. Parsing
    it as a URL would read the first segment as an authority and drop it, and
    the policy and the upstream would see a different path from the one sent.
    """

    if target.startswith("/"):
        path, _, query = target.split("#", 1)[0].partition("?")
        return path, query
    split = urlsplit(target)
    return split.path or "/", split.query


def _read_body(
    sock: socket.socket,
    headers: dict[str, str],
    *,
    stop: threading.Event | None = None,
) -> bytes:
    deadline = time.monotonic() + _REQUEST_BODY_TIMEOUT_S
    if _is_chunked(headers):
        return _read_chunked(sock, stop=stop, deadline=deadline)
    length = _content_length(headers)
    if length is None:
        return b""
    return _recv_exact(sock, length, stop=stop, deadline=deadline)


def _recv_exact(
    sock: socket.socket,
    n: int,
    *,
    stop: threading.Event | None = None,
    deadline: float | None = None,
) -> bytes:
    if n < 0:
        raise _ProxyProtocolError("malformed_request_body", "Negative body length.")
    if n > _MAX_REQUEST_BYTES:
        raise _ProxyProtocolError("request_body_too_large", "Request body too large.")
    deadline = deadline or (time.monotonic() + _REQUEST_BODY_TIMEOUT_S)
    buffer = bytearray()
    while len(buffer) < n:
        chunk = _recv_with_deadline(
            sock,
            min(65536, n - len(buffer)),
            stop=stop,
            deadline=deadline,
            timeout_error_code="request_body_timeout",
            timeout_message="Request body deadline exceeded.",
        )
        if not chunk:
            raise _ProxyProtocolError(
                "malformed_request_body",
                "Connection closed before the full body was received.",
            )
        buffer += chunk
    return bytes(buffer)


def _read_line(
    sock: socket.socket,
    *,
    stop: threading.Event | None,
    deadline: float,
) -> bytes:
    buffer = bytearray()
    while not buffer.endswith(b"\n"):
        byte = _recv_with_deadline(
            sock,
            1,
            stop=stop,
            deadline=deadline,
            timeout_error_code="request_body_timeout",
            timeout_message="Request body deadline exceeded.",
        )
        if not byte:
            raise _ProxyProtocolError(
                "malformed_request_body",
                "Connection closed before a body line was complete.",
            )
        buffer += byte
        if len(buffer) > _MAX_HEADER_LINE_BYTES + 2:
            raise _ProxyProtocolError("header_line_too_large", "Body framing line too long.")
    return bytes(buffer).rstrip(b"\r\n")


def _is_chunked(headers: dict[str, str]) -> bool:
    for key, value in headers.items():
        if key.lower() == "transfer-encoding" and "chunked" in value.lower():
            return True
    return False


def _read_chunked(
    sock: socket.socket,
    *,
    stop: threading.Event | None,
    deadline: float,
) -> bytes:
    body = bytearray()
    while True:
        size_line = _read_line(sock, stop=stop, deadline=deadline)
        if not size_line:
            raise _ProxyProtocolError("malformed_request_body", "Missing chunk size.")
        token = size_line.split(b";", 1)[0].strip()
        invalid_size = False
        try:
            size = int(token, 16)
        except ValueError:
            invalid_size = True
            size = -1
        if invalid_size or size < 0:
            raise _ProxyProtocolError("malformed_request_body", "Invalid chunk size.")
        if size == 0:
            # Consume any trailer headers up to the final blank line.
            trailer_count = 0
            while _read_line(sock, stop=stop, deadline=deadline):
                trailer_count += 1
                if trailer_count > _MAX_HEADER_COUNT:
                    raise _ProxyProtocolError("too_many_headers", "Too many trailer headers.")
            break
        if size > _MAX_REQUEST_BYTES - len(body):
            raise _ProxyProtocolError("request_body_too_large", "Request body too large.")
        body += _recv_exact(sock, size, stop=stop, deadline=deadline)
        if _read_line(sock, stop=stop, deadline=deadline):
            raise _ProxyProtocolError("malformed_request_body", "Malformed chunk terminator.")
    return bytes(body)


def _content_length(headers: dict[str, str]) -> int | None:
    for key, value in headers.items():
        if key.lower() == "content-length":
            invalid_length = False
            try:
                length = int(value.strip())
            except ValueError:
                invalid_length = True
                length = -1
            # A malformed Content-Length is an error, not a zero-length body:
            # silently dropping the body would forward a truncated request.
            if invalid_length or length < 0:
                raise _ProxyProtocolError(
                    "malformed_request_body",
                    "Invalid Content-Length.",
                )
            return length
    return None


def _serialize_response_head(
    response: CapturedResponse, *, chunked: bool = False, is_head: bool = False
) -> bytes:
    from cayu.egress.broker import _validated_set_cookie_headers

    cookies = _validated_set_cookie_headers(response.set_cookie_headers)
    try:
        reason = HTTPStatus(response.status_code).phrase
    except ValueError:
        reason = "Unknown Status"
    lines = [f"HTTP/1.1 {response.status_code} {reason}"]
    headers = {
        k: v
        for k, v in response.headers.items()
        if k.lower() not in {"content-length", "transfer-encoding", "connection"}
    }
    if chunked:
        headers["Transfer-Encoding"] = "chunked"
    elif not is_head:
        headers["Content-Length"] = str(len(response.body))
    elif type(response.representation_length) is int and response.representation_length >= 0:
        # A HEAD response has no body; its Content-Length is the size of the
        # representation a GET would return, which SDKs read (an object's size).
        headers["Content-Length"] = str(response.representation_length)
    headers["Connection"] = "close"
    for key, value in headers.items():
        lines.append(f"{key}: {value}")
    lines.extend(f"Set-Cookie: {value}" for value in cookies)
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")


def _serialize_response(response: CapturedResponse) -> bytes:
    """Compatibility helper for tests; production sends the bounded body separately."""

    return _serialize_response_head(response) + response.body


def _complete_tls_handshake(
    sock: ssl.SSLSocket,
    *,
    stop: threading.Event | None,
    timeout_s: float = _TLS_HANDSHAKE_TIMEOUT_S,
) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        if stop is not None and stop.is_set():
            raise _ProxyProtocolError("proxy_shutting_down", "Proxy is shutting down.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _ProxyProtocolError("tls_handshake_timeout", "TLS handshake timed out.")
        sock.settimeout(min(_SOCKET_POLL_INTERVAL_S, remaining))
        try:
            sock.do_handshake()
            return
        except (TimeoutError, ssl.SSLWantReadError, ssl.SSLWantWriteError):
            continue


def _recv_with_deadline(
    sock: socket.socket,
    size: int,
    *,
    stop: threading.Event | None,
    deadline: float,
    timeout_error_code: str,
    timeout_message: str,
) -> bytes:
    while True:
        if stop is not None and stop.is_set():
            raise _ProxyProtocolError("proxy_shutting_down", "Proxy is shutting down.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _ProxyProtocolError(timeout_error_code, timeout_message)
        sock.settimeout(min(_SOCKET_POLL_INTERVAL_S, remaining))
        try:
            return sock.recv(size)
        except (TimeoutError, ssl.SSLWantReadError, ssl.SSLWantWriteError):
            continue


def _send_all(
    sock: socket.socket,
    data: bytes,
    *,
    stop: threading.Event | None,
    timeout_s: float = _REQUEST_BODY_TIMEOUT_S,
) -> None:
    if not data:
        return
    deadline = time.monotonic() + timeout_s
    view = memoryview(data)
    sent = 0
    while sent < len(view):
        if stop is not None and stop.is_set():
            raise _ProxyProtocolError("proxy_shutting_down", "Proxy is shutting down.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _ProxyProtocolError("response_write_timeout", "Response write timed out.")
        sock.settimeout(min(_SOCKET_POLL_INTERVAL_S, remaining))
        try:
            written = sock.send(view[sent:])
        except (TimeoutError, ssl.SSLWantReadError, ssl.SSLWantWriteError):
            continue
        if written <= 0:
            raise OSError("Socket closed during response write.")
        sent += written


def _send_protocol_rejection(
    sock: socket.socket,
    error: _ProxyProtocolError,
    *,
    stop: threading.Event | None,
) -> None:
    if error.error_code in {"client_disconnected", "proxy_shutting_down"}:
        return
    if error.error_code.endswith("_timeout"):
        status, reason = 408, "Request Timeout"
    elif error.error_code == "proxy_unavailable":
        status, reason = 503, "Service Unavailable"
    elif error.error_code in {
        "request_head_too_large",
        "request_line_too_large",
        "header_line_too_large",
        "too_many_headers",
    }:
        status, reason = 431, "Request Header Fields Too Large"
    else:
        status, reason = 400, "Bad Request"
    response = (
        f"HTTP/1.1 {status} {reason}\r\n"
        f"{CAYU_EGRESS_ERROR_HEADER}: {error.error_code}\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n"
        "\r\n"
    ).encode("ascii")
    with contextlib.suppress(Exception):
        _send_all(sock, response, stop=stop, timeout_s=1.0)


def _log_agent_broker_refusal(reason: str, *, limit: int | None = None) -> None:
    """Say why an unauthenticated agent broker connection was closed unanswered.

    ``reason`` names the limit or check (``connection_limit``, ``tls_handshake_timeout``,
    ``request_head_timeout``, ``request_head_too_large`` and the other head limits,
    ``preamble_not_authenticated``); nothing the peer sent is logged.
    """

    _logger.warning(
        "Cayu agent broker listener closed a connection before authentication: %s%s.",
        reason,
        "" if limit is None else f" ({limit})",
    )


def _relay_tunnel(outer: ssl.SSLSocket, relay_end: socket.socket, stop: threading.Event) -> None:
    """Carry bytes both ways between a TLS connection and a socket pair's end.

    Ends when either side ends or fails, or the proxy stops, and then shuts the
    pair's end so its handler sees the end too. Only this thread uses ``outer``.
    """

    # A selector, not select(), so descriptors above FD_SETSIZE work.
    watched = selectors.DefaultSelector()
    try:
        watched.register(outer, selectors.EVENT_READ)
        watched.register(relay_end, selectors.EVENT_READ)
        while not stop.is_set():
            if outer.pending():
                ready: list[socket.socket] = [outer]
            else:
                ready = [
                    outer if key.fileobj is outer else relay_end
                    for key, _ in watched.select(_SOCKET_POLL_INTERVAL_S)
                ]
            for source in ready:
                destination = relay_end if source is outer else outer
                source.settimeout(_SOCKET_POLL_INTERVAL_S)
                try:
                    data = source.recv(_TLS_MAX_RECORD_PLAINTEXT_BYTES)
                except (TimeoutError, ssl.SSLWantReadError, ssl.SSLWantWriteError):
                    continue
                if not data:
                    return
                # The same allowance a plain listener gives a slow reader.
                _send_all(destination, data, stop=stop, timeout_s=_REQUEST_BODY_TIMEOUT_S)
    except (OSError, ValueError, _ProxyProtocolError):
        return
    finally:
        watched.close()
        with contextlib.suppress(OSError):
            relay_end.shutdown(socket.SHUT_RDWR)


def _shutdown(sock: socket.socket) -> None:
    with contextlib.suppress(OSError):
        sock.shutdown(socket.SHUT_RDWR)
    with contextlib.suppress(OSError):
        sock.close()


def _peer_address(address: str) -> IPv4Address | IPv6Address:
    """Parse a peer address, reading an IPv4-mapped IPv6 address as its IPv4 address.

    A dual-stack listener reports IPv4 clients as ``::ffff:a.b.c.d``.
    """

    parsed = ip_address(address)
    if isinstance(parsed, IPv6Address) and parsed.ipv4_mapped is not None:
        return parsed.ipv4_mapped
    return parsed


def _interrupt(sock: socket.socket) -> None:
    """Wake a blocking handler without mutating its SSL wrapper concurrently."""

    try:
        duplicate = socket.socket(
            sock.family,
            sock.type,
            sock.proto,
            fileno=socket.dup(sock.fileno()),
        )
    except OSError:
        return
    try:
        with contextlib.suppress(OSError):
            duplicate.shutdown(socket.SHUT_RDWR)
    finally:
        duplicate.close()


def _client_disconnected(sock: ssl.SSLSocket) -> bool:
    """Observe peer closure while an async broker call owns the request.

    One proxy connection carries exactly one request and is always closed after
    its response, so consuming unexpected pipelined input cannot affect a later
    request. A readable TLS socket is probed without blocking; EOF or a socket
    failure means the broker operation no longer has a response consumer.
    """

    try:
        readable, _, _ = select.select((sock,), (), (), 0)
    except (OSError, ValueError):
        return True
    if not readable:
        return False
    try:
        return sock.recv(1) == b""
    except (TimeoutError, ssl.SSLWantReadError, ssl.SSLWantWriteError):
        return False
    except OSError:
        return True
