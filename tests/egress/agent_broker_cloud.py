"""Cayu Cloud's side of ``agent_broker`` sandbox egress, written from the contract, for tests.

``open_listener`` is what Cloud's sandbox proxy does with each of the sandbox's
connections: TLS to the Agent's listener for ``cayu-agent-broker.invalid``, trusting
only the CA the Agent named, then the transport preamble with the listener's token and
where the session's upstream entry is. ``FakeUpstreamEntry`` is that entry: an HTTP
CONNECT proxy that serves only the listener's address with the credential derived from
the token, and here splices every CONNECT it takes to ``FakeOrigin``, an HTTPS server
standing in for a public destination. ``AgentBrokerCloud`` adds the egress mode to the
in-memory broker: it validates the request, keeps the token out of the record, and
probes the listener before a sandbox is ready.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import hmac
import re
import ssl
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from cryptography import x509

from cayu.egress.proxy_server import SessionCertificateAuthority
from cayu.testing.sandbox_broker import FakeSandboxBroker as FakeBroker
from cayu.testing.sandbox_broker import _error

LISTENER_NAME = "cayu-agent-broker.invalid"
CA_PATH = "/var/lib/cayu-sandbox/home/.cayu/egress-ca.pem"
ORIGIN_HOST = "docs.example.com"
# Where the broker's resolver pins ``ORIGIN_HOST``; the fake entry never dials it.
ORIGIN_PINNED_ADDRESS = "1.1.1.1"


def upstream_credential(token: str) -> str:
    """The contract's derivation, written out again so the test doesn't trust Runtime's."""

    derived = hmac.new(token.encode(), b"cayu-agent-broker-upstream", hashlib.sha256).hexdigest()
    return "Basic " + base64.b64encode(f"cayu:{derived}".encode()).decode()


def listener_context(ca_pem: bytes | str) -> ssl.SSLContext:
    """Cloud's client context: the Agent's CA alone, TLS 1.2 or later, strict checks."""

    context = ssl.create_default_context(
        cadata=ca_pem.decode() if isinstance(ca_pem, bytes) else ca_pem
    )
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    return context


async def read_head(reader: asyncio.StreamReader, timeout: float = 5.0) -> bytes:
    """An answer's head, or b"" when the other side closed without one."""

    try:
        return await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=timeout)
    except (asyncio.IncompleteReadError, ConnectionError, ssl.SSLError):
        return b""


async def open_listener(
    host: str,
    port: int,
    *,
    ca_pem: bytes | str,
    token: str,
    upstream: str,
    preamble: bytes | None = None,
) -> tuple[bytes, asyncio.StreamReader, asyncio.StreamWriter]:
    """Connect to a listener as Cloud does and send the preamble; return its answer."""

    reader, writer = await asyncio.open_connection(
        host, port, ssl=listener_context(ca_pem), server_hostname=LISTENER_NAME
    )
    if preamble is None:
        authorization = base64.b64encode(f"cayu:{token}".encode()).decode()
        preamble = (
            "CONNECT cayu-transport.invalid:443 HTTP/1.1\r\n"
            "Host: cayu-transport.invalid:443\r\n"
            f"Proxy-Authorization: Basic {authorization}\r\n"
            f"Cayu-Upstream-Proxy: {upstream}\r\n\r\n"
        ).encode()
    writer.write(preamble)
    await writer.drain()
    return await read_head(reader), reader, writer


async def probe(host: str, port: int, *, ca_pem: bytes | str, token: str, upstream: str) -> bool:
    """Cloud's probe: the preamble answered 200, then the connection closed."""

    try:
        answer, _reader, writer = await open_listener(
            host, port, ca_pem=ca_pem, token=token, upstream=upstream
        )
    except (OSError, ssl.SSLError):
        return False
    writer.close()
    with contextlib.suppress(OSError, ssl.SSLError):
        await writer.wait_closed()
    return answer.startswith(b"HTTP/1.1 200 ")


async def sandbox_request(
    host: str,
    port: int,
    *,
    ca_pem: bytes | str,
    token: str,
    upstream: str,
    request: bytes,
    destination: str = ORIGIN_HOST,
) -> tuple[bytes, bytes]:
    """One sandbox request through Cloud's proxy: the listener's answers to the CONNECT
    and to the request, which the sandbox sends over TLS it trusts the session CA for."""

    answer, reader, writer = await open_listener(
        host, port, ca_pem=ca_pem, token=token, upstream=upstream
    )
    try:
        if not answer.startswith(b"HTTP/1.1 200 "):
            return answer, b""
        writer.write(
            f"CONNECT {destination}:443 HTTP/1.1\r\nHost: {destination}:443\r\n\r\n".encode()
        )
        await writer.drain()
        connected = await read_head(reader)
        if not connected.startswith(b"HTTP/1.1 200 "):
            return connected, b""
        await writer.start_tls(listener_context(ca_pem), server_hostname=destination)
        writer.write(request)
        await writer.drain()
        return connected, await asyncio.wait_for(reader.read(), timeout=10)
    finally:
        writer.close()
        with contextlib.suppress(OSError, ssl.SSLError):
            await writer.wait_closed()


class FakeOrigin:
    """An HTTPS server for ``ORIGIN_HOST`` that answers every request with ``answer``.

    With ``pace`` it sends the answer a byte at a time that many seconds apart; with
    ``stall`` it then keeps the connection open without sending more. ``released``
    is set once the client has closed its connection.
    """

    def __init__(
        self,
        answer: bytes = b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\norigin",
        *,
        pace: float = 0.0,
        stall: bool = False,
    ) -> None:
        self.authority = SessionCertificateAuthority()
        self.answer = answer
        self.pace = pace
        self.stall = stall
        self.requests: list[bytes] = []
        self.released = asyncio.Event()
        self.port = 0
        self._server: asyncio.Server | None = None

    def trust(self) -> ssl.SSLContext:
        return ssl.create_default_context(cadata=self.authority.ca_cert_pem().decode())

    async def __aenter__(self) -> FakeOrigin:
        self._server = await asyncio.start_server(
            self._serve, "127.0.0.1", 0, ssl=self.authority.server_ssl_context(ORIGIN_HOST)
        )
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *_exc: object) -> None:
        assert self._server is not None
        self._server.close()
        self.authority.close()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with contextlib.suppress(OSError, asyncio.IncompleteReadError, ssl.SSLError):
            self.requests.append(await reader.readuntil(b"\r\n\r\n"))
            if self.pace:
                for index in range(len(self.answer)):
                    writer.write(self.answer[index : index + 1])
                    await writer.drain()
                    await asyncio.sleep(self.pace)
            else:
                writer.write(self.answer)
                await writer.drain()
            if self.stall:
                await reader.read()
        self.released.set()
        writer.close()


@dataclass
class FakeUpstreamEntry:
    """A session's upstream entry: CONNECT only, from ``listener_host``, with ``credential``.

    Every CONNECT it takes is spliced to ``origin``; with ``refuse`` it answers that
    status instead, as Cloud does for a destination it vets out.
    """

    listener_host: str
    credential: str
    origin: FakeOrigin
    refuse: int | None = None
    #: The reason code a refusal names, as Cloud does after authentication.
    refuse_code: str | None = None
    connects: list[str] = field(default_factory=list)
    authorizations: list[str] = field(default_factory=list)
    closed_unanswered: int = 0
    port: int = 0
    _server: asyncio.Server | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def __aenter__(self) -> FakeUpstreamEntry:
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *_exc: object) -> None:
        assert self._server is not None
        self._server.close()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            if writer.get_extra_info("peername")[0] != self.listener_host:
                self.closed_unanswered += 1
                return
            head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1")
            line, *headers = head.split("\r\n")
            presented = [
                value.strip()
                for name, _, value in (item.partition(":") for item in headers)
                if name.strip().lower() == "proxy-authorization"
            ]
            self.authorizations.extend(presented)
            match = re.fullmatch(r"CONNECT (\S+):443 HTTP/1\.1", line)
            if presented != [self.credential] or match is None:
                self.closed_unanswered += 1
                return
            self.connects.append(match.group(1))
            if self.refuse is not None:
                named = (
                    f"{self.refuse} Refused\r\n"
                    if self.refuse_code is None
                    else f"{self.refuse} {self.refuse_code}\r\n"
                    f"Cayu-Refusal-Reason: {self.refuse_code}\r\n"
                )
                writer.write(f"HTTP/1.1 {named}Content-Length: 0\r\n\r\n".encode())
                await writer.drain()
                return
            origin_reader, origin_writer = await asyncio.open_connection(
                "127.0.0.1", self.origin.port
            )
            writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            await writer.drain()

            async def pipe(source: asyncio.StreamReader, sink: asyncio.StreamWriter) -> None:
                with contextlib.suppress(OSError):
                    while chunk := await source.read(65536):
                        sink.write(chunk)
                        await sink.drain()
                sink.close()

            await asyncio.gather(pipe(reader, origin_writer), pipe(origin_reader, writer))
        except (OSError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            pass
        finally:
            writer.close()


class AgentBrokerCloud(FakeBroker):
    """The in-memory broker, offering ``agent_broker`` egress as the contract describes.

    A create's listener and CA are validated; the record shows the listener without
    its token, the CA's digest and ``CA_PATH``. Before a sandbox is ready Cloud probes
    the listener (``probe_listener=False`` skips it); one that doesn't answer fails
    with ``egress_unavailable``. ``record_egress`` overrides what the record reports.
    ``tunnel_limit`` is the sandbox's tunnel limit, which the record reports from
    the probe that readies the sandbox on, as Cloud does once it is ready.
    """

    def __init__(self, base: Path, *, upstream: str) -> None:
        super().__init__(base)
        self.upstream = upstream
        self.probe_listener = True
        self.record_egress: dict[str, Any] | None = None
        self.listeners: dict[str, dict[str, Any]] = {}
        self.probes: list[bool] = []
        self.tunnel_limit: int | None = None

    def _create(self, body: dict[str, Any], application: str) -> httpx.Response:
        egress = body.get("egress")
        if not isinstance(egress, dict) or egress.get("mode") != "agent_broker":
            return super()._create(body, application)
        listener = egress.get("listener")
        certificate = egress.get("ca_certificate")
        if (
            set(egress) != {"mode", "listener", "ca_certificate"}
            or not isinstance(listener, dict)
            or set(listener) != {"host", "port", "token"}
            or re.fullmatch(r"[0-9a-f]{64}", str(listener["token"])) is None
            or not 32768 <= int(listener["port"]) <= 60999
            or body.get("git") is not None
        ):
            return _error(422, "sandbox_invalid")
        try:
            [ca] = x509.load_pem_x509_certificates(str(certificate).encode())
            constraints = ca.extensions.get_extension_for_class(x509.BasicConstraints)
        except (ValueError, x509.ExtensionNotFound):
            return _error(422, "sandbox_invalid")
        if not constraints.value.ca:
            return _error(422, "sandbox_invalid")
        response = super()._create({**body, "egress": {"mode": "none"}}, application)
        if response.status_code == 202:
            sandbox = self.sandboxes[response.json()["id"]]
            sandbox.guarantees = tuple(
                item for item in sandbox.guarantees if item != "egress_deny_by_default"
            )
            digest = "sha256:" + hashlib.sha256(str(certificate).encode()).hexdigest()
            sandbox.body = {
                **sandbox.body,
                "egress": self.record_egress
                or {
                    "mode": "agent_broker",
                    "listener": {"host": listener["host"], "port": listener["port"]},
                    "ca_certificate_sha256": digest,
                    "ca_path": CA_PATH,
                },
            }
            self.listeners[sandbox.id] = {**listener, "ca_certificate": certificate}
            return httpx.Response(202, json=sandbox.record())
        return response

    async def handle(self, request: httpx.Request) -> httpx.Response:
        sandbox_id = request.url.path.rstrip("/").rsplit("/", 1)[-1]
        sandbox = self.sandboxes.get(sandbox_id)
        listener = self.listeners.get(sandbox_id)
        if (
            request.method == "GET"
            and sandbox is not None
            and listener is not None
            and sandbox.status == "provisioning"
            and self.probe_listener
        ):
            answered = await probe(
                listener["host"],
                listener["port"],
                ca_pem=listener["ca_certificate"],
                token=listener["token"],
                upstream=self.upstream,
            )
            self.probes.append(answered)
            if not answered:
                sandbox.status = "failed"
                sandbox.failure = {"code": "egress_unavailable", "message": ""}
            elif self.tunnel_limit is not None:
                sandbox.body = {
                    **sandbox.body,
                    "egress": {**sandbox.body["egress"], "tunnel_limit": self.tunnel_limit},
                }
        return await super().handle(request)
