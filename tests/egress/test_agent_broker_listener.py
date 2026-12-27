"""The egress proxy as an agent broker listener behind Cayu Cloud's sandbox proxy.

Cloud's side is ``tests.egress.agent_broker_cloud``, written from the contract. The
listener and the entry run on loopback here, which the address checks refuse in
production, so ``non_public_ipv4`` is widened to loopback for these tests only.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import socket
import ssl
import time
from collections.abc import Sequence
from typing import Any

import httpcore
import pytest
from tests.egress.agent_broker_cloud import (
    ORIGIN_HOST,
    ORIGIN_PINNED_ADDRESS,
    FakeOrigin,
    FakeUpstreamEntry,
    listener_context,
    open_listener,
    probe,
    read_head,
    sandbox_request,
    upstream_credential,
)

import cayu.egress.agent_broker as agent_broker_module
import cayu.egress.proxy_server as proxy_server_module
from cayu.egress import (
    AgentBrokerUpstreamTransport,
    ApprovedEgressDestination,
    HttpEgressPolicy,
    HttpxUpstream,
    TransparentEgressBroker,
    VirtualCredentialRegistry,
)
from cayu.egress.agent_broker import (
    AgentBrokerEntryRefusedError,
    AgentBrokerRoute,
    agent_broker_upstream_authorization,
)
from cayu.egress.proxy_server import TransparentEgressProxyServer

TOKEN = "ab" * 32
OTHER_TOKEN = "cd" * 32
REQUEST = f"GET /sdk/index.json HTTP/1.1\r\nHost: {ORIGIN_HOST}\r\n\r\n".encode()
_real_non_public_ipv4 = agent_broker_module.non_public_ipv4


@pytest.fixture(autouse=True)
def _loopback_counts_as_a_pod_address(monkeypatch: pytest.MonkeyPatch) -> None:
    def check(value: object) -> str:
        if value == "127.0.0.1":
            return value
        return _real_non_public_ipv4(value)

    monkeypatch.setattr(agent_broker_module, "non_public_ipv4", check)


async def _resolve(host: str, port: int) -> Sequence[str]:
    del host, port
    return (ORIGIN_PINNED_ADDRESS,)


def _broker(origin: FakeOrigin, **upstream: Any) -> TransparentEgressBroker:
    return TransparentEgressBroker(
        registry=VirtualCredentialRegistry(),
        policies={
            "docs": HttpEgressPolicy(
                name="docs",
                allowed_hosts=[ORIGIN_HOST],
                allowed_endpoints=[("GET", "/sdk/index.json")],
            )
        },
        approved_destinations=[
            ApprovedEgressDestination(destination=ORIGIN_HOST, policy_name="docs")
        ],
        upstream=HttpxUpstream(
            transport=AgentBrokerUpstreamTransport(ssl_context=origin.trust()),
            destination_resolver=_resolve,
            **upstream,
        ),
    )


async def _listener(
    broker: TransparentEgressBroker, *, token: str = TOKEN, **options: Any
) -> TransparentEgressProxyServer:
    server = TransparentEgressProxyServer(
        broker,
        loop=asyncio.get_running_loop(),
        host="127.0.0.1",
        transport_auth_token=token.encode(),
        agent_broker_listener=True,
        **options,
    )
    await server.start()
    return server


def _ca(server: TransparentEgressProxyServer) -> bytes:
    return server.authority.ca_cert_pem()


def test_a_sandbox_request_reaches_its_destination_only_through_the_upstream_entry(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Proxy settings in the environment never reach the tunnel.
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")
    caplog.set_level(logging.DEBUG)

    async def run() -> tuple[bytes, bytes, FakeUpstreamEntry, FakeOrigin, int]:
        async with (
            FakeOrigin() as origin,
            FakeUpstreamEntry("127.0.0.1", upstream_credential(TOKEN), origin) as entry,
        ):
            server = await _listener(_broker(origin))
            try:
                connected, answer = await sandbox_request(
                    "127.0.0.1",
                    server.port,
                    ca_pem=_ca(server),
                    token=TOKEN,
                    upstream=entry.url,
                    request=REQUEST,
                )
                return connected, answer, entry, origin, server.authenticated_transports
            finally:
                await server.close()

    connected, answer, entry, origin, authenticated = asyncio.run(run())

    assert connected.startswith(b"HTTP/1.1 200 Connection Established")
    assert answer.startswith(b"HTTP/1.1 200 ") and answer.endswith(b"origin")
    assert authenticated == 1
    # The pinned address, through the entry, with the derived credential and never the token.
    assert entry.connects == [ORIGIN_PINNED_ADDRESS]
    assert entry.authorizations == [upstream_credential(TOKEN)]
    [forwarded] = origin.requests
    assert forwarded.startswith(b"GET /sdk/index.json HTTP/1.1")
    logged = caplog.text
    for secret in (
        TOKEN,
        upstream_credential(TOKEN),
        base64.b64encode(f"cayu:{TOKEN}".encode()).decode(),
    ):
        assert secret not in logged


@pytest.mark.parametrize(
    ("refuse", "status"),
    [(403, b"HTTP/1.1 403 "), (502, b"HTTP/1.1 502 "), (503, b"HTTP/1.1 502 ")],
)
def test_a_destination_the_entry_refuses_is_refused_to_the_sandbox(
    refuse: int, status: bytes
) -> None:
    async def run() -> bytes:
        async with (
            FakeOrigin() as origin,
            FakeUpstreamEntry(
                "127.0.0.1", upstream_credential(TOKEN), origin, refuse=refuse
            ) as entry,
        ):
            server = await _listener(_broker(origin))
            try:
                _connected, answer = await sandbox_request(
                    "127.0.0.1",
                    server.port,
                    ca_pem=_ca(server),
                    token=TOKEN,
                    upstream=entry.url,
                    request=REQUEST,
                )
                assert origin.requests == []
                return answer
            finally:
                await server.close()

    answer = asyncio.run(run())

    assert answer.startswith(status)
    # The entry's own answer reaches the sandbox and the decision record.
    assert f"({refuse} Refused)".encode() in answer
    if refuse == 403:
        assert b"destination_denied" in answer
    else:
        assert b"upstream_entry_refused" in answer


def test_each_connection_uses_the_upstream_entry_its_own_preamble_names() -> None:
    async def run() -> tuple[list[str], list[str]]:
        async with FakeOrigin() as origin:
            credential = upstream_credential(TOKEN)
            async with (
                FakeUpstreamEntry("127.0.0.1", credential, origin) as first,
                FakeUpstreamEntry("127.0.0.1", credential, origin) as second,
            ):
                server = await _listener(_broker(origin))
                try:
                    # A handover: the next connection names the new broker's entry.
                    for entry in (first, second, first):
                        _connected, answer = await sandbox_request(
                            "127.0.0.1",
                            server.port,
                            ca_pem=_ca(server),
                            token=TOKEN,
                            upstream=entry.url,
                            request=REQUEST,
                        )
                        assert answer.endswith(b"origin")
                    return first.connects, second.connects
                finally:
                    await server.close()

    first, second = asyncio.run(run())

    assert first == [ORIGIN_PINNED_ADDRESS, ORIGIN_PINNED_ADDRESS]
    assert second == [ORIGIN_PINNED_ADDRESS]


def test_cloud_probe_is_answered_and_ends_quietly() -> None:
    async def run() -> tuple[bool, bool, int]:
        async with (
            FakeOrigin() as origin,
            FakeUpstreamEntry("127.0.0.1", upstream_credential(TOKEN), origin) as entry,
        ):
            server = await _listener(_broker(origin))
            try:
                first = await probe(
                    "127.0.0.1",
                    server.port,
                    ca_pem=_ca(server),
                    token=TOKEN,
                    upstream=entry.url,
                )
                second = await probe(
                    "127.0.0.1",
                    server.port,
                    ca_pem=_ca(server),
                    token=TOKEN,
                    upstream=entry.url,
                )
                return first, second, server.authenticated_transports
            finally:
                await server.close()

    assert asyncio.run(run()) == (True, True, 2)


def _preamble(token: str, *, upstream: str | None, extra: str = "") -> bytes:
    authorization = base64.b64encode(f"cayu:{token}".encode()).decode()
    lines = [
        "CONNECT cayu-transport.invalid:443 HTTP/1.1",
        "Host: cayu-transport.invalid:443",
        f"Proxy-Authorization: Basic {authorization}",
    ]
    if upstream is not None:
        lines.append(f"Cayu-Upstream-Proxy: {upstream}")
    return ("\r\n".join(lines) + "\r\n" + extra + "\r\n").encode()


@pytest.mark.parametrize(
    "preamble",
    [
        _preamble(OTHER_TOKEN, upstream="http://127.0.0.1:40000"),
        _preamble(TOKEN, upstream=None),
        _preamble(TOKEN, upstream="http://8.8.8.8:40000"),
        _preamble(TOKEN, upstream="http://169.254.169.254:80"),
        _preamble(TOKEN, upstream="http://broker.example:40000"),
        _preamble(TOKEN, upstream="https://127.0.0.1:40000"),
        _preamble(TOKEN, upstream="http://127.0.0.1:40000/path"),
        _preamble(
            TOKEN,
            upstream="http://127.0.0.1:40000",
            extra="Cayu-Upstream-Proxy: http://127.0.0.1:40001\r\n",
        ),
        _preamble(TOKEN, upstream="http://127.0.0.1:40000").replace(
            b"cayu-transport.invalid:443 ", b"api.example.com:443 ", 1
        ),
        _preamble(TOKEN, upstream="http://127.0.0.1:40000", extra="X-Pad: " + "a" * 9000 + "\r\n"),
    ],
    ids=[
        "another-listeners-token",
        "no-upstream",
        "public-upstream",
        "metadata-upstream",
        "named-upstream",
        "https-upstream",
        "upstream-with-path",
        "two-upstreams",
        "not-the-transport-target",
        "oversized-header",
    ],
)
def test_a_preamble_that_fails_any_check_is_closed_unanswered(preamble: bytes) -> None:
    async def run() -> tuple[bytes, int]:
        async with FakeOrigin() as origin:
            server = await _listener(_broker(origin))
            try:
                answer, _reader, writer = await open_listener(
                    "127.0.0.1",
                    server.port,
                    ca_pem=_ca(server),
                    token=TOKEN,
                    upstream="",
                    preamble=preamble,
                )
                writer.close()
                return answer, server.authenticated_transports
            finally:
                await server.close()

    assert asyncio.run(run()) == (b"", 0)


def test_one_sandboxs_listener_never_serves_another_sandboxs_connection() -> None:
    async def run() -> tuple[bool, bool, bool]:
        async with FakeOrigin() as origin:
            broker = _broker(origin)
            first = await _listener(broker, token=TOKEN)
            second = await _listener(broker, token=OTHER_TOKEN)
            try:
                upstream = "http://127.0.0.1:40000"
                # The other sandbox's token on this listener, and this listener's CA for
                # the other one, are both refused; each is served with its own.
                crossed_token = await probe(
                    "127.0.0.1", first.port, ca_pem=_ca(first), token=OTHER_TOKEN, upstream=upstream
                )
                crossed_ca = await probe(
                    "127.0.0.1",
                    second.port,
                    ca_pem=_ca(first),
                    token=OTHER_TOKEN,
                    upstream=upstream,
                )
                own = await probe(
                    "127.0.0.1",
                    second.port,
                    ca_pem=_ca(second),
                    token=OTHER_TOKEN,
                    upstream=upstream,
                )
                return crossed_token, crossed_ca, own
            finally:
                await first.close()
                await second.close()

    assert asyncio.run(run()) == (False, False, True)


def test_nothing_is_read_or_answered_before_tls() -> None:
    async def run() -> bytes:
        async with FakeOrigin() as origin:
            server = await _listener(_broker(origin))
            try:

                def plaintext() -> bytes:
                    with socket.create_connection(("127.0.0.1", server.port), timeout=5) as conn:
                        conn.sendall(_preamble(TOKEN, upstream="http://127.0.0.1:40000"))
                        try:
                            return conn.recv(4096)
                        except OSError:
                            return b""

                answer = await asyncio.to_thread(plaintext)
                assert server.authenticated_transports == 0
                return answer
            finally:
                await server.close()

    # At most a TLS alert record; never an HTTP answer.
    answer = asyncio.run(run())
    assert not answer.startswith(b"HTTP")


@pytest.mark.parametrize("stage", ["before_tls", "before_preamble", "after_preamble"])
def test_every_wait_on_the_listener_is_bounded(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, stage: str
) -> None:
    # The listener's waits are the proxy's own limits for a TLS handshake and a head.
    monkeypatch.setattr(proxy_server_module, "_TLS_HANDSHAKE_TIMEOUT_S", 0.5)
    monkeypatch.setattr(proxy_server_module, "_REQUEST_HEAD_TIMEOUT_S", 0.5)
    caplog.set_level(logging.WARNING, logger="cayu.egress.proxy_server")

    async def run() -> tuple[bytes, float]:
        async with FakeOrigin() as origin:
            server = await _listener(_broker(origin))
            try:
                started = time.monotonic()
                if stage == "before_tls":

                    def silent() -> bytes:
                        with socket.create_connection(
                            ("127.0.0.1", server.port), timeout=5
                        ) as conn:
                            return conn.recv(4096)

                    answer = await asyncio.to_thread(silent)
                else:
                    reader, writer = await asyncio.open_connection(
                        "127.0.0.1",
                        server.port,
                        ssl=listener_context(_ca(server)),
                        server_hostname="cayu-agent-broker.invalid",
                    )
                    if stage == "after_preamble":
                        writer.write(_preamble(TOKEN, upstream="http://127.0.0.1:40000"))
                        assert (await read_head(reader)).startswith(b"HTTP/1.1 200 ")
                    # Then nothing more: the listener gives up on its own.
                    answer = await asyncio.wait_for(reader.read(), timeout=5)
                    writer.close()
                return answer, time.monotonic() - started
            finally:
                await server.close()

    answer, waited = asyncio.run(run())

    # Before the preamble passes nothing is answered, but the operator is told which
    # limit closed it; after it, the timeout answers with its reason.
    assert waited < 3.0
    if stage == "after_preamble":
        assert answer == b"" or b"X-Cayu-Egress-Error: request_head_timeout" in answer
    else:
        assert answer == b""
        expected = "tls_handshake_timeout" if stage == "before_tls" else "request_head_timeout"
        assert f"before authentication: {expected}" in caplog.text


@pytest.mark.parametrize("lowered", [False, True], ids=["max-workers", "limited-after-start"])
def test_connections_over_the_limit_are_closed_unanswered(
    caplog: pytest.LogCaptureFixture, lowered: bool
) -> None:
    caplog.set_level(logging.WARNING, logger="cayu.egress.proxy_server")

    async def open_connections(server: Any, count: int) -> None:
        # The slot, not the set of connections: a closing connection leaves the set before it
        # gives its slot back, and until then the next one is over the limit. The time limit
        # only ends a hang.
        async with asyncio.timeout(60):
            while True:
                with server._slots_lock:
                    if server._open_connections == count:
                        return
                await asyncio.sleep(0.01)

    async def run() -> tuple[bytes, bool]:
        async with FakeOrigin() as origin:
            server = await _listener(_broker(origin), max_workers=4 if lowered else 1)
            if lowered:
                with pytest.raises(ValueError, match="at most"):
                    server.limit_connections(5)
                server.limit_connections(1)
            try:
                held = socket.create_connection(("127.0.0.1", server.port), timeout=5)
                try:
                    await open_connections(server, 1)

                    def over() -> bytes:
                        with socket.create_connection(
                            ("127.0.0.1", server.port), timeout=5
                        ) as conn:
                            return conn.recv(4096)

                    answer = await asyncio.to_thread(over)
                finally:
                    held.close()
                await open_connections(server, 0)
                served = await probe(
                    "127.0.0.1",
                    server.port,
                    ca_pem=_ca(server),
                    token=TOKEN,
                    upstream="http://127.0.0.1:40000",
                )
                return answer, served
            finally:
                await server.close()

    assert asyncio.run(run()) == (b"", True)
    assert "before authentication: connection_limit (1)" in caplog.text


def test_a_request_outside_an_agent_broker_connection_reaches_nothing() -> None:
    async def run() -> tuple[int, str | None, FakeUpstreamEntry]:
        async with (
            FakeOrigin() as origin,
            FakeUpstreamEntry("127.0.0.1", upstream_credential(TOKEN), origin) as entry,
        ):
            broker = _broker(origin)
            from cayu.egress import CapturedRequest

            response = await broker.handle_request(
                CapturedRequest(method="GET", host=ORIGIN_HOST, path="/sdk/index.json")
            )
            return response.status_code, response.headers.get("X-Cayu-Egress-Error"), entry

    status, code, entry = asyncio.run(run())

    assert status == 502 and code == "upstream_failed"
    assert entry.connects == []


def test_the_route_and_credential_keep_the_token_out_of_reprs() -> None:
    route = AgentBrokerRoute.from_preamble(
        "http://127.0.0.1:40000", token=TOKEN.encode(), local_address="127.0.0.1"
    )

    assert route.authorization == upstream_credential(TOKEN)
    assert agent_broker_upstream_authorization(TOKEN.encode()) == upstream_credential(TOKEN)
    assert TOKEN not in repr(route) and route.authorization not in repr(route)
    with pytest.raises(ValueError):
        _real_non_public_ipv4("127.0.0.1")
    with pytest.raises(ValueError):
        _real_non_public_ipv4("169.254.169.254")
    assert _real_non_public_ipv4("10.20.0.7") == "10.20.0.7"


def test_the_listener_presents_a_certificate_cloud_accepts_under_strict_checks() -> None:
    async def run() -> ssl.SSLObject | None:
        async with FakeOrigin() as origin:
            server = await _listener(_broker(origin))
            try:
                # Python 3.13 and later set strict checks by default; ask for them anyway.
                context = listener_context(_ca(server))
                context.verify_flags |= ssl.VERIFY_X509_STRICT
                _reader, writer = await asyncio.open_connection(
                    "127.0.0.1",
                    server.port,
                    ssl=context,
                    server_hostname="cayu-agent-broker.invalid",
                )
                tls = writer.get_extra_info("ssl_object")
                writer.close()
                return tls
            finally:
                await server.close()

    tls = asyncio.run(run())
    assert tls is not None and tls.version() in {"TLSv1.2", "TLSv1.3"}


@pytest.mark.parametrize("origin_kind", ["trickles_its_head", "stalls_mid_body"])
def test_a_slow_origin_ends_at_the_upstream_deadline(origin_kind: str) -> None:
    if origin_kind == "trickles_its_head":
        origin = FakeOrigin(b"HTTP/1.1 200 OK\r\nX-Slow: " + b"a" * 4096, pace=0.05)
    else:
        origin = FakeOrigin(b"HTTP/1.1 200 OK\r\nContent-Length: 4096\r\n\r\npartial", stall=True)

    async def run() -> tuple[bytes, float, bool, int]:
        async with (
            origin,
            FakeUpstreamEntry("127.0.0.1", upstream_credential(TOKEN), origin) as entry,
        ):
            broker = _broker(origin, timeout_s=1.0)
            server = await _listener(broker)
            try:
                started = time.monotonic()
                _connected, answer = await sandbox_request(
                    "127.0.0.1",
                    server.port,
                    ca_pem=_ca(server),
                    token=TOKEN,
                    upstream=entry.url,
                    request=REQUEST,
                )
                waited = time.monotonic() - started
                # The tunnel to the origin is closed, and no upstream slot is held.
                await asyncio.wait_for(origin.released.wait(), timeout=2)
                return (
                    answer,
                    waited,
                    origin.released.is_set(),
                    len(broker._active_upstream_operations),
                )
            finally:
                await server.close()

    answer, waited, released, active = asyncio.run(run())

    assert waited < 3.0
    assert released and active == 0
    assert answer.startswith(b"HTTP/1.1 504 ") and b"X-Cayu-Egress-Error: timeout" in answer


def test_a_sandbox_that_pauses_reading_still_gets_the_whole_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The unauthenticated phase's waits don't reach the relay; make them shorter than
    # the pause.
    monkeypatch.setattr(proxy_server_module, "_TLS_HANDSHAKE_TIMEOUT_S", 0.5)
    body = b"x" * (24 * 1024 * 1024)
    origin = FakeOrigin(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body) + body)

    async def run() -> int:
        async with (
            origin,
            FakeUpstreamEntry("127.0.0.1", upstream_credential(TOKEN), origin) as entry,
        ):
            server = await _listener(_broker(origin))
            try:
                answer, reader, writer = await open_listener(
                    "127.0.0.1", server.port, ca_pem=_ca(server), token=TOKEN, upstream=entry.url
                )
                assert answer.startswith(b"HTTP/1.1 200 ")
                writer.write(f"CONNECT {ORIGIN_HOST}:443 HTTP/1.1\r\n\r\n".encode())
                assert (await read_head(reader)).startswith(b"HTTP/1.1 200 ")
                await writer.start_tls(listener_context(_ca(server)), server_hostname=ORIGIN_HOST)
                writer.write(REQUEST)
                await writer.drain()
                head = await read_head(reader, timeout=10)
                assert head.startswith(b"HTTP/1.1 200 ")
                # Stop reading for longer than the preamble deadline, then resume.
                await asyncio.sleep(1.5)
                received = 0
                while chunk := await asyncio.wait_for(reader.read(1 << 20), timeout=10):
                    received += len(chunk)
                writer.close()
                return received
            finally:
                await server.close()

    # The chunked framing adds a little to the body's own bytes.
    assert asyncio.run(run()) >= len(body)


def test_the_tunnel_refuses_an_httpx_it_cannot_take_over(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    original = httpx.AsyncHTTPTransport.__init__

    def without_pool(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        del self._pool

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "__init__", without_pool)

    with pytest.raises(RuntimeError, match="can't carry the agent broker tunnel"):
        AgentBrokerUpstreamTransport()


def test_the_tunnel_carries_only_a_pinned_address() -> None:
    import httpx

    async def run() -> None:
        route = AgentBrokerRoute.from_preamble(
            "http://127.0.0.1:40000", token=TOKEN.encode(), local_address="127.0.0.1"
        )
        transport = AgentBrokerUpstreamTransport()
        with (
            agent_broker_module.agent_broker_route(route),
            pytest.raises(Exception, match="pinned"),
        ):
            await transport.handle_async_request(
                httpx.Request("GET", f"https://{ORIGIN_HOST}/sdk/index.json")
            )

    asyncio.run(run())


def test_public_web_accepts_only_the_tunnel_itself_with_public_roots() -> None:
    from cayu.egress import PublicWebEgressPolicy

    class LookAlike(AgentBrokerUpstreamTransport):
        pass

    def broker(transport: Any) -> TransparentEgressBroker:
        return TransparentEgressBroker(
            registry=VirtualCredentialRegistry(),
            policies={"research": PublicWebEgressPolicy(name="research")},
            public_web_policy="research",
            upstream=HttpxUpstream(transport=transport),
        )

    broker(AgentBrokerUpstreamTransport())
    for transport in (
        LookAlike(),
        AgentBrokerUpstreamTransport(ssl_context=ssl.create_default_context()),
    ):
        with pytest.raises(ValueError, match="cannot override upstream"):
            broker(transport)


@pytest.mark.parametrize("refuse", [403, 502])
def test_the_entrys_refusal_code_reaches_the_sandbox(refuse: int) -> None:
    async def run() -> bytes:
        async with (
            FakeOrigin() as origin,
            FakeUpstreamEntry(
                "127.0.0.1",
                upstream_credential(TOKEN),
                origin,
                refuse=refuse,
                refuse_code="agent_broker_unavailable",
            ) as entry,
        ):
            server = await _listener(_broker(origin))
            try:
                _connected, answer = await sandbox_request(
                    "127.0.0.1",
                    server.port,
                    ca_pem=_ca(server),
                    token=TOKEN,
                    upstream=entry.url,
                    request=REQUEST,
                )
                return answer
            finally:
                await server.close()

    answer = asyncio.run(run())

    assert f"({refuse} agent_broker_unavailable)".encode() in answer
    # With the code named, nothing points at Cloud's logs for it.
    assert b"sandbox_egress_refused" not in answer


def test_a_refusal_code_names_the_error_only_when_it_is_one() -> None:
    def refused(*headers: tuple[bytes, bytes]) -> AgentBrokerEntryRefusedError:
        response = httpcore.Response(
            503, headers=list(headers), extensions={"reason_phrase": b"Service Unavailable"}
        )
        code = agent_broker_module._refusal_code(response)
        return AgentBrokerEntryRefusedError(
            agent_broker_module._entry_answer(response, code), code=code
        )

    named = refused((b"Cayu-Refusal-Reason", b"agent_broker_refused"))
    assert named.code == "agent_broker_refused"
    assert "(503 agent_broker_refused)" in named.reason
    for headers in (
        (),
        ((b"Cayu-Refusal-Reason", b"not a code\x07"),),
        ((b"Cayu-Refusal-Reason", b"a"), (b"Cayu-Refusal-Reason", b"b")),
    ):
        bare = refused(*headers)
        assert bare.code is None
        assert "(503 Service Unavailable)" in bare.reason
        assert "sandbox_egress_refused" in bare.reason
