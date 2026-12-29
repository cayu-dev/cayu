"""The public HTTP transport admits an address and connects to that address only."""

from __future__ import annotations

import asyncio
import gzip
import re
from collections.abc import Sequence
from pathlib import Path

import httpcore
import httpx
import pytest

from cayu.egress import (
    EgressDestinationDeniedError,
    PublicHttpTransport,
    public_fetch,
    public_http,
)

PUBLIC = "93.184.216.34"
PUBLIC_V6 = "2606:2800:220:1:248:1893:25c8:1946"


class _Network(httpcore.AsyncNetworkBackend):
    """Answers each connection from a script and records the address it was opened to."""

    def __init__(
        self, *responses: bytes, unreachable: Sequence[str] = (), silent: Sequence[str] = ()
    ) -> None:
        self.responses = list(responses)
        self.silent = set(silent)
        self.unreachable = set(unreachable)
        self.connected: list[tuple[str, int]] = []
        self.written: list[bytes] = []

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        self.connected.append((host, port))
        if host in self.unreachable:
            raise httpcore.ConnectError("unreachable")
        if host in self.silent:
            await asyncio.sleep(timeout)
            raise httpcore.ConnectTimeout("silent")
        return _Stream(self)

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


class _Stream(httpcore.AsyncNetworkStream):
    def __init__(self, network: _Network) -> None:
        self.network = network

    async def read(self, max_bytes, timeout=None):
        return self.network.responses.pop(0) if self.network.responses else b""

    async def write(self, buffer, timeout=None):
        self.network.written.append(bytes(buffer))

    async def aclose(self):
        return None

    async def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        raise AssertionError("these tests use plain HTTP")

    def get_extra_info(self, info):
        return None


def _answer(status: str, *headers: str, body: bytes = b"") -> bytes:
    lines = [f"HTTP/1.1 {status}", f"Content-Length: {len(body)}", *headers, "", ""]
    return "\r\n".join(lines).encode() + body


def _resolver(monkeypatch, answers: dict[str, list[Sequence[str]]]) -> list[str]:
    """Each lookup of a name takes its next answer, so a second lookup is visible."""

    looked_up: list[str] = []

    async def resolve(host: str, port: int) -> tuple[str, ...]:
        looked_up.append(host)
        return tuple(answers[host].pop(0))

    monkeypatch.setattr(public_http, "resolve_destination", resolve)
    return looked_up


def _transport(network: _Network) -> PublicHttpTransport:
    transport = PublicHttpTransport()
    transport._pool._network_backend._network = network
    return transport


def _get(network: _Network, url: str, **options) -> httpx.Response:
    async def scenario() -> httpx.Response:
        async with httpx.AsyncClient(transport=_transport(network), **options) as client:
            return await client.get(url)

    return asyncio.run(scenario())


def test_connects_to_the_admitted_address_and_keeps_the_host(monkeypatch) -> None:
    # A second lookup would answer the metadata address.
    looked_up = _resolver(monkeypatch, {"example.com": [[PUBLIC], ["169.254.169.254"]]})
    network = _Network(_answer("200 OK", body=b"ok"))

    assert _get(network, "http://example.com/page").text == "ok"
    assert looked_up == ["example.com"]
    assert network.connected == [(PUBLIC, 80)]
    assert b"Host: example.com\r\n" in b"".join(network.written)


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "0.0.0.0",
        "100.64.0.1",
        "100.100.100.200",
        "169.254.169.254",
        "168.63.129.16",
        "192.0.0.192",
        "224.0.0.1",
        "255.255.255.255",
        "::",
        "::1",
        "fe80::1",
        "fc00::1",
        "fd00:ec2::254",
        "ff02::1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "::ffff:169.254.169.254",
        "::ffff:168.63.129.16",
        "::ffff:224.0.0.1",
        "::127.0.0.1",
        "64:ff9b::a9fe:a9fe",
        "64:ff9b:1::a9fe:a9fe",
        "2002:a9fe:a9fe::1",
    ],
)
def test_refuses_an_address_that_is_not_public(monkeypatch, address) -> None:
    _resolver(monkeypatch, {"example.com": [[address]]})
    network = _Network()
    with pytest.raises(EgressDestinationDeniedError):
        _get(network, "http://example.com/")
    assert network.connected == []


def test_refuses_a_name_with_one_private_answer_among_public_ones(monkeypatch) -> None:
    _resolver(monkeypatch, {"example.com": [[PUBLIC, "10.0.0.1"]]})
    network = _Network()
    with pytest.raises(EgressDestinationDeniedError):
        _get(network, "http://example.com/")
    assert network.connected == []


@pytest.mark.parametrize(
    "host",
    ["127.0.0.1", "169.254.169.254", "[::1]", "[::ffff:169.254.169.254]", "2130706433", "0x7f.1"],
)
def test_refuses_a_private_address_written_in_the_url(host) -> None:
    # The operating system's resolver reads these forms; no name is looked up.
    network = _Network()
    with pytest.raises(EgressDestinationDeniedError):
        _get(network, f"http://{host}/")
    assert network.connected == []


@pytest.mark.parametrize("target", ["http://internal.example/", "http://169.254.169.254/latest"])
def test_a_redirect_to_a_private_address_is_refused(monkeypatch, target) -> None:
    _resolver(
        monkeypatch,
        {
            "example.com": [[PUBLIC]],
            "internal.example": [["10.0.0.1"]],
            "169.254.169.254": [["169.254.169.254"]],
        },
    )
    network = _Network(_answer("302 Found", f"Location: {target}"))
    with pytest.raises(EgressDestinationDeniedError):
        _get(network, "http://example.com/", follow_redirects=True)
    assert network.connected == [(PUBLIC, 80)]


def test_a_reconnect_to_a_rebound_name_is_refused(monkeypatch) -> None:
    _resolver(monkeypatch, {"example.com": [[PUBLIC], ["127.0.0.1"]]})
    network = _Network(_answer("200 OK", "Connection: close"))

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=_transport(network)) as client:
            assert (await client.get("http://example.com/")).status_code == 200
            with pytest.raises(EgressDestinationDeniedError):
                await client.get("http://example.com/")

    asyncio.run(scenario())
    assert network.connected == [(PUBLIC, 80)]


def test_hosts_that_share_an_address_do_not_share_a_connection(monkeypatch) -> None:
    looked_up = _resolver(monkeypatch, {"one.example": [[PUBLIC]], "two.example": [[PUBLIC]]})
    network = _Network(_answer("200 OK"), _answer("200 OK"))

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=_transport(network)) as client:
            await client.get("http://one.example/")
            await client.get("http://two.example/")

    asyncio.run(scenario())
    assert looked_up == ["one.example", "two.example"]
    assert network.connected == [(PUBLIC, 80), (PUBLIC, 80)]


def test_every_hop_keeps_its_status_headers_type_and_body(monkeypatch) -> None:
    _resolver(monkeypatch, {"example.com": [[PUBLIC]], "www.example.com": [[PUBLIC]]})
    network = _Network(
        _answer("301 Moved Permanently", "Location: http://www.example.com/x", body=b"moved"),
        _answer("503 Service Unavailable", "Content-Type: image/png", body=b"\x89PNG"),
    )
    response = _get(network, "http://example.com/x", follow_redirects=True)
    (first,) = response.history
    assert (first.status_code, first.content) == (301, b"moved")
    assert (response.status_code, response.content) == (503, b"\x89PNG")
    assert response.headers["content-type"] == "image/png"


def test_tries_the_next_admitted_address(monkeypatch) -> None:
    _resolver(monkeypatch, {"example.com": [[PUBLIC_V6, PUBLIC]]})
    network = _Network(_answer("200 OK"), unreachable=[PUBLIC_V6])
    assert _get(network, "http://example.com/").status_code == 200
    assert network.connected == [(PUBLIC_V6, 80), (PUBLIC, 80)]


def test_an_address_that_never_answers_leaves_time_for_the_next(monkeypatch) -> None:
    _resolver(monkeypatch, {"example.com": [[PUBLIC_V6, PUBLIC]]})
    network = _Network(_answer("200 OK"), silent=[PUBLIC_V6])
    assert _get(network, "http://example.com/", timeout=1).status_code == 200
    assert network.connected == [(PUBLIC_V6, 80), (PUBLIC, 80)]


def test_the_documented_audit_bounds_compressed_bodies_and_keeps_repeated_headers(
    monkeypatch,
) -> None:
    guide = Path(__file__).parents[2] / "docs/web-fetch.md"
    section = guide.read_text(encoding="utf-8").split("## An application's own requests\n", 1)[1]
    source = re.search(r"```python\n(.*?)```", section, re.DOTALL)
    assert source is not None
    compressed = gzip.compress(b"a" * 1_000_000)
    network = _Network(
        _answer("302 Found", "Location: /next", "Set-Cookie: a=1", "Set-Cookie: b=2", body=b"go"),
        _answer("200 OK", "Content-Encoding: gzip", body=compressed),
    )
    _resolver(monkeypatch, {"example.com": [[PUBLIC], [PUBLIC]]})
    namespace: dict = {}
    exec(source.group(1), namespace)
    monkeypatch.setattr(public_fetch, "PublicHttpTransport", lambda: _transport(network))
    first, second = asyncio.run(
        namespace["audit"]("http://example.com/", max_hops=3, keep_bytes=100, max_body_bytes=100)
    )
    assert (first.status, first.body, first.body_complete) == (302, b"go", True)
    assert [value for name, value in first.headers if name == "set-cookie"] == ["a=1", "b=2"]
    # The bytes as sent: nothing was decompressed to apply the limit.
    assert (second.status, second.body, second.body_bytes, second.body_complete) == (
        200,
        compressed[:100],
        100,
        False,
    )
    assert second.body_sha256 is None


def test_the_documented_audit_refuses_a_redirect_to_a_private_address(monkeypatch) -> None:
    guide = Path(__file__).parents[2] / "docs/web-fetch.md"
    section = guide.read_text(encoding="utf-8").split("## An application's own requests\n", 1)[1]
    source = re.search(r"```python\n(.*?)```", section, re.DOTALL)
    assert source is not None
    network = _Network(_answer("302 Found", "Location: http://internal.example/"))
    _resolver(monkeypatch, {"example.com": [[PUBLIC]], "internal.example": [["::ffff:10.0.0.1"]]})
    namespace: dict = {}
    exec(source.group(1), namespace)
    monkeypatch.setattr(public_fetch, "PublicHttpTransport", lambda: _transport(network))
    first, second = asyncio.run(
        namespace["audit"]("http://example.com/", max_hops=3, keep_bytes=100, max_body_bytes=100)
    )
    assert (first.status, first.next_url, first.error) == (302, "http://internal.example/", None)
    assert (second.status, second.url, second.error) == (
        None,
        "http://internal.example/",
        "destination_denied",
    )
    assert network.connected == [(PUBLIC, 80)]


@pytest.mark.parametrize("answer", [[], ["not-an-address"]])
def test_an_unusable_answer_is_a_connection_failure(monkeypatch, answer) -> None:
    _resolver(monkeypatch, {"example.com": [answer]})
    with pytest.raises(httpx.ConnectError):
        _get(_Network(), "http://example.com/")


def test_a_failed_lookup_is_a_connection_failure(monkeypatch) -> None:
    async def resolve(host: str, port: int) -> tuple[str, ...]:
        raise OSError("no such host")

    monkeypatch.setattr(public_http, "resolve_destination", resolve)
    with pytest.raises(httpx.ConnectError):
        _get(_Network(), "http://example.com/")


def test_the_connect_timeout_covers_the_lookup(monkeypatch) -> None:
    async def resolve(host: str, port: int) -> tuple[str, ...]:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    monkeypatch.setattr(public_http, "resolve_destination", resolve)
    with pytest.raises(httpx.ConnectTimeout):
        _get(_Network(), "http://example.com/", timeout=0.01)


def test_environment_proxies_are_not_used(monkeypatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")
    _resolver(monkeypatch, {"example.com": [[PUBLIC]]})
    network = _Network(_answer("200 OK"))
    assert _get(network, "http://example.com/").status_code == 200
    assert network.connected == [(PUBLIC, 80)]


def test_an_httpx_that_would_ignore_the_check_is_refused(monkeypatch) -> None:
    def without_pool(self, **kwargs) -> None:
        del kwargs

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "__init__", without_pool)
    with pytest.raises(RuntimeError, match="public address check"):
        PublicHttpTransport()
