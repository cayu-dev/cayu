"""Hop-by-hop public HTTP fetching for site audits."""

from __future__ import annotations

import asyncio
import dataclasses
import gzip
import hashlib
import re
from contextlib import aclosing
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from cayu import egress
from cayu.egress import (
    EgressDestinationDeniedError,
    FetchedHop,
    PublicHttpTransport,
    fetch_hops,
    public_fetch,
)


class _TrackingMockTransport(httpx.MockTransport):
    """MockTransport that records whether ``aclose`` was called."""

    def __init__(self, handler: Any) -> None:
        super().__init__(handler)
        self.closed_count = 0

    async def aclose(self) -> None:
        self.closed_count += 1
        await super().aclose()


class _ScriptedStream(httpx.AsyncByteStream):
    """Async stream yielding chunks and optionally raising an exception mid-body."""

    def __init__(
        self,
        chunks: list[bytes],
        *,
        error: BaseException | None = None,
    ) -> None:
        self._chunks = list(chunks)
        self._error = error
        self.yielded_count = 0
        self.closed = False

    async def __aiter__(self):
        for chunk in self._chunks:
            self.yielded_count += 1
            yield chunk
        if self._error is not None:
            raise self._error

    async def aclose(self) -> None:
        self.closed = True


async def _collect(url: str, **kwargs: Any) -> list[FetchedHop]:
    hops: list[FetchedHop] = []
    async with aclosing(fetch_hops(url, **kwargs)) as stream:
        async for hop in stream:
            hops.append(hop)
    return hops


def test_exports_and_frozen_record() -> None:
    exported = cast("Any", egress).__all__
    assert "fetch_hops" in exported
    assert "FetchedHop" in exported
    assert egress.fetch_hops is fetch_hops
    assert egress.FetchedHop is FetchedHop

    hop = FetchedHop(
        index=0,
        url="http://example.com/",
        status=200,
        headers=cast("Any", [("content-type", "text/plain")]),
        location=None,
        next_url=None,
        body_bytes=2,
        body_complete=True,
        body_sha256=hashlib.sha256(b"ok").hexdigest(),
        body=b"ok",
    )
    assert hop.headers == (("content-type", "text/plain"),)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cast("Any", hop).status = 404


def test_http_redirects_to_large_body_with_full_hash_and_kept_prefix() -> None:
    full_body = b"0123456789abcdef" * 512  # 8192 bytes

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "http://example.com/start":
            return httpx.Response(
                301,
                headers=[
                    ("Location", "https://example.com/mid"),
                    ("Set-Cookie", "a=1"),
                    ("Set-Cookie", "b=2"),
                ],
                content=b"moved",
            )
        if str(request.url) == "https://example.com/mid":
            return httpx.Response(
                302,
                headers={"Location": "/final?ok=1"},
                content=b"almost",
            )
        if str(request.url) == "https://example.com/final?ok=1":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                content=full_body,
            )
        raise AssertionError(f"unexpected URL: {request.url}")

    hops = asyncio.run(
        _collect(
            "http://example.com/start",
            transport=httpx.MockTransport(handler),
            keep_bytes=64,
        )
    )
    assert [hop.index for hop in hops] == [0, 1, 2]

    first, second, third = hops
    assert first.url == "http://example.com/start"
    assert first.status == 301
    assert first.location == "https://example.com/mid"
    assert first.next_url == "https://example.com/mid"
    assert [v for k, v in first.headers if k == "set-cookie"] == ["a=1", "b=2"]
    assert ("location", "https://example.com/mid") in first.headers
    assert first.body == b"moved"
    assert first.body_bytes == 5
    assert first.body_complete is True
    assert first.body_sha256 == hashlib.sha256(b"moved").hexdigest()
    assert first.error is None

    assert second.url == "https://example.com/mid"
    assert second.status == 302
    assert second.location == "/final?ok=1"
    assert second.next_url == "https://example.com/final?ok=1"
    assert second.body == b"almost"
    assert second.body_bytes == 6
    assert second.body_complete is True
    assert second.body_sha256 == hashlib.sha256(b"almost").hexdigest()
    assert second.error is None

    assert third.url == "https://example.com/final?ok=1"
    assert third.status == 200
    assert third.location is None
    assert third.next_url is None
    assert third.body_bytes == len(full_body)
    assert third.body_complete is True
    assert third.body_sha256 == hashlib.sha256(full_body).hexdigest()
    assert third.body == full_body[:64]
    assert third.error is None


@pytest.mark.parametrize("status_code", [301, 302, 303, 307, 308])
def test_follows_all_redirect_status_codes_with_get(status_code: int) -> None:
    methods: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        if str(request.url) == "http://example.com/a":
            return httpx.Response(status_code, headers={"Location": "/b"})
        return httpx.Response(200, content=b"done")

    hops = asyncio.run(_collect("http://example.com/a", transport=httpx.MockTransport(handler)))
    assert methods == ["GET", "GET"]
    assert [(h.status, h.location, h.next_url, h.error) for h in hops] == [
        (status_code, "/b", "http://example.com/b", None),
        (200, None, None, None),
    ]


def test_non_redirect_or_locationless_302_stops_cleanly() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/201":
            return httpx.Response(201, headers={"Location": "http://[::1"}, content=b"created")
        return httpx.Response(302, content=b"no-location")

    transport = httpx.MockTransport(handler)
    (hop_201,) = asyncio.run(_collect("http://example.com/201", transport=transport, keep_bytes=32))
    assert (hop_201.status, hop_201.location, hop_201.next_url, hop_201.error) == (
        201,
        None,
        None,
        None,
    )
    assert ("location", "http://[::1") in hop_201.headers

    (hop_302,) = asyncio.run(_collect("http://example.com/302", transport=transport, keep_bytes=32))
    assert (hop_302.status, hop_302.location, hop_302.next_url, hop_302.error) == (
        302,
        None,
        None,
        None,
    )


def test_body_bytes_and_hash_measure_wire_bytes_before_decompression() -> None:
    compressed = gzip.compress(b"a" * 50_000)
    seen_accept_encoding: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_accept_encoding.append(request.headers["accept-encoding"])
        if request.url.path == "/stream":
            return httpx.Response(
                200,
                headers={"Content-Encoding": "gzip"},
                stream=_ScriptedStream([compressed[:16], compressed[16:]]),
            )
        return httpx.Response(200, headers={"Content-Encoding": "gzip"}, content=compressed)

    transport = httpx.MockTransport(handler)
    (hop_mock,) = asyncio.run(
        _collect("http://example.com/mock", transport=transport, keep_bytes=20)
    )
    (hop_stream,) = asyncio.run(
        _collect(
            "http://example.com/stream",
            transport=transport,
            headers={"Accept-Encoding": "gzip"},
            keep_bytes=20,
        )
    )

    assert seen_accept_encoding == ["identity", "gzip"]
    for hop in (hop_mock, hop_stream):
        assert hop.body_bytes == len(compressed)
        assert hop.body_complete is True
        assert hop.body_sha256 == hashlib.sha256(compressed).hexdigest()
        assert hop.body == compressed[:20]


def test_max_body_bytes_bounds_reading_and_omits_hash_when_reached() -> None:
    stream_over = _ScriptedStream([b"12345", b"67890", b"should-not-read"])
    stream_exact = _ScriptedStream([b"12345", b"67890"])
    stream_under = _ScriptedStream([b"12345", b"6789"])
    stream_zero = _ScriptedStream([b"should-not-read"])
    stream_redirect = _ScriptedStream([b"0123456789", b"extra"])

    def handler(request: httpx.Request) -> httpx.Response:
        mapping = {
            "/over": httpx.Response(200, stream=stream_over),
            "/exact": httpx.Response(200, stream=stream_exact),
            "/under": httpx.Response(200, stream=stream_under),
            "/zero": httpx.Response(200, stream=stream_zero),
            "/redir": httpx.Response(302, headers={"Location": "/under"}, stream=stream_redirect),
        }
        return mapping[request.url.path]

    transport = httpx.MockTransport(handler)
    (over,) = asyncio.run(
        _collect("http://example.com/over", transport=transport, keep_bytes=8, max_body_bytes=10)
    )
    assert over.body_bytes == 10
    assert over.body_complete is False
    assert over.body_sha256 is None
    assert over.body == b"12345678"
    assert stream_over.yielded_count == 2
    assert stream_over.closed is True

    (exact,) = asyncio.run(
        _collect("http://example.com/exact", transport=transport, keep_bytes=20, max_body_bytes=10)
    )
    assert exact.body_bytes == 10
    assert exact.body_complete is False
    assert exact.body_sha256 is None
    assert exact.body == b"1234567890"

    (under,) = asyncio.run(
        _collect("http://example.com/under", transport=transport, keep_bytes=4, max_body_bytes=10)
    )
    assert under.body_bytes == 9
    assert under.body_complete is True
    assert under.body_sha256 == hashlib.sha256(b"123456789").hexdigest()
    assert under.body == b"1234"

    (zero,) = asyncio.run(
        _collect("http://example.com/zero", transport=transport, keep_bytes=10, max_body_bytes=0)
    )
    assert (zero.body_bytes, zero.body_complete, zero.body_sha256, zero.body) == (
        0,
        False,
        None,
        b"",
    )
    assert stream_zero.yielded_count == 0
    assert stream_zero.closed is True

    # Reset /under stream for redirect test.
    stream_under_2 = _ScriptedStream([b"ok"])

    def redirect_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/redir":
            return httpx.Response(302, headers={"Location": "/end"}, stream=stream_redirect)
        return httpx.Response(200, stream=stream_under_2)

    first, second = asyncio.run(
        _collect(
            "http://example.com/redir",
            transport=httpx.MockTransport(redirect_handler),
            max_body_bytes=5,
        )
    )
    assert (first.status, first.body_bytes, first.body_complete, first.error) == (
        302,
        5,
        False,
        None,
    )
    assert (second.status, second.body_bytes, second.body_complete, second.error) == (
        200,
        2,
        True,
        None,
    )


def test_redirect_to_private_address_keeps_earlier_hops_and_records_destination_denied() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "example.com":
            return httpx.Response(
                302,
                headers={"Location": "http://169.254.169.254/latest/meta-data/"},
                content=b"redirecting",
            )
        raise EgressDestinationDeniedError("The destination is not a public address.")

    hops = asyncio.run(
        _collect("http://example.com/", transport=httpx.MockTransport(handler), keep_bytes=64)
    )
    assert len(hops) == 2
    first, second = hops
    assert (first.index, first.status, first.location, first.next_url, first.error) == (
        0,
        302,
        "http://169.254.169.254/latest/meta-data/",
        "http://169.254.169.254/latest/meta-data/",
        None,
    )
    assert first.body == b"redirecting"
    assert (second.index, second.url, second.status, second.headers, second.error) == (
        1,
        "http://169.254.169.254/latest/meta-data/",
        None,
        (),
        "destination_denied",
    )
    assert (second.body_bytes, second.body_complete, second.body_sha256, second.body) == (
        0,
        False,
        None,
        b"",
    )


def test_default_transport_refuses_loopback_as_destination_denied() -> None:
    (hop,) = asyncio.run(_collect("http://127.0.0.1/"))
    assert hop.index == 0
    assert hop.url == "http://127.0.0.1/"
    assert hop.status is None
    assert hop.error == "destination_denied"


@pytest.mark.parametrize(
    "bad_location",
    [
        "http://[::1",
        "http://example.com:99999/bad",
        "https:///nohost",
        "https://xn--abc.com/",
        "https://xn--/",
        "//xn--abc.com/path",
        "mailto:audit@example.com",
        "javascript:alert(1)",
        "file:///etc/passwd",
        "",
        "   ",
    ],
)
def test_malformed_or_non_http_location_records_invalid_redirect_without_losing_hop(
    bad_location: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start":
            return httpx.Response(302, headers={"Location": "/bad"}, content=b"step0")
        return httpx.Response(
            302,
            headers=[("Location", bad_location), ("X-Hop", "one")],
            content=b"redirect-body",
        )

    hops = asyncio.run(
        _collect("http://example.com/start", transport=httpx.MockTransport(handler), keep_bytes=64)
    )
    assert len(hops) == 2
    first, second = hops
    assert (first.status, first.next_url, first.error) == (302, "http://example.com/bad", None)
    assert second.index == 1
    assert second.status == 302
    assert second.location == bad_location
    assert second.next_url is None
    assert ("location", bad_location) in second.headers
    assert ("x-hop", "one") in second.headers
    assert second.body == b"redirect-body"
    assert second.body_bytes == len(b"redirect-body")
    assert second.body_complete is True
    assert second.body_sha256 == hashlib.sha256(b"redirect-body").hexdigest()
    assert second.error == "invalid_redirect"


def test_duplicate_location_headers_record_invalid_redirect() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302,
            headers=[
                ("Location", "http://example.com/a"),
                ("Location", "http://example.com/b"),
            ],
        )

    (hop,) = asyncio.run(_collect("http://example.com/", transport=httpx.MockTransport(handler)))
    assert hop.status == 302
    assert hop.location == "http://example.com/a, http://example.com/b"
    assert hop.next_url is None
    assert hop.error == "invalid_redirect"


@pytest.mark.parametrize(
    ("exc", "expected_error"),
    [
        (httpx.ConnectError("name did not resolve"), "connect_failed"),
        (httpx.ConnectTimeout("connect timed out"), "timeout"),
        (httpx.ReadTimeout("read timed out"), "timeout"),
        (httpx.RemoteProtocolError("server disconnected"), "connection_lost"),
        (httpx.ReadError("reset by peer"), "connection_lost"),
    ],
)
def test_send_failures_keep_earlier_hops_and_record_error(
    exc: Exception, expected_error: str
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start":
            return httpx.Response(302, headers={"Location": "/next"}, content=b"hop0")
        raise exc

    first, second = asyncio.run(
        _collect("http://example.com/start", transport=httpx.MockTransport(handler), keep_bytes=32)
    )
    assert (first.status, first.body, first.error) == (302, b"hop0", None)
    assert second.index == 1
    assert second.url == "http://example.com/next"
    assert second.status is None
    assert second.headers == ()
    assert second.body_bytes == 0
    assert second.body_complete is False
    assert second.body_sha256 is None
    assert second.body == b""
    assert second.error == expected_error


@pytest.mark.parametrize(
    ("stream_error", "expected_error"),
    [
        (httpx.ReadError("connection dropped"), "connection_lost"),
        (httpx.RemoteProtocolError("premature EOF"), "connection_lost"),
        (httpx.ReadTimeout("body stalled"), "timeout"),
    ],
)
def test_mid_body_failure_keeps_status_headers_and_partial_bytes(
    stream_error: Exception, expected_error: str
) -> None:
    stream = _ScriptedStream([b"hello ", b"world"], error=stream_error)
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.path == "/start":
            return httpx.Response(302, headers={"Location": "/cut"}, content=b"hop0")
        return httpx.Response(
            200,
            headers={"Content-Type": "text/plain", "X-Tag": "partial"},
            stream=stream,
        )

    first, second = asyncio.run(
        _collect("http://example.com/start", transport=httpx.MockTransport(handler), keep_bytes=8)
    )
    assert first.error is None
    assert second.status == 200
    assert ("x-tag", "partial") in second.headers
    assert second.body_bytes == 11
    assert second.body == b"hello wo"
    assert second.body_complete is False
    assert second.body_sha256 is None
    assert second.error == expected_error
    assert stream.closed is True
    assert seen == ["http://example.com/start", "http://example.com/cut"]


def test_mid_body_failure_on_redirect_does_not_follow_next_hop() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(
            302,
            headers={"Location": "/never-fetched"},
            stream=_ScriptedStream([b"part"], error=httpx.ReadError("reset")),
        )

    (hop,) = asyncio.run(
        _collect("http://example.com/start", transport=httpx.MockTransport(handler), keep_bytes=16)
    )
    assert hop.status == 302
    assert hop.location == "/never-fetched"
    assert hop.next_url == "http://example.com/never-fetched"
    assert hop.body == b"part"
    assert hop.body_complete is False
    assert hop.body_sha256 is None
    assert hop.error == "connection_lost"
    assert seen == ["http://example.com/start"]


def test_hop_is_yielded_before_next_request_and_has_no_redirect_limit() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        step = int(request.url.path.lstrip("/") or "0")
        return httpx.Response(302, headers={"Location": f"/{step + 1}"})

    async def scenario() -> list[int]:
        indices: list[int] = []
        async with aclosing(
            fetch_hops("http://example.com/0", transport=httpx.MockTransport(handler))
        ) as hops:
            async for hop in hops:
                # Only requests up to the yielded hop have been sent so far.
                assert len(seen) == hop.index + 1
                indices.append(hop.index)
                if hop.index == 14:
                    break
        return indices

    indices = asyncio.run(scenario())
    assert indices == list(range(15))
    assert len(seen) == 15


def test_headers_strip_authorization_and_cookie_off_origin_and_keep_http_to_https_upgrade() -> None:
    recorded: list[tuple[str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append((str(request.url), dict(request.headers)))
        routes = {
            "http://example.com/0": (
                302,
                [("Location", "/1"), ("Set-Cookie", "server=should-not-overwrite")],
            ),
            "http://example.com/1": (302, [("Location", "https://example.com/2")]),
            "https://example.com/2": (302, [("Location", "https://other.example/3")]),
            "https://other.example/3": (302, [("Location", "https://example.com:8443/4")]),
            "https://example.com:8443/4": (200, []),
        }
        status, headers = routes[str(request.url)]
        return httpx.Response(status, headers=headers)

    hops = asyncio.run(
        _collect(
            "http://example.com/0",
            transport=httpx.MockTransport(handler),
            headers={
                "User-Agent": "site-audit/1",
                "authorization": "Bearer top-secret",
                "COOKIE": "session=caller",
            },
        )
    )
    assert len(hops) == 5

    for idx in (0, 1, 2):
        _, hdrs = recorded[idx]
        assert hdrs["user-agent"] == "site-audit/1"
        assert hdrs["authorization"] == "Bearer top-secret"
        assert hdrs["cookie"] == "session=caller"

    for idx in (3, 4):
        _, hdrs = recorded[idx]
        assert hdrs["user-agent"] == "site-audit/1"
        assert "authorization" not in hdrs
        assert "cookie" not in hdrs


def test_https_to_http_downgrade_strips_authorization_and_cookie() -> None:
    recorded: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append(dict(request.headers))
        if request.url.scheme == "https":
            return httpx.Response(302, headers={"Location": "http://example.com/plain"})
        return httpx.Response(200)

    hops = asyncio.run(
        _collect(
            "https://example.com/secure",
            transport=httpx.MockTransport(handler),
            headers={"Authorization": "Bearer secret", "Cookie": "sid=1", "X-Audit": "yes"},
        )
    )
    assert len(hops) == 2
    assert recorded[0]["authorization"] == "Bearer secret"
    assert recorded[0]["cookie"] == "sid=1"
    assert "authorization" not in recorded[1]
    assert "cookie" not in recorded[1]
    assert recorded[1]["x-audit"] == "yes"


def test_non_ascii_raw_byte_headers_are_preserved() -> None:
    seen_raw: list[list[tuple[bytes, bytes]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_raw.append(list(request.headers.raw))
        if request.url.host == "example.com":
            return httpx.Response(302, headers={"Location": "https://other.example/next"})
        return httpx.Response(200, content=b"ok")

    hops = asyncio.run(
        _collect(
            "http://example.com/start",
            transport=httpx.MockTransport(handler),
            headers=httpx.Headers({b"X-Name": b"caf\xe9", b"Authorization": b"Bearer tok"}),
        )
    )
    assert [hop.status for hop in hops] == [302, 200]
    assert (b"X-Name", b"caf\xe9") in seen_raw[0]
    assert (b"Authorization", b"Bearer tok") in seen_raw[0]
    assert (b"X-Name", b"caf\xe9") in seen_raw[1]
    assert all(name.lower() != b"authorization" for name, _ in seen_raw[1])


def test_passed_transport_stays_open_and_default_transport_is_closed(monkeypatch) -> None:
    transport = _TrackingMockTransport(lambda req: httpx.Response(200, content=b"ok"))
    first = asyncio.run(_collect("http://example.com/1", transport=transport))
    second = asyncio.run(_collect("http://example.com/2", transport=transport))
    assert first[0].status == 200
    assert second[0].status == 200
    assert transport.closed_count == 0

    # Early break inside aclosing also keeps a passed transport open.
    async def break_early() -> None:
        loop_transport = _TrackingMockTransport(
            lambda req: httpx.Response(302, headers={"Location": "/again"})
        )
        async with aclosing(fetch_hops("http://example.com/0", transport=loop_transport)) as hops:
            async for _ in hops:
                break
        assert loop_transport.closed_count == 0

    asyncio.run(break_early())

    # Default PublicHttpTransport is created and closed at the end.
    created: list[_TrackingMockTransport] = []

    def fake_public_transport() -> _TrackingMockTransport:
        t = _TrackingMockTransport(lambda req: httpx.Response(200, content=b"ok"))
        created.append(t)
        return t

    monkeypatch.setattr(public_fetch, "PublicHttpTransport", fake_public_transport)
    (hop,) = asyncio.run(_collect("http://example.com/"))
    assert hop.status == 200
    assert len(created) == 1
    assert created[0].closed_count == 1


def test_cancellation_and_programming_errors_propagate() -> None:
    def buggy_handler(request: httpx.Request) -> httpx.Response:
        raise RuntimeError("bug in caller transport")

    with pytest.raises(RuntimeError, match="bug in caller transport"):
        asyncio.run(_collect("http://example.com/", transport=httpx.MockTransport(buggy_handler)))

    async def cancel_scenario() -> None:
        started = asyncio.Event()

        async def slow_handler(request: httpx.Request) -> httpx.Response:
            started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        task = asyncio.create_task(
            _collect("http://example.com/", transport=httpx.MockTransport(slow_handler))
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_scenario())


def test_argument_validation_is_eager() -> None:
    with pytest.raises(TypeError, match="url"):
        fetch_hops(cast("Any", 123))
    for bad_url in (
        "",
        "   ",
        "/relative",
        "mailto:a@example.com",
        "http://[::1",
        "http://a:99999",
        "https://xn--abc.com/",
    ):
        with pytest.raises(ValueError, match="url"):
            fetch_hops(bad_url)
    with pytest.raises(TypeError, match="transport"):
        fetch_hops("http://example.com/", transport=cast("Any", "bad"))
    with pytest.raises(TypeError, match="headers"):
        fetch_hops("http://example.com/", headers=cast("Any", "User-Agent: x"))
    with pytest.raises(TypeError, match="timeout"):
        fetch_hops("http://example.com/", timeout=True)
    for bad_timeout in (0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="timeout"):
            fetch_hops("http://example.com/", timeout=bad_timeout)
    with pytest.raises(TypeError, match="keep_bytes"):
        fetch_hops("http://example.com/", keep_bytes=True)
    with pytest.raises(ValueError, match="keep_bytes"):
        fetch_hops("http://example.com/", keep_bytes=-1)
    with pytest.raises(TypeError, match="max_body_bytes"):
        fetch_hops("http://example.com/", max_body_bytes=False)
    with pytest.raises(ValueError, match="max_body_bytes"):
        fetch_hops("http://example.com/", max_body_bytes=-1)


def test_timeout_accepts_float_httpx_timeout_and_none() -> None:
    seen_timeouts: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_timeouts.append(dict(request.extensions["timeout"]))
        return httpx.Response(200)

    transport = httpx.MockTransport(handler)
    asyncio.run(_collect("http://example.com/", transport=transport))
    asyncio.run(_collect("http://example.com/", transport=transport, timeout=12.5))
    asyncio.run(
        _collect(
            "http://example.com/",
            transport=transport,
            timeout=httpx.Timeout(3.0, read=15.0),
        )
    )
    asyncio.run(_collect("http://example.com/", transport=transport, timeout=None))

    assert seen_timeouts[0] == httpx.AsyncClient().timeout.as_dict()
    assert seen_timeouts[1] == httpx.Timeout(12.5).as_dict()
    assert seen_timeouts[2] == httpx.Timeout(3.0, read=15.0).as_dict()
    assert seen_timeouts[3] == httpx.Timeout(None).as_dict()


def test_docs_web_fetch_example_runs(monkeypatch) -> None:
    doc = Path(__file__).parents[2] / "docs/web-fetch.md"
    section = doc.read_text(encoding="utf-8").split("## An application's own requests\n", 1)[1]
    match = re.search(r"```python\n(.*?)```", section, re.DOTALL)
    assert match is not None

    namespace: dict[str, Any] = {}
    exec(compile(match.group(1), "docs/web-fetch.md", "exec"), namespace)

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "http://example.com/":
            return httpx.Response(
                302, headers={"Location": "https://example.com/ok"}, content=b"go"
            )
        return httpx.Response(200, content=b"hello world")

    monkeypatch.setattr(public_fetch, "PublicHttpTransport", lambda: httpx.MockTransport(handler))
    hops = asyncio.run(namespace["audit"]("http://example.com/", max_hops=5, keep_bytes=5))
    assert [hop.status for hop in hops] == [302, 200]
    assert hops[1].body == b"hello"
    assert hops[1].body_bytes == 11
    assert hops[1].body_sha256 == hashlib.sha256(b"hello world").hexdigest()
    assert isinstance(PublicHttpTransport(), httpx.AsyncBaseTransport)
