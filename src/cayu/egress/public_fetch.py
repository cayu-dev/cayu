"""Hop-by-hop public HTTP fetching for site audits and redirect inspection.

``fetch_hops`` streams GET requests over ``PublicHttpTransport`` by default and
yields one frozen :class:`FetchedHop` per address as soon as that hop finishes,
before the next connection is opened::

    from contextlib import aclosing

    from cayu.egress import fetch_hops

    async with aclosing(fetch_hops(url, keep_bytes=65_536)) as hops:
        async for hop in hops:
            await save(hop)
            if hop.index == 9:
                break

There is no built-in redirect limit: a redirect loop continues until the caller
leaves the loop. Leaving ``max_body_bytes=None`` reads each hop's full body so
it can be hashed; against an untrusted site that means unbounded time and
traffic, while memory stays bounded because only ``keep_bytes`` are kept.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from cayu.egress.errors import EgressDestinationDeniedError
from cayu.egress.public_http import PublicHttpTransport

FetchHopError = Literal[
    "destination_denied",
    "connect_failed",
    "timeout",
    "connection_lost",
    "invalid_redirect",
]

_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
_SENSITIVE_CROSS_ORIGIN_HEADERS = frozenset({b"authorization", b"cookie"})


class _DefaultTimeoutType:
    """Sentinel that leaves timeout selection to HTTPX's ``AsyncClient`` default."""

    def __repr__(self) -> str:
        return "HTTPX_DEFAULT_TIMEOUT"


_DEFAULT_TIMEOUT = _DefaultTimeoutType()


@dataclass(frozen=True)
class FetchedHop:
    """The recorded result of one address visited by :func:`fetch_hops`."""

    index: int
    url: str
    status: int | None
    headers: tuple[tuple[str, str], ...]
    location: str | None
    next_url: str | None
    body_bytes: int
    body_complete: bool
    body_sha256: str | None
    body: bytes
    error: FetchHopError | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "headers",
            tuple((name, value) for name, value in self.headers),
        )


class _BorrowedTransport(httpx.AsyncBaseTransport):
    """Forwards requests to a caller-owned transport without closing it."""

    def __init__(self, transport: httpx.AsyncBaseTransport) -> None:
        self._transport = transport

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self._transport.handle_async_request(request)

    async def aclose(self) -> None:
        return None


def _port_or_default(url: httpx.URL) -> int | None:
    if url.port is not None:
        return url.port
    if url.scheme == "http":
        return 80
    if url.scheme == "https":
        return 443
    return None


def _keeps_origin_headers(initial: httpx.URL, current: httpx.URL) -> bool:
    """Whether ``current`` keeps sensitive headers from ``initial``'s origin.

    Matches HTTPX's rule: the same scheme, host and effective port, or a direct
    ``http`` (port 80) to ``https`` (port 443) upgrade on the same host.
    """

    if initial.host != current.host:
        return False
    initial_port = _port_or_default(initial)
    current_port = _port_or_default(current)
    if initial.scheme == current.scheme and initial_port == current_port:
        return True
    return (
        initial.scheme == "http"
        and initial_port == 80
        and current.scheme == "https"
        and current_port == 443
    )


def _resolve_redirect(current_url: httpx.URL, location: str) -> httpx.URL | None:
    """Resolve a redirect ``Location`` header against ``current_url``."""

    if not location.strip():
        return None
    try:
        parsed = httpx.URL(location)
        if parsed.scheme:
            if parsed.scheme not in {"http", "https"} or not parsed.host:
                return None
            resolved = parsed
        else:
            resolved = current_url.join(parsed)
            if resolved.scheme not in {"http", "https"} or not resolved.host:
                return None
        if resolved.port is not None and not (1 <= resolved.port <= 65535):
            return None
        if current_url.fragment and not resolved.fragment:
            resolved = resolved.copy_with(fragment=current_url.fragment)
        # Validate host decoding (e.g. IDNA/Punycode) eagerly before yielding.
        _ = resolved.host
        return resolved
    except (httpx.InvalidURL, UnicodeError, ValueError):
        return None


def _headers_for_hop(
    caller_headers: tuple[tuple[bytes, bytes], ...],
    initial_url: httpx.URL,
    current_url: httpx.URL,
) -> httpx.Headers:
    same_origin = _keeps_origin_headers(initial_url, current_url)
    hop_headers: list[tuple[bytes, bytes]] = []
    has_accept_encoding = False
    for name, value in caller_headers:
        lower = name.lower()
        if not same_origin and lower in _SENSITIVE_CROSS_ORIGIN_HEADERS:
            continue
        if lower == b"host" and current_url.netloc != initial_url.netloc:
            continue
        if lower == b"accept-encoding":
            has_accept_encoding = True
        hop_headers.append((name, value))
    if not has_accept_encoding:
        hop_headers.append((b"Accept-Encoding", b"identity"))
    return httpx.Headers(hop_headers)


async def _iter_raw_chunks(response: httpx.Response) -> AsyncIterator[bytes]:
    """Yield raw wire bytes before decompression for streaming and mock responses."""

    if not response.is_stream_consumed:
        async for chunk in response.aiter_raw():
            if chunk:
                yield chunk
        return
    # httpx.MockTransport returns Response(content=...) already marked consumed
    # with its raw ByteStream preserved on response.stream.
    yielded = False
    if isinstance(response.stream, httpx.AsyncByteStream):
        async for chunk in response.stream:
            if chunk:
                yielded = True
                yield chunk
    elif isinstance(response.stream, httpx.SyncByteStream):
        for chunk in response.stream:
            if chunk:
                yielded = True
                yield chunk
    if not yielded and response.content:
        yield response.content


def fetch_hops(
    url: str,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    headers: Mapping[str, str]
    | Mapping[bytes, bytes]
    | Sequence[tuple[str, str]]
    | Sequence[tuple[bytes, bytes]]
    | httpx.Headers
    | None = None,
    timeout: float | httpx.Timeout | None | _DefaultTimeoutType = _DEFAULT_TIMEOUT,
    keep_bytes: int = 0,
    max_body_bytes: int | None = None,
) -> AsyncGenerator[FetchedHop, None]:
    """Fetch ``url`` with ``GET``, yielding one :class:`FetchedHop` per hop.

    Each hop is yielded as soon as its response finishes and is closed, before
    opening a connection for the next redirect target, so callers can persist
    progress incrementally and stop by leaving the loop (wrap with
    ``contextlib.aclosing`` when stopping early). There is no redirect limit: a
    redirect loop runs until the caller stops.

    ``body_bytes``, ``body_sha256`` and ``body`` measure and retain the raw
    bytes as sent before decompression; ``body`` keeps at most the first
    ``keep_bytes`` bytes and ``body_sha256`` is populated only when the body is
    read to its end. ``max_body_bytes`` is optional (``None`` by default): a
    body that reaches it stops reading and is recorded with
    ``body_complete=False`` and ``body_sha256=None``. Leaving
    ``max_body_bytes=None`` against an untrusted site can consume unbounded time
    and network traffic, though memory stays bounded by ``keep_bytes``.

    ``headers`` are sent on every hop sharing the first address's origin (an
    ``http``-to-``https`` upgrade on the same host counts as the same origin,
    matching HTTPX); ``Authorization`` and ``Cookie`` are omitted on any other
    origin.

    Network failures, timeouts, refused addresses and invalid redirects end the
    chain with a hop carrying ``error`` instead of raising: ``destination_denied``,
    ``connect_failed`` (including DNS resolution failures), ``timeout``,
    ``connection_lost`` and ``invalid_redirect``. Cancellation and programming
    errors are raised as usual.

    When ``transport`` is omitted, a fresh :class:`PublicHttpTransport` is
    created and closed when the iterator finishes or is closed. A caller-passed
    transport (such as an ``httpx.MockTransport``) stays open.
    """

    if not isinstance(url, str):
        raise TypeError("url must be a string.")
    if not url.strip():
        raise ValueError("url must be an absolute http or https URL.")
    try:
        initial_url = httpx.URL(url)
        initial_host = initial_url.host
    except (httpx.InvalidURL, UnicodeError, ValueError) as exc:
        raise ValueError("url must be an absolute http or https URL.") from exc
    if (
        initial_url.scheme not in {"http", "https"}
        or not initial_host
        or (initial_url.port is not None and not (1 <= initial_url.port <= 65535))
    ):
        raise ValueError("url must be an absolute http or https URL.")

    if transport is not None and not isinstance(transport, httpx.AsyncBaseTransport):
        raise TypeError("transport must be an httpx.AsyncBaseTransport or None.")

    caller_headers: tuple[tuple[bytes, bytes], ...] = ()
    if headers is not None:
        if isinstance(headers, (str, bytes, bytearray)):
            raise TypeError("headers must be a mapping or sequence of (name, value) pairs.")
        caller_headers = tuple(httpx.Headers(headers).raw)

    client_timeout: float | httpx.Timeout | None | _DefaultTimeoutType
    if timeout is _DEFAULT_TIMEOUT or timeout is httpx.USE_CLIENT_DEFAULT:
        client_timeout = _DEFAULT_TIMEOUT
    elif timeout is None or isinstance(timeout, httpx.Timeout):
        client_timeout = timeout
    elif isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise TypeError("timeout must be a positive number, an httpx.Timeout, or None.")
    elif not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive finite number, an httpx.Timeout, or None.")
    else:
        client_timeout = float(timeout)

    if isinstance(keep_bytes, bool) or not isinstance(keep_bytes, int):
        raise TypeError("keep_bytes must be a non-negative integer.")
    if keep_bytes < 0:
        raise ValueError("keep_bytes must be a non-negative integer.")

    if max_body_bytes is not None:
        if isinstance(max_body_bytes, bool) or not isinstance(max_body_bytes, int):
            raise TypeError("max_body_bytes must be a non-negative integer or None.")
        if max_body_bytes < 0:
            raise ValueError("max_body_bytes must be a non-negative integer or None.")

    return _fetch_hops_stream(
        initial_url,
        transport=transport,
        caller_headers=caller_headers,
        timeout=client_timeout,
        keep_bytes=keep_bytes,
        max_body_bytes=max_body_bytes,
    )


async def _fetch_hops_stream(
    initial_url: httpx.URL,
    *,
    transport: httpx.AsyncBaseTransport | None,
    caller_headers: tuple[tuple[bytes, bytes], ...],
    timeout: float | httpx.Timeout | None | _DefaultTimeoutType,
    keep_bytes: int,
    max_body_bytes: int | None,
) -> AsyncGenerator[FetchedHop, None]:
    client_transport: httpx.AsyncBaseTransport = (
        PublicHttpTransport() if transport is None else _BorrowedTransport(transport)
    )
    captured_headers: tuple[tuple[str, str], ...] | None = None
    captured_locations: list[str] = []

    async def capture_response(response: httpx.Response) -> None:
        nonlocal captured_headers, captured_locations
        captured_headers = tuple(response.headers.multi_items())
        captured_locations = response.headers.get_list("location")
        # Strip Location before HTTPX parses it inside client.send(), so a
        # malformed Location never raises and loses the redirect response.
        if "location" in response.headers:
            del response.headers["location"]

    client_kwargs: dict[str, Any] = {
        "transport": client_transport,
        "follow_redirects": False,
        "trust_env": False,
        "event_hooks": {"response": [capture_response]},
    }
    if timeout is not _DEFAULT_TIMEOUT:
        client_kwargs["timeout"] = timeout

    async with httpx.AsyncClient(**client_kwargs) as client:
        current_url = initial_url
        index = 0
        while True:
            client.cookies.clear()
            hop_headers = _headers_for_hop(caller_headers, initial_url, current_url)
            captured_headers = None
            captured_locations = []
            status: int | None = None
            hop_url = str(current_url)
            raw_headers: tuple[tuple[str, str], ...] = ()
            location: str | None = None
            next_url_obj: httpx.URL | None = None
            redirect_error: FetchHopError | None = None
            hasher = hashlib.sha256()
            kept = bytearray()
            body_bytes = 0
            body_complete = False
            hop_error: FetchHopError | None = None

            try:
                async with client.stream("GET", current_url, headers=hop_headers) as response:
                    status = response.status_code
                    hop_url = str(response.request.url)
                    raw_headers = (
                        captured_headers
                        if captured_headers is not None
                        else tuple(response.headers.multi_items())
                    )
                    if response.status_code in _REDIRECT_STATUS_CODES and captured_locations:
                        if len(captured_locations) > 1:
                            location = ", ".join(captured_locations)
                            redirect_error = "invalid_redirect"
                        else:
                            location = captured_locations[0]
                            next_url_obj = _resolve_redirect(current_url, location)
                            if next_url_obj is None:
                                redirect_error = "invalid_redirect"

                    try:
                        if max_body_bytes != 0:
                            body_complete = True
                            async for chunk in _iter_raw_chunks(response):
                                if max_body_bytes is not None:
                                    remaining = max_body_bytes - body_bytes
                                    if len(chunk) >= remaining:
                                        take = chunk[:remaining]
                                        body_bytes += len(take)
                                        if len(kept) < keep_bytes:
                                            kept.extend(take[: keep_bytes - len(kept)])
                                        body_complete = False
                                        break
                                body_bytes += len(chunk)
                                hasher.update(chunk)
                                if len(kept) < keep_bytes:
                                    kept.extend(chunk[: keep_bytes - len(kept)])
                    except (httpx.TimeoutException, TimeoutError):
                        body_complete = False
                        hop_error = "timeout"
                    except (httpx.NetworkError, httpx.RemoteProtocolError):
                        body_complete = False
                        hop_error = "connection_lost"
            except EgressDestinationDeniedError:
                body_complete = False
                if hop_error is None:
                    hop_error = "destination_denied"
            except (httpx.TimeoutException, TimeoutError):
                body_complete = False
                if hop_error is None:
                    hop_error = "timeout"
            except httpx.ConnectError:
                body_complete = False
                if hop_error is None:
                    hop_error = "connect_failed" if status is None else "connection_lost"
            except (httpx.NetworkError, httpx.RemoteProtocolError):
                body_complete = False
                if hop_error is None:
                    hop_error = "connection_lost"

            if hop_error is None:
                hop_error = redirect_error

            yield FetchedHop(
                index=index,
                url=hop_url,
                status=status,
                headers=raw_headers,
                location=location,
                next_url=None if next_url_obj is None else str(next_url_obj),
                body_bytes=body_bytes,
                body_complete=body_complete,
                body_sha256=hasher.hexdigest() if body_complete else None,
                body=bytes(kept),
                error=hop_error,
            )

            if hop_error is not None or next_url_obj is None:
                return
            current_url = next_url_obj
            index += 1


__all__ = ["FetchedHop", "fetch_hops"]
