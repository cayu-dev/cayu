"""HTTP for an application's own requests that reaches only public addresses.

``PublicHttpTransport`` is an HTTPX transport, so the application keeps its own
client, methods, headers, statuses and bodies::

    async with httpx.AsyncClient(transport=PublicHttpTransport()) as client:
        response = await client.get(url)

The address check is part of opening the connection and is offered no other way:
a check that returned an address or a verdict could be followed by a connection
to somewhere else.
"""

from __future__ import annotations

import asyncio
import ssl
from typing import Any, cast

import certifi
import httpcore
import httpx

from cayu.egress._resolution import (
    InvalidResolvedAddressError,
    ProhibitedResolvedAddressError,
    resolve_destination,
    validated_resolved_address,
)
from cayu.egress.errors import EgressDestinationDeniedError


class PublicHttpTransport(httpx.AsyncHTTPTransport):
    """An HTTPX transport that connects only to public addresses.

    Each new connection resolves the host once, requires every answer to be a
    public address, and connects to those answers and nothing else, so a name
    that resolves differently a moment later changes nothing. A redirect the
    client follows to another origin opens its own connection and passes the same
    check. A refused destination raises ``EgressDestinationDeniedError`` before
    any connection is opened; a name that does not resolve raises
    ``httpx.ConnectError``.

    A kept-alive connection is reused only for the scheme, host and port it was
    opened for, and stays at the address it was admitted to. TLS verifies the
    request's own host, against certifi's roots unless ``ssl_context`` says
    otherwise. No proxy is used, from the environment or otherwise: a proxy would
    resolve the name again itself.

    The transport decides addresses only. Schemes, ports, response sizes, elapsed
    time and how many redirects to follow stay with the application's client. It
    does not isolate the process: other code in it can still connect anywhere.
    """

    def __init__(self, *, ssl_context: ssl.SSLContext | None = None) -> None:
        if ssl_context is not None and not isinstance(ssl_context, ssl.SSLContext):
            raise TypeError("ssl_context must be an ssl.SSLContext.")
        context = ssl_context or ssl.create_default_context(cafile=certifi.where())
        super().__init__(verify=context, trust_env=False, retries=0)
        # HTTPX has no public way to give its transport a network backend, so the one
        # in the pool it built is replaced, which keeps HTTPX's own pool limits. An
        # HTTPX or httpcore that keeps it elsewhere would ignore the replacement and
        # connect unchecked, so it is refused.
        pool = getattr(self, "_pool", None)
        if not isinstance(pool, httpcore.AsyncConnectionPool) or not isinstance(
            getattr(pool, "_network_backend", None), httpcore.AsyncNetworkBackend
        ):
            raise RuntimeError("This HTTPX version can't carry the public address check.")
        pool._network_backend = _PublicNetworkBackend()


class _PublicNetworkBackend(httpcore.AsyncNetworkBackend):
    """Opens TCP connections to admitted public addresses and nothing else."""

    def __init__(self) -> None:
        self._network = cast("httpcore.AsyncNetworkBackend", httpcore.AnyIOBackend())

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        failure: httpcore.ConnectError | httpcore.ConnectTimeout | None = None
        addresses = await _admitted_addresses(host, port, timeout)
        for index, address in enumerate(addresses):
            remaining = None if deadline is None else deadline - loop.time()
            if remaining is not None:
                if remaining <= 0:
                    raise httpcore.ConnectTimeout("Connecting to the destination timed out.")
                # An equal share of what is left, so an address that never answers
                # leaves time for the ones after it.
                remaining /= len(addresses) - index
            try:
                # An address, never the name: nothing resolves it again.
                return await self._network.connect_tcp(
                    address,
                    port,
                    timeout=remaining,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                # Such as an IPv6 answer on a host without IPv6.
                failure = exc
        assert failure is not None  # _admitted_addresses never returns nothing.
        raise failure

    async def connect_unix_socket(self, *args: Any, **kwargs: Any) -> httpcore.AsyncNetworkStream:
        del args, kwargs
        raise EgressDestinationDeniedError("A Unix socket is not a public destination.")

    async def sleep(self, seconds: float) -> None:
        await self._network.sleep(seconds)


async def _admitted_addresses(host: str, port: int, timeout: float | None) -> tuple[str, ...]:
    """Every address ``host`` resolves to, or a refusal if any of them is not public."""

    try:
        async with asyncio.timeout(timeout):
            addresses = await resolve_destination(host, port)
    except TimeoutError as exc:
        raise httpcore.ConnectTimeout("Resolving the destination timed out.") from exc
    except (OSError, UnicodeError) as exc:
        raise httpcore.ConnectError("The destination could not be resolved.") from exc
    if not addresses:
        raise httpcore.ConnectError("The destination did not resolve to an address.")
    try:
        return tuple(
            validated_resolved_address(address, allow_private=False) for address in addresses
        )
    except InvalidResolvedAddressError as exc:
        raise httpcore.ConnectError("The destination resolved to an invalid address.") from exc
    except ProhibitedResolvedAddressError as exc:
        raise EgressDestinationDeniedError("The destination is not a public address.") from exc


__all__ = ["PublicHttpTransport"]
