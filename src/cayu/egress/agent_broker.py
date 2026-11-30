"""The wire protocol between Runtime's egress broker and Cayu Cloud's sandbox proxy.

In Cayu Cloud's ``agent_broker`` sandbox egress, a sandbox still reaches only its own
session in Cloud's proxy. Cloud hands each of the sandbox's CONNECTs to a listener the
Agent runs (``TransparentEgressProxyServer(agent_broker_listener=True)``), and the broker
reaches every destination through the session's upstream entry, an HTTP CONNECT proxy
that Cloud names in each connection's preamble:

- Cloud connects to the listener over TLS for :data:`AGENT_BROKER_LISTENER_NAME`,
  trusting only the CA the Agent named, then sends the transport preamble with the
  listener's token and ``Cayu-Upstream-Proxy: http://<address>:<port>``.
- Every request the broker forwards for that connection is tunnelled through that
  address with :func:`agent_broker_upstream_authorization`, a credential derived
  from the token, by :class:`AgentBrokerUpstreamTransport`. There is no other path:
  a request that didn't come in on such a connection fails.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import re
import ssl
from collections.abc import AsyncIterator, Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from ipaddress import IPv4Address, IPv4Network, ip_address
from typing import Any, cast

import certifi
import httpcore
import httpx

from cayu.egress.errors import (
    EgressDestinationDeniedError,
    EgressError,
    _bounded_denial_reason,
)
from cayu.egress.proxy_exposure import HttpProxyEndpoint

#: The server name the listener presents a certificate for, from its session CA.
AGENT_BROKER_LISTENER_NAME = "cayu-agent-broker.invalid"
#: The preamble header naming the session's upstream entry, ``http://<IPv4>:<port>``.
AGENT_BROKER_UPSTREAM_HEADER = "Cayu-Upstream-Proxy"
#: The header the upstream entry names a refusal's reason code in, as in its reason phrase.
AGENT_BROKER_REFUSAL_REASON_HEADER = "Cayu-Refusal-Reason"
_REFUSAL_CODE = re.compile(r"[a-z][a-z0-9_]*")
#: The ports a listener may take: the kernel's ephemeral range.
AGENT_BROKER_LISTENER_PORTS = range(32768, 61000)
_UPSTREAM_CREDENTIAL_CONTEXT = b"cayu-agent-broker-upstream"
_THIS_NETWORK = IPv4Network("0.0.0.0/8")


def agent_broker_upstream_authorization(token: bytes) -> str:
    """The ``Proxy-Authorization`` the broker presents on the upstream entry.

    ``Basic base64("cayu:" + hex(HMAC-SHA256(key=token, message=...)))``: derived
    from the listener's token, so what the Agent sends Cloud in the clear is
    never what Cloud proves itself to the listener with.
    """

    if type(token) is not bytes or not token:
        raise TypeError("token must be nonempty bytes.")
    credential = hmac.new(token, _UPSTREAM_CREDENTIAL_CONTEXT, hashlib.sha256).hexdigest()
    return "Basic " + base64.b64encode(f"cayu:{credential}".encode("ascii")).decode("ascii")


def non_public_ipv4(value: object) -> str:
    """``value`` as a canonical IPv4 address of a private network, or ``ValueError``.

    Public, loopback, link-local (the metadata service), multicast, reserved and
    unspecified addresses are refused.
    """

    try:
        address = ip_address(value) if type(value) is str else None
    except ValueError:
        address = None
    if not isinstance(address, IPv4Address) or (
        address.is_global
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_unspecified
        or address.is_reserved
        or address in _THIS_NETWORK
    ):
        raise ValueError("The address must be a non-public IPv4 unicast address.")
    return str(address)


@dataclass(frozen=True)
class AgentBrokerRoute:
    """Where one listener connection's requests go: the upstream entry Cloud named.

    ``local_address`` is the listener's own address, which the entry admits as the
    only source. ``authorization`` is the derived credential; it never appears in
    the route's repr.
    """

    entry_host: str
    entry_port: int
    local_address: str
    authorization: str = field(repr=False)

    @classmethod
    def from_preamble(cls, value: str, *, token: bytes, local_address: str) -> AgentBrokerRoute:
        """The route a preamble's ``Cayu-Upstream-Proxy`` names, or ``ValueError``."""

        endpoint = HttpProxyEndpoint.parse(value)
        if endpoint.url != f"http://{endpoint.host}:{endpoint.port}":
            raise ValueError("The upstream entry must be http://<IPv4>:<port>.")
        return cls(
            entry_host=non_public_ipv4(endpoint.host),
            entry_port=endpoint.port,
            local_address=local_address,
            authorization=agent_broker_upstream_authorization(token),
        )


_CURRENT_ROUTE: ContextVar[AgentBrokerRoute | None] = ContextVar(
    "cayu_agent_broker_route", default=None
)


@contextlib.contextmanager
def agent_broker_route(route: AgentBrokerRoute | None) -> Iterator[None]:
    """Send the requests made in this context through ``route``."""

    reset = _CURRENT_ROUTE.set(route)
    try:
        yield
    finally:
        _CURRENT_ROUTE.reset(reset)


class AgentBrokerUpstreamTransport(httpx.AsyncBaseTransport):
    """An HTTPX transport that tunnels every request through Cloud's upstream entry.

    Pass it as ``HttpxUpstream(transport=AgentBrokerUpstreamTransport())`` to the
    broker of a factory whose adapter is ``CloudAgentBrokerEgressAdapter``. Each
    request uses the route of the listener connection it came in on: a CONNECT to
    the address the broker pinned (port 443 only), with the derived credential,
    from the listener's address, then TLS for the request's server name. It never
    connects anywhere else, reads no proxy settings from the environment, and
    retries nothing: a request outside such a connection fails, and so does one
    the entry refuses (403 as a denied destination, anything else as a failed
    connection). Destinations are verified against certifi's roots unless
    ``ssl_context`` says otherwise.
    """

    def __init__(self, *, ssl_context: ssl.SSLContext | None = None) -> None:
        if ssl_context is not None and not isinstance(ssl_context, ssl.SSLContext):
            raise TypeError("ssl_context must be an ssl.SSLContext.")
        _require_tunnel_support()
        self._verifies_public_roots = ssl_context is None
        self._ssl_context = ssl_context or ssl.create_default_context(cafile=certifi.where())

    @property
    def verifies_public_roots(self) -> bool:
        """Whether destinations are verified against certifi's roots, not a supplied context."""

        return self._verifies_public_roots

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        route = _CURRENT_ROUTE.get()
        if route is None:
            raise RuntimeError("The request did not come in on an agent broker connection.")
        if request.url.scheme != "https" or (request.url.port or 443) != 443:
            raise EgressDestinationDeniedError(
                "Cayu Cloud's upstream entry reaches only HTTPS destinations on port 443."
            )
        try:
            ip_address(request.url.host)
        except ValueError:
            # HttpxUpstream sends the address it resolved and vetted, never a name.
            raise EgressDestinationDeniedError(
                "The agent broker tunnel carries only an address the broker pinned."
            ) from None
        transport = _TunnelTransport(route, self._ssl_context)
        try:
            response = await transport.handle_async_request(request)
        except BaseException:
            await transport.aclose()
            raise
        return httpx.Response(
            status_code=response.status_code,
            headers=response.headers,
            stream=_ClosingStream(response.stream, transport),
            extensions=response.extensions,
        )

    async def aclose(self) -> None:
        # Each request owns its own tunnel, closed with its response; the
        # transport is shared and outlives every client that uses it.
        return None


def _require_tunnel_support() -> None:
    """Refuse an HTTPX whose transport doesn't keep its httpcore pool where the tunnel
    replaces it. Without this, the replacement would be ignored and HTTPX would
    connect directly."""

    if not isinstance(
        getattr(httpx.AsyncHTTPTransport(trust_env=False), "_pool", None),
        httpcore.AsyncConnectionPool,
    ):
        raise RuntimeError("This HTTPX version can't carry the agent broker tunnel.")


class _TunnelTransport(httpx.AsyncHTTPTransport):
    """HTTPX's transport over one connection pool whose only network is the tunnel.

    HTTPX offers no public way to give its transport an httpcore network backend,
    so the pool it built is replaced; ``_require_tunnel_support`` refuses an HTTPX
    where that would not take effect.
    """

    def __init__(self, route: AgentBrokerRoute, ssl_context: ssl.SSLContext) -> None:
        super().__init__(verify=ssl_context, trust_env=False, retries=0)
        if not isinstance(getattr(self, "_pool", None), httpcore.AsyncConnectionPool):
            raise RuntimeError("This HTTPX version can't carry the agent broker tunnel.")
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=ssl_context,
            # Each pool carries exactly one request, so it needs one connection.
            max_connections=1,
            http1=True,
            http2=False,
            retries=0,
            network_backend=_TunnelBackend(route),
        )


class _TunnelBackend(httpcore.AsyncNetworkBackend):
    """Opens each connection as a CONNECT tunnel through the route's upstream entry."""

    def __init__(self, route: AgentBrokerRoute) -> None:
        self._route = route
        self._network = cast("httpcore.AsyncNetworkBackend", httpcore.AnyIOBackend())

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        del local_address, socket_options
        if port != 443:
            raise EgressDestinationDeniedError("Cayu Cloud's upstream entry reaches only port 443.")
        route = self._route
        # HTTPX's connect timeout bounds each step of the CONNECT, as it bounds a
        # direct connection's; HttpxUpstream's total deadline bounds the whole request.
        stream = await self._network.connect_tcp(
            route.entry_host,
            route.entry_port,
            timeout=timeout,
            local_address=route.local_address,
        )
        target = f"[{host}]:443" if ":" in host else f"{host}:443"
        connection = httpcore.AsyncHTTP11Connection(
            origin=httpcore.Origin(b"http", route.entry_host.encode("ascii"), route.entry_port),
            stream=stream,
        )
        try:
            response = await connection.handle_async_request(
                httpcore.Request(
                    b"CONNECT",
                    httpcore.URL(
                        scheme=b"http",
                        host=route.entry_host.encode("ascii"),
                        port=route.entry_port,
                        target=target.encode("ascii"),
                    ),
                    headers=[
                        (b"Host", target.encode("ascii")),
                        (b"Proxy-Authorization", route.authorization.encode("ascii")),
                    ],
                    extensions={"timeout": {"connect": timeout, "read": timeout, "write": timeout}},
                )
            )
        except BaseException:
            await connection.aclose()
            raise
        if response.status == 200:
            return response.extensions["network_stream"]
        await connection.aclose()
        code = _refusal_code(response)
        answer = _entry_answer(response, code)
        if response.status == 403:
            raise EgressDestinationDeniedError(
                f"Cayu Cloud's upstream entry refused the destination ({answer})."
            )
        raise AgentBrokerEntryRefusedError(answer, code=code)

    async def connect_unix_socket(self, *args: Any, **kwargs: Any) -> httpcore.AsyncNetworkStream:
        del args, kwargs
        raise httpcore.ConnectError("The agent broker tunnel has no Unix sockets.")

    async def sleep(self, seconds: float) -> None:
        await self._network.sleep(seconds)


class AgentBrokerEntryRefusedError(EgressError):
    """Cayu Cloud's upstream entry answered a CONNECT with something other than 200 or 403.

    ``reason`` carries the entry's status and its reason code (its
    ``Cayu-Refusal-Reason`` header, such as ``agent_broker_unavailable``), or its
    reason phrase when it names none, as untrusted text made printable and bounded
    like a denial reason; the broker answers it as a 502 ``upstream_entry_refused``
    and records it. ``code`` is that reason code, or ``None``. The entry names no
    code for a connection over the session's tunnel limit, nor before Cayu Cloud
    sent codes; Cloud's ``sandbox_egress_refused`` log lines for the sandbox then
    name why.
    """

    def __init__(self, answer: str, *, code: str | None = None) -> None:
        self.code = code
        where = (
            ""
            if code is not None
            else "; the sandbox's sandbox_egress_refused log lines in Cayu Cloud name why"
        )
        self.reason = _bounded_denial_reason(
            f"Cayu Cloud's upstream entry didn't connect the destination ({answer}){where}."
        )
        super().__init__(self.reason)


def _refusal_code(response: httpcore.Response) -> str | None:
    """The entry's one ``Cayu-Refusal-Reason``, when it is a reason code."""

    name = AGENT_BROKER_REFUSAL_REASON_HEADER.lower().encode("ascii")
    values = [value for key, value in response.headers if key.lower() == name]
    if len(values) != 1:
        return None
    code = values[0].decode("latin-1").strip()
    return code if _REFUSAL_CODE.fullmatch(code) else None


def _entry_answer(response: httpcore.Response, code: str | None) -> str:
    if code is not None:
        return f"{response.status} {code}"
    phrase = response.extensions.get("reason_phrase", b"")
    text = phrase.decode("latin-1") if isinstance(phrase, bytes) else ""
    return f"{response.status} {text}".strip()


class _ClosingStream(httpx.AsyncByteStream):
    """A response body that closes its tunnel with it."""

    def __init__(self, stream: httpx.AsyncByteStream | Any, transport: _TunnelTransport) -> None:
        self._stream = stream
        self._transport = transport

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._stream:
            yield chunk

    async def aclose(self) -> None:
        try:
            await self._stream.aclose()
        finally:
            await self._transport.aclose()


__all__ = [
    "AGENT_BROKER_LISTENER_NAME",
    "AGENT_BROKER_LISTENER_PORTS",
    "AGENT_BROKER_REFUSAL_REASON_HEADER",
    "AGENT_BROKER_UPSTREAM_HEADER",
    "AgentBrokerEntryRefusedError",
    "AgentBrokerRoute",
    "AgentBrokerUpstreamTransport",
    "agent_broker_route",
    "agent_broker_upstream_authorization",
    "non_public_ipv4",
]
