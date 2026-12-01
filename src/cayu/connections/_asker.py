"""Who is asking: the signed-in person's identity an Agent forwards to Cayu Cloud's broker.

A slot Cayu Cloud binds to the asking person's own connection uses the own connection of
whoever is asking. The Agent says who that is by forwarding, unchanged, the ``X-Cayu-Identity``
its router signed for the request it is serving (``cayu.proxy-identity`` v1), on its call to the
broker (``POST .../{slot}/request`` and the Agent's own ``.../{slot}/tools/{tool}``). Cloud
verifies it and reads it only for such a slot; it never widens what the Agent may do.

The identity is forwarded only while the request it came with is being served:

* ``ProxyIdentityAuth`` records it (``remember``) only once it verified it, into the scope
  ``ServingRequest`` opens for each HTTP or WebSocket request. Without that middleware, nothing
  is forwarded.
* The scope is one object every task the request spawns shares through the context variable,
  and it is closed once the response is sent (before any background task the response runs)
  and when the request ends: a task that outlives the request (a detached stream whose client
  left, a reconciler, a ``BackgroundTasks`` task) then forwards nothing.
* A session's tool runs forward it only for the person who owns the session: its root
  invocation's server-verified ``subject`` and ``tenant`` (``SessionInvocation.origin``, kept
  across its whole tree of child sessions) must be the identity's ``sub`` and ``org``. A run
  continued in someone else's request (an approval, a resume, a settle or retry, a child's
  delivery, an operator's action) forwards nothing, so Cloud refuses it (``asker_required``)
  rather than use the other person's own connection for the owner's session. Any other
  application work (a reconciler, a policy, recovery) forwards nothing either; only a request
  handler's own calls, outside the application's operations, forward it as they are.
* A worker, a schedule or recovery never forwards one: their loops start outside any request,
  so they have no scope; a task a worker runs (``TaskStoreDispatcher.process_next``, which
  schedules queue into) runs ``outside_request`` even when called inside one; and recovery is
  refused one by its execution owner kind (``cayu.sessions.execution``).

Cloud's router signs an identity for about two minutes: a turn, stream or WebSocket that runs
longer forwards one that has expired, and Cloud refuses it (``asker_expired``); the person asks
again. Nothing refreshes it.

The identity is never logged and never in a ``repr``.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Final

from cayu._operation_context import operation_stack

if TYPE_CHECKING:
    from collections.abc import Iterator

    from starlette.types import ASGIApp, Message, Receive, Scope, Send

    from cayu.sessions.invocation import InvocationOrigin

#: The header an Agent forwards the asking person's identity in, as Cayu Cloud's broker reads it.
ASKER_HEADER: Final = "X-Cayu-Identity"
#: The execution owners that serve the request itself: its own handler, or the stream it runs.
_REQUEST_OWNERS: Final = frozenset({"in_process_runner", "server_stream"})


class _Served:
    """One request's scope: the identity its auth verified, while the request is served."""

    __slots__ = ("_identity", "_open", "_person")

    def __init__(self) -> None:
        self._identity: str | None = None
        #: Who the identity names: its ``sub`` and ``org``.
        self._person: tuple[str, str | None] | None = None
        self._open = True

    def __repr__(self) -> str:
        return f"<request scope {'open' if self._open else 'closed'}>"

    def remember(self, identity: str, person: tuple[str, str | None]) -> None:
        if self._open:
            self._identity, self._person = identity, person

    def identity(self) -> tuple[str, tuple[str, str | None]] | None:
        if not self._open or self._identity is None or self._person is None:
            return None
        return self._identity, self._person

    def close(self) -> None:
        self._open = False
        self._identity = self._person = None


class _Run:
    """A session's tool run: the person who owns the session, when Cayu's server verified who
    started it; None for one nobody verified started (a schedule, an SDK host's claim)."""

    __slots__ = ("owner",)

    def __init__(self, owner: tuple[str, str | None] | None) -> None:
        self.owner = owner


_SERVING: ContextVar[_Served | None] = ContextVar("cayu_connections_serving", default=None)
_RUN: ContextVar[_Run | None] = ContextVar("cayu_connections_session_run", default=None)


class ServingRequest:
    """ASGI middleware that opens a scope for each HTTP or WebSocket request, closed when the
    request ends, which its proxy identity is forwarded within."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return
        served = _Served()
        token = _SERVING.set(served)
        try:
            # Closed once the response is sent: a background task it runs next serves no request.
            await ResponseSent(self.app)(scope, receive, send)
        finally:
            served.close()
            _SERVING.reset(token)


def _finished(message: Message) -> bool:
    """Whether ``message`` ends the response: its last body, or a WebSocket's close."""

    return message["type"] == "websocket.close" or (
        message["type"] == "http.response.body" and not message.get("more_body", False)
    )


class ResponseSent:
    """ASGI middleware, innermost around an application's routes, that closes the request's
    scope as soon as a route's response ends: before any background task of that response or
    of a middleware between it and ``ServingRequest`` (a host's ``BaseHTTPMiddleware``)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        served = _SERVING.get()
        if served is None or scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        async def sending(message: Message) -> None:
            await send(message)
            if _finished(message):
                served.close()

        await self.app(scope, receive, sending)


def remember(identity: str, *, subject: str, tenant: str | None) -> None:
    """Keep ``identity``, the proxy identity just verified for the request being served, naming
    the person ``subject`` of the Organization ``tenant``, to forward while it is served;
    nothing outside a request's scope."""

    served = _SERVING.get()
    if served is not None:
        served.remember(identity, (subject, tenant))


@contextmanager
def session_run(origin: InvocationOrigin) -> Iterator[None]:
    """Run one of a session's tools, whose root invocation is ``origin``: who is asking is
    forwarded only when it is the person Cayu's server verified started the session."""

    from cayu.sessions.invocation import InvocationOriginTrust

    verified = origin.trust is InvocationOriginTrust.SERVER_VERIFIED and origin.subject
    token = _RUN.set(_Run((origin.subject, origin.tenant) if verified else None))
    try:
        yield
    finally:
        _RUN.reset(token)


@contextmanager
def outside_request() -> Iterator[None]:
    """Run work that serves no request, such as a queued task, with no identity to forward,
    and so with none in any task it spawns."""

    token = _SERVING.set(None)
    try:
        yield
    finally:
        _SERVING.reset(token)


def forwarded_identity() -> str | None:
    """The verified proxy identity of the request this code serves, unchanged; None outside a
    request, after its response, without a verified identity, in a task worker or recovery,
    or in a session's tool run when the identity isn't the session owner's."""

    served = _SERVING.get()
    verified = None if served is None else served.identity()
    if verified is None:
        return None
    identity, person = verified
    run = _RUN.get()
    if run is None and operation_stack.get():
        # Application work outside a session's tool run (a reconciler, a policy, recovery):
        # nobody's own connection is its to use.
        return None
    if run is not None and run.owner != person:
        return None
    from cayu.sessions.execution import current_execution_owner_kind

    return identity if current_execution_owner_kind() in _REQUEST_OWNERS else None


def asker_headers() -> dict[str, str]:
    """The header that forwards who is asking, on a call to the broker; none when nobody is."""

    identity = forwarded_identity()
    return {} if identity is None else {ASKER_HEADER: identity}
