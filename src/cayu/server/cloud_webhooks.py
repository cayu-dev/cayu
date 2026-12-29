"""Receive the webhook deliveries Cayu Cloud sends an Agent, each as one task.

Cayu Cloud checks a sender's signature itself, with a webhook endpoint's secret or, for an
event through a connection (a Slack mention), with the install's own app. It keeps the
delivery and sends it to the Agent at ``POST /.cayu/webhooks/...`` with the sender's headers
and body and an ``X-Cayu-Cloud-Delivery`` token it signs for that send: an ES256 JWT, header
``typ`` ``cayu-webhook-delivery+jwt``, whose claims name the delivery (``jti``, the same on
every send of it), the Organization (``org``), what it came through (``kind`` ``endpoint``
with ``endpoint`` and ``endpoint_name``, or ``connector`` with ``connection`` and ``slot``),
the ``sender``, the sender's ``delivery_id``, ``received_at`` and the body's
``body_sha256``.

``app.on_webhook_endpoint(name, task=...)`` and ``app.on_connection_event(slot, events=...,
task=...)`` each subscribe to one source and name the task its deliveries become;
``cayu serve`` and ``create_agent_service`` then serve the route outside ``--auth``, since
the token is the authentication. :class:`CloudWebhookReceiver` holds those subscriptions,
checks the token against the keys at ``CAYU_WEBHOOK_DELIVERY_JWKS_URL`` (with
``CAYU_WEBHOOK_DELIVERY_ISSUER`` and ``CAYU_WEBHOOK_DELIVERY_AUDIENCE``, which Cloud binds on
every Release) and that the body is the one it names, then creates one task per delivery id,
so a delivery Cloud sends again is accepted without a second task. Cloud sends a delivery
again after a 5xx, 408, 425 or 429 (holding the Agent's later deliveries behind it, up to its
attempt limit) and drops it after any other 4xx. The route answers:

- ``202`` with the task's id, for a new delivery and for one already taken;
- ``401`` for a missing, forged or invalid token, or a body the token doesn't name;
- ``404`` for an endpoint, slot or kind the Agent doesn't subscribe to, answered before the
  body is read, and for a connection event the slot doesn't take: sending it again can't
  change the answer, so Cloud drops it rather than holding later deliveries behind it;
- ``413`` for a body over 5 MiB, the most Cloud keeps for an Agent;
- ``422`` for a delivery that can't become a task (the task refuses its input), which
  Cloud drops for the same reason;
- ``404`` too for a delivery its handler's ``check`` or ``confirm`` refuses (``refused``), and
  ``503`` when one of them fails, such as for a service that can't be reached just now;
- ``503`` while Cloud's keys can't be fetched, for a key the Agent hasn't fetched yet (Cloud
  signs with a new key as soon as it publishes it), and for a token Cloud signed that is
  expired or not yet valid by the Agent's clock: Cloud signs a fresh token for each send, so
  it sends the delivery again.

No task is created for any answer but ``202``, except that a delivery whose handler's ``confirm``
step refuses or fails keeps the task it already has. Without the three variables the route isn't
served (one warning says so), so a local ``cayu serve`` still starts.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import inspect
import json
import logging
import os
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, Self

from cayu._validation import require_clean_nonblank
from cayu.connections.slots import (
    CONNECTION_EVENT_PATTERN,
    CONNECTION_SLOT_PATTERN,
    MAX_SLOT_EVENTS,
    event_matches,
)
from cayu.server._extra import reraise_missing_server_extra
from cayu.sessions.invocation import TaskExecutionSource
from cayu.tasks._own_tasks import probe_as_receiver
from cayu.tasks.creation import TaskCreate, task_create_with_execution_source
from cayu.tasks.operations import TaskCreationResultDeleted
from cayu.webhooks import webhook_task_id

try:
    from fastapi import APIRouter, Request
    from fastapi.responses import JSONResponse

    from cayu.server._external_wait_delivery import _bounded_body
    from cayu.server.auth import AuthConfigurationError
    from cayu.server.oidc import (
        OidcBearerAuth,
        OidcTokenError,
        _is_numeric_date,
        _require_pyjwt,
        _unverified_header,
    )
except ModuleNotFoundError as exc:
    reraise_missing_server_extra(exc)

if TYPE_CHECKING:
    import httpx

    from cayu.applications import CayuApp
    from cayu.server.oidc import OidcSigningKeys

logger = logging.getLogger(__name__)

__all__ = [
    "CLOUD_WEBHOOK_PATH",
    "DELIVERY_HEADER",
    "DELIVERY_TOKEN_TYPE",
    "WEBHOOK_DELIVERY_AUDIENCE_VARIABLE",
    "WEBHOOK_DELIVERY_ISSUER_VARIABLE",
    "WEBHOOK_DELIVERY_JWKS_URL_VARIABLE",
    "CloudDeliveryVerifier",
    "CloudWebhookDelivery",
    "DeliveryRefused",
    "DeliveryStep",
]

#: Where Cloud sends deliveries; the route dispatches on the token, never on the path.
CLOUD_WEBHOOK_PATH: Final = "/.cayu/webhooks"
DELIVERY_HEADER: Final = "X-Cayu-Cloud-Delivery"
DELIVERY_TOKEN_TYPE: Final = "cayu-webhook-delivery+jwt"
WEBHOOK_DELIVERY_ISSUER_VARIABLE: Final = "CAYU_WEBHOOK_DELIVERY_ISSUER"
WEBHOOK_DELIVERY_AUDIENCE_VARIABLE: Final = "CAYU_WEBHOOK_DELIVERY_AUDIENCE"
WEBHOOK_DELIVERY_JWKS_URL_VARIABLE: Final = "CAYU_WEBHOOK_DELIVERY_JWKS_URL"
_VARIABLES: Final = (
    WEBHOOK_DELIVERY_ISSUER_VARIABLE,
    WEBHOOK_DELIVERY_AUDIENCE_VARIABLE,
    WEBHOOK_DELIVERY_JWKS_URL_VARIABLE,
)
#: Cloud signs each send for five minutes; a token claiming longer is refused.
_MAX_LIFETIME_SECONDS: Final = 300
_LEEWAY_SECONDS: Final = 30
#: ``OidcBearerAuth``'s reasons for a token checked only up to its time window.
_OUTSIDE_WINDOW: Final = frozenset({"token has expired", "token is not yet valid"})
#: The largest body Cloud keeps for an Agent, so nothing Cloud accepted is refused.
DEFAULT_MAX_BODY_BYTES: Final = 5 * 1024 * 1024
_TASK_ID_NAMESPACE: Final = "cayu-cloud-webhook"
_WARN_INTERVAL_SECONDS: Final = 60.0
#: Headers never copied into a task: credentials, Cloud's token, and the request's framing.
_UNKEPT_HEADERS: Final = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "x-cayu-dev-person",
        "x-cayu-cloud-delivery",
        "x-cayu-identity",
        "host",
        "content-length",
    }
)
_KINDS: Final = ("endpoint", "connector")
#: A webhook endpoint's name, as Cayu Cloud allows one.
_ENDPOINT_NAME: Final = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")


@dataclass(frozen=True)
class CloudWebhookDelivery:
    """One delivery Cloud signed, with the sender's headers and body.

    ``delivery_id`` is Cloud's (``jti``), the same on every send of the delivery.
    ``endpoint_id`` and ``endpoint_name`` are set for ``kind`` ``endpoint``,
    ``connection``, ``slot`` and ``event`` for ``kind`` ``connector``: ``event`` is the
    sender's event, ``app_mention`` for a Slack mention, ``pull_request.opened`` (event and
    action) for a GitHub event. ``body`` is the bytes the token names; the sender's query
    string isn't, and isn't kept. An event of the Agent's own email is ``mail.reply``,
    ``mail.new``, ``mail.bounced`` or ``mail.complained``.
    """

    delivery_id: str
    organization: str
    kind: Literal["endpoint", "connector"]
    sender: str
    sender_delivery_id: str | None
    received_at: str
    endpoint_id: str | None
    endpoint_name: str | None
    connection: str | None
    slot: str | None
    headers: Mapping[str, str]
    body: bytes
    event: str | None = None

    @classmethod
    def from_claims(
        cls, claims: Mapping[str, Any], headers: Mapping[str, str], body: bytes
    ) -> Self:
        """Read a verified token's claims; ``ValueError`` names a claim it can't use."""

        kind = claims.get("kind")
        if kind not in _KINDS:
            raise ValueError("kind")
        named = ("endpoint", "endpoint_name") if kind == "endpoint" else ("connection", "slot")
        for name in ("jti", "org", "sender", "received_at", *named):
            if type(claims.get(name)) is not str or not claims[name].strip():
                raise ValueError(name)
        require_clean_nonblank(claims["jti"], "jti")
        sender_delivery_id = claims.get("delivery_id")
        if sender_delivery_id is not None and type(sender_delivery_id) is not str:
            raise ValueError("delivery_id")
        return cls(
            delivery_id=claims["jti"],
            organization=claims["org"],
            kind=kind,
            sender=claims["sender"],
            sender_delivery_id=sender_delivery_id,
            received_at=claims["received_at"],
            endpoint_id=claims.get("endpoint") if kind == "endpoint" else None,
            endpoint_name=claims.get("endpoint_name") if kind == "endpoint" else None,
            connection=claims.get("connection") if kind == "connector" else None,
            slot=claims.get("slot") if kind == "connector" else None,
            headers=dict(headers),
            body=body,
            event=_connection_event(claims["sender"], headers, body)
            if kind == "connector"
            else None,
        )

    def task_input(self) -> dict[str, Any]:
        """The task input a template gets: where the delivery came from, then its content.

        The body is ``body`` as text, or ``body_base64`` when it isn't UTF-8 text a task
        input can hold.
        """

        source = (
            {"endpoint": self.endpoint_id, "endpoint_name": self.endpoint_name}
            if self.kind == "endpoint"
            else {"connection": self.connection, "slot": self.slot, "event": self.event}
        )
        return {
            "delivery_id": self.delivery_id,
            "organization": self.organization,
            "kind": self.kind,
            **source,
            "sender": self.sender,
            "sender_delivery_id": self.sender_delivery_id,
            "received_at": self.received_at,
            "headers": dict(self.headers),
            **_body_input(self.body),
        }


class CloudDeliveryVerifier:
    """Checks an ``X-Cayu-Cloud-Delivery`` token and that it names the body it came with.

    The token must be ES256, signed by a key in the JWKS at ``jwks_url`` (by ``kid``), with
    ``typ`` ``cayu-webhook-delivery+jwt``, ``iss`` ``issuer``, ``aud`` ``audience``, a ``jti``,
    an ``org``, within ``nbf`` and ``exp`` (30 seconds of clock skew) and living at most five
    minutes (:meth:`verify_token`), and a ``body_sha256`` equal to the body's
    (:meth:`check_body`).
    """

    def __init__(
        self,
        *,
        issuer: str,
        audience: str,
        jwks_url: str | None = None,
        signing_keys: OidcSigningKeys | None = None,
        http_client: httpx.AsyncClient | None = None,
        allow_insecure_loopback: bool = False,
    ) -> None:
        if signing_keys is None and jwks_url is None:
            raise ValueError("Pass `jwks_url`, or `signing_keys` that name it.")
        self._verifier = OidcBearerAuth(
            issuer=issuer,
            audience=audience,
            jwks_url=jwks_url,
            algorithms=("ES256",),
            leeway_seconds=_LEEWAY_SECONDS,
            subject_claim="jti",
            tenant_claim="org",
            signing_keys=signing_keys,
            http_client=http_client,
            allow_insecure_loopback=allow_insecure_loopback,
        )

    @classmethod
    def from_environment(
        cls, *, environ: Mapping[str, str] | None = None, allow_insecure_loopback: bool = False
    ) -> Self:
        """Build it from ``CAYU_WEBHOOK_DELIVERY_ISSUER``, ``_AUDIENCE`` and ``_JWKS_URL``.

        ``AuthConfigurationError`` names a variable that is unset or can't be used, never
        its value.
        """

        source: Mapping[str, str] = os.environ if environ is None else environ
        values = {name: source.get(name, "").strip() for name in _VARIABLES}
        missing = [name for name, value in values.items() if not value]
        if missing:
            raise AuthConfigurationError(
                f"Receiving Cayu Cloud webhooks needs {', '.join(missing)}, which Cayu Cloud "
                "sets on every Agent it runs."
            )
        try:
            return cls(
                issuer=values[WEBHOOK_DELIVERY_ISSUER_VARIABLE],
                audience=values[WEBHOOK_DELIVERY_AUDIENCE_VARIABLE],
                jwks_url=values[WEBHOOK_DELIVERY_JWKS_URL_VARIABLE],
                allow_insecure_loopback=allow_insecure_loopback,
            )
        except ValueError as exc:
            raise AuthConfigurationError(
                f"The {', '.join(_VARIABLES)} variables can't be used: {exc}"
            ) from None

    async def verify_token(self, token: str) -> dict[str, Any]:
        """The token's claims, or ``OidcTokenError`` with a reason that quotes nothing."""

        if type(token) is not str or len(token) > self._verifier.max_token_bytes:
            raise OidcTokenError("malformed token")
        header = _unverified_header(token)
        if header is None or header.get("typ") != DELIVERY_TOKEN_TYPE:
            raise OidcTokenError("token is not a webhook delivery")
        try:
            claims = await self._verifier.verify_token(token)
        except OidcTokenError as exc:
            if exc.reason not in _OUTSIDE_WINDOW:
                raise
            # Signed by Cloud, but not live by this clock: Cloud signs each send afresh, so a
            # retryable answer gets a new token, where a 401 would drop the delivery.
            claims = await self._untimed_claims(token, header)
            _check_lifetime(claims)
            raise OidcTokenError(
                "token is outside its live window", error=None, status_code=503
            ) from None
        _check_lifetime(claims)
        return claims

    async def _untimed_claims(self, token: str, header: Mapping[str, Any]) -> dict[str, Any]:
        """The claims of a token that is all a delivery's but its time window, else 401."""

        jwt = _require_pyjwt()
        verifier = self._verifier
        key = await verifier.signing_keys.signing_key(header["kid"], "ES256")
        try:
            claims = jwt.decode(
                token,
                key=key,
                algorithms=["ES256"],
                audience=list(verifier.audience),
                issuer=verifier.issuer,
                options={
                    "require": ["exp", "iat", "iss", "jti", "org"],
                    "verify_exp": False,
                    "verify_nbf": False,
                    "verify_iat": False,
                },
            )
        except (jwt.PyJWTError, TypeError, ValueError, OverflowError, RecursionError):
            raise OidcTokenError("token is invalid") from None
        if not all(_is_numeric_date(claims.get(name)) for name in ("exp", "iat")):
            raise OidcTokenError("token time claim is not a number")
        return claims

    @staticmethod
    def check_body(claims: Mapping[str, Any], body: bytes) -> None:
        """``OidcTokenError`` unless the verified ``claims`` name ``body``."""

        digest = claims.get("body_sha256")
        if type(digest) is not str or not hmac.compare_digest(
            hashlib.sha256(body).hexdigest().encode(), digest.lower().encode("utf-8")
        ):
            raise OidcTokenError("token names another body")


class _TaskFunctionError(Exception):
    """The application's task function raised on a delivery."""


class DeliveryRefused(Exception):
    """Raised by a ``check`` or ``confirm`` step: this Agent won't take the delivery, however often
    it is sent. Its text is logged, so it says nothing the sender wrote."""


_TaskSpec = TaskCreate | Callable[[CloudWebhookDelivery], TaskCreate]
#: What a handler does with a delivery before the receiver answers it.
DeliveryStep = Callable[[CloudWebhookDelivery], Awaitable[None]]


@dataclass(frozen=True)
class _Subscription:
    task: _TaskSpec
    events: frozenset[str] = frozenset()
    check: DeliveryStep | None = None
    confirm: DeliveryStep | None = None


class CloudWebhookReceiver:
    """The application's subscriptions to Cloud's deliveries, and the route that takes them.

    ``app.on_webhook_endpoint`` and ``app.on_connection_event`` add subscriptions until the
    application's service builds :meth:`router`, which closes them on the app. A body
    is bounded by ``max_body_bytes`` (5 MiB, the most Cloud keeps for an Agent).
    """

    def __init__(self, app: CayuApp) -> None:
        if app.task_store is None:
            raise ValueError("Receiving Cayu Cloud webhooks needs a task store.")
        self.app = app
        self._task_store = app.task_store
        self.endpoints: dict[str, _Subscription] = {}
        self.slots: dict[str, list[_Subscription]] = {}
        self.defaults: dict[str, list[_Subscription]] = {}
        self.mounted = False
        self._warned: dict[str, float] = {}
        self.max_body_bytes = DEFAULT_MAX_BODY_BYTES

    def add_endpoint(self, name: str, *, task: _TaskSpec) -> None:
        name = _name(name, _ENDPOINT_NAME, "A webhook endpoint name is 1-64")
        if name in self.endpoints:
            raise ValueError(f"The webhook endpoint {name} already has a handler.")
        self.endpoints[name] = _Subscription(_task(task))

    def add_connection_event(
        self,
        slot: str,
        *,
        events: Iterable[str],
        task: _TaskSpec,
        check: DeliveryStep | None = None,
        confirm: DeliveryStep | None = None,
        default: bool = False,
    ) -> None:
        slot = _name(slot, CONNECTION_SLOT_PATTERN, "A connection slot is 1-63")
        if isinstance(events, str):
            raise TypeError("`events` is a collection of event names, not one string.")
        named = frozenset(events)
        if not named:
            raise ValueError(f"Name the events slot {slot} takes, such as 'app_mention'.")
        for event in named:
            if type(event) is not str or CONNECTION_EVENT_PATTERN.fullmatch(event) is None:
                raise ValueError(
                    f"{event!r} isn't an event name: an event such as 'app_mention', or an "
                    "event and action such as 'pull_request.opened'."
                )
        kept = self.defaults if default else self.slots
        existing = kept.get(slot, [])
        taken = _events(existing)
        for event in sorted(named):
            if any(_overlaps(event, other) for other in taken):
                raise ValueError(f"Slot {slot}'s event {event} already has a handler.")
            if any(_overlaps(event, other) for other in named - {event}):
                raise ValueError(f"Slot {slot}'s events {sorted(named)} overlap.")
        added = _Subscription(_task(task), named, check=_step(check), confirm=_step(confirm))
        other = (self.slots if default else self.defaults).get(slot, [])
        # Counted as the slot will declare them, the default handlers' events included.
        if len(_declared([*existing, added, *other])) > MAX_SLOT_EVENTS:
            raise ValueError(f"A connection slot takes at most {MAX_SLOT_EVENTS} events.")
        kept[slot] = [*existing, added]

    def events_by_slot(self) -> dict[str, tuple[str, ...]]:
        """Each subscribed slot's events, which its declaration carries for Cloud's routing."""

        slots = {slot: self.slot_handlers(slot) for slot in {*self.slots, *self.defaults}}
        return {slot: _declared(items) for slot, items in sorted(slots.items())}

    def slot_handlers(self, slot: str) -> list[_Subscription]:
        """The slot's handlers, then its default ones: the first that takes an event has it."""

        return [*self.slots.get(slot, ()), *self.defaults.get(slot, ())]

    def describe(self) -> str:
        """The subscriptions, for ``cayu serve``'s startup line."""

        return ", ".join(
            [
                *(f"endpoint {name}" for name in sorted(self.endpoints)),
                *(
                    f"slot {slot} ({', '.join(events)})"
                    for slot, events in self.events_by_slot().items()
                ),
            ]
        )

    def _subscriptions(self, claims: Mapping[str, Any]) -> list[_Subscription]:
        """What the token's endpoint or slot is subscribed with, read before the body."""

        kind = claims.get("kind")
        if kind == "endpoint":
            name = claims.get("endpoint_name")
            found = self.endpoints.get(name) if type(name) is str else None
            return [] if found is None else [found]
        if kind == "connector":
            slot = claims.get("slot")
            return self.slot_handlers(slot) if type(slot) is str else []
        # A kind a later Cloud adds is one this Agent doesn't serve.
        return []

    @staticmethod
    def _matching(
        subscriptions: list[_Subscription], delivery: CloudWebhookDelivery
    ) -> _Subscription | None:
        """An endpoint's subscription, or the slot's one that takes the delivery's event."""

        if delivery.kind == "endpoint":
            return subscriptions[0]
        event = delivery.event
        return next(
            (
                item
                for item in subscriptions
                if event is not None and any(event_matches(name, event) for name in item.events)
            ),
            None,
        )

    async def accept(
        self, subscription: _Subscription, delivery: CloudWebhookDelivery
    ) -> tuple[str, bool]:
        """The id of the delivery's task, and whether this call created it."""

        task_id = webhook_task_id(delivery.delivery_id, namespace=_TASK_ID_NAMESPACE)
        # A send again after a lost answer finds its task before the task function runs
        # again, which could now refuse it or repeat what it does.
        existing = await self._task_store.load_task(task_id)
        if existing is not None:
            return task_id, False
        if subscription.check is not None:
            await _run_step(subscription.check, delivery)
        if isinstance(subscription.task, TaskCreate):
            request = subscription.task.model_copy(
                update={"task_id": task_id, "input": delivery.task_input()}
            )
        else:
            try:
                request = subscription.task(delivery)
            except Exception as exc:
                # The application's own function failed on this delivery: sending it again
                # fails the same way, so it is refused (422) rather than retried (500).
                raise _TaskFunctionError from exc
            if not isinstance(request, TaskCreate) or request.task_id is not None:
                raise TypeError("A webhook task function returns a TaskCreate without task_id.")
            request = request.model_copy(update={"task_id": task_id})
        request = task_create_with_execution_source(request, source=TaskExecutionSource.WEBHOOK)
        try:
            await self.app.create_task(request)
            return task_id, True
        except TaskCreationResultDeleted:
            # Taken already; its task was deleted since.
            return task_id, False
        except ValueError:
            # Taken already, by a send racing this one; any other refusal finds no task and
            # is raised.
            existing = await self._task_store.load_task(task_id)
            if existing is None:
                raise
            return task_id, False

    def router(self, *, allow_insecure_loopback: bool = False) -> APIRouter | None:
        """``POST /.cayu/webhooks/{path}``, outside any auth dependency, or None.

        ``ValueError`` for a subscribed slot the application doesn't declare
        (``require_connection`` or a connector toolkit's tools). The verifier is read from the
        environment now, allowing a plain-HTTP loopback JWKS only with
        ``allow_insecure_loopback`` (``cayu serve --dev``). Without Cloud's variables there is
        no route: one warning says so, and None is returned.
        """

        handled = {*self.slots, *self.defaults}
        undeclared = sorted(handled - self.app._connection_slot_names())
        if undeclared:
            raise ValueError(
                f"on_connection_event names the connection slot {undeclared[0]}, which the "
                "application doesn't declare: declare it with "
                f"app.require_connection({undeclared[0]!r}, ...) or an agent's toolkit."
            )
        missing = [name for name in _VARIABLES if not os.environ.get(name, "").strip()]
        if missing:
            logger.warning(
                "Not receiving Cayu Cloud webhooks: %s unset. Cayu Cloud sets them on every "
                "Agent it runs.",
                ", ".join(missing),
            )
            return None
        verifier = CloudDeliveryVerifier.from_environment(
            allow_insecure_loopback=allow_insecure_loopback
        )
        self.mounted = True
        return self._router(verifier)

    @asynccontextmanager
    async def _started(self, _: object) -> AsyncIterator[None]:
        """As the service starts, ask for the proof its handlers may need that a worker runs."""

        await probe_as_receiver(self.app)
        yield

    def _warn_unavailable(self, reason: str) -> None:
        """Say why deliveries are being sent back, at most once a minute per reason: a clock
        off by more than 30 seconds would otherwise make Cloud retry, then drop, every one
        unseen."""

        now = time.monotonic()
        last = self._warned.get(reason)
        if last is None or now - last >= _WARN_INTERVAL_SECONDS:
            self._warned[reason] = now
            logger.warning("Asking Cayu Cloud to send a webhook delivery again: %s.", reason)

    def _router(self, verifier: CloudDeliveryVerifier) -> APIRouter:
        router = APIRouter(lifespan=self._started)

        @router.post(CLOUD_WEBHOOK_PATH + "/{path:path}", include_in_schema=False)
        async def receive_cloud_webhook(path: str, request: Request) -> JSONResponse:
            tokens = request.headers.getlist(DELIVERY_HEADER)
            if len(tokens) != 1:
                return _unauthenticated()
            # The token, then what it's for, before the body: nobody without a token, and no
            # delivery this Agent doesn't take, makes it read one.
            try:
                claims = await verifier.verify_token(tokens[0])
            except OidcTokenError as exc:
                # Retryable: keys not fetchable, a key Cloud just started signing with, or a
                # token outside its window by this clock. Cloud drops a 401 for good.
                if exc.status_code == 503 or exc.reason == "unknown signing key":
                    self._warn_unavailable(exc.reason)
                    return JSONResponse({"code": "unavailable"}, status_code=503)
                return _unauthenticated()
            subscriptions = self._subscriptions(claims)
            if not subscriptions:
                return _not_subscribed()
            body, refusal = await _bounded_body(request, self.max_body_bytes)
            if refusal is not None:
                return refusal
            headers = {
                name: ", ".join(request.headers.getlist(name))
                for name in request.headers
                if name not in _UNKEPT_HEADERS
            }
            try:
                verifier.check_body(claims, body)
                delivery = CloudWebhookDelivery.from_claims(claims, headers, body)
            except (OidcTokenError, ValueError):
                return _unauthenticated()
            return await self.answer(subscriptions, delivery)

        return router

    async def answer(
        self, subscriptions: list[_Subscription], delivery: CloudWebhookDelivery
    ) -> JSONResponse:
        """Take a delivery whose token was checked: its handler's steps, its task, the answer."""

        # A connection's event is named only in the body, so it is matched once the body
        # is the one Cloud vouched for.
        subscription = self._matching(subscriptions, delivery)
        if subscription is None:
            return _not_subscribed()
        try:
            task_id, created = await self.accept(subscription, delivery)
            if subscription.confirm is not None:
                # On every send, since the answer to an earlier one may have been lost.
                await _run_step(subscription.confirm, delivery)
        except DeliveryRefused as exc:
            logger.warning(
                "Cayu Cloud webhook delivery %s is refused: %s", delivery.delivery_id, exc
            )
            return JSONResponse({"code": "refused"}, status_code=404)
        except _StepFailed as exc:
            self._warn_unavailable(f"a handler's step failed ({type(exc.__cause__).__name__})")
            return JSONResponse({"code": "unavailable"}, status_code=503)
        except (ValueError, TypeError, NotImplementedError, _TaskFunctionError) as exc:
            cause = exc.__cause__ if isinstance(exc, _TaskFunctionError) else exc
            # Sending it again can't change the answer, and Cloud would hold the Agent's
            # later deliveries behind it.
            logger.warning(
                "Cayu Cloud webhook delivery %s can't become a task: %s",
                delivery.delivery_id,
                type(cause).__name__,
            )
            return JSONResponse({"code": "task_refused"}, status_code=422)
        return JSONResponse({"task_id": task_id, "duplicate": not created}, status_code=202)


class _StepFailed(Exception):
    """A handler's step raised something other than a refusal, which may pass."""


async def _run_step(step: DeliveryStep, delivery: CloudWebhookDelivery) -> None:
    try:
        await step(delivery)
    except DeliveryRefused:
        raise
    except Exception as exc:
        raise _StepFailed from exc


def _step(step: DeliveryStep | None) -> DeliveryStep | None:
    if step is not None and not callable(step):
        raise TypeError("A delivery's `check` or `confirm` is an async function of the delivery.")
    return step


def _check_lifetime(claims: Mapping[str, Any]) -> None:
    issued_at = claims.get("iat")
    if not _is_numeric_date(issued_at) or claims["exp"] - issued_at > _MAX_LIFETIME_SECONDS:
        raise OidcTokenError("token lifetime is not a delivery's")


def _body_input(body: bytes) -> dict[str, str]:
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        text = None
    if text is not None and "\x00" not in text:
        return {"body": text}
    return {"body_base64": base64.b64encode(body).decode("ascii")}


def _not_subscribed() -> JSONResponse:
    return JSONResponse({"code": "not_subscribed"}, status_code=404)


def _unauthenticated() -> JSONResponse:
    return JSONResponse({"code": "unauthenticated"}, status_code=401)


def _name(value: str, pattern: re.Pattern[str], label: str) -> str:
    """Cloud's names for endpoints and slots, so a typo fails here, not as a 404 later."""

    if type(value) is not str or not pattern.fullmatch(value):
        raise ValueError(
            f"{label} lowercase letters, digits or interior hyphens, as Cayu Cloud names it; "
            f"got {value!r}."
        )
    return value


def _task(task: _TaskSpec) -> _TaskSpec:
    if isinstance(task, TaskCreate):
        if task.task_id is not None or task.input:
            raise ValueError(
                "A webhook task template sets neither task_id nor input: the receiver sets "
                "both from each delivery."
            )
        return task
    if not callable(task) or inspect.iscoroutinefunction(task):
        raise TypeError(
            "`task` must be a TaskCreate template or a plain (not async) function returning one."
        )
    return task


def _events(subscriptions: Iterable[_Subscription]) -> set[str]:
    return {event for subscription in subscriptions for event in subscription.events}


def _overlaps(first: str, second: str) -> bool:
    return event_matches(first, second) or event_matches(second, first)


def _declared(subscriptions: Iterable[_Subscription]) -> tuple[str, ...]:
    """The events the handlers take together, without one that a broader name covers."""

    names = _events(subscriptions)
    return tuple(
        sorted(
            name
            for name in names
            if not any(other != name and event_matches(other, name) for other in names)
        )
    )


def _connection_event(sender: str, headers: Mapping[str, str], body: bytes) -> str | None:
    """The sender's event, read where that sender names it (``_EVENT_NAMES``)."""

    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        payload = None
    if not isinstance(payload, dict):
        payload = {}
    read = _EVENT_NAMES.get(sender)
    name = None if read is None else read(headers, payload)
    return name if type(name) is str and CONNECTION_EVENT_PATTERN.fullmatch(name) else None


def _slack_event(headers: Mapping[str, str], payload: dict[str, Any]) -> object:
    event = payload.get("event")
    return event.get("type") if isinstance(event, dict) else None


def _github_event(headers: Mapping[str, str], payload: dict[str, Any]) -> object:
    name, action = headers.get("x-github-event"), payload.get("action")
    return f"{name}.{action}" if name and type(action) is str and action else name


def _named_event(headers: Mapping[str, str], payload: dict[str, Any]) -> object:
    return payload.get("event")


#: How each sender names its event: Slack in ``event.type``, GitHub in ``X-GitHub-Event`` and
#: the body's action, the Agent's own email in ``event``.
_EVENT_NAMES: Final[Mapping[str, Callable[[Mapping[str, str], dict[str, Any]], object]]] = {
    "slack": _slack_event,
    "github": _github_event,
    "email": _named_event,
}
