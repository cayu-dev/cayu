"""The connection clients: Cayu Cloud's broker and local slots (see ``cayu.connections``)."""

from __future__ import annotations

import base64
import contextlib
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol
from urllib.parse import unquote

import httpx

from cayu.connections._asker import asker_headers

URL_ENVIRONMENT = "CAYU_CONNECTIONS_URL"
#: The Agent's credential for the connection broker, and for nothing else.
TOKEN_ENVIRONMENT = "CAYU_CONNECTIONS_TOKEN"
DEFAULT_TIMEOUT_SECONDS = 70.0
#: The largest body one call carries, as Cayu Cloud's broker limits it.
MAX_BODY_BYTES = 5 * 1024 * 1024
#: The longest wait a ``Retry-After`` is read as; a longer one is clamped to it.
MAX_RETRY_AFTER_SECONDS = 24 * 60 * 60
_HOP_HEADERS = frozenset(
    {
        "connection",
        "content-length",
        "host",
        "keep-alive",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)
#: Cayu Cloud's refusals of a call through a slot bound to the asking person's own connection,
#: for who is asking (403, nothing sent): nobody valid is (``asker_required`` from a schedule, a
#: worker or a request without a signed-in person, ``asker_expired``, ``asker_invalid``), they
#: left the Organization (``asker_not_member``), they have no own connection to the slot's
#: connector (``own_connection_missing``), or an admin turned own connections to it off
#: (``connector_personal_off``).
ASKER_REFUSALS = frozenset(
    {
        "asker_required",
        "asker_expired",
        "asker_invalid",
        "asker_not_member",
        "own_connection_missing",
        "connector_personal_off",
    }
)
#: A slot name: 1-63 lowercase letters, digits or interior hyphens.
_SLOT = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")

#: A request's query: each name's value, or its values, sent in order. An integer is sent as
#: its decimal text (``{"per_page": 5}``). A bool is refused, as APIs spell one differently
#: (``true``, ``1``): give the text the API reads.
Query = Mapping[str, str | int | Sequence[str | int]]
#: What ``query_text`` takes, in its refusals.
_QUERY_VALUE = "a string, an integer or a list of them"


@dataclass(frozen=True)
class ConnectionResponse:
    status: int
    #: Lowercase names, in the order the connector sent them.
    headers: tuple[tuple[str, str], ...]
    body: bytes

    def header(self, name: str) -> str | None:
        return next((value for key, value in self.headers if key == name.lower()), None)


#: The codes a slot's host refuses a call with before the connector carries it out: the call
#: never reached the connector, or the connector refused it unexecuted (a 401 its credential
#: couldn't be renewed for). Cayu Cloud's broker refuses with these before forwarding, as the
#: clients here do before sending. ``scope_not_allowed`` also refuses a read's answer once it
#: has come (Slack's email addresses), never a write's: a host refuses a call with an effect
#: after sending it only with a code not in this set. Cloud refuses a connector package tool's
#: run before running it with these too, and with the run's own (``tool_changed``, ...).
#: Cloud also refuses unsent a fact about the calling Agent, which it answers itself, that the
#: Agent doesn't declare or that it can't give (``fact_not_declared``, ``fact_unavailable``),
#: a change to a message the Agent didn't post (``message_not_own``), a call needing a scope
#: the install no longer offers (``scope_not_offered``), a write that needs a host's decision
#: first (``issue_review_required``) and a request that didn't arrive whole in time
#: (``request_timed_out``).
#: It refuses every call of a quarantined Agent (``agent_quarantined``) or a suspended
#: Organization (``organization_suspended``) the same way. Agent email's own refusals
#: (``mail_...``, ``recipient_suppressed``, ``send_key_reused``, ``senders_in_code``) each say
#: that the refused call sent nothing, ``mail_unavailable`` and ``mail_rejected`` included; an
#: earlier call with the same key may have.
_REFUSED_BEFORE_SENDING = frozenset(
    {
        "agent_credential_invalid",
        "agent_not_found",
        "agent_quarantined",
        "auth_failed",
        "body_invalid",
        "body_not_allowed",
        "body_too_large",
        "connection_not_ready",
        "connection_unavailable",
        "connection_unbound",
        "connector_mismatch",
        "connector_not_brokered",
        "connector_unavailable",
        "credential_invalid",
        "credential_unavailable",
        "fact_not_declared",
        "fact_unavailable",
        "header_not_allowed",
        "headers_invalid",
        "host_not_allowed",
        "invalid_request",
        "issue_review_required",
        "mail_daily_cap_reached",
        "mail_invalid",
        "mail_message_not_found",
        "mail_not_declared",
        "mail_off",
        "mail_over_limit",
        "mail_rejected",
        "mail_sending_paused",
        "mail_unavailable",
        "message_not_own",
        "method_not_allowed",
        "organization_suspended",
        "path_invalid",
        "path_not_allowed",
        "query_not_allowed",
        "recipient_suppressed",
        "request_too_large",
        "request_timed_out",
        "scope_not_allowed",
        "scope_not_offered",
        "send_key_reused",
        "senders_in_code",
        "slot_invalid",
        "token_url_unreachable",
        "too_many_calls",
        "tool_changed",
        "tool_unavailable",
        *ASKER_REFUSALS,
    }
)


#: Those of the codes above that Cayu Cloud answers only for one call it was about to send,
#: never for a connector package tool's run before it starts. A run makes several calls, so a
#: write run refused with one of these may have carried out an earlier call, and so stays
#: ambiguous (``cayu.connections._tools``) unless Cloud says whether one went out (``sent``).
#: An Agent quarantined, or an Organization suspended, while a run is under way has the run's
#: next call refused, so these two leave a run as ambiguous.
_REFUSED_ONLY_FOR_A_CALL = frozenset(
    {
        "agent_quarantined",
        "fact_not_declared",
        "fact_unavailable",
        "issue_review_required",
        "message_not_own",
        "organization_suspended",
        "scope_not_offered",
    }
)


#: What a refusal's ``detail`` holds that ``ConnectionCallError`` has an attribute for.
_REFUSAL_FIELDS = frozenset({"code", "message", "sent"})


class ConnectionCallError(Exception):
    """The call through the slot failed without the connector's answer; ``code`` names why,
    when the host said.

    ``ambiguous`` is true when the connector may have carried the call out all the same: no
    answer from the host (no ``code``), ``upstream_failed``, ``upstream_response_too_large``
    (the connector answered, too much), or any code but those a host refuses with before
    sending. A write that fails ambiguous mustn't be sent again before checking whether it
    took effect. ``retry_after`` is how many seconds the host asked the caller to wait before
    trying again (its ``Retry-After``), when it said.

    ``sent`` is what the host said of a connector package tool's run it refused: whether any of
    the run's calls had gone to the connector (``True``) or none had (``False``); None where it
    didn't say (a call through the slot, or a host from before it said). When it said, that
    decides ``ambiguous`` whatever the code.

    ``detail`` is what else the host's refusal held beside its code and message (a limit, the
    field at fault), by name; empty when it held nothing.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status: int | None = None,
        retry_after: float | None = None,
        sent: bool | None = None,
        detail: Mapping[str, Any] | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.status = status
        self.retry_after = retry_after
        self.sent = sent
        self.detail: dict[str, Any] = dict(detail or {})

    @property
    def ambiguous(self) -> bool:
        if self.sent is not None:
            return self.sent
        return self.code not in _REFUSED_BEFORE_SENDING


class ConnectionClient(Protocol):
    async def request(
        self,
        slot: str,
        method: str,
        path: str,
        *,
        query: Query | None = None,
        headers: Mapping[str, str] | None = None,
        body: bytes = b"",
    ) -> ConnectionResponse: ...


class CloudConnectionBroker:
    """Cayu Cloud's connection broker, authenticated as the Agent.

    A call made while the Agent serves a request whose proxy identity its server verified
    forwards that identity, unchanged, as ``X-Cayu-Identity``, so a slot bound to the asking
    person's own connection uses theirs; any other call (a worker's, a schedule's, one after the
    request ended) forwards none, and such a slot refuses it (``ASKER_REFUSALS``)."""

    def __init__(
        self,
        *,
        url: str,
        token: str,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        if not url.startswith(("https://", "http://")):
            raise ValueError("The connection broker URL must be http(s).")
        if not token:
            raise ValueError("The connection broker token must not be empty.")
        self._url = url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}"}
        self._transport = kept_open(transport)
        self._timeout = timeout_seconds

    def __repr__(self) -> str:
        return f"CloudConnectionBroker(url={self._url!r})"

    @classmethod
    def from_environment(
        cls, environ: Mapping[str, str] | None = None
    ) -> CloudConnectionBroker | None:
        """The broker Cayu Cloud bound this process to; None outside Cayu Cloud."""

        environ = os.environ if environ is None else environ
        url = environ.get(URL_ENVIRONMENT, "").strip()
        if not url:
            return None
        token = environ.get(TOKEN_ENVIRONMENT, "").strip()
        if not token:
            raise ValueError(f"{URL_ENVIRONMENT} is set without {TOKEN_ENVIRONMENT}.")
        return cls(url=url, token=token)

    async def slots(self) -> list[dict[str, Any]]:
        """The Agent's bound slots and each connection's state."""

        items = (await self.listing()).get("items")
        return items if isinstance(items, list) else []

    async def listing(self, *, release: str | None = None) -> dict[str, Any]:
        """The broker's whole listing: the slots (``items``), and the model slots (``models``)
        and ``approved_models`` where Cloud serves them.

        ``release`` names this process's Release, so the model slots are those it declares;
        without it Cloud lists the serving Release's.
        """

        return await self._call("GET", "", params=None if release is None else {"release": release})

    async def request(
        self,
        slot: str,
        method: str,
        path: str,
        *,
        query: Query | None = None,
        headers: Mapping[str, str] | None = None,
        body: bytes = b"",
    ) -> ConnectionResponse:
        answer = await self._call(
            "POST",
            f"/{_slot(slot)}/request",
            json={
                "method": method.upper(),
                "path": path,
                "query": query_text(query),
                "headers": checked_headers(path, headers, body),
                "body": base64.b64encode(body).decode(),
            },
            headers=asker_headers(),
        )
        try:
            return ConnectionResponse(
                status=int(answer["status"]),
                headers=tuple((str(name), str(value)) for name, value in answer["headers"]),
                body=base64.b64decode(answer["body"], validate=True),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ConnectionCallError("The connection broker's answer is malformed.") from exc

    async def _call(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(
                transport=self._transport, timeout=self._timeout, headers=self._headers
            ) as client:
                response = await client.request(method, f"{self._url}{path}", **kwargs)
        except httpx.HTTPError as exc:
            raise ConnectionCallError(
                f"The connection broker is unreachable ({type(exc).__name__})."
            ) from exc
        return broker_answer(response)


def broker_answer(response: httpx.Response) -> dict[str, Any]:
    """A Cayu Cloud connection route's JSON object; its refusal (``{"detail": {"code",
    "message"}}``, with ``"sent"`` from a tool run's route, or a bare status) as a
    ``ConnectionCallError``."""

    if not 200 <= response.status_code < 300:
        code = message = sent = None
        more: dict[str, Any] = {}
        with contextlib.suppress(ValueError, AttributeError, TypeError):
            detail = response.json().get("detail")
            code, message = detail.get("code"), detail.get("message")
            sent = detail.get("sent")
            more = {name: detail[name] for name in detail if name not in _REFUSAL_FIELDS}
        raise ConnectionCallError(
            message if isinstance(message, str) else f"The broker answered {response.status_code}.",
            code=code if isinstance(code, str) else None,
            status=response.status_code,
            retry_after=retry_after_seconds(response.headers.get("retry-after")),
            sent=sent if isinstance(sent, bool) else None,
            detail=more,
        )
    try:
        answer = response.json()
    except ValueError as exc:
        raise ConnectionCallError("The connection broker answered with invalid JSON.") from exc
    if not isinstance(answer, dict):
        raise ConnectionCallError("The connection broker's answer is malformed.")
    return answer


@dataclass(frozen=True)
class LocalSlot:
    """Where a slot's requests go locally, and the headers that carry its credential."""

    base_url: str
    #: Never in its repr: it carries the credential.
    headers: Mapping[str, str] = field(default_factory=dict, repr=False)


class LocalConnections:
    """Each slot straight to its own host, for local runs and tests."""

    #: The largest answer read. A connector's own client may read less.
    _max_answer_bytes = MAX_BODY_BYTES

    def __init__(
        self,
        slots: Mapping[str, LocalSlot],
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self._slots = dict(slots)
        self._transport = kept_open(transport)
        self._timeout = timeout_seconds

    async def request(
        self,
        slot: str,
        method: str,
        path: str,
        *,
        query: Query | None = None,
        headers: Mapping[str, str] | None = None,
        body: bytes = b"",
    ) -> ConnectionResponse:
        configured = self._slots.get(slot)
        if configured is None:
            raise ConnectionCallError(
                f"The slot {slot} isn't configured.", code="connection_unbound"
            )
        # The slot's own headers win, whatever case either side names them in.
        # The slot's host alone names where its credential goes: never the application's `Host`,
        # nor the hop-by-hop headers of its own connection, as Cayu Cloud's broker drops them.
        sent = {
            name: value
            for name, value in checked_headers(path, headers, body).items()
            if name not in _HOP_HEADERS
        }
        sent.update({name.lower(): value for name, value in configured.headers.items()})
        # Uncompressed, as the broker asks: the size limit then holds as the answer arrives,
        # and no small compressed chunk inflates past it in memory.
        sent["accept-encoding"] = "identity"
        url = httpx.URL(configured.base_url.rstrip("/") + path)
        if url.host != httpx.URL(configured.base_url).host:
            raise ConnectionCallError(
                f"The path leaves the slot {slot}'s host.", code="path_invalid"
            )
        try:
            async with (
                httpx.AsyncClient(transport=self._transport, timeout=self._timeout) as client,
                client.stream(
                    method.upper(),
                    url,
                    params=query_text(query),
                    headers=sent,
                    content=body,
                    follow_redirects=False,
                ) as response,
            ):
                answered = await _bounded_body(response, self._max_answer_bytes)
        except httpx.HTTPError as exc:
            raise ConnectionCallError(
                f"The slot {slot}'s host is unreachable ({type(exc).__name__}).",
                code="upstream_failed",
            ) from exc
        return ConnectionResponse(
            status=response.status_code,
            headers=tuple((name.lower(), value) for name, value in response.headers.multi_items()),
            body=answered,
        )


async def _bounded_body(response: httpx.Response, limit: int) -> bytes:
    """The answer's body, refused (``upstream_response_too_large``) once it passes
    ``limit``, as Cayu Cloud's broker refuses it: the connector has answered, so a
    write it carried out is ambiguous."""

    received = bytearray()
    async for chunk in response.aiter_bytes():
        if len(received) + len(chunk) > limit:
            raise ConnectionCallError(
                f"The app's answer is over {limit} bytes.",
                code="upstream_response_too_large",
            )
        received.extend(chunk)
    return bytes(received)


def retry_after_seconds(value: str | None) -> float | None:
    """A ``Retry-After`` value in seconds from now: delay seconds or an HTTP date; None when
    absent or unreadable."""

    value = (value or "").strip()
    if not value:
        return None
    if value.isascii() and value.isdigit():
        return float(min(int(value), MAX_RETRY_AFTER_SECONDS))
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return min(max(0.0, (when - datetime.now(UTC)).total_seconds()), MAX_RETRY_AFTER_SECONDS)


def query_text(query: Query | None) -> dict[str, str | list[str]]:
    """``query`` as the text it is sent as, before anything leaves the process: each integer as
    its decimal text, each sequence as a list. A connection client of the connectors' own, such
    as a test's fake, reads a query the same way. Any other value, a bool or bytes included,
    raises ``TypeError`` naming its key."""

    sent: dict[str, str | list[str]] = {}
    for name, value in (query or {}).items():
        if isinstance(value, str | int) and not isinstance(value, bool):
            sent[name] = _query_item(value, f"query[{name!r}]", _QUERY_VALUE)
        elif isinstance(value, Sequence) and not isinstance(value, bytes | bytearray | memoryview):
            sent[name] = [
                _query_item(each, f"query[{name!r}][{index}]", "a string or an integer")
                for index, each in enumerate(value)
            ]
        else:
            raise TypeError(f"query[{name!r}] must be {_QUERY_VALUE}, not {type(value).__name__}.")
    return sent


def _query_item(value: object, where: str, expected: str) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return str(int(value))
    raise TypeError(f"{where} must be {expected}, not {type(value).__name__}.")


def checked_headers(path: str, headers: Mapping[str, str] | None, body: bytes) -> dict[str, str]:
    """The request's headers, lowercased, once its path and body are ones the broker sends,
    before anything leaves the process. A connection client of the connectors' own, such as a
    test's fake, checks them the same way.

    A ``/``, ``?`` or ``#`` inside one segment is sent percent-encoded (``%2F``, ``%3F``,
    ``%23``), as GitHub's label names need. What could change which resource a path names
    is refused: a dot or empty segment, also once decoded (``a%2F..%2Fb``), a backslash or NUL
    raw or encoded, and a raw ``?`` or ``#``."""

    decoded = unquote(path)
    if (
        not path.startswith("/")
        or "//" in decoded
        or any(segment in {".", ".."} for segment in decoded.split("/"))
        or any(character in decoded for character in "\\\x00")
        or any(character in path for character in "?#")
    ):
        raise ConnectionCallError(
            "A path starts with /, has no . or .. segment or empty segment (also once "
            "decoded), no backslash or NUL, and no raw ? or #: encode one inside a segment.",
            code="path_invalid",
        )
    if len(body) > MAX_BODY_BYTES:
        raise ConnectionCallError(
            f"A body is at most {MAX_BODY_BYTES} bytes.", code="body_too_large"
        )
    lowered: dict[str, str] = {}
    for name, value in (headers or {}).items():
        key = name.lower()
        if key in lowered:
            raise ConnectionCallError(f"The header {key} is given twice.", code="headers_invalid")
        lowered[key] = value
    return lowered


def _slot(slot: str) -> str:
    """The slot's name, once it is one: never a name that would change the broker's route."""

    if not _SLOT.fullmatch(slot):
        raise ConnectionCallError(
            "A slot name is 1-63 lowercase letters, digits or interior hyphens.",
            code="slot_invalid",
        )
    return slot


class _KeptOpen(httpx.AsyncBaseTransport):
    """An application's transport, shared by every call: closing one call's client leaves it
    open for the others, and its owner closes it."""

    def __init__(self, transport: httpx.AsyncBaseTransport) -> None:
        self._transport = transport

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self._transport.handle_async_request(request)

    async def aclose(self) -> None:
        return None


def kept_open(transport: httpx.AsyncBaseTransport | None) -> httpx.AsyncBaseTransport | None:
    """An application's transport, shared by each call's client and closed only by its owner;
    the connectors' own direct calls keep it open the same way."""

    return None if transport is None else _KeptOpen(transport)
