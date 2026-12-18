from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import math
import re
import ssl
import threading
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from cayu._task_wait import (
    await_shielded_task_outcome,
    restore_task_cancellation_requests,
)
from cayu._validation import require_clean_nonblank
from cayu.egress._content_decoding import (
    ContentDecodingError,
    DecodedContentTooLargeError,
    UnsupportedContentEncodingError,
    content_decoder,
)
from cayu.egress._resolution import (
    InvalidResolvedAddressError,
    ProhibitedResolvedAddressError,
)
from cayu.egress._resolution import (
    resolve_destination_owned as _resolve_destination_owned,
)
from cayu.egress._resolution import (
    validated_resolved_address as _validated_resolved_address,
)
from cayu.egress.agent_broker import AgentBrokerEntryRefusedError, AgentBrokerUpstreamTransport
from cayu.egress.credential_kinds import (
    AppliedCredential,
    OutboundRequest,
    describe_aws_request,
    extract_presented_credential,
    presigned_virtual_aws_credential,
    supported_credential_kind_descriptor,
    uses_virtual_credential_namespace,
)
from cayu.egress.destinations import (
    ApprovedEgressDestination,
    EgressProtocol,
    normalize_egress_hostname,
    validate_approved_destinations,
)
from cayu.egress.errors import EgressDestinationDeniedError, VirtualCredentialError
from cayu.egress.grants import VirtualCredentialGrant, VirtualCredentialRegistry
from cayu.egress.policy import (
    BrowserEgressPolicy,
    EgressPolicy,
    EgressRequest,
    OpenInternetEgressPolicy,
    PublicWebEgressPolicy,
)
from cayu.vaults import (
    REDACTED_SECRET,
    ResolvedSecret,
    SecretRedactor,
    SecretRef,
    SecretResolver,
    validate_secret_resolver,
)

CAYU_EGRESS_ERROR_HEADER = "X-Cayu-Egress-Error"
# Responses are buffered so the broker can scrub credentials before the guest
# sees them. Defaults fit package and repository traffic (pip wheels, git
# packs); the ceiling bounds per-operation memory and is configurable below it.
DEFAULT_EGRESS_UPSTREAM_MAX_RESPONSE_BYTES = 256 * 1024 * 1024
DEFAULT_EGRESS_BROWSER_MAX_RESPONSE_BYTES = 64 * 1024 * 1024
MAX_EGRESS_UPSTREAM_MAX_RESPONSE_BYTES = 2 * 1024 * 1024 * 1024
# Concurrent upstream requests per session broker. One more is refused with
# 503 ``upstream_capacity_exhausted``; package managers and browsers open many
# connections at once. Buffered memory is bounded separately by the budget below.
DEFAULT_EGRESS_MAX_ACTIVE_UPSTREAM_OPERATIONS = 64
MAX_EGRESS_MAX_ACTIVE_UPSTREAM_OPERATIONS = 512
_MAX_ACTIVE_CREDENTIAL_RESOLUTIONS = 16
# Total time one upstream request may take, including a streamed response body.
DEFAULT_EGRESS_UPSTREAM_TOTAL_TIMEOUT_S = 3600.0
MAX_EGRESS_UPSTREAM_TOTAL_TIMEOUT_S = 3600.0
# Every in-flight buffered response draws on one broker-wide budget, so many
# concurrent large downloads fail clearly instead of exhausting host memory.
DEFAULT_EGRESS_RESPONSE_BUFFER_BUDGET_BYTES = 1024 * 1024 * 1024
MAX_EGRESS_RESPONSE_BUFFER_BUDGET_BYTES = 64 * 1024 * 1024 * 1024
# Incremental response bodies (server-sent events, newline-delimited JSON) are
# forwarded as they arrive instead of being buffered, so a long streamed model
# call reaches the client before the upstream finishes. At most this many
# scrubbed bytes wait between the upstream and a slower client.
_STREAMED_RESPONSE_MEDIA_TYPES = frozenset({"text/event-stream", "application/x-ndjson"})
_RESPONSE_STREAM_WINDOW_BYTES = 256 * 1024

# Headers that must not be forwarded verbatim between hops.
_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        # Recomputed by the upstream client from the actual body/target.
        "content-length",
        "host",
        # Cayu owns this response-only diagnostic namespace. Never allow an
        # upstream origin or sandbox request to forge one of these values.
        CAYU_EGRESS_ERROR_HEADER.lower(),
    }
)

_PROCESS_CONTROL_SIGNALS = (KeyboardInterrupt, SystemExit, GeneratorExit)


def _contains_process_control_signal(error: BaseException) -> bool:
    if isinstance(error, _PROCESS_CONTROL_SIGNALS):
        return True
    if isinstance(error, BaseExceptionGroup):
        return any(_contains_process_control_signal(child) for child in error.exceptions)
    return False


class CapturedRequest(BaseModel):
    """One outbound request captured outside the sandbox by the egress proxy."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    method: str
    host: str
    path: str
    protocol: EgressProtocol = "https"
    port: int = 443
    query: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    body: bytes = b""

    @field_validator("method")
    @classmethod
    def normalize_method(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name).upper()

    @field_validator("host")
    @classmethod
    def normalize_host(cls, value: str, info) -> str:
        return normalize_egress_hostname(value, field_name=info.field_name)

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str, info) -> str:
        value = require_clean_nonblank(value, info.field_name)
        if not value.startswith("/"):
            raise ValueError("`path` must start with '/'.")
        return value

    @field_validator("port")
    @classmethod
    def validate_port(cls, value: int) -> int:
        if type(value) is not int:
            raise TypeError("`port` must be an integer.")
        if value <= 0 or value > 65535:
            raise ValueError("`port` must be between 1 and 65535.")
        return value

    def policy_view(self) -> EgressRequest:
        return EgressRequest(
            method=self.method,
            host=self.host,
            path=self.path,
            query=self.query,
            body=self.body,
            content_type=_header_get(self.headers, "content-type"),
        )

    def url(self) -> str:
        suffix = f"?{self.query}" if self.query else ""
        authority = self.host if self.port == 443 else f"{self.host}:{self.port}"
        return f"{self.protocol}://{authority}{self.path}{suffix}"


class CapturedResponse(BaseModel):
    """The provider response returned to the sandbox after scrubbing.

    Header strings represent wire octets decoded as Latin-1, not Unicode text.
    Repeated Set-Cookie values belong in ``set_cookie_headers``, in wire order,
    not a comma-joined mapping value. A single Set-Cookie in ``headers`` is also
    supported and precedes the separate values when both are supplied.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    status_code: int
    headers: dict[str, str] = Field(default_factory=dict)
    set_cookie_headers: tuple[str, ...] = Field(default_factory=tuple, repr=False)
    body: bytes = b""
    #: For a HEAD response, the origin's ``Content-Length``: the size of the
    #: representation a GET would return (RFC 9110, section 8.6), not of this
    #: response's empty body. ``headers`` never carries ``Content-Length``,
    #: because the proxy frames bodies itself; this is passed on separately.
    representation_length: int | None = Field(default=None, ge=0)

    @field_validator("set_cookie_headers", mode="before")
    @classmethod
    def validate_set_cookie_headers(cls, value: object) -> tuple[str, ...]:
        return _validated_set_cookie_headers(value)


class _UpstreamCookieHeadersError(ValueError):
    pass


def _validated_set_cookie_headers(value: object) -> tuple[str, ...]:
    # Validate again at scrubbing/serialization because extension-owned response
    # models may have been mutated or copied without Pydantic validation.
    if not isinstance(value, (tuple, list)) or len(value) > 64:
        raise _UpstreamCookieHeadersError("Set-Cookie headers must be a bounded sequence.")
    result = []
    size = 0
    for item in value:
        if type(item) is not str:
            raise _UpstreamCookieHeadersError(
                "Set-Cookie headers must contain valid HTTP field values."
            )
        # Every permitted character is one Latin-1 byte. Bound the value before
        # scanning or allocating an encoded copy of extension-controlled text.
        size += len(item)
        if size > 64 * 1024:
            raise _UpstreamCookieHeadersError("Set-Cookie headers exceed their byte bound.")
        if any(
            (ord(char) < 32 and char != "\t") or ord(char) == 127 or ord(char) > 255
            for char in item
        ):
            raise _UpstreamCookieHeadersError(
                "Set-Cookie headers must contain valid HTTP field values."
            )
        result.append(item)
    return tuple(result)


@dataclass(frozen=True)
class EgressDecision:
    """Secret-free audit record of one broker decision.

    Intentionally has no field that could carry the real credential, so it is
    always safe to log or emit as an event.
    """

    allowed: bool
    status_code: int
    destination: str
    method: str
    path: str
    grant_id: str | None
    policy_name: str | None
    reason: str | None
    authorization_kind: Literal["virtual_credential", "credentialless", "transport"] = (
        "virtual_credential"
    )
    error_code: str | None = None
    # The grant's secret name (never its value), for a virtual-credential request.
    credential: str | None = None
    # The AWS service, region and operation of an ``aws_sigv4`` request, as the
    # request names them; the operation is absent for REST services.
    aws_service: str | None = None
    aws_region: str | None = None
    aws_operation: str | None = None
    # The request body's length, and the length of the scrubbed response body as
    # handed on (counted to a streamed response's end); absent where there is none.
    request_bytes: int | None = None
    response_bytes: int | None = None


@dataclass(frozen=True)
class _RequestRecord:
    """What a decision records about the request beyond its destination and policy."""

    credential: str | None = None
    aws: Mapping[str, str] = field(default_factory=dict)

    def fields(self) -> dict[str, Any]:
        return {"credential": self.credential, **self.aws}


@dataclass(frozen=True)
class EgressUpstreamLimits:
    """Cayu-owned limits that an upstream must enforce while reading.

    ``response_buffer``, when present, is this operation's share of the
    broker-wide buffer budget: an upstream calls ``reserve_to`` with the bytes
    it holds for the response so far, and stops reading if that raises.

    ``response_stream``, when present, lets the upstream hand an incremental
    body to the broker chunk by chunk instead of buffering it; see
    :class:`EgressResponseStream`. Upstreams that ignore it keep working.
    """

    max_response_bytes: int
    total_timeout_s: float
    response_buffer: EgressResponseBuffer | None = None
    response_stream: EgressResponseStream | None = None

    def __post_init__(self) -> None:
        if self.response_buffer is not None and not isinstance(
            self.response_buffer, EgressResponseBuffer
        ):
            raise TypeError("response_buffer must be an EgressResponseBuffer.")
        if self.response_stream is not None and not isinstance(
            self.response_stream, EgressResponseStream
        ):
            raise TypeError("response_stream must be an EgressResponseStream.")
        object.__setattr__(
            self,
            "max_response_bytes",
            _bounded_response_bytes(self.max_response_bytes),
        )
        object.__setattr__(
            self,
            "total_timeout_s",
            _bounded_timeout(self.total_timeout_s),
        )


UpstreamOperationFactory = Callable[[], Awaitable[CapturedResponse]]
UpstreamCancellationOwner = Callable[[asyncio.Task[CapturedResponse]], Awaitable[None]]


class EgressUpstreamOperation:
    """One prepared upstream call with positive cancellation settlement.

    Construction is side-effect free. ``result()`` starts the operation once.
    When no cancellation owner is supplied, cancellation waits for natural
    completion rather than treating cancellation of an asyncio wrapper as
    proof that opaque delegated work stopped.
    """

    def __init__(
        self,
        operation_factory: UpstreamOperationFactory,
        *,
        cancel_and_wait: UpstreamCancellationOwner | None = None,
    ) -> None:
        if not callable(operation_factory):
            raise TypeError("operation_factory must be callable.")
        if cancel_and_wait is not None and not callable(cancel_and_wait):
            raise TypeError("cancel_and_wait must be callable or None.")
        self._operation_factory = operation_factory
        self._cancellation_owner = cancel_and_wait
        self._task: asyncio.Task[CapturedResponse] | None = None
        self._cancelled_before_start = False
        self._factory_started = False
        self._settlement_lock = asyncio.Lock()

    def _start_task(self) -> asyncio.Task[CapturedResponse] | None:
        task = self._task
        if task is None:
            if self._cancelled_before_start:
                return None

            async def invoke() -> CapturedResponse:
                if self._cancelled_before_start:
                    raise asyncio.CancelledError(
                        "Egress upstream operation was cancelled before dispatch."
                    )
                self._factory_started = True
                try:
                    return await self._operation_factory()
                except BaseException as error:
                    if _contains_process_control_signal(error):
                        raise _QuiescentUpstreamProcessControl(error) from None
                    raise

            task = asyncio.create_task(
                invoke(),
                name="cayu-egress-upstream-operation",
            )
            self._task = task
        return task

    async def result(self) -> CapturedResponse:
        """Return the provider result, preserving fatal signals for direct callers."""

        task = self._start_task()
        if task is None:
            raise asyncio.CancelledError("Egress upstream operation was cancelled before dispatch.")
        try:
            return await asyncio.shield(task)
        except _QuiescentUpstreamProcessControl as outcome:
            raise outcome.signal from None

    async def cancel_and_wait(self) -> None:
        """Request cancellation and return only after positive quiescence."""

        async with self._settlement_lock:
            task = self._task
            if task is None:
                self._cancelled_before_start = True
                return
            if not self._factory_started:
                self._cancelled_before_start = True
                task.cancel("Egress upstream operation was cancelled before dispatch.")
                outcome = await await_shielded_task_outcome(task)
                if outcome.timed_out:  # pragma: no cover - no timeout is supplied
                    raise RuntimeError("Upstream operation settlement timed out.")
                return
            if task.done():
                try:
                    task.result()
                except _QuiescentUpstreamProcessControl:
                    raise
                except BaseException as error:
                    if _contains_process_control_signal(error):
                        raise _QuiescentUpstreamProcessControl(error) from None
                return
            if self._cancellation_owner is not None:
                try:
                    await self._cancellation_owner(task)
                except BaseException as error:
                    task_error: BaseException | None = None
                    if task.done():
                        with contextlib.suppress(asyncio.CancelledError):
                            task_error = task.exception()
                    if error is task_error and isinstance(error, _QuiescentUpstreamProcessControl):
                        raise
                    if error is task_error and _contains_process_control_signal(error):
                        raise _QuiescentUpstreamProcessControl(error) from None
                    raise
            outcome = await await_shielded_task_outcome(task)
            if isinstance(outcome.error, _QuiescentUpstreamProcessControl):
                raise outcome.error
            if outcome.error is not None and _contains_process_control_signal(outcome.error):
                raise _QuiescentUpstreamProcessControl(outcome.error) from None
            if outcome.timed_out:  # pragma: no cover - no timeout is supplied
                raise RuntimeError("Upstream operation settlement timed out.")


@runtime_checkable
class EgressUpstream(Protocol):
    """Prepares a bounded provider call without dispatching it."""

    def prepare(
        self,
        request: CapturedRequest,
        *,
        limits: EgressUpstreamLimits,
    ) -> EgressUpstreamOperation: ...


DestinationResolver = Callable[[str, int], Awaitable[Sequence[str]]]
AuthorizationKind = Literal["virtual_credential", "credentialless"]


@dataclass(frozen=True)
class _ResolvedUpstreamTarget:
    url: str
    host_header: str
    sni_hostname: str | None


@dataclass(frozen=True)
class _ForwardingAuthorization:
    grant_id: str | None
    policy_name: str
    authorization_kind: AuthorizationKind
    secrets: tuple[str, ...] = ()
    require_identity_encoding: bool = False
    record: _RequestRecord | None = None


@dataclass
class _ActiveUpstreamOperation:
    operation: EgressUpstreamOperation
    result_task: asyncio.Task[CapturedResponse]
    response_buffer: EgressResponseBuffer | None = None
    settlement_task: asyncio.Task[None] | None = None


@dataclass
class _ActiveCredentialResolution:
    task: asyncio.Task[ResolvedSecret] | None = None
    started: bool = False


@dataclass(eq=False)
class _ConnectDestinationAdmission:
    host: str
    port: int
    revoked: threading.Event = field(default_factory=threading.Event)


class _UpstreamDestinationDeniedError(ValueError):
    pass


class _UpstreamDnsError(ValueError):
    pass


class _UpstreamTimeoutError(RuntimeError):
    pass


class _UpstreamResponseTooLargeError(RuntimeError):
    pass


class _UpstreamUnsupportedEncodingError(RuntimeError):
    pass


class _UpstreamContentDecodingError(RuntimeError):
    pass


class _UpstreamCapacityError(RuntimeError):
    pass


class _UpstreamBufferBudgetError(RuntimeError):
    pass


class EgressResponseBufferBudget:
    """Bytes of buffered upstream responses held at once, shared by brokers.

    One budget may back many brokers (``VirtualEgressEnvironmentFactory`` shares
    one across every session it creates), so its accounting is thread-safe.
    """

    def __init__(self, limit_bytes: int = DEFAULT_EGRESS_RESPONSE_BUFFER_BUDGET_BYTES) -> None:
        self._limit_bytes = _bounded_buffer_budget(limit_bytes)
        self._used_bytes = 0
        self._lock = threading.Lock()

    @property
    def limit_bytes(self) -> int:
        return self._limit_bytes

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    def _take(self, size: int) -> None:
        with self._lock:
            if self._used_bytes + size > self._limit_bytes:
                raise _UpstreamBufferBudgetError("Egress response buffer budget is exhausted.")
            self._used_bytes += size

    def _give(self, size: int) -> None:
        with self._lock:
            self._used_bytes = max(0, self._used_bytes - size)


class EgressResponseBuffer:
    """One forwarded request's reservation against an egress buffer budget.

    The broker creates one per forwarded request. It holds the reservation until
    the response body has been handed on: ``handle_request`` releases it when it
    returns, and the proxy server releases it only after it has written or
    dropped the body. Release is deferred while its upstream operation remains
    unsettled. ``reserve_to`` only grows the reservation; it raises when
    the shared budget cannot hold the new total, or after release. Both are
    thread-safe, so a custom upstream may reserve from another thread.
    """

    __slots__ = (
        "_budget",
        "_lock",
        "_release_requested",
        "_released",
        "_reserved_bytes",
        "_upstream_pending",
    )

    def __init__(self, budget: EgressResponseBufferBudget) -> None:
        if not isinstance(budget, EgressResponseBufferBudget):
            raise TypeError("budget must be an EgressResponseBufferBudget.")
        self._budget = budget
        self._lock = threading.Lock()
        self._reserved_bytes = 0
        self._released = False
        self._release_requested = False
        self._upstream_pending = False

    @property
    def reserved_bytes(self) -> int:
        return self._reserved_bytes

    @property
    def released(self) -> bool:
        return self._released

    def reserve_to(self, total_bytes: int) -> None:
        if type(total_bytes) is not int or total_bytes < 0:
            raise ValueError("total_bytes must be a non-negative integer.")
        with self._lock:
            if self._released:
                raise _UpstreamBufferBudgetError("Egress response buffer was already released.")
            if total_bytes <= self._reserved_bytes:
                return
            self._budget._take(total_bytes - self._reserved_bytes)
            self._reserved_bytes = total_bytes

    def _shrink_to(self, total_bytes: int) -> None:
        # Broker-internal: once the final body is known, hold only its size.
        with self._lock:
            if self._released or self._upstream_pending or total_bytes >= self._reserved_bytes:
                return
            surplus = self._reserved_bytes - total_bytes
            self._reserved_bytes = total_bytes
            self._budget._give(surplus)

    def _hold_for_upstream(self) -> None:
        # Request/stream cleanup cannot free memory still held by the upstream.
        with self._lock:
            self._upstream_pending = True

    def _upstream_settled(self) -> None:
        with self._lock:
            self._upstream_pending = False
            release_requested = self._release_requested
        if release_requested:
            self.release()

    def release(self) -> None:
        """Return the reservation once upstream settles; later calls do nothing."""

        with self._lock:
            if self._released:
                return
            self._release_requested = True
            if self._upstream_pending:
                return
            self._released = True
            reserved, self._reserved_bytes = self._reserved_bytes, 0
            self._budget._give(reserved)


# The proxy server's request: keep the reservation past ``handle_request`` so it
# covers the body until the worker has written it.
_RESPONSE_BUFFER_HANDOFF: contextvars.ContextVar[list[EgressResponseBuffer] | None] = (
    contextvars.ContextVar("cayu_egress_response_buffer_handoff", default=None)
)
# The proxy server's channel for a response the broker forwards incrementally.
_RESPONSE_STREAM_CHANNEL: contextvars.ContextVar[_ResponseStreamChannel | None] = (
    contextvars.ContextVar("cayu_egress_response_stream_channel", default=None)
)


class _ResponseStreamStoppedError(RuntimeError):
    """A streamed response stopped because authority ended or its client left."""

    def __init__(self, reason: Literal["authority_revoked", "client_disconnected"]) -> None:
        super().__init__("The streamed egress response was stopped.")
        self.reason = reason


class _ResponseStreamChannel:
    """Bounded hand-off of one streamed response from the broker loop to a proxy worker.

    The broker side runs on the event loop and waits for space without blocking
    it. The worker side runs on a proxy thread and polls with a timeout so it
    still observes shutdown and client disconnects. Items are ``("head",
    CapturedResponse)``, then ``("data", bytes)`` chunks, then ``("end", None)``
    for a complete body or ``("abort", None)`` for a truncated one.
    """

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        max_pending_bytes: int = _RESPONSE_STREAM_WINDOW_BYTES,
    ) -> None:
        self._loop = loop
        self._max_pending_bytes = max_pending_bytes
        self._condition = threading.Condition()
        self._items: deque[tuple[str, object]] = deque()
        self._pending_bytes = 0
        self._claimed = False
        self._started = False
        self._closed = False
        self._abandoned = False
        self._abandon_reason: str | None = None
        self._reservation: EgressResponseBuffer | None = None
        self._space = asyncio.Event()

    @property
    def started(self) -> bool:
        return self._started

    @property
    def pending_bytes(self) -> int:
        return self._pending_bytes

    @property
    def abandon_reason(self) -> str | None:
        """Why the worker abandoned the stream, or None while it is still relaying."""

        return self._abandon_reason

    def release_when_drained(self, reservation: EgressResponseBuffer) -> None:
        """Hold a response's buffer reservation until the worker has taken every chunk.

        Queued chunks are still in memory after the broker finishes, so the
        reservation covering them is released only once the worker has taken
        the final marker or abandoned the stream.
        """

        with self._condition:
            if not (self._abandoned or (self._closed and not self._items)):
                self._reservation = reservation
                return
        reservation.release()

    def claim(self) -> bool:
        """Give the channel to one forwarded response; later claims are refused."""

        with self._condition:
            if self._claimed or self._abandoned:
                return False
            self._claimed = True
            return True

    def put_head(self, head: CapturedResponse) -> None:
        with self._condition:
            if self._abandoned:
                raise _ResponseStreamStoppedError("client_disconnected")
            self._started = True
            self._items.append(("head", head))
            self._condition.notify_all()

    async def put_data(self, data: bytes) -> None:
        while True:
            with self._condition:
                if self._abandoned:
                    raise _ResponseStreamStoppedError("client_disconnected")
                if (
                    self._pending_bytes == 0
                    or self._pending_bytes + len(data) <= self._max_pending_bytes
                ):
                    self._items.append(("data", data))
                    self._pending_bytes += len(data)
                    self._condition.notify_all()
                    return
                # Cleared under the lock, so a worker that frees space after
                # this check schedules a set() that runs after this wait starts.
                self._space.clear()
            await self._space.wait()

    def close(self, *, complete: bool) -> None:
        with self._condition:
            if self._closed or not self._started:
                return
            self._closed = True
            self._items.append(("end" if complete else "abort", None))
            self._condition.notify_all()

    def wait(self, timeout: float) -> None:
        """Wait on the worker thread until an item arrives, a wake, or the timeout."""

        with self._condition:
            if not self._items:
                self._condition.wait(timeout)

    def wake(self) -> None:
        with self._condition:
            self._condition.notify_all()

    def get(self, timeout: float) -> tuple[str, object] | None:
        with self._condition:
            if not self._items:
                self._condition.wait(timeout)
            if not self._items:
                return None
            kind, payload = self._items.popleft()
            reservation = None
            if kind == "data":
                assert isinstance(payload, bytes)
                self._pending_bytes -= len(payload)
            elif kind in {"end", "abort"}:
                reservation, self._reservation = self._reservation, None
        if reservation is not None:
            reservation.release()
        self._signal_space()
        return kind, payload

    def abandon(self, reason: str = "client_disconnected") -> None:
        """Drop queued data; the broker side then stops at its next write."""

        with self._condition:
            if not self._abandoned:
                self._abandoned = True
                self._abandon_reason = reason
            self._items.clear()
            self._pending_bytes = 0
            reservation, self._reservation = self._reservation, None
            self._condition.notify_all()
        if reservation is not None:
            reservation.release()
        self._signal_space()

    def _signal_space(self) -> None:
        with contextlib.suppress(RuntimeError):  # the loop is closed
            self._loop.call_soon_threadsafe(self._space.set)


class EgressResponseStream:
    """Hands an incremental upstream response body to the broker as it arrives.

    The broker passes one in ``EgressUpstreamLimits.response_stream`` when its
    caller can forward a body incrementally (the proxy server can). Once the
    response head is known, the upstream offers it to :meth:`start` with an
    empty body. If ``start`` returns ``True`` the broker has accepted the
    response for streaming: the upstream passes each body chunk, in order, to
    :meth:`write` and, after the last one, returns the same head (still with an
    empty body) from its operation. If it returns ``False`` the upstream reads
    the body into its returned ``CapturedResponse`` as usual.

    The broker accepts only identity-encoded ``text/event-stream`` and
    ``application/x-ndjson`` bodies, and only after the same authority, header
    and cookie checks a buffered response gets. It scrubs resolved secrets from
    every chunk (holding back only bytes that could begin a secret split across
    chunks) and applies the response byte limit to the bytes received and
    forwarded. ``write`` raises when that limit or the response buffer budget is
    exceeded, when authority ends, or when the client goes away; the upstream
    must then stop reading and let the error propagate. Await both methods on
    the broker's event loop.
    """

    __slots__ = (
        "_accept",
        "_channel",
        "_ensure_authority",
        "_failure",
        "_forwarded_bytes",
        "_head",
        "_max_body_bytes",
        "_pattern",
        "_received_bytes",
        "_response_buffer",
        "_secrets",
        "_state",
        "_tail",
    )
    _accept: Callable[[CapturedResponse], CapturedResponse | None]
    _channel: _ResponseStreamChannel
    _ensure_authority: Callable[[], None] | None
    _failure: Exception | None
    _forwarded_bytes: int
    _head: CapturedResponse | None
    _max_body_bytes: int
    _pattern: re.Pattern[bytes] | None
    _received_bytes: int
    _response_buffer: EgressResponseBuffer | None
    _secrets: tuple[bytes, ...]
    _state: str
    _tail: bytes

    def __init__(self) -> None:
        raise TypeError("EgressResponseStream instances are created by the broker.")

    @classmethod
    def _create(
        cls,
        *,
        channel: _ResponseStreamChannel,
        accept: Callable[[CapturedResponse], CapturedResponse | None],
        secrets: tuple[str, ...],
        max_body_bytes: int,
        response_buffer: EgressResponseBuffer | None,
        ensure_authority: Callable[[], None] | None,
    ) -> EgressResponseStream:
        stream = cls.__new__(cls)
        stream._channel = channel
        stream._accept = accept
        stream._secrets = _secret_wire_forms(secrets)
        # Longest first, so a match at a position is the longest form there.
        stream._pattern = (
            re.compile(b"|".join(re.escape(secret) for secret in stream._secrets))
            if stream._secrets
            else None
        )
        stream._max_body_bytes = max_body_bytes
        stream._response_buffer = response_buffer
        stream._ensure_authority = ensure_authority
        stream._state = "new"
        stream._head = None
        stream._tail = b""
        stream._received_bytes = 0
        stream._forwarded_bytes = 0
        stream._failure = None
        return stream

    @property
    def started(self) -> bool:
        """Whether the broker accepted the response and forwarded its head."""

        return self._head is not None

    @property
    def finished(self) -> bool:
        """Whether the whole body was forwarded and its decision recorded."""

        return self._state == "finished"

    async def start(self, head: CapturedResponse) -> bool:
        """Offer the response head; ``True`` means deliver the body through ``write``."""

        if type(head) is not CapturedResponse:
            raise TypeError("head must be a CapturedResponse instance.")
        if self._state != "new":
            raise RuntimeError("An egress response stream can be started only once.")
        accepted = self._accept(head)
        if accepted is None:
            self._state = "declined"
            return False
        try:
            self._channel.put_head(accepted)
        except BaseException as error:
            self._fail(error)
            raise
        self._head = accepted
        self._state = "streaming"
        return True

    async def write(self, chunk: bytes) -> None:
        """Forward the next body chunk once there is room for it."""

        if self._state != "streaming":
            if self._failure is not None:
                raise self._failure
            raise RuntimeError("The egress response stream is not accepting body chunks.")
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise TypeError("chunk must be bytes.")
        data = bytes(chunk)
        if not data:
            return
        try:
            if self._ensure_authority is not None:
                try:
                    self._ensure_authority()
                except VirtualCredentialError:
                    raise _ResponseStreamStoppedError("authority_revoked") from None
            self._received_bytes += len(data)
            if self._received_bytes > self._max_body_bytes:
                raise _UpstreamResponseTooLargeError(
                    "Streamed upstream response exceeded the configured byte limit."
                )
            await self._forward(self._redact(data))
        except BaseException as error:
            self._fail(error)
            raise

    def _fail(self, error: BaseException) -> None:
        self._state = "stopped"
        if isinstance(error, Exception):
            self._failure = error

    def _redact(self, data: bytes) -> bytes:
        if self._pattern is None:
            return data
        window = self._tail + data
        # Hold back the longest suffix that could still grow into a longer
        # secret form, even when it already ends a shorter one: a secret's
        # Latin-1 form can be a prefix of its UTF-8 form.
        cut = len(window)
        longest = max(len(secret) for secret in self._secrets) - 1
        for size in range(min(longest, len(window)), 0, -1):
            suffix = window[-size:]
            if any(len(secret) > size and secret.startswith(suffix) for secret in self._secrets):
                cut -= size
                break
        # A match starting before the cut cannot grow any longer, so it is
        # replaced whole even when it ends inside the held-back suffix.
        parts: list[bytes] = []
        position = 0
        for match in self._pattern.finditer(window):
            if match.start() >= cut:
                break
            parts += (window[position : match.start()], REDACTED_SECRET.encode())
            position = match.end()
        cut = max(cut, position)
        parts.append(window[position:cut])
        self._tail = window[cut:]
        return b"".join(parts)

    async def _forward(self, data: bytes) -> None:
        if not data:
            return
        self._forwarded_bytes += len(data)
        if self._forwarded_bytes > self._max_body_bytes:
            raise _UpstreamResponseTooLargeError(
                "Redacted streamed response exceeded the configured byte limit."
            )
        if self._response_buffer is not None:
            # Covers the chunks waiting for the client, this chunk, and the
            # held-back tail. The reservation only grows, so it tracks the peak.
            self._response_buffer.reserve_to(
                self._channel.pending_bytes + len(data) + len(self._tail)
            )
        await self._channel.put_data(data)

    async def _flush(self) -> None:
        # Broker-internal: forward the held-back tail after the last chunk.
        if self._state != "streaming":
            if self._failure is not None:
                raise self._failure
            raise RuntimeError("The egress response stream is not streaming.")
        tail, self._tail = self._tail, b""
        if self._pattern is not None:
            # No more bytes can extend a form the tail already completes.
            tail = self._pattern.sub(REDACTED_SECRET.encode(), tail)
        try:
            await self._forward(tail)
        except BaseException as error:
            self._fail(error)
            raise

    def _complete(self) -> None:
        self._state = "finished"
        self._channel.close(complete=True)

    def _stop(self) -> None:
        # Broker-internal: truncate a started stream that will not complete.
        if self._state == "finished":
            return
        if self._state in {"new", "streaming"}:
            self._state = "stopped"
        self._channel.close(complete=False)


_UpstreamFailureCode = Literal[
    "upstream_connect_failed",
    "upstream_connection_reset",
    "upstream_tls_failed",
    "upstream_protocol_error",
    "upstream_read_timeout",
    "upstream_failed",
]
_MAX_UPSTREAM_FAILURE_CHAIN = 16


def _upstream_failure_code(error: BaseException) -> _UpstreamFailureCode:
    """Map an unclassified upstream failure to a stable, content-free code.

    Only exception types are inspected, never messages or arguments. The
    explicit cause/context chain is walked because transports and the upstream
    operation machinery may wrap the originating error.
    """

    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and len(chain) < _MAX_UPSTREAM_FAILURE_CHAIN:
        if any(current is seen for seen in chain):
            break
        chain.append(current)
        if current.__cause__ is not None:
            current = current.__cause__
        elif current.__suppress_context__:
            current = None
        else:
            current = current.__context__
    if any(isinstance(item, ssl.SSLError) for item in chain):
        return "upstream_tls_failed"
    for item in chain:
        if isinstance(item, httpx.ReadTimeout):
            return "upstream_read_timeout"
        if isinstance(item, (httpx.ConnectError, httpx.ConnectTimeout, ConnectionRefusedError)):
            return "upstream_connect_failed"
        if isinstance(item, httpx.ProtocolError):
            return "upstream_protocol_error"
        if isinstance(
            item,
            (
                httpx.ReadError,
                httpx.WriteError,
                ConnectionResetError,
                ConnectionAbortedError,
                BrokenPipeError,
            ),
        ):
            return "upstream_connection_reset"
    return "upstream_failed"


class _QuiescentUpstreamProcessControl(BaseException):
    """Carries a fatal operation outcome after exact quiescence is proven."""

    def __init__(self, signal: BaseException) -> None:
        super().__init__("A quiescent upstream operation produced a process-control signal.")
        self.signal = signal


class _UnsettledUpstreamProcessControl(BaseException):
    """Carries a fatal settlement failure while upstream work may remain active."""

    def __init__(self, signal: BaseException) -> None:
        super().__init__("Upstream settlement produced a process-control signal.")
        self.signal = signal


async def _owned_upstream_result(operation: EgressUpstreamOperation) -> CapturedResponse:
    """Invoke the public result seam without leaking fatal signals through its task."""

    try:
        return await operation.result()
    except _QuiescentUpstreamProcessControl:
        raise
    except BaseException as error:
        if _contains_process_control_signal(error):
            raise _QuiescentUpstreamProcessControl(error) from None
        raise


async def _owned_upstream_settlement(operation: EgressUpstreamOperation) -> None:
    """Run extension settlement without leaking fatal signals through its task."""

    try:
        await operation.cancel_and_wait()
    except _QuiescentUpstreamProcessControl:
        raise
    except BaseException as error:
        if _contains_process_control_signal(error):
            raise _UnsettledUpstreamProcessControl(error) from None
        raise


class _CredentialResolutionCapacityError(RuntimeError):
    pass


class HttpxUpstream:
    """Default upstream that forwards requests to the provider over HTTPS."""

    def __init__(
        self,
        *,
        timeout_s: float = DEFAULT_EGRESS_UPSTREAM_TOTAL_TIMEOUT_S,
        max_response_bytes: int = DEFAULT_EGRESS_UPSTREAM_MAX_RESPONSE_BYTES,
        transport: httpx.AsyncBaseTransport | None = None,
        routes: Mapping[str, str] | None = None,
        destination_resolver: DestinationResolver | None = None,
    ) -> None:
        self._timeout_s = _bounded_timeout(timeout_s)
        self._max_response_bytes = _bounded_response_bytes(max_response_bytes)
        self._transport = transport
        self._routes = _validated_upstream_routes(routes or {})
        self._owns_destination_resolver = destination_resolver is None
        self._destination_resolver = destination_resolver or _resolve_destination_owned

    def prepare(
        self,
        request: CapturedRequest,
        *,
        limits: EgressUpstreamLimits,
    ) -> EgressUpstreamOperation:
        if not isinstance(limits, EgressUpstreamLimits):
            raise TypeError("limits must be an EgressUpstreamLimits instance.")
        effective_limits = EgressUpstreamLimits(
            max_response_bytes=min(self._max_response_bytes, limits.max_response_bytes),
            total_timeout_s=min(self._timeout_s, limits.total_timeout_s),
            response_buffer=limits.response_buffer,
            response_stream=limits.response_stream,
        )
        return EgressUpstreamOperation(
            lambda: self._send(request, limits=effective_limits),
            cancel_and_wait=self._cancel_and_wait,
        )

    async def send(self, request: CapturedRequest) -> CapturedResponse:
        """Direct convenience entrance using this upstream's configured limits."""

        operation = self.prepare(
            request,
            limits=EgressUpstreamLimits(
                max_response_bytes=self._max_response_bytes,
                total_timeout_s=self._timeout_s,
            ),
        )
        caller_cancellation: asyncio.CancelledError | None = None
        cancellation_cause: RuntimeError | None = None
        child_stopped = False
        response: CapturedResponse | None = None
        try:
            response = await operation.result()
        except asyncio.CancelledError as cancellation:
            current_task = asyncio.current_task()
            caller_cancelled = current_task is not None and current_task.cancelling() > 0
            settlement_task = asyncio.create_task(
                _owned_upstream_settlement(operation),
                name="cayu-httpx-upstream-direct-settlement",
            )
            outcome = await await_shielded_task_outcome(
                settlement_task,
                cancellation=cancellation if caller_cancelled else None,
            )
            if caller_cancelled and outcome.cancellation is not None:
                restore_task_cancellation_requests(
                    outcome.cancellation_requests_consumed,
                    cancellation=outcome.cancellation,
                )
            if outcome.error is not None:
                if isinstance(outcome.error, _QuiescentUpstreamProcessControl):
                    raise outcome.error.signal from cancellation
                if isinstance(outcome.error, _UnsettledUpstreamProcessControl):
                    raise outcome.error.signal from cancellation
                if _contains_process_control_signal(outcome.error):
                    raise outcome.error from cancellation
                if caller_cancelled:
                    caller_cancellation = cancellation
                    cancellation_cause = RuntimeError(
                        "Direct upstream cancellation settlement was incomplete."
                    )
                else:
                    child_stopped = True
            elif caller_cancelled:
                caller_cancellation = cancellation
            else:
                child_stopped = True
        if caller_cancellation is not None:
            if cancellation_cause is not None:
                raise caller_cancellation from cancellation_cause
            raise caller_cancellation
        if child_stopped:
            raise RuntimeError("Direct upstream operation stopped unexpectedly.")
        assert response is not None
        return response

    @staticmethod
    async def _cancel_and_wait(task: asyncio.Task[CapturedResponse]) -> None:
        task.cancel("Cayu egress upstream operation was cancelled.")
        await await_shielded_task_outcome(task)

    async def _send(
        self,
        request: CapturedRequest,
        *,
        limits: EgressUpstreamLimits,
    ) -> CapturedResponse:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + limits.total_timeout_s
        try:
            target = await asyncio.wait_for(
                self._target(request),
                timeout=max(deadline - loop.time(), 0.0),
            )
        except ProhibitedResolvedAddressError as exc:
            raise _UpstreamDestinationDeniedError(
                "Upstream destination resolved to a prohibited address."
            ) from exc
        except InvalidResolvedAddressError as exc:
            raise _UpstreamDnsError("Upstream destination returned an invalid address.") from exc
        except TimeoutError as exc:
            raise _UpstreamTimeoutError("Upstream request timed out.") from exc

        remaining = max(deadline - loop.time(), 0.0)
        if remaining <= 0:
            raise _UpstreamTimeoutError("Upstream request timed out.")
        # The agent broker tunnel is first-party and cancellation-safe, so it runs
        # under the same total deadline as the default transport, whose expiry
        # cancels the whole exchange (tunnel, TLS, request and every read).
        if self._transport is None or type(self._transport) is AgentBrokerUpstreamTransport:
            try:
                async with asyncio.timeout(remaining):
                    return await self._send_to_target(
                        request,
                        target=target,
                        limits=limits,
                        timeout_s=remaining,
                    )
            except (TimeoutError, httpx.TimeoutException) as exc:
                raise _UpstreamTimeoutError("Upstream request timed out.") from exc

        send_task = asyncio.create_task(
            self._send_to_target(
                request,
                target=target,
                limits=limits,
                timeout_s=remaining,
            ),
            name="cayu-httpx-injected-transport-send",
        )
        try:
            return await asyncio.wait_for(asyncio.shield(send_task), timeout=remaining)
        except asyncio.CancelledError as cancellation:
            outcome = await await_shielded_task_outcome(
                send_task,
                cancellation=cancellation,
            )
            restore_task_cancellation_requests(
                outcome.cancellation_requests_consumed,
                cancellation=outcome.cancellation,
            )
            raise cancellation
        except (TimeoutError, httpx.TimeoutException) as exc:
            await await_shielded_task_outcome(send_task)
            raise _UpstreamTimeoutError("Upstream request timed out.") from exc

    async def _send_to_target(
        self,
        request: CapturedRequest,
        *,
        target: _ResolvedUpstreamTarget,
        limits: EgressUpstreamLimits,
        timeout_s: float,
    ) -> CapturedResponse:
        headers = {
            key: value
            for key, value in _forwardable_headers(request.headers).items()
            if key.lower() != "accept-encoding"
        }
        headers["Host"] = target.host_header
        headers["Accept-Encoding"] = "identity"
        extensions = (
            {"sni_hostname": target.sni_hostname} if target.sni_hostname is not None else None
        )
        async with (
            httpx.AsyncClient(
                timeout=timeout_s,
                transport=self._transport,
                trust_env=False,
                follow_redirects=False,
            ) as client,
            client.stream(
                request.method,
                target.url,
                # Captured values are Latin-1; HTTPX encodes string values as ASCII.
                headers=[
                    (key.encode("ascii"), value.encode("latin-1")) for key, value in headers.items()
                ],
                content=request.body or None,
                extensions=extensions,
            ) as response,
        ):
            # Identity is requested, but some origins return a stored coding
            # regardless. One bounded coding is decoded here; unknown or stacked
            # codings are rejected before the body is read.
            try:
                decoder = content_decoder(
                    response.headers.get("content-encoding"),
                    max_response_bytes=limits.max_response_bytes,
                )
            except UnsupportedContentEncodingError as exc:
                raise _UpstreamUnsupportedEncodingError(
                    "Upstream response content encoding is unsupported."
                ) from exc
            if decoder is not None and response.status_code == 206:
                # Byte ranges refer to the encoded representation. Decoding
                # cannot preserve their offsets, even for a complete coding.
                raise _UpstreamUnsupportedEncodingError(
                    "Upstream partial response content encoding is unsupported."
                )
            content_length = response.headers.get("content-length")
            # Bodyless responses can describe a representation rather than a
            # body to be received. Actual received bytes are still bounded below.
            if content_length is not None and not _response_has_no_body(
                request.method, response.status_code
            ):
                with contextlib.suppress(ValueError):
                    if int(content_length) > limits.max_response_bytes:
                        raise _UpstreamResponseTooLargeError(
                            "Upstream response exceeded the configured byte limit."
                        )
            # Match the proxy's Latin-1 serialization rather than HTTPX's
            # automatic UTF-8 decoding, preserving the origin's header octets.
            response.headers.encoding = "latin-1"
            head = CapturedResponse(
                status_code=response.status_code,
                # A decoded GET returns more bytes than the encoded length the
                # origin states, so a HEAD under a content coding states none.
                representation_length=(
                    _representation_length(content_length)
                    if request.method == "HEAD" and decoder is None
                    else None
                ),
                headers=_identity_response_headers(
                    {key: value for key, value in response.headers.items() if key != "set-cookie"}
                ),
                set_cookie_headers=tuple(
                    value.decode("latin-1")
                    for key, value in response.headers.raw
                    if key.lower() == b"set-cookie"
                ),
            )
            response_stream = limits.response_stream
            if (
                response_stream is not None
                and decoder is None
                and await response_stream.start(head)
            ):
                # The broker scrubs and forwards each chunk as it arrives;
                # the same received-byte limit still stops the read.
                received = 0
                async for chunk in response.aiter_bytes():
                    received += len(chunk)
                    if received > limits.max_response_bytes:
                        raise _UpstreamResponseTooLargeError(
                            "Upstream response exceeded the configured byte limit."
                        )
                    await response_stream.write(chunk)
                return head
            body = bytearray()
            reserve = None if limits.response_buffer is None else limits.response_buffer.reserve_to
            try:
                if decoder is None:
                    async for chunk in response.aiter_bytes():
                        if len(body) + len(chunk) > limits.max_response_bytes:
                            raise DecodedContentTooLargeError
                        if reserve is not None:
                            reserve(len(body) + len(chunk))
                        body.extend(chunk)
                else:
                    # Read raw bytes so httpx's unbounded decoders never run.
                    # Received and decoded bytes both count against the limit.
                    received = 0
                    async for chunk in response.aiter_raw():
                        received += len(chunk)
                        if received > limits.max_response_bytes:
                            raise DecodedContentTooLargeError
                        # The decoder reserves before each bounded output step.
                        decoder.feed(chunk, body, limits.max_response_bytes, reserve)
                    # HEAD, 204, and 304 responses may announce a coding with
                    # no body; only a started encoded body must be complete.
                    if received:
                        decoder.finish(body, limits.max_response_bytes, reserve)
            except DecodedContentTooLargeError as exc:
                raise _UpstreamResponseTooLargeError(
                    "Upstream response exceeded the configured byte limit."
                ) from exc
            except ContentDecodingError as exc:
                raise _UpstreamContentDecodingError(
                    "Upstream response content encoding is invalid."
                ) from exc
            return head.model_copy(update={"body": bytes(body)})

    def _origin(self, request: CapturedRequest) -> tuple[str | None, str, str, int]:
        route = self._routes.get(request.host)
        origin = route or f"{request.protocol}://{request.host}:{request.port}"
        split = urlsplit(origin)
        host = split.hostname
        if host is None:  # pragma: no cover - constructors already validate origins
            raise ValueError("Upstream target has no hostname.")
        port = split.port or (443 if split.scheme == "https" else 80)
        return route, split.scheme, host, port

    def _host_header(self, request: CapturedRequest) -> str:
        """The ``Host`` this upstream sends for a request: a route's authority, if routed."""

        _route, scheme, host, port = self._origin(request)
        return _format_authority(host, port, scheme)

    async def _target(self, request: CapturedRequest) -> _ResolvedUpstreamTarget:
        route, scheme, host, port = self._origin(request)
        try:
            if self._owns_destination_resolver:
                addresses = tuple(await self._destination_resolver(host, port))
            else:

                async def resolve_destination() -> Sequence[str]:
                    return await self._destination_resolver(host, port)

                resolver_task = asyncio.create_task(
                    resolve_destination(),
                    name="cayu-egress-destination-resolution",
                )
                try:
                    addresses = tuple(await asyncio.shield(resolver_task))
                except asyncio.CancelledError as cancellation:
                    outcome = await await_shielded_task_outcome(
                        resolver_task,
                        cancellation=cancellation,
                    )
                    restore_task_cancellation_requests(
                        outcome.cancellation_requests_consumed,
                        cancellation=outcome.cancellation,
                    )
                    raise cancellation
        except EgressDestinationDeniedError:
            raise
        except OSError as exc:
            raise _UpstreamDnsError("Upstream destination resolution failed.") from exc
        if not addresses:
            raise _UpstreamDnsError("Upstream destination did not resolve to an address.")
        allow_private = route is not None
        normalized = tuple(
            _validated_resolved_address(address, allow_private=allow_private)
            for address in addresses
        )
        pinned_host = normalized[0]
        pinned_authority = _format_authority(pinned_host, port, scheme)
        host_header = _format_authority(host, port, scheme)
        suffix = f"?{request.query}" if request.query else ""
        return _ResolvedUpstreamTarget(
            url=f"{scheme}://{pinned_authority}{request.path}{suffix}",
            host_header=host_header,
            sni_hostname=host if scheme == "https" else None,
        )


def _bounded_upstream_operations(value: int) -> int:
    if type(value) is not int:
        raise TypeError("max_active_upstream_operations must be an integer.")
    if not 1 <= value <= MAX_EGRESS_MAX_ACTIVE_UPSTREAM_OPERATIONS:
        raise ValueError(
            "max_active_upstream_operations must be between 1 and "
            f"{MAX_EGRESS_MAX_ACTIVE_UPSTREAM_OPERATIONS}."
        )
    return value


def _bounded_timeout(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("timeout_s must be a finite positive number.")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError("timeout_s must be a finite positive number.")
    if normalized > MAX_EGRESS_UPSTREAM_TOTAL_TIMEOUT_S:
        raise ValueError(
            f"timeout_s must be at most {MAX_EGRESS_UPSTREAM_TOTAL_TIMEOUT_S:g} seconds."
        )
    return normalized


def _bounded_buffer_budget(value: int) -> int:
    if type(value) is not int:
        raise TypeError("response_buffer_budget_bytes must be an integer.")
    if value <= 0 or value > MAX_EGRESS_RESPONSE_BUFFER_BUDGET_BYTES:
        raise ValueError(
            "response_buffer_budget_bytes must be between 1 and "
            f"{MAX_EGRESS_RESPONSE_BUFFER_BUDGET_BYTES}."
        )
    return value


def _bounded_response_bytes(value: int) -> int:
    if type(value) is not int:
        raise TypeError("max_response_bytes must be an integer.")
    if value <= 0 or value > MAX_EGRESS_UPSTREAM_MAX_RESPONSE_BYTES:
        raise ValueError(
            f"max_response_bytes must be between 1 and {MAX_EGRESS_UPSTREAM_MAX_RESPONSE_BYTES}."
        )
    return value


def _format_authority(host: str, port: int, scheme: str) -> str:
    rendered_host = f"[{host}]" if ":" in host else host
    default_port = 443 if scheme == "https" else 80
    return rendered_host if port == default_port else f"{rendered_host}:{port}"


def _validated_upstream_routes(routes: Mapping[str, str]) -> dict[str, str]:
    validated: dict[str, str] = {}
    for logical_host, target in routes.items():
        host = normalize_egress_hostname(
            logical_host,
            field_name="HttpxUpstream route host",
        )
        split = urlsplit(target)
        if (
            split.scheme not in {"http", "https"}
            or split.hostname is None
            or split.username is not None
            or split.password is not None
            or split.path not in {"", "/"}
            or split.query
            or split.fragment
        ):
            raise ValueError(
                "HttpxUpstream route target must be an absolute HTTP(S) origin without "
                "credentials, path, query, or fragment."
            )
        try:
            port = split.port
        except ValueError as exc:
            raise ValueError("HttpxUpstream route target has an invalid port.") from exc
        if port is not None and port <= 0:
            raise ValueError("HttpxUpstream route target has an invalid port.")
        if host in validated:
            raise ValueError(f"HttpxUpstream route host {host!r} is duplicated.")
        validated[host] = target.rstrip("/")
    return validated


class TransparentEgressBroker:
    """Authorizes, resolves, rewrites, forwards, and scrubs outbound requests.

    The broker is the *only* place a ``SecretRef`` is resolved to a real value.
    The real value is written into the upstream request and nowhere else — never
    into a decision record, a returned response's diagnostics, or an exception.
    """

    def __init__(
        self,
        *,
        registry: VirtualCredentialRegistry,
        resolver: SecretResolver | None = None,
        policies: Mapping[str, EgressPolicy],
        approved_destinations: Sequence[ApprovedEgressDestination] = (),
        public_web_policy: str | None = None,
        open_internet_policy: str | None = None,
        upstream: EgressUpstream | None = None,
        audit: Callable[[EgressDecision], None] | None = None,
        require_test_mode_credentials: bool = True,
        browser_max_response_bytes: int | None = None,
        max_active_upstream_operations: int = DEFAULT_EGRESS_MAX_ACTIVE_UPSTREAM_OPERATIONS,
        upstream_max_response_bytes: int = DEFAULT_EGRESS_UPSTREAM_MAX_RESPONSE_BYTES,
        upstream_total_timeout_s: float = DEFAULT_EGRESS_UPSTREAM_TOTAL_TIMEOUT_S,
        response_buffer_budget_bytes: int | None = None,
        response_buffer_budget: EgressResponseBufferBudget | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if resolver is not None:
            validate_secret_resolver(resolver, "resolver")
        if not callable(clock):
            raise TypeError("clock must be callable.")
        # The time a credential kind applies a credential at (a signature's time).
        self._clock = clock
        max_active_upstream_operations = _bounded_upstream_operations(
            max_active_upstream_operations
        )
        self._registry = registry
        self._resolver = resolver
        self._policies = dict(policies)
        self._approved_destinations = _approved_destination_map(approved_destinations)
        if public_web_policy is not None and open_internet_policy is not None:
            raise ValueError("Pass either public_web_policy or open_internet_policy, not both.")
        self._public_web_policy = public_web_policy
        # Public research and open internet egress both admit any public hostname
        # through one credentialless policy; only the policy's semantics differ.
        self._any_public_host_policy = public_web_policy or open_internet_policy
        if public_web_policy is not None:
            if type(policies.get(public_web_policy)) is not PublicWebEgressPolicy:
                raise ValueError("public_web_policy must name a PublicWebEgressPolicy.")
        elif any(type(policy) is PublicWebEgressPolicy for policy in policies.values()):
            raise ValueError("PublicWebEgressPolicy requires explicit public_web_policy admission.")
        if open_internet_policy is not None:
            if type(policies.get(open_internet_policy)) is not OpenInternetEgressPolicy:
                raise ValueError("open_internet_policy must name an OpenInternetEgressPolicy.")
        elif any(type(policy) is OpenInternetEgressPolicy for policy in policies.values()):
            raise ValueError(
                "OpenInternetEgressPolicy requires explicit open_internet_policy admission."
            )
        if self._any_public_host_policy is not None:
            mode = "Public research" if public_web_policy is not None else "Open internet egress"
            if (
                resolver is not None
                or approved_destinations
                or registry.active_grants()
                or len(policies) != 1
            ):
                raise ValueError(f"{mode} requires a separate credentialless broker.")
            if upstream is not None and type(upstream) is not HttpxUpstream:
                raise ValueError(f"{mode} requires the checked, pinned HttpxUpstream.")
            # Only the agent broker tunnel itself (no subclass), with certifi's roots:
            # it connects to nothing but the address this upstream pinned, through
            # Cayu Cloud's entry, which vets it again.
            transport = None if upstream is None else upstream._transport
            if upstream is not None and (
                upstream._routes
                or not (
                    transport is None
                    or (
                        type(transport) is AgentBrokerUpstreamTransport
                        and transport.verifies_public_roots
                    )
                )
            ):
                raise ValueError(f"{mode} cannot override upstream routing or transport.")
        self._credentialless_authority_active = True
        self._credentialless_active_requests = 0
        self._credentialless_idle = asyncio.Event()
        self._credentialless_idle.set()
        self._active_connect_admissions: set[_ConnectDestinationAdmission] = set()
        self._connect_admissions_idle = asyncio.Event()
        self._connect_admissions_idle.set()
        self._revoking_grant_ids: set[str] = set()
        self._audit = audit
        self._require_test_mode = require_test_mode_credentials
        self._max_active_upstream_operations = max_active_upstream_operations
        self._active_upstream_operations: dict[object, _ActiveUpstreamOperation | None] = {}
        self._upstream_operations_idle = asyncio.Event()
        self._upstream_operations_idle.set()
        self._active_credential_resolutions: dict[
            object,
            _ActiveCredentialResolution | None,
        ] = {}
        self._credential_resolutions_idle = asyncio.Event()
        self._credential_resolutions_idle.set()
        self._browser_max_response_bytes = _bounded_response_bytes(
            DEFAULT_EGRESS_BROWSER_MAX_RESPONSE_BYTES
            if browser_max_response_bytes is None
            else browser_max_response_bytes
        )
        self._upstream_max_response_bytes = _bounded_response_bytes(upstream_max_response_bytes)
        self._upstream_total_timeout_s = _bounded_timeout(upstream_total_timeout_s)
        if response_buffer_budget is not None:
            if response_buffer_budget_bytes is not None:
                raise ValueError(
                    "Pass either response_buffer_budget or response_buffer_budget_bytes, not both."
                )
            if not isinstance(response_buffer_budget, EgressResponseBufferBudget):
                raise TypeError("response_buffer_budget must be an EgressResponseBufferBudget.")
            self._response_buffer_budget = response_buffer_budget
        else:
            self._response_buffer_budget = EgressResponseBufferBudget(
                DEFAULT_EGRESS_RESPONSE_BUFFER_BUDGET_BYTES
                if response_buffer_budget_bytes is None
                else response_buffer_budget_bytes
            )
        largest_response = max(self._upstream_max_response_bytes, self._browser_max_response_bytes)
        if self._response_buffer_budget.limit_bytes < largest_response:
            raise ValueError(
                "The response buffer budget must hold at least one largest response "
                f"({largest_response} bytes)."
            )
        # The default upstream takes the broker's limits as its own ceilings, so
        # raising a broker limit is enough; a supplied upstream keeps its own.
        self._upstream = upstream or HttpxUpstream(
            timeout_s=self._upstream_total_timeout_s,
            max_response_bytes=max(
                self._upstream_max_response_bytes, self._browser_max_response_bytes
            ),
        )

    @property
    def upstream_total_timeout_s(self) -> float:
        """Total time one upstream request may take, including the response body."""

        return self._upstream_total_timeout_s

    @property
    def registry(self) -> VirtualCredentialRegistry:
        """The credential registry, for session-close revocation by adapters."""
        return self._registry

    @property
    def has_credentialless_destinations(self) -> bool:
        """Whether the broker requires an isolated, independently authenticated transport."""

        return bool(self._approved_destinations) or self._any_public_host_policy is not None

    async def authorize_connect_destination(self, *, host: str, port: int) -> bool:
        """Return positive coarse authority before the proxy mints a leaf certificate.

        This entrance deliberately authorizes only the HTTPS destination. It does
        not acquire a credential lease, resolve a secret, or replace the complete
        method/path authorization performed by :meth:`handle_request` after TLS.
        Keeping the lookup on the broker's event loop also avoids reading the
        mutable grant registry from a proxy worker thread.
        """

        return self._authorized_connect_host(host=host, port=port) is not None

    async def begin_connect_destination_admission(
        self,
        *,
        host: str,
        port: int,
    ) -> _ConnectDestinationAdmission | None:
        """Lease coarse CONNECT authority through leaf generation and success."""

        normalized_host = self._authorized_connect_host(host=host, port=port)
        if normalized_host is None:
            # CONNECT carries no HTTP authorization or path yet. Preserve the
            # coarse transport refusal as its own audit classification instead
            # of fabricating credential or credentialless request authority.
            self._record(
                EgressDecision(
                    allowed=False,
                    status_code=403,
                    destination=host,
                    method="CONNECT",
                    path="/",
                    grant_id=None,
                    policy_name=None,
                    reason="CONNECT destination has no active egress authority.",
                    authorization_kind="transport",
                )
            )
            return None
        admission = _ConnectDestinationAdmission(host=normalized_host, port=port)
        self._active_connect_admissions.add(admission)
        self._connect_admissions_idle.clear()
        return admission

    async def connect_destination_admission_is_active(
        self,
        admission: _ConnectDestinationAdmission,
    ) -> bool:
        """Revalidate one broker-owned CONNECT admission before success."""

        return (
            admission in self._active_connect_admissions
            and not admission.revoked.is_set()
            and self._authorized_connect_host(host=admission.host, port=admission.port)
            == admission.host
        )

    async def end_connect_destination_admission(
        self,
        admission: _ConnectDestinationAdmission,
    ) -> None:
        """Release one CONNECT admission after success or denial is written."""

        self._active_connect_admissions.discard(admission)
        if not self._active_connect_admissions:
            self._connect_admissions_idle.set()

    def _authorized_connect_host(self, *, host: str, port: int) -> str | None:
        if type(port) is not int or port != 443:
            return None
        try:
            normalized_host = normalize_egress_hostname(host, field_name="CONNECT host")
        except (TypeError, ValueError):
            return None
        if self._credentialless_authority_active and self._any_public_host_policy is not None:
            return (
                normalized_host if PublicWebEgressPolicy.admits_hostname(normalized_host) else None
            )
        destination = self._approved_destinations.get((normalized_host, "https", port))
        if (
            self._credentialless_authority_active
            and destination is not None
            and destination.policy_name in self._policies
        ):
            return normalized_host
        if any(
            normalized_host in grant.destinations
            and grant.policy_name is not None
            and grant.policy_name in self._policies
            for grant in self._registry.active_grants()
        ):
            return normalized_host
        return None

    async def _handle_request_holding_buffer(
        self,
        request: CapturedRequest,
        *,
        response_stream: _ResponseStreamChannel | None = None,
    ) -> tuple[CapturedResponse, tuple[EgressResponseBuffer, ...]]:
        """Handle one request, returning its buffer reservations to the caller.

        The caller must release every returned reservation once it has written or
        dropped the response body. Any failure or cancellation here releases them.
        With ``response_stream``, an eligible response is delivered through that
        channel as it arrives; the returned response is then only its head.
        """

        handoff: list[EgressResponseBuffer] = []
        token = _RESPONSE_BUFFER_HANDOFF.set(handoff)
        stream_token = _RESPONSE_STREAM_CHANNEL.set(response_stream)
        try:
            response = await self.handle_request(request)
        except BaseException:
            for response_buffer in handoff:
                response_buffer.release()
            raise
        finally:
            _RESPONSE_STREAM_CHANNEL.reset(stream_token)
            _RESPONSE_BUFFER_HANDOFF.reset(token)
        return response, tuple(handoff)

    async def handle_request(self, request: CapturedRequest) -> CapturedResponse:
        if type(request) is not CapturedRequest:
            raise TypeError("request must be a CapturedRequest instance.")
        request = CapturedRequest(**request.model_dump(mode="python", warnings=False))
        if self._any_public_host_policy is not None:
            # Never let a discovered host enter credential resolution, even if
            # a workload presents a virtual credential or an origin cookie.
            return await self._handle_credentialless(request)
        presented = extract_presented_credential(request.headers)
        if presented is None and presigned_virtual_aws_credential(request.query):
            # A presigned URL made in the sandbox is signed with its placeholder, and one
            # signed here would carry a real signature wherever the URL is handed.
            return self._deny(
                request,
                None,
                None,
                400,
                "Presigned AWS requests are not supported; sign in the Authorization header.",
                error_code="unsupported_credential_use",
            )
        if presented is None:
            if self._approved_destinations:
                return await self._handle_credentialless(request)
            return self._deny(request, None, None, 401, "No credential presented to broker.")

        try:
            lease = self._registry.acquire(presented.value)
        except Exception:  # unknown / expired / revoked — never echo the value
            if self._credentialless_destination(
                request
            ) is not None and not uses_virtual_credential_namespace(presented.value):
                return await self._handle_credentialless(request)
            return self._deny(request, None, None, 403, "Virtual credential is not valid.")

        try:
            grant = lease.grant
            record = _RequestRecord(
                credential=grant.secret.name,
                aws=describe_aws_request(grant.credential_kind, request.headers, request.body),
            )

            if (
                request.host not in grant.destinations
                or request.protocol != "https"
                or request.port != 443
            ):
                return self._deny(
                    request,
                    grant.grant_id,
                    grant.policy_name,
                    403,
                    "Destination not bound to grant.",
                    error_code="destination_denied",
                    record=record,
                )

            policy = self._policies.get(grant.policy_name) if grant.policy_name else None
            if policy is None:
                return self._deny(
                    request,
                    grant.grant_id,
                    grant.policy_name,
                    403,
                    "No egress policy bound to grant.",
                    record=record,
                )

            decision = policy.authorize(request.policy_view())
            if not decision.allowed:
                # Denied BEFORE any vault resolution — the real secret is never touched.
                return self._deny(
                    request,
                    grant.grant_id,
                    policy.name,
                    403,
                    decision.reason or "Denied by policy.",
                    error_code="destination_denied",
                    record=record,
                )

            credential_kind = supported_credential_kind_descriptor(grant.credential_kind)
            if credential_kind is None:
                return self._deny(
                    request,
                    grant.grant_id,
                    policy.name,
                    403,
                    f"Unsupported credential kind {grant.credential_kind!r}.",
                    record=record,
                )
            if not credential_kind.accepts(presented):
                return self._deny(
                    request,
                    grant.grant_id,
                    policy.name,
                    403,
                    "Virtual credential authentication scheme does not match its grant.",
                    record=record,
                )

            # The request as it will go upstream: the request target as HTTPX encodes
            # it, and the broker's final wire headers, the values that
            # _forward_authorized_buffered and HttpxUpstream set again later (Host is
            # a route's authority when the upstream routes this host). A credential
            # kind that signs the request therefore covers what is sent.
            wire_path, wire_query = _wire_path_and_query(request.path, request.query)
            outbound = OutboundRequest(
                method=request.method,
                host=request.host,
                path=wire_path,
                query=wire_query,
                headers={
                    **{
                        key: value
                        for key, value in _forwardable_headers(request.headers).items()
                        if key.lower() != "accept-encoding"
                    },
                    "Accept-Encoding": "identity",
                    "Host": (
                        self._upstream._host_header(request)
                        if isinstance(self._upstream, HttpxUpstream)
                        else request.host
                    ),
                },
                body=request.body,
            )
            # The kind refuses a request shape it can't broker before the vault is called.
            refusal = credential_kind.refuse(outbound)
            if refusal is not None:
                return self._deny(
                    request,
                    grant.grant_id,
                    policy.name,
                    400,
                    refusal,
                    error_code="unsupported_credential_use",
                    record=record,
                )

            # A resolution failure (bad vault, etc.) is reported distinctly from a
            # policy denial and an upstream failure, and never leaks a value.
            try:
                if self._resolver is None:
                    raise RuntimeError("No credential resolver is configured.")
                resolved = await self._resolve_credential(
                    grant.secret,
                    grant_id=grant.grant_id,
                )
                real_secret = resolved.value.get_secret_value()
            except _CredentialResolutionCapacityError:
                return self._deny(
                    request,
                    grant.grant_id,
                    policy.name,
                    503,
                    "Credential resolution capacity is exhausted.",
                    error_code="credential_resolution_capacity_exhausted",
                    record=record,
                )
            except Exception:
                return self._deny(
                    request,
                    grant.grant_id,
                    policy.name,
                    502,
                    "Credential resolution failed.",
                    error_code="credential_resolution_failed",
                    record=record,
                )

            try:
                lease.ensure_active()
            except VirtualCredentialError:
                return self._deny(
                    request,
                    grant.grant_id,
                    policy.name,
                    403,
                    "Virtual credential is not valid.",
                    record=record,
                )

            # Test-mode-only guard: the key class is checked inside broker code (the
            # value never leaves) so a live key bound by mistake fails closed.
            if self._require_test_mode:
                prefixes = credential_kind.test_mode_real_secret_prefixes
                if prefixes and not real_secret.startswith(prefixes):
                    return self._deny(
                        request,
                        grant.grant_id,
                        policy.name,
                        403,
                        "Bound credential is not a test-mode key; refusing "
                        "(set require_test_mode_credentials=False to allow live keys).",
                        record=record,
                    )

            try:
                applied = credential_kind.apply(real_secret, outbound, self._clock())
                if not isinstance(applied, AppliedCredential):
                    raise TypeError("A credential kind must return an AppliedCredential.")
            except Exception:
                # No detail: an error raised while parsing a resolved value could echo it.
                return self._deny(
                    request,
                    grant.grant_id,
                    policy.name,
                    502,
                    "Credential could not be applied to the request.",
                    error_code="credential_application_failed",
                    record=record,
                )

            return await self._forward_authorized(
                request=request,
                upstream_request=request.model_copy(
                    update={
                        "headers": dict(applied.headers),
                        "path": outbound.path,
                        "query": outbound.query,
                    }
                ),
                authorization=_ForwardingAuthorization(
                    grant_id=grant.grant_id,
                    policy_name=policy.name,
                    authorization_kind="virtual_credential",
                    secrets=applied.secrets,
                    record=record,
                    require_identity_encoding=isinstance(
                        policy, (BrowserEgressPolicy, PublicWebEgressPolicy)
                    ),
                ),
                ensure_authority=lease.ensure_active,
            )
        finally:
            lease.close()

    def _credentialless_destination(
        self,
        request: CapturedRequest,
    ) -> ApprovedEgressDestination | None:
        if not self._credentialless_authority_active:
            return None
        if self._any_public_host_policy is not None:
            if (
                request.protocol != "https"
                or request.port != 443
                or not PublicWebEgressPolicy.admits_hostname(request.host)
            ):
                return None
            return ApprovedEgressDestination(
                destination=request.host,
                policy_name=self._any_public_host_policy,
            )
        return self._approved_destinations.get(
            (request.host, request.protocol, request.port),
        )

    async def revoke_authority_and_wait(self, presented_values: Sequence[str]) -> int:
        """Revoke routes, settle dispatched upstream work, and drain requests."""

        self._credentialless_authority_active = False
        revoked_count, grant_ids = self._registry.revoke_values(presented_values)
        for admission in tuple(self._active_connect_admissions):
            admission.revoked.set()
        self._revoking_grant_ids.update(grant_ids)
        drain_grant_ids = tuple(self._revoking_grant_ids)
        await self.settle_active_operations()
        await asyncio.gather(
            self._registry.wait_for_inactive_grants(drain_grant_ids),
            self._credentialless_idle.wait(),
            self._connect_admissions_idle.wait(),
        )
        self._revoking_grant_ids.difference_update(drain_grant_ids)
        return revoked_count

    async def settle_active_operations(self) -> None:
        """Settle every dispatched credential resolution and upstream call."""

        outcomes = await asyncio.gather(
            self.settle_active_credential_resolutions(),
            self.settle_active_upstream_operations(),
            return_exceptions=True,
        )
        failures = [outcome for outcome in outcomes if isinstance(outcome, BaseException)]
        if failures:
            raise BaseExceptionGroup("Egress operation settlement was incomplete.", failures)

    async def settle_active_credential_resolutions(self) -> None:
        """Retain cancellation-opaque resolution work until natural settlement."""

        resolutions = tuple(
            (token, owner)
            for token, owner in tuple(self._active_credential_resolutions.items())
            if owner is not None and owner.task is not None
        )
        failures: list[BaseException] = []
        for _token, owner in resolutions:
            task = owner.task
            assert task is not None
            if not owner.started:
                task.cancel("Credential resolution was revoked before dispatch.")
        for token, owner in resolutions:
            task = owner.task
            assert task is not None
            outcome = await await_shielded_task_outcome(task)
            if outcome.cancellation is not None:
                restore_task_cancellation_requests(
                    outcome.cancellation_requests_consumed,
                    cancellation=outcome.cancellation,
                )
            if outcome.error is not None and _contains_process_control_signal(outcome.error):
                failures.append(outcome.error)
            self._release_credential_resolution(token)
        if failures:
            raise BaseExceptionGroup(
                "Credential resolution settlement received a process-control signal.",
                failures,
            )
        await self._credential_resolutions_idle.wait()

    async def settle_active_upstream_operations(self) -> None:
        """Cancel dispatched upstream calls and retain failures for retry."""

        settlements = tuple(
            (token, owner, self._arm_upstream_settlement(owner))
            for token, owner in tuple(self._active_upstream_operations.items())
            if owner is not None
        )
        failures: list[BaseException] = []
        for token, owner, settlement_task in settlements:
            try:
                await self._await_upstream_settlement(
                    token,
                    owner,
                    settlement_task,
                )
            except BaseException as exc:
                failures.append(exc)
        if failures:
            raise BaseExceptionGroup("Egress upstream settlement was incomplete.", failures)
        await self._upstream_operations_idle.wait()

    def renew_authority(self, grants: Sequence[VirtualCredentialGrant]) -> None:
        """Install fresh virtual values and reopen unchanged credentialless routes."""

        if self._credentialless_authority_active:
            raise RuntimeError("Egress authority must be revoked before it can be renewed.")
        bound_values: list[str] = []
        try:
            for grant in grants:
                self._registry.bind(grant)
                bound_values.append(grant.presented_value)
        except BaseException:
            for value in bound_values:
                self._registry.revoke(value)
            raise
        self._credentialless_authority_active = True

    async def _handle_credentialless(self, request: CapturedRequest) -> CapturedResponse:
        destination = self._credentialless_destination(request)
        if destination is None:
            return self._deny(
                request,
                None,
                None,
                403,
                "Destination is not approved for credentialless egress.",
                authorization_kind="credentialless",
                error_code="destination_denied",
            )
        if not self._begin_credentialless_request():
            return self._deny(
                request,
                None,
                destination.policy_name,
                403,
                "Credentialless egress authority has been revoked.",
                authorization_kind="credentialless",
            )
        try:
            policy = self._policies.get(destination.policy_name)
            if policy is None:
                return self._deny(
                    request,
                    None,
                    destination.policy_name,
                    403,
                    "No egress policy bound to approved destination.",
                    authorization_kind="credentialless",
                )
            decision = policy.authorize(request.policy_view())
            if not decision.allowed:
                return self._deny(
                    request,
                    None,
                    policy.name,
                    403,
                    decision.reason or "Denied by policy.",
                    authorization_kind="credentialless",
                    error_code="destination_denied",
                )
            forwarded = request
            if self._public_web_policy is not None:
                forwarded = CapturedRequest.model_validate(
                    {
                        **request.model_dump(mode="python"),
                        "headers": {"Accept": "*/*", "User-Agent": "Cayu-Public-Research"},
                    }
                )
            return await self._forward_authorized(
                request=request,
                upstream_request=forwarded,
                authorization=_ForwardingAuthorization(
                    grant_id=None,
                    policy_name=policy.name,
                    authorization_kind="credentialless",
                    require_identity_encoding=isinstance(
                        policy, (BrowserEgressPolicy, PublicWebEgressPolicy)
                    ),
                ),
                ensure_authority=self._ensure_credentialless_authority,
            )
        finally:
            self._end_credentialless_request()

    async def _resolve_credential(
        self,
        secret: SecretRef,
        *,
        grant_id: str,
    ) -> ResolvedSecret:
        token = self._reserve_credential_resolution()
        if token is None:
            raise _CredentialResolutionCapacityError("Credential resolution capacity is exhausted.")
        try:
            resolver = self._resolver
            if resolver is None:  # pragma: no cover - checked by the caller
                raise RuntimeError("No credential resolver is configured.")

            owner = _ActiveCredentialResolution()

            async def resolve() -> ResolvedSecret:
                owner.started = True
                return await resolver.resolve(secret, scope={"grant_id": grant_id})

            task = asyncio.create_task(
                resolve(),
                name="cayu-egress-credential-resolution",
            )
            owner.task = task
            self._active_credential_resolutions[token] = owner
            child_cancellation_error: RuntimeError | None = None
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError as cancellation:
                current_task = asyncio.current_task()
                if current_task is None or current_task.cancelling() <= 0:
                    child_cancellation_error = RuntimeError(
                        "Credential resolution stopped without caller cancellation."
                    )
                else:
                    if not owner.started:
                        task.cancel("Credential resolution was cancelled before dispatch.")
                    outcome = await await_shielded_task_outcome(
                        task,
                        cancellation=cancellation,
                    )
                    if outcome.cancellation is not None:
                        restore_task_cancellation_requests(
                            outcome.cancellation_requests_consumed,
                            cancellation=outcome.cancellation,
                        )
                    if outcome.error is not None and _contains_process_control_signal(
                        outcome.error
                    ):
                        raise outcome.error from cancellation
                    raise cancellation
            if child_cancellation_error is not None:
                # Raise only after leaving the handler so the resolver-owned
                # cancellation and any sensitive diagnostic cannot become the
                # sanitized error's implicit ``__context__``.
                raise child_cancellation_error
            raise RuntimeError("Credential resolution ended without an outcome.")
        finally:
            self._release_credential_resolution(token)

    def _reserve_credential_resolution(self) -> object | None:
        if len(self._active_credential_resolutions) >= _MAX_ACTIVE_CREDENTIAL_RESOLUTIONS:
            return None
        token = object()
        self._active_credential_resolutions[token] = None
        self._credential_resolutions_idle.clear()
        return token

    def _release_credential_resolution(self, token: object) -> None:
        self._active_credential_resolutions.pop(token, None)
        if not self._active_credential_resolutions:
            self._credential_resolutions_idle.set()

    async def _forward_authorized(
        self,
        *,
        request: CapturedRequest,
        upstream_request: CapturedRequest,
        authorization: _ForwardingAuthorization,
        ensure_authority: Callable[[], None] | None = None,
    ) -> CapturedResponse:
        # The reservation covers the buffered body until the scrubbed response is
        # handed on; cancellation and every denial release it here.
        response_buffer = EgressResponseBuffer(self._response_buffer_budget)
        handoff = _RESPONSE_BUFFER_HANDOFF.get()
        channel = _RESPONSE_STREAM_CHANNEL.get()
        response_stream: EgressResponseStream | None = None
        if channel is not None and channel.claim():
            _, response_limit = self._response_limits(authorization)

            def accept(head: CapturedResponse) -> CapturedResponse | None:
                return self._streamable_response_head(
                    request,
                    head,
                    authorization=authorization,
                    ensure_authority=ensure_authority,
                    response_buffer=response_buffer,
                    response_limit=response_limit,
                )

            response_stream = EgressResponseStream._create(
                channel=channel,
                accept=accept,
                secrets=authorization.secrets,
                max_body_bytes=response_limit,
                response_buffer=response_buffer,
                ensure_authority=ensure_authority,
            )
        try:
            response = await self._forward_authorized_buffered(
                request=request,
                upstream_request=upstream_request,
                authorization=authorization,
                ensure_authority=ensure_authority,
                response_buffer=response_buffer,
                response_stream=response_stream,
            )
        except BaseException:
            if response_stream is not None and response_stream.started:
                if not response_stream.finished:
                    # The upstream already received the request and its
                    # credential and the guest already received part of the
                    # body, so a cancelled stream still leaves its decision.
                    self._record_cancelled_stream(request, authorization, channel)
                response_stream._stop()
                assert channel is not None
                channel.release_when_drained(response_buffer)
            else:
                response_buffer.release()
                if response_stream is not None:
                    response_stream._stop()
            raise
        if response_stream is not None:
            # A started stream that did not complete ends truncated, so the
            # client cannot mistake a partial body for a whole one.
            response_stream._stop()
            if response_stream.started:
                # Chunks may still be queued for a slow client; the channel
                # keeps their reservation until the worker has taken them.
                assert channel is not None
                channel.release_when_drained(response_buffer)
                return response
        if handoff is None:
            response_buffer.release()
        else:
            # The proxy server keeps the reservation until it has written the
            # body; it now covers exactly the body handed on (scrubbed, or a
            # small denial), not the transient copies made on the way.
            response_buffer._shrink_to(len(response.body))
            handoff.append(response_buffer)
        return response

    async def _forward_authorized_buffered(
        self,
        *,
        request: CapturedRequest,
        upstream_request: CapturedRequest,
        authorization: _ForwardingAuthorization,
        ensure_authority: Callable[[], None] | None,
        response_buffer: EgressResponseBuffer,
        response_stream: EgressResponseStream | None = None,
    ) -> CapturedResponse:
        if ensure_authority is not None:
            try:
                ensure_authority()
            except VirtualCredentialError:
                return self._authority_revoked(request, authorization)
        if authorization.require_identity_encoding or authorization.secrets:
            # Redaction matches a secret's bytes, which a compressed body hides.
            upstream_request = upstream_request.model_copy(
                update={
                    "headers": {
                        **{
                            key: value
                            for key, value in upstream_request.headers.items()
                            if key.lower() != "accept-encoding"
                        },
                        "Accept-Encoding": "identity",
                    }
                }
            )
        effective_response_limit, response_limit = self._response_limits(authorization)
        try:
            response = await self._run_upstream_operation(
                upstream_request,
                max_response_bytes=effective_response_limit,
                response_buffer=response_buffer,
                response_stream=response_stream,
            )
            # A custom upstream may not reserve while reading; hold what it returned.
            response_buffer.reserve_to(len(response.body))
        except _UpstreamBufferBudgetError:
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                503,
                "Egress response buffer budget is exhausted; retry when other downloads finish.",
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code="upstream_capacity_exhausted",
            )
        except _UpstreamCapacityError:
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                503,
                "Upstream operation capacity is exhausted.",
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code="upstream_capacity_exhausted",
            )
        except _UpstreamDestinationDeniedError:
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                403,
                "Upstream destination is not publicly routable.",
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code="destination_denied",
            )
        except EgressDestinationDeniedError as exc:
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                403,
                exc.reason,
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code="destination_denied",
            )
        except AgentBrokerEntryRefusedError as exc:
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                502,
                exc.reason,
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code="upstream_entry_refused",
            )
        except _UpstreamDnsError:
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                502,
                "Upstream destination resolution failed.",
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code="dns_failure",
            )
        except _UpstreamTimeoutError:
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                504,
                "Upstream request timed out.",
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code="timeout",
            )
        except _UpstreamResponseTooLargeError:
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                502,
                "Upstream response exceeded the configured byte limit.",
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code="oversized_response",
            )
        except _UpstreamUnsupportedEncodingError:
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                502,
                "Upstream response content encoding is unsupported.",
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code="unsupported_content",
            )
        except _UpstreamContentDecodingError:
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                502,
                "Upstream response content encoding is invalid.",
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code="fetch_failed",
            )
        except _ResponseStreamStoppedError as stopped:
            return self._stopped_response_stream(request, authorization, stopped)
        except Exception as error:
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                502,
                "Upstream request failed.",
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code=_upstream_failure_code(error),
            )
        if response_stream is not None and response_stream.started:
            return await self._complete_response_stream(
                request=request,
                response=response,
                authorization=authorization,
                ensure_authority=ensure_authority,
                response_stream=response_stream,
            )
        if ensure_authority is not None:
            try:
                ensure_authority()
            except VirtualCredentialError:
                return self._authority_revoked(request, authorization)
        # The built-in upstream decodes any accepted coding and strips the
        # header. A custom upstream must do the same: the guest never receives
        # encoded bytes on browser or public-web paths, and a credentialed body
        # must be identity bytes for redaction to find the secret in it.
        content_encoding = _header_get(response.headers, "content-encoding")
        if (
            content_encoding is not None
            and content_encoding.strip().lower() != "identity"
            and (
                authorization.require_identity_encoding or (authorization.secrets and response.body)
            )
        ):
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                502,
                "Upstream returned an encoded response body.",
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code="unsupported_content",
            )
        if authorization.require_identity_encoding:
            if len(response.body) > self._browser_max_response_bytes:
                return self._deny(
                    request,
                    authorization.grant_id,
                    authorization.policy_name,
                    502,
                    "Upstream response exceeded the browser byte limit.",
                    authorization_kind=authorization.authorization_kind,
                    record=authorization.record,
                    error_code="oversized_response",
                )
        elif len(response.body) > effective_response_limit:
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                502,
                "Upstream response exceeded the proxy byte limit.",
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code="oversized_response",
            )
        if response.representation_length is not None and (
            # Browser and public-web pages weigh a declared length against their
            # page budget, so a HEAD for a large file would close the page; and an
            # encoded length is not the size of the decoded bytes a GET returns.
            authorization.require_identity_encoding
            or (content_encoding is not None and content_encoding.strip().lower() != "identity")
        ):
            response = response.model_copy(update={"representation_length": None})
        try:
            scrubbed_response = _scrub_response(
                response,
                secrets=authorization.secrets,
                max_body_bytes=response_limit,
                response_buffer=response_buffer,
            )
        except _UpstreamBufferBudgetError:
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                503,
                "Egress response buffer budget is exhausted; retry when other downloads finish.",
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code="upstream_capacity_exhausted",
            )
        except _UpstreamCookieHeadersError:
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                502,
                "Upstream Set-Cookie headers are invalid or exceed their bound.",
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code="fetch_failed",
            )
        except _UpstreamResponseTooLargeError:
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                502,
                "Redacted upstream response exceeded the proxy byte limit.",
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code="oversized_response",
            )
        self._record(
            EgressDecision(
                allowed=True,
                status_code=response.status_code,
                destination=request.host,
                method=request.method,
                path=request.path,
                grant_id=authorization.grant_id,
                policy_name=authorization.policy_name,
                reason=None,
                authorization_kind=authorization.authorization_kind,
                request_bytes=len(request.body),
                **(authorization.record.fields() if authorization.record else {}),
                # The proxy never sends a HEAD response's body.
                response_bytes=0
                if request.method.upper() == "HEAD"
                else len(scrubbed_response.body),
            )
        )
        return scrubbed_response

    def _response_limits(self, authorization: _ForwardingAuthorization) -> tuple[int, int]:
        """Return the upstream read limit and the limit on the body handed on."""

        if authorization.require_identity_encoding:
            return (
                min(self._upstream_max_response_bytes, self._browser_max_response_bytes),
                self._browser_max_response_bytes,
            )
        return self._upstream_max_response_bytes, self._upstream_max_response_bytes

    def _streamable_response_head(
        self,
        request: CapturedRequest,
        head: CapturedResponse,
        *,
        authorization: _ForwardingAuthorization,
        ensure_authority: Callable[[], None] | None,
        response_buffer: EgressResponseBuffer,
        response_limit: int,
    ) -> CapturedResponse | None:
        """Return the scrubbed head of a response to stream, or None to buffer it.

        Anything the buffered path would refuse is declined here, so that path
        still produces its specific denial instead of a truncated stream.
        """

        if _response_has_no_body(request.method, head.status_code) or head.body:
            return None
        content_type = _header_get(head.headers, "content-type") or ""
        if content_type.split(";", 1)[0].strip().lower() not in _STREAMED_RESPONSE_MEDIA_TYPES:
            return None
        content_encoding = _header_get(head.headers, "content-encoding")
        if content_encoding is not None and content_encoding.strip().lower() != "identity":
            return None
        if ensure_authority is not None:
            try:
                ensure_authority()
            except VirtualCredentialError:
                return None
        try:
            scrubbed = _scrub_response(
                head,
                secrets=authorization.secrets,
                max_body_bytes=response_limit,
                response_buffer=response_buffer,
            )
        except (
            _UpstreamBufferBudgetError,
            _UpstreamCookieHeadersError,
            _UpstreamResponseTooLargeError,
        ):
            return None
        return scrubbed.model_copy(update={"headers": _identity_response_headers(scrubbed.headers)})

    async def _complete_response_stream(
        self,
        *,
        request: CapturedRequest,
        response: CapturedResponse,
        authorization: _ForwardingAuthorization,
        ensure_authority: Callable[[], None] | None,
        response_stream: EgressResponseStream,
    ) -> CapturedResponse:
        """Finish a streamed body and record its decision, or report why it stopped."""

        if response.body:
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                502,
                "Upstream returned a body for a response it streamed.",
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code="upstream_failed",
            )
        if ensure_authority is not None:
            try:
                ensure_authority()
            except VirtualCredentialError:
                return self._authority_revoked(request, authorization)
        try:
            await response_stream._flush()
        except _ResponseStreamStoppedError as stopped:
            return self._stopped_response_stream(request, authorization, stopped)
        except _UpstreamBufferBudgetError:
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                503,
                "Egress response buffer budget is exhausted; retry when other downloads finish.",
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code="upstream_capacity_exhausted",
            )
        except _UpstreamResponseTooLargeError:
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                502,
                "Upstream response exceeded the configured byte limit.",
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code="oversized_response",
            )
        except Exception:
            return self._deny(
                request,
                authorization.grant_id,
                authorization.policy_name,
                502,
                "Upstream request failed.",
                authorization_kind=authorization.authorization_kind,
                record=authorization.record,
                error_code="upstream_failed",
            )
        head = response_stream._head
        assert head is not None
        self._record(
            EgressDecision(
                allowed=True,
                status_code=head.status_code,
                destination=request.host,
                method=request.method,
                path=request.path,
                grant_id=authorization.grant_id,
                policy_name=authorization.policy_name,
                reason=None,
                authorization_kind=authorization.authorization_kind,
                request_bytes=len(request.body),
                **(authorization.record.fields() if authorization.record else {}),
                # Every scrubbed byte the stream handed on, its held-back tail included.
                response_bytes=response_stream._forwarded_bytes,
            )
        )
        # No await follows: the end marker and the recorded decision cannot be
        # separated by cancellation.
        response_stream._complete()
        return head

    def _record_cancelled_stream(
        self,
        request: CapturedRequest,
        authorization: _ForwardingAuthorization,
        channel: _ResponseStreamChannel | None,
    ) -> None:
        error_code = (channel.abandon_reason if channel is not None else None) or (
            "request_cancelled"
        )
        self._deny(
            request,
            authorization.grant_id,
            authorization.policy_name,
            504 if error_code == "proxy_broker_timeout" else 502,
            "The streamed response was cancelled before it completed.",
            authorization_kind=authorization.authorization_kind,
            record=authorization.record,
            error_code=error_code,
        )

    def _stopped_response_stream(
        self,
        request: CapturedRequest,
        authorization: _ForwardingAuthorization,
        stopped: _ResponseStreamStoppedError,
    ) -> CapturedResponse:
        if stopped.reason == "authority_revoked":
            return self._authority_revoked(request, authorization)
        return self._deny(
            request,
            authorization.grant_id,
            authorization.policy_name,
            502,
            "Client disconnected during the streamed response.",
            authorization_kind=authorization.authorization_kind,
            record=authorization.record,
            error_code="client_disconnected",
        )

    async def _run_upstream_operation(
        self,
        request: CapturedRequest,
        *,
        max_response_bytes: int,
        response_buffer: EgressResponseBuffer | None = None,
        response_stream: EgressResponseStream | None = None,
    ) -> CapturedResponse:
        token = self._reserve_upstream_operation()
        if token is None:
            raise _UpstreamCapacityError("Upstream operation capacity is exhausted.")
        release_owner = True
        caller_cancellation: asyncio.CancelledError | None = None
        cancellation_cause: RuntimeError | None = None
        child_stopped = False
        response: CapturedResponse | None = None
        try:
            operation = self._upstream.prepare(
                request,
                limits=EgressUpstreamLimits(
                    max_response_bytes=max_response_bytes,
                    total_timeout_s=self._upstream_total_timeout_s,
                    response_buffer=response_buffer,
                    response_stream=response_stream,
                ),
            )
            if not isinstance(operation, EgressUpstreamOperation):
                raise TypeError("Egress upstream returned an invalid prepared operation.")
            result_task = asyncio.create_task(
                _owned_upstream_result(operation),
                name="cayu-egress-upstream-result",
            )
            owner = _ActiveUpstreamOperation(
                operation=operation,
                result_task=result_task,
                response_buffer=response_buffer,
            )
            self._active_upstream_operations[token] = owner
            if response_buffer is not None:
                response_buffer._hold_for_upstream()
            try:
                response = await asyncio.shield(result_task)
            except _QuiescentUpstreamProcessControl as outcome:
                raise outcome.signal from None
            except asyncio.CancelledError as cancellation:
                current_task = asyncio.current_task()
                if current_task is None or current_task.cancelling() <= 0:
                    await self._settle_upstream_owner(token, owner)
                    child_stopped = True
                else:
                    try:
                        await self._settle_upstream_owner(
                            token,
                            owner,
                            cancellation=cancellation,
                        )
                    except BaseException as settlement_error:
                        release_owner = False
                        if _contains_process_control_signal(settlement_error):
                            raise settlement_error from cancellation
                        cancellation_cause = RuntimeError(
                            "Egress upstream cancellation settlement was incomplete."
                        )
                    caller_cancellation = cancellation
        finally:
            if release_owner:
                self._release_upstream_operation(token)
        if caller_cancellation is not None:
            if cancellation_cause is not None:
                raise caller_cancellation from cancellation_cause
            raise caller_cancellation
        if child_stopped:
            raise RuntimeError("Egress upstream operation stopped unexpectedly.")
        assert response is not None
        return response

    def _reserve_upstream_operation(self) -> object | None:
        if len(self._active_upstream_operations) >= self._max_active_upstream_operations:
            return None
        token = object()
        self._active_upstream_operations[token] = None
        self._upstream_operations_idle.clear()
        return token

    def _release_upstream_operation(self, token: object) -> None:
        owner = self._active_upstream_operations.pop(token, None)
        if owner is not None and owner.response_buffer is not None:
            owner.response_buffer._upstream_settled()
        if not self._active_upstream_operations:
            self._upstream_operations_idle.set()

    async def _settle_upstream_owner(
        self,
        token: object,
        owner: _ActiveUpstreamOperation,
        *,
        cancellation: asyncio.CancelledError | None = None,
    ) -> None:
        settlement_task = self._arm_upstream_settlement(owner)
        await self._await_upstream_settlement(
            token,
            owner,
            settlement_task,
            cancellation=cancellation,
        )

    @staticmethod
    def _arm_upstream_settlement(
        owner: _ActiveUpstreamOperation,
    ) -> asyncio.Task[None]:
        settlement_task = owner.settlement_task
        retry_settlement = settlement_task is None
        if settlement_task is not None and settlement_task.done():
            try:
                retry_settlement = settlement_task.exception() is not None
            except asyncio.CancelledError:
                retry_settlement = True
        if retry_settlement:

            async def settle() -> None:
                quiescent_process_control: _QuiescentUpstreamProcessControl | None = None
                try:
                    await _owned_upstream_settlement(owner.operation)
                except _QuiescentUpstreamProcessControl as error:
                    quiescent_process_control = error
                result_outcome = await await_shielded_task_outcome(owner.result_task)
                if quiescent_process_control is not None:
                    raise quiescent_process_control from None
                if isinstance(result_outcome.error, _QuiescentUpstreamProcessControl):
                    raise result_outcome.error
                if result_outcome.error is not None and _contains_process_control_signal(
                    result_outcome.error
                ):
                    raise _QuiescentUpstreamProcessControl(result_outcome.error) from None

            settlement_task = asyncio.create_task(
                settle(),
                name="cayu-egress-upstream-settlement",
            )
            owner.settlement_task = settlement_task
        assert settlement_task is not None
        return settlement_task

    async def _await_upstream_settlement(
        self,
        token: object,
        owner: _ActiveUpstreamOperation,
        settlement_task: asyncio.Task[None],
        *,
        cancellation: asyncio.CancelledError | None = None,
    ) -> None:
        if owner.settlement_task is not settlement_task:
            raise RuntimeError("Egress upstream settlement ownership changed.")
        outcome = await await_shielded_task_outcome(
            settlement_task,
            cancellation=cancellation,
        )
        if outcome.cancellation is not None:
            restore_task_cancellation_requests(
                outcome.cancellation_requests_consumed,
                cancellation=outcome.cancellation,
            )
        if outcome.error is not None:
            if isinstance(outcome.error, _QuiescentUpstreamProcessControl):
                self._release_upstream_operation(token)
                if cancellation is not None:
                    raise outcome.error.signal from cancellation
                raise outcome.error.signal
            if isinstance(outcome.error, _UnsettledUpstreamProcessControl):
                if cancellation is not None:
                    raise outcome.error.signal from cancellation
                raise outcome.error.signal
            if _contains_process_control_signal(outcome.error):
                if cancellation is not None:
                    raise outcome.error from cancellation
                raise outcome.error
            raise RuntimeError("Egress upstream operation did not settle.") from None
        if outcome.timed_out:
            raise RuntimeError("Egress upstream operation settlement timed out.")
        self._release_upstream_operation(token)

    def _authority_revoked(
        self,
        request: CapturedRequest,
        authorization: _ForwardingAuthorization,
    ) -> CapturedResponse:
        reason = (
            "Virtual credential is not valid."
            if authorization.authorization_kind == "virtual_credential"
            else "Credentialless egress authority has been revoked."
        )
        return self._deny(
            request,
            authorization.grant_id,
            authorization.policy_name,
            403,
            reason,
            authorization_kind=authorization.authorization_kind,
            record=authorization.record,
        )

    def _begin_credentialless_request(self) -> bool:
        if not self._credentialless_authority_active:
            return False
        self._credentialless_active_requests += 1
        self._credentialless_idle.clear()
        return True

    def _ensure_credentialless_authority(self) -> None:
        if not self._credentialless_authority_active:
            raise VirtualCredentialError("Credentialless egress authority has been revoked.")

    def _end_credentialless_request(self) -> None:
        self._credentialless_active_requests -= 1
        if self._credentialless_active_requests == 0:
            self._credentialless_idle.set()

    def _deny(
        self,
        request: CapturedRequest,
        grant_id: str | None,
        policy_name: str | None,
        status_code: int,
        reason: str,
        *,
        authorization_kind: Literal["virtual_credential", "credentialless"] = (
            "virtual_credential"
        ),
        error_code: str = "request_denied",
        record: _RequestRecord | None = None,
    ) -> CapturedResponse:
        self._record(
            EgressDecision(
                allowed=False,
                status_code=status_code,
                destination=request.host,
                method=request.method,
                path=request.path,
                grant_id=grant_id,
                policy_name=policy_name,
                reason=reason,
                authorization_kind=authorization_kind,
                error_code=error_code,
                request_bytes=len(request.body),
                **(record.fields() if record else {}),
            )
        )
        body = json.dumps({"error": {"message": reason, "code": error_code}}).encode()
        return CapturedResponse(
            status_code=status_code,
            headers={
                "Content-Type": "application/json",
                CAYU_EGRESS_ERROR_HEADER: error_code,
            },
            body=body,
        )

    def _record_proxy_failure(
        self,
        error_code: Literal[
            "egress_sidecar_unreachable", "proxy_broker_failed", "proxy_broker_timeout"
        ],
    ) -> None:
        reason = {
            "egress_sidecar_unreachable": "Docker sidecar could not reach the authenticated broker.",
            "proxy_broker_failed": "Proxy closed the connection because the broker call failed.",
            "proxy_broker_timeout": "Proxy closed the connection because the broker call timed out.",
        }[error_code]
        self._record(
            EgressDecision(
                allowed=False,
                status_code=504 if error_code == "proxy_broker_timeout" else 502,
                destination="",
                method="",
                path="",
                grant_id=None,
                policy_name=None,
                reason=reason,
                authorization_kind="transport",
                error_code=error_code,
            )
        )

    def _record(self, decision: EgressDecision) -> None:
        if self._audit is None:
            return
        # Auditing is best-effort: a failing sink must never discard an
        # already-fetched provider response or turn a success into an error.
        with contextlib.suppress(Exception):
            self._audit(decision)


def _approved_destination_map(
    destinations: Sequence[ApprovedEgressDestination],
) -> dict[tuple[str, str, int], ApprovedEgressDestination]:
    return {
        destination.authority: destination
        for destination in validate_approved_destinations(destinations)
    }


def _representation_length(value: str | None) -> int | None:
    """An origin's ``Content-Length`` as a number, or ``None`` when it isn't one."""

    if value is None:
        return None
    value = value.strip()
    # Digits only (RFC 9110, section 8.6): no sign, space or list of values.
    if not value.isascii() or not value.isdigit():
        return None
    return int(value)


def _response_has_no_body(method: str, status_code: int) -> bool:
    return method == "HEAD" or status_code < 200 or status_code in {204, 205, 304}


def _header_get(headers: Mapping[str, str], name: str) -> str | None:
    lowered = name.lower()
    for key, value in headers.items():
        if key.lower() == lowered:
            return value
    return None


def _wire_path_and_query(path: str, query: str) -> tuple[str, str]:
    """Return the request target as HTTPX sends it: percent-encoded, dot segments removed.

    Encoding it again leaves it unchanged, so the upstream sends exactly this target.
    A target HTTPX can't build is left as captured and fails at the upstream as before.
    """

    suffix = f"?{query}" if query else ""
    try:
        target = httpx.URL(f"https://target.invalid{path}{suffix}").raw_path.decode("ascii")
    except (httpx.InvalidURL, UnicodeDecodeError, ValueError):
        return path, query
    wire_path, _, wire_query = target.partition("?")
    return wire_path, wire_query


def _forwardable_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {key: value for key, value in headers.items() if key.lower() not in _HOP_BY_HOP}


def _identity_response_headers(headers: Mapping[str, str]) -> dict[str, str]:
    # The body is identity bytes: either the origin sent identity or the
    # upstream decoded its single coding. Do not forward even a redundant
    # identity marker as authority for a downstream transformation.
    return {
        key: value
        for key, value in _forwardable_headers(headers).items()
        if key.lower() != "content-encoding"
    }


def _secret_wire_forms(secrets: Sequence[str]) -> tuple[bytes, ...]:
    """Return every byte form in which a secret may have been sent upstream.

    The built-in upstream sends header values as Latin-1 octets, and a custom
    upstream may send UTF-8, so an origin can echo either. Longest first, so a
    secret that contains another is replaced whole.
    """

    forms: set[bytes] = set()
    for secret in secrets:
        if not secret:
            continue
        forms.add(secret.encode("utf-8"))
        with contextlib.suppress(UnicodeEncodeError):
            forms.add(secret.encode("latin-1"))
    return tuple(sorted(forms, key=lambda form: (-len(form), form)))


def _scrub_response(
    response: CapturedResponse,
    *,
    secrets: tuple[str, ...] = (),
    max_body_bytes: int,
    response_buffer: EgressResponseBuffer | None = None,
) -> CapturedResponse:
    headers = _forwardable_headers(response.headers)
    cookies = _validated_set_cookie_headers(response.set_cookie_headers)
    if not secrets:
        return response.model_copy(update={"headers": headers, "set_cookie_headers": cookies})

    wire_forms = _secret_wire_forms(secrets)
    # Header values preserve wire bytes through Latin-1, so each byte form of a
    # secret appears as its Latin-1 reading; a custom upstream may also return
    # the secret's own characters.
    redactor = SecretRedactor((*secrets, *(form.decode("latin-1") for form in wire_forms)))
    redacted_headers = {key: redactor.redact_text(value) for key, value in headers.items()}
    redacted_cookies = _validated_set_cookie_headers(
        tuple(redactor.redact_text(value) for value in cookies)
    )
    redacted_body = response.body
    replacement = REDACTED_SECRET.encode()
    for encoded_secret in wire_forms:
        occurrences = redacted_body.count(encoded_secret)
        if not occurrences:
            continue
        projected_size = len(redacted_body) + occurrences * (len(replacement) - len(encoded_secret))
        if projected_size > max_body_bytes:
            raise _UpstreamResponseTooLargeError(
                "Redaction would expand the response beyond its byte limit."
            )
        if response_buffer is not None:
            # Hold whichever is larger, the received body or its expanded copy.
            # The brief overlap while replace() builds the copy is transient and,
            # like other transient copies, not counted.
            response_buffer.reserve_to(max(len(response.body), projected_size))
        redacted_body = redacted_body.replace(encoded_secret, replacement)
    return response.model_copy(
        update={
            "headers": redacted_headers,
            "set_cookie_headers": redacted_cookies,
            "body": redacted_body,
        }
    )
