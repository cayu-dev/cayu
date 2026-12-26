"""Provider-neutral model-stream deadline ownership.

The four clocks deliberately observe different facts. Raw transport activity
must never authenticate decoded protocol activity or semantic model progress.
"""

from __future__ import annotations

import asyncio
import inspect
import math
from collections.abc import Awaitable, Callable, Iterable
from contextlib import suppress
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from threading import RLock
from typing import Any, TypeVar, cast
from weakref import finalize

from cayu.providers._stream_cleanup import _local_http_cleanup_observer

# The official Anthropic and OpenAI Python SDKs time a request out after 600
# seconds by default (``DEFAULT_TIMEOUT = httpx.Timeout(600, connect=5.0)`` in
# ``anthropic._constants`` and ``openai._constants``), and that read timeout also
# ends a stream whose socket stays silent that long. Neither SDK is a dependency,
# so the value is written here rather than imported.
PROVIDER_SDK_DEFAULT_TIMEOUT_SECONDS = 600.0
# The same SDK constants bound connecting (TCP and TLS setup) separately.
PROVIDER_SDK_CONNECT_TIMEOUT_SECONDS = 5.0
# A silent socket is the one stall the providers' own SDKs bound; match them.
DEFAULT_TRANSPORT_IDLE_TIMEOUT_SECONDS = PROVIDER_SDK_DEFAULT_TIMEOUT_SECONDS


def _positive_finite_seconds(value: object, field_name: str) -> float:
    if type(value) not in {int, float}:
        raise TypeError(f"{field_name} must be a number.")
    try:
        normalized = float(cast("int | float", value))
    except OverflowError:
        raise ValueError(f"{field_name} must be finite and greater than zero.") from None
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{field_name} must be finite and greater than zero.")
    return normalized


def _optional_positive_finite_seconds(value: object, field_name: str) -> float | None:
    return None if value is None else _positive_finite_seconds(value, field_name)


def _positive_stream_capacity(value: object, field_name: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int:
        raise TypeError(f"{field_name} must be an int.")
    if value < 1:
        raise ValueError(f"{field_name} must be >= 1.")
    return value


@dataclass(frozen=True, slots=True)
class ProviderStreamDeadlines:
    """Stream clocks and process-wide stream capacity for one provider.

    The three idle clocks expire when raw bytes, decoded events, or semantic
    progress (content, reasoning, tool calls and the like) stop arriving.
    ``absolute_stream_timeout_s`` expires when the stream has produced no
    semantic progress for that long on the wall clock, consumer pauses
    included; a stream that keeps producing output is not cut off by it.
    ``max_concurrent_streams`` bounds open provider streams in the process;
    a dispatch over it fails at once instead of waiting.

    ``None`` leaves a clock or the capacity unset. Only the transport clock is
    set by default, to the read timeout of the providers' own SDKs. Nothing
    documents how long a provider may stay silent between decoded events or
    between pieces of output, so those clocks are opt-in: the transport clock,
    the per-event SSE size limits, the run's execution deadline and
    interruption still bound such a stream. Open streams are not capped by
    default; the number of runs the process admits bounds them.
    """

    transport_idle_timeout_s: float | None = DEFAULT_TRANSPORT_IDLE_TIMEOUT_SECONDS
    protocol_idle_timeout_s: float | None = None
    semantic_progress_timeout_s: float | None = None
    absolute_stream_timeout_s: float | None = None
    max_concurrent_streams: int | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        for field_name in (
            "transport_idle_timeout_s",
            "protocol_idle_timeout_s",
            "semantic_progress_timeout_s",
            "absolute_stream_timeout_s",
        ):
            object.__setattr__(
                self,
                field_name,
                _optional_positive_finite_seconds(getattr(self, field_name), field_name),
            )
        object.__setattr__(
            self,
            "max_concurrent_streams",
            _positive_stream_capacity(self.max_concurrent_streams, "max_concurrent_streams"),
        )


def _resolve_provider_stream_deadlines(
    *,
    stream_deadlines: ProviderStreamDeadlines | None = None,
) -> ProviderStreamDeadlines:
    if stream_deadlines is None:
        return ProviderStreamDeadlines()
    if type(stream_deadlines) is not ProviderStreamDeadlines:
        raise TypeError("stream_deadlines must be ProviderStreamDeadlines or None.")
    return stream_deadlines


class ProviderDeadlineKind(StrEnum):
    TRANSPORT_IDLE = "transport_idle"
    PROTOCOL_IDLE = "protocol_idle"
    SEMANTIC_IDLE = "semantic_idle"
    ABSOLUTE = "absolute"


class ProviderProgressKind(StrEnum):
    RESPONSE_IDENTITY = "response_identity"
    REASONING = "reasoning"
    CONTENT = "content"
    TOOL_CALL = "tool_call"
    HOSTED_TOOL = "hosted_tool"
    CITATION = "citation"
    USAGE = "usage"
    TERMINAL = "terminal"


@dataclass(frozen=True, slots=True)
class ProviderStreamDeadlineEvidence:
    deadline_kind: ProviderDeadlineKind
    configured_timeout_s: float
    elapsed_s: float
    last_progress_kind: ProviderProgressKind | None
    last_progress_elapsed_s: float | None
    last_progress_at: datetime | None
    whitespace_since_progress: bool = False
    semantic_idle_elapsed_s: float | None = None
    excluded_semantic_pause_s: float | None = None

    def __post_init__(self) -> None:
        for name in ("semantic_idle_elapsed_s", "excluded_semantic_pause_s"):
            value = getattr(self, name)
            if value is not None and (
                type(value) not in {int, float} or not math.isfinite(value) or value < 0
            ):
                raise ValueError(f"{name} must be finite and non-negative.")
        if (self.semantic_idle_elapsed_s is None) != (self.excluded_semantic_pause_s is None):
            raise ValueError("Semantic timing evidence must be present or absent together.")
        if type(self.whitespace_since_progress) is not bool:
            raise TypeError("whitespace_since_progress must be a bool.")
        if type(self.deadline_kind) is not ProviderDeadlineKind:
            raise TypeError("deadline_kind must be ProviderDeadlineKind.")
        _positive_finite_seconds(self.configured_timeout_s, "configured_timeout_s")
        if type(self.elapsed_s) not in {int, float} or not math.isfinite(self.elapsed_s):
            raise ValueError("elapsed_s must be a finite non-negative number.")
        if self.elapsed_s < 0:
            raise ValueError("elapsed_s must be a finite non-negative number.")
        if self.last_progress_kind is None:
            if self.last_progress_elapsed_s is not None or self.last_progress_at is not None:
                raise ValueError("Progress evidence must be present or absent as one unit.")
            return
        if type(self.last_progress_kind) is not ProviderProgressKind:
            raise TypeError("last_progress_kind must be ProviderProgressKind or None.")
        last_progress_elapsed_s = self.last_progress_elapsed_s
        if (
            last_progress_elapsed_s is None
            or type(last_progress_elapsed_s) not in {int, float}
            or not math.isfinite(last_progress_elapsed_s)
            or last_progress_elapsed_s < 0
            or last_progress_elapsed_s > self.elapsed_s
        ):
            raise ValueError("last_progress_elapsed_s must be within stream elapsed time.")
        if self.last_progress_at is None:
            raise ValueError("last_progress_at is required with progress evidence.")
        if self.last_progress_at.tzinfo is None or self.last_progress_at.utcoffset() is None:
            raise ValueError("last_progress_at must include a timezone.")

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "provider_deadline_kind": self.deadline_kind.value,
            "provider_deadline_timeout_s": self.configured_timeout_s,
            "provider_stream_elapsed_s": self.elapsed_s,
        }
        if self.semantic_idle_elapsed_s is not None:
            payload["provider_semantic_idle_elapsed_s"] = self.semantic_idle_elapsed_s
            payload["provider_excluded_semantic_pause_s"] = self.excluded_semantic_pause_s
        if self.whitespace_since_progress:
            payload["provider_whitespace_since_progress"] = True
        if self.last_progress_kind is not None:
            payload["provider_last_progress_kind"] = self.last_progress_kind.value
        if self.last_progress_elapsed_s is not None:
            payload["provider_last_progress_elapsed_s"] = self.last_progress_elapsed_s
        if self.last_progress_at is not None:
            payload["provider_last_progress_at"] = self.last_progress_at.isoformat()
        return payload


class ProviderStreamDeadlineExceeded(TimeoutError):
    """Private typed expiry propagated until a provider mints its public error."""

    def __init__(
        self,
        evidence: ProviderStreamDeadlineEvidence,
        *,
        stream_cleanup_failed: bool = False,
    ) -> None:
        if type(stream_cleanup_failed) is not bool:
            raise TypeError("stream_cleanup_failed must be a bool.")
        self.evidence = evidence
        self.stream_cleanup_failed = stream_cleanup_failed
        label = evidence.deadline_kind.value.replace("_", " ")
        super().__init__(
            f"Model provider stream exceeded its {label} deadline after "
            f"{evidence.elapsed_s:g} seconds."
        )


class ProviderStreamCapacityExhausted(RuntimeError):
    """A model call found the process's provider stream capacity already in use.

    Raised by both the deadline-read and the live-cleanup reservation that
    ``max_concurrent_streams`` bounds, before the provider is entered, so nothing reached it. The session
    fails with ``failure_code="provider_stream_capacity_exhausted"``.
    """


_T = TypeVar("_T")
_DEADLINE_PRECEDENCE = (
    ProviderDeadlineKind.ABSOLUTE,
    ProviderDeadlineKind.SEMANTIC_IDLE,
    ProviderDeadlineKind.PROTOCOL_IDLE,
    ProviderDeadlineKind.TRANSPORT_IDLE,
)
_CURRENT_PROVIDER_DEADLINE_CONTROLLER: ContextVar[ProviderStreamDeadlineController | None] = (
    ContextVar("cayu_provider_deadline_controller", default=None)
)
_CURRENT_PROVIDER_DEADLINE_ADMISSION: ContextVar[ProviderStreamDeadlineAdmission | None] = (
    ContextVar("cayu_provider_deadline_admission", default=None)
)
# Reentrant because garbage collection can start on a thread that holds this lock.
# Collecting an abandoned admission or controller releases its ownership, and
# closing an abandoned suspended read retains its operation; both take the lock
# again on that thread. Every critical section must therefore tolerate a nested
# release or retain at any allocation or Python call. Nothing nested reserves, so
# a capacity check stays valid until the add that follows it.
_PROVIDER_DEADLINE_AWAIT_OWNERS_LOCK = RLock()
_PROVIDER_DEADLINE_AWAIT_OWNERS: set[_ProviderDeadlineAwaitOwnership] = set()


class _ProviderDeadlineAwaitOwnership:
    """Bound one dispatch until every retained provider read actually settles."""

    __slots__ = (
        "_awaits",
        "_release_requested",
        "_released",
    )

    def __init__(self) -> None:
        self._awaits: set[asyncio.Future[Any]] = set()
        self._release_requested = False
        self._released = False

    def retain(self, awaited: asyncio.Future[Any]) -> None:
        if awaited.done():
            _consume_deadline_await_outcome(awaited)
            return
        with _PROVIDER_DEADLINE_AWAIT_OWNERS_LOCK:
            if self._released:
                raise RuntimeError("Provider deadline-read ownership is already released.")
            if awaited in self._awaits:
                return
            self._awaits.add(awaited)
        awaited.add_done_callback(self._settled)

    def release(self) -> None:
        with _PROVIDER_DEADLINE_AWAIT_OWNERS_LOCK:
            if self._released:
                return
            self._release_requested = True
            self._release_if_settled_locked()

    def _settled(self, awaited: asyncio.Future[Any]) -> None:
        with _PROVIDER_DEADLINE_AWAIT_OWNERS_LOCK:
            self._awaits.discard(awaited)
            self._release_if_settled_locked()
        _consume_deadline_await_outcome(awaited)

    def _release_if_settled_locked(self) -> None:
        if self._released or not self._release_requested or self._awaits:
            return
        self._released = True
        _PROVIDER_DEADLINE_AWAIT_OWNERS.discard(self)


def _reserve_provider_deadline_await_ownership(
    max_concurrent_streams: int | None,
) -> _ProviderDeadlineAwaitOwnership:
    """Reserve ownership, within the capacity when one is set, before stream code runs."""

    with _PROVIDER_DEADLINE_AWAIT_OWNERS_LOCK:
        if (
            max_concurrent_streams is not None
            and len(_PROVIDER_DEADLINE_AWAIT_OWNERS) >= max_concurrent_streams
        ):
            raise ProviderStreamCapacityExhausted(
                "Provider stream deadline-read capacity is exhausted: "
                f"{max_concurrent_streams} provider streams are already open in this "
                "process. Raise ProviderStreamDeadlines(max_concurrent_streams=...) on "
                "the provider."
            )
        ownership = _ProviderDeadlineAwaitOwnership()
        _PROVIDER_DEADLINE_AWAIT_OWNERS.add(ownership)
    return ownership


class ProviderStreamDeadlineAdmission:
    """Own one bounded provider-read slot before durable dispatch."""

    __slots__ = (
        "__weakref__",
        "_claimed",
        "_deadlines",
        "_max_concurrent_streams",
        "_ownership",
        "_ownership_finalizer",
    )

    def __init__(self, deadlines: ProviderStreamDeadlines) -> None:
        if type(deadlines) is not ProviderStreamDeadlines:
            raise TypeError("deadlines must be ProviderStreamDeadlines.")
        ownership = _reserve_provider_deadline_await_ownership(deadlines.max_concurrent_streams)
        self._claimed = False
        self._deadlines = deadlines
        self._max_concurrent_streams = deadlines.max_concurrent_streams
        self._ownership = ownership
        self._ownership_finalizer = finalize(self, ownership.release)

    @property
    def deadlines(self) -> ProviderStreamDeadlines:
        return self._deadlines

    @property
    def max_concurrent_streams(self) -> int | None:
        return self._max_concurrent_streams

    def claim(self, deadlines: ProviderStreamDeadlines) -> _ProviderDeadlineAwaitOwnership:
        if type(deadlines) is not ProviderStreamDeadlines:
            raise TypeError("deadlines must be ProviderStreamDeadlines.")
        if deadlines != self._deadlines:
            raise ValueError("Provider stream deadline policy changed after dispatch admission.")
        if deadlines.max_concurrent_streams != self._max_concurrent_streams:
            raise ValueError("Provider stream capacity changed after dispatch admission.")
        with _PROVIDER_DEADLINE_AWAIT_OWNERS_LOCK:
            if self._claimed:
                raise RuntimeError("Provider stream deadline admission was already claimed.")
            if not self._ownership_finalizer.alive:
                raise RuntimeError("Provider stream deadline admission is already closed.")
            self._claimed = True
            self._ownership_finalizer.detach()
            return self._ownership

    def close(self) -> None:
        """Release an unused admission; a claimed controller owns its release."""

        self._ownership_finalizer()


def _consume_deadline_await_outcome(awaited: asyncio.Future[Any]) -> None:
    if not awaited.done() or awaited.cancelled():
        return
    with suppress(BaseException):
        awaited.exception()


def _wake_deadline_waiter(wakeup: asyncio.Future[None]) -> None:
    if not wakeup.done():
        wakeup.set_result(None)


class ProviderStreamDeadlineController:
    """One dispatch-scoped monotonic owner for all provider stream clocks."""

    def __init__(
        self,
        deadlines: ProviderStreamDeadlines,
        *,
        admission: ProviderStreamDeadlineAdmission | None = None,
        started_wall_at: datetime | None = None,
    ) -> None:
        if type(deadlines) is not ProviderStreamDeadlines:
            raise TypeError("deadlines must be ProviderStreamDeadlines.")
        loop = asyncio.get_running_loop()
        admitted = current_provider_deadline_admission() if admission is None else admission
        ownership = (
            _reserve_provider_deadline_await_ownership(deadlines.max_concurrent_streams)
            if admitted is None
            else admitted.claim(deadlines)
        )
        self._await_ownership = ownership
        self.deadlines = deadlines
        self._await_ownership_finalizer = finalize(self, ownership.release)
        self._loop = loop
        self._started_at = loop.time()
        wall = datetime.now(UTC) if started_wall_at is None else started_wall_at
        if wall.tzinfo is None or wall.utcoffset() is None:
            raise ValueError("started_wall_at must include a timezone.")
        self._started_wall_at = wall.astimezone(UTC)
        self._last_transport_at = self._started_at
        self._last_protocol_at = self._started_at
        self._last_semantic_at = self._started_at
        self._last_progress_observed_at: float | None = None
        self._last_progress_kind: ProviderProgressKind | None = None
        self._cleanup_observer = _local_http_cleanup_observer.get()
        self._terminal_observed = False
        self._whitespace_since_progress = False
        self._excluded_semantic_pause_s = 0.0

    def close(self) -> None:
        """Release admission only after every retained provider read settles."""

        self._await_ownership_finalizer()

    def retain_dispatched_operation(self, operation: asyncio.Future[Any]) -> None:
        """Retain one already-dispatched provider operation until settlement."""

        if not isinstance(operation, asyncio.Future):
            raise TypeError("operation must be an asyncio Future.")
        if operation.get_loop() is not self._loop:
            raise ValueError("operation must belong to the deadline controller event loop.")
        self._await_ownership.retain(operation)

    def observe_transport(self) -> None:
        self._last_transport_at = self._loop.time()

    def observe_protocol(self) -> None:
        self._last_protocol_at = self._loop.time()

    def observe_text(self, delta: str | None) -> None:
        """Record content-free whitespace evidence without extending any clock.

        Python str.isspace defines Unicode whitespace. The existing semantic
        idle budget is the grace period; text bytes and chunk counts are irrelevant.
        """
        if delta and delta.isspace():
            self._whitespace_since_progress = True

    def observe_semantic(self, kind: ProviderProgressKind) -> None:
        if type(kind) is not ProviderProgressKind:
            raise TypeError("kind must be ProviderProgressKind.")
        observed_at = self._loop.time()
        self._whitespace_since_progress = False
        self._excluded_semantic_pause_s = 0.0
        self._last_semantic_at = observed_at
        self._last_progress_observed_at = observed_at
        self._last_progress_kind = kind
        if kind is ProviderProgressKind.TERMINAL:
            self._terminal_observed = True

    def idle_pause_started(self) -> float:
        return self._loop.time()

    def exclude_idle_pause(
        self,
        started_at: float,
        *,
        kinds: Iterable[ProviderDeadlineKind],
    ) -> None:
        elapsed = max(0.0, self._loop.time() - started_at)
        selected = frozenset(kinds)
        if ProviderDeadlineKind.TRANSPORT_IDLE in selected:
            self._last_transport_at += elapsed
        if ProviderDeadlineKind.PROTOCOL_IDLE in selected:
            self._last_protocol_at += elapsed
        if ProviderDeadlineKind.SEMANTIC_IDLE in selected:
            self._last_semantic_at += elapsed
            self._excluded_semantic_pause_s += elapsed

    def _deadline_at(self, kind: ProviderDeadlineKind) -> float:
        if kind is ProviderDeadlineKind.ABSOLUTE:
            # Measured from the last accepted progress, or the start, on the
            # wall clock: consumer pauses are not excluded, so it still bounds
            # a stream whose idle clocks keep being extended, while a stream
            # that keeps producing output is never cut off by it.
            last_output_at = (
                self._started_at
                if self._last_progress_observed_at is None
                else self._last_progress_observed_at
            )
            return _clock_deadline(last_output_at, self.deadlines.absolute_stream_timeout_s)
        if kind is ProviderDeadlineKind.SEMANTIC_IDLE:
            return _clock_deadline(
                self._last_semantic_at, self.deadlines.semantic_progress_timeout_s
            )
        if kind is ProviderDeadlineKind.PROTOCOL_IDLE:
            return _clock_deadline(self._last_protocol_at, self.deadlines.protocol_idle_timeout_s)
        return _clock_deadline(self._last_transport_at, self.deadlines.transport_idle_timeout_s)

    def _configured_timeout(self, kind: ProviderDeadlineKind) -> float | None:
        if kind is ProviderDeadlineKind.ABSOLUTE:
            return self.deadlines.absolute_stream_timeout_s
        if kind is ProviderDeadlineKind.SEMANTIC_IDLE:
            return self.deadlines.semantic_progress_timeout_s
        if kind is ProviderDeadlineKind.PROTOCOL_IDLE:
            return self.deadlines.protocol_idle_timeout_s
        return self.deadlines.transport_idle_timeout_s

    def evidence(
        self,
        kinds: Iterable[ProviderDeadlineKind],
        *,
        now: float | None = None,
    ) -> ProviderStreamDeadlineEvidence:
        observed_at = self._loop.time() if now is None else now
        available = frozenset(kinds)
        if not available:
            raise ValueError("At least one deadline kind is required.")
        selected: ProviderDeadlineKind | None = None
        for candidate in _DEADLINE_PRECEDENCE:
            if candidate in available and observed_at >= self._deadline_at(candidate):
                selected = candidate
                break
        if selected is None:
            selected = min(available, key=self._deadline_at)
        elapsed = max(0.0, observed_at - self._started_at)
        last_progress_elapsed = (
            None
            if self._last_progress_observed_at is None
            else max(0.0, self._last_progress_observed_at - self._started_at)
        )
        configured_timeout_s = self._configured_timeout(selected)
        if configured_timeout_s is None:
            raise ValueError("Deadline evidence requires a deadline kind that is set.")
        return ProviderStreamDeadlineEvidence(
            whitespace_since_progress=self._whitespace_since_progress,
            semantic_idle_elapsed_s=max(0.0, observed_at - self._last_semantic_at),
            excluded_semantic_pause_s=self._excluded_semantic_pause_s,
            deadline_kind=selected,
            configured_timeout_s=configured_timeout_s,
            elapsed_s=elapsed,
            last_progress_kind=self._last_progress_kind,
            last_progress_elapsed_s=last_progress_elapsed,
            last_progress_at=(
                None
                if last_progress_elapsed is None
                else self._started_wall_at + timedelta(seconds=last_progress_elapsed)
            ),
        )

    async def _confirm_cleanup_expiry(self, evidence: ProviderStreamDeadlineEvidence) -> bool:
        """Retain bounded receipt publication; return whether it is unconfirmed."""
        observer = self._cleanup_observer
        if observer is None:
            return False
        observer.expired(evidence)
        publication = observer.confirm_expiry()
        if publication is None:
            return False
        receipt_task = asyncio.create_task(publication)
        self._await_ownership.retain(receipt_task)
        if evidence.deadline_kind is ProviderDeadlineKind.SEMANTIC_IDLE:
            await asyncio.wait((receipt_task,), timeout=0.05)
        else:
            await asyncio.sleep(0)
        if not receipt_task.done() or receipt_task.cancelled():
            return True
        try:
            receipt_task.result()
        except Exception:
            # Missing durable local evidence never replaces the deadline or
            # grants retry authority. Parent cancellation at the wait propagates.
            return True
        return False

    async def wait_for(
        self,
        awaitable: Awaitable[_T],
        *,
        kinds: Iterable[ProviderDeadlineKind],
        accept_cancelled_result: Callable[[_T], bool] | None = None,
        on_interrupted: Callable[[asyncio.Future[_T]], None] | None = None,
        semantic_cleanup_grace_s: float = 0.0,
    ) -> _T:
        """Wait within stream clocks, handing interrupted reads back to their owner.

        ``on_interrupted`` runs only for a read this controller cancelled, so the
        iterator owner can join finalization before closing the stream.
        """
        if (
            type(semantic_cleanup_grace_s) not in {int, float}
            or not 0 <= semantic_cleanup_grace_s <= 0.1
        ):
            raise ValueError("semantic_cleanup_grace_s must be between zero and 0.1 seconds.")
        selected = tuple(dict.fromkeys(kinds))
        if not selected:
            raise ValueError("At least one deadline kind is required.")
        now = self._loop.time()
        remaining = min(self._deadline_at(kind) - now for kind in selected)
        if remaining <= 0 and inspect.iscoroutine(awaitable):
            awaitable.close()
            expiry = self.evidence(selected, now=now)
            cleanup_failed = await self._confirm_cleanup_expiry(expiry)
            raise ProviderStreamDeadlineExceeded(expiry, stream_cleanup_failed=cleanup_failed)
        # The decision is taken before the read starts: progress or terminal
        # evidence the late read records during its start turn cannot revive it.
        late_expiry = (
            (self.evidence(selected, now=now), self._terminal_observed) if remaining <= 0 else None
        )
        # Once an expiry is decided, terminal evidence recorded afterwards can
        # no longer let the read outlast that expiry or caller cancellation.
        decided_terminal = None if late_expiry is None else late_expiry[1]
        operation = asyncio.ensure_future(awaitable)
        interrupted = False
        try:
            if late_expiry is not None:
                # Closing an unstarted __anext__() would throw GeneratorExit into
                # the whole provider generator and run its async cleanup
                # synchronously. Start the read for one turn so the expiry below
                # cancels it and hands it to the iterator owner. The yield stays
                # inside this try so caller cancellation still retains the read.
                await asyncio.sleep(0)
            while True:
                now = self._loop.time()
                remaining = min(self._deadline_at(kind) - now for kind in selected)
                if late_expiry is not None or remaining <= 0:
                    if late_expiry is not None:
                        expiry, terminal_was_observed = late_expiry
                    else:
                        terminal_was_observed = self._terminal_observed
                        expiry = self.evidence(selected, now=now)
                    decided_terminal = terminal_was_observed
                    # A late read that finished in its start turn did not
                    # resist cancellation; only its result is discarded.
                    finished_unprompted = (
                        late_expiry is not None
                        and operation.done()
                        and not operation.cancelled()
                        and operation.exception() is None
                    )
                    late_expiry = None
                    interrupted = operation.cancel()
                    # Bundled semantic reads may join nested HTTP shutdown within
                    # a finite grace. Other deadline kinds keep immediate handoff;
                    # a real caller cancellation remains authoritative.
                    if (
                        semantic_cleanup_grace_s
                        and expiry.deadline_kind is ProviderDeadlineKind.SEMANTIC_IDLE
                    ):
                        await asyncio.wait((operation,), timeout=semantic_cleanup_grace_s)
                    else:
                        await asyncio.sleep(0)
                    accepted, accepted_result = _accepted_cancelled_result(
                        operation,
                        accept_cancelled_result,
                        terminal_was_observed=terminal_was_observed,
                    )
                    if accepted:
                        return cast("_T", accepted_result)
                    cleanup_failed = not operation.cancelled()
                    if operation.cancelled():
                        from cayu.providers._credential_boundary import (
                            provider_cancellation_failures,
                        )

                        try:
                            operation.result()
                        except asyncio.CancelledError as cancellation:
                            cleanup_failed = bool(provider_cancellation_failures(cancellation))
                    if not operation.done():
                        cleanup_failed = True
                    elif not operation.cancelled():
                        operation_failure = operation.exception()
                        if operation_failure is not None and _contains_process_control(
                            operation_failure
                        ):
                            raise operation_failure
                        cleanup_failed = not finished_unprompted
                    self._await_ownership.retain(operation)
                    raise ProviderStreamDeadlineExceeded(
                        expiry,
                        stream_cleanup_failed=cleanup_failed,
                    )

                wakeup: asyncio.Future[None] = self._loop.create_future()
                # With every selected clock unset nothing wakes the wait but the
                # read itself, or an observation that re-arms it.
                wakeup_handle = (
                    None
                    if math.isinf(remaining)
                    else self._loop.call_later(remaining, _wake_deadline_waiter, wakeup)
                )
                try:
                    await asyncio.wait(
                        (operation, wakeup),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    if wakeup_handle is not None:
                        wakeup_handle.cancel()
                    wakeup.cancel()

                now = self._loop.time()
                expired = any(now >= self._deadline_at(kind) for kind in selected)
                if operation.done():
                    if operation.cancelled():
                        return operation.result()
                    operation_failure = operation.exception()
                    if operation_failure is not None:
                        raise operation_failure
                    if expired:
                        accepted, accepted_result = _accepted_cancelled_result(
                            operation,
                            accept_cancelled_result,
                            terminal_was_observed=self._terminal_observed,
                        )
                        if accepted:
                            return cast("_T", accepted_result)
                        raise ProviderStreamDeadlineExceeded(self.evidence(selected, now=now))
                    return operation.result()
                if expired:
                    # Re-enter through the common expiry path so cancellation
                    # settlement and evidence precedence have one owner.
                    continue
                # An observed transport/protocol transition may have extended an
                # idle clock while the read itself remained pending. Re-arm the
                # wakeup against the controller's current deadlines.
        except ProviderStreamDeadlineExceeded as expiry_failure:
            # Expiry already cancelled and retained the provider read. Do not
            # inject a second cancellation while it is settling cooperatively.
            self._await_ownership.retain(operation)
            if interrupted and on_interrupted is not None:
                on_interrupted(operation)
            if await self._confirm_cleanup_expiry(expiry_failure.evidence):
                raise ProviderStreamDeadlineExceeded(
                    expiry_failure.evidence, stream_cleanup_failed=True
                ) from None
            raise
        except BaseException as failure:
            terminal_was_observed = (
                self._terminal_observed if decided_terminal is None else decided_terminal
            )
            if not operation.done() and not interrupted:
                interrupted = operation.cancel()
            if isinstance(failure, asyncio.CancelledError):
                # Let every cooperative read settle before its owner closes the
                # iterator. Bundled parsers may also preserve a terminal frame;
                # opaque reads never gain permission to resume caller work.
                try:
                    # Nested HTTP shutdown can take more than one loop turn.
                    # Only an already accepted bundled terminal gets the same
                    # bounded settlement grace used by semantic expiry.
                    if (
                        semantic_cleanup_grace_s
                        and terminal_was_observed
                        and accept_cancelled_result is not None
                    ):
                        await asyncio.wait((operation,), timeout=semantic_cleanup_grace_s)
                    else:
                        await asyncio.sleep(0)
                except BaseException:
                    self._await_ownership.retain(operation)
                    if interrupted and on_interrupted is not None:
                        on_interrupted(operation)
                    raise
                accepted, accepted_result = _accepted_cancelled_result(
                    operation,
                    accept_cancelled_result,
                    terminal_was_observed=terminal_was_observed,
                )
                if accepted:
                    return cast("_T", accepted_result)
            self._await_ownership.retain(operation)
            if (
                interrupted
                and isinstance(failure, asyncio.CancelledError)
                and on_interrupted is not None
            ):
                on_interrupted(operation)
            raise


def _clock_deadline(started_at: float, timeout_s: float | None) -> float:
    return math.inf if timeout_s is None else started_at + timeout_s


def _accepted_cancelled_result(
    operation: asyncio.Future[_T],
    accept_result: Callable[[_T], bool] | None,
    *,
    terminal_was_observed: bool,
) -> tuple[bool, _T | None]:
    """Accept only a trusted result for terminal evidence seen before cancellation."""

    if (
        accept_result is None
        or not terminal_was_observed
        or not operation.done()
        or operation.cancelled()
    ):
        return False, None
    operation_failure = operation.exception()
    if operation_failure is not None:
        if _contains_process_control(operation_failure):
            raise operation_failure
        return False, None
    result = operation.result()
    return (True, result) if accept_result(result) else (False, None)


def _contains_process_control(exc: BaseException) -> bool:
    pending = [exc]
    while pending:
        current = pending.pop()
        if isinstance(current, (GeneratorExit, KeyboardInterrupt, SystemExit)):
            return True
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
    return False


def current_provider_deadline_admission() -> ProviderStreamDeadlineAdmission | None:
    return _CURRENT_PROVIDER_DEADLINE_ADMISSION.get()


def bind_provider_deadline_admission(
    admission: ProviderStreamDeadlineAdmission,
) -> Token[ProviderStreamDeadlineAdmission | None]:
    if type(admission) is not ProviderStreamDeadlineAdmission:
        raise TypeError("admission must be ProviderStreamDeadlineAdmission.")
    return _CURRENT_PROVIDER_DEADLINE_ADMISSION.set(admission)


def reset_provider_deadline_admission(
    token: Token[ProviderStreamDeadlineAdmission | None],
) -> None:
    _CURRENT_PROVIDER_DEADLINE_ADMISSION.reset(token)


def current_provider_deadline_controller() -> ProviderStreamDeadlineController | None:
    return _CURRENT_PROVIDER_DEADLINE_CONTROLLER.get()


def bind_provider_deadline_controller(
    controller: ProviderStreamDeadlineController,
) -> Token[ProviderStreamDeadlineController | None]:
    if type(controller) is not ProviderStreamDeadlineController:
        raise TypeError("controller must be ProviderStreamDeadlineController.")
    return _CURRENT_PROVIDER_DEADLINE_CONTROLLER.set(controller)


def reset_provider_deadline_controller(
    token: Token[ProviderStreamDeadlineController | None],
) -> None:
    _CURRENT_PROVIDER_DEADLINE_CONTROLLER.reset(token)


def observe_provider_semantic_progress(kind: ProviderProgressKind) -> None:
    controller = current_provider_deadline_controller()
    if controller is not None:
        controller.observe_semantic(kind)


__all__ = [
    "DEFAULT_TRANSPORT_IDLE_TIMEOUT_SECONDS",
    "PROVIDER_SDK_CONNECT_TIMEOUT_SECONDS",
    "PROVIDER_SDK_DEFAULT_TIMEOUT_SECONDS",
    "ProviderDeadlineKind",
    "ProviderProgressKind",
    "ProviderStreamDeadlineAdmission",
    "ProviderStreamDeadlineController",
    "ProviderStreamDeadlineEvidence",
    "ProviderStreamDeadlineExceeded",
    "ProviderStreamDeadlines",
    "bind_provider_deadline_admission",
    "bind_provider_deadline_controller",
    "current_provider_deadline_admission",
    "current_provider_deadline_controller",
    "observe_provider_semantic_progress",
    "reset_provider_deadline_admission",
    "reset_provider_deadline_controller",
]
