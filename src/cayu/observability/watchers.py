from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    TypeAdapter,
    field_validator,
)

from cayu._task_wait import await_shielded_task_outcome, run_thread_to_completion
from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    require_durable_nonblank,
    require_positive_timedelta_seconds,
)
from cayu._validation import (
    require_durable_clean_nonblank as require_clean_nonblank,
)
from cayu.runtime._diagnostics import exception_diagnostic
from cayu.sessions.event_queries import EventOrder, EventQuery, copy_event_query
from cayu.sessions.records import EventRecord
from cayu.vaults import SecretRedactor

if TYPE_CHECKING:
    from cayu.applications import CayuApp

EVENT_WATCHER_QUERY_PAGE_LIMIT = 5000


class EventWatcherDeliveryStatus(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    DEAD_LETTERED = "dead_lettered"
    LEASED = "leased"
    LEASE_LOST = "lease_lost"
    PUBLICATION_FAILED = "publication_failed"


# The one rule for progress: a delivery that ended so moved the watcher's cursor past its
# event. Any other ending leaves the event to be delivered again.
SETTLED_DELIVERY_STATUSES = frozenset(
    {EventWatcherDeliveryStatus.SUCCEEDED, EventWatcherDeliveryStatus.DEAD_LETTERED}
)


class EventWatcherQuery(BaseModel):
    """One query that a watcher is known by, and since when.

    Two versions of an application that run side by side can give one watcher name
    different queries, and storage retention goes by each.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    # As ``event_watcher_query_document`` writes it. A newer version may have written a
    # filter that this one doesn't know, so it isn't an ``EventQuery`` here.
    query: dict[str, Any]
    registered_at: AwareDatetime
    # Set when a person asked to forget it. It protects as before until they confirm with
    # the mark, and a process that still uses the query registers it anew in the meantime.
    forget_mark: str | None = None
    forget_asked_at: AwareDatetime | None = None

    @property
    def query_id(self) -> str:
        """A short name for the query, the same in every process."""

        text = json.dumps(self.query, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()[:12]


class EventWatcherState(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    watcher_name: str
    cursor_sequence: StrictInt = Field(default=0, ge=0, le=MAX_DURABLE_JSON_INTEGER)
    pending_event_id: str | None = None
    pending_event_sequence: StrictInt | None = Field(
        default=None, ge=1, le=MAX_DURABLE_JSON_INTEGER
    )
    pending_attempt: StrictInt = Field(default=0, ge=0, le=MAX_DURABLE_JSON_INTEGER)
    pending_claim_id: str | None = None
    delivery_status: EventWatcherDeliveryStatus | None = None
    lease_expires_at: datetime | None = None
    last_error: str | None = None
    dead_lettered_count: StrictInt = Field(default=0, ge=0, le=MAX_DURABLE_JSON_INTEGER)
    # What storage retention goes by. ``None`` when no query was registered.
    queries: tuple[EventWatcherQuery, ...] | None = None
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("watcher_name", "pending_event_id", "pending_claim_id", "last_error")
    @classmethod
    def validate_optional_clean_strings(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        if info.field_name == "last_error":
            return require_durable_nonblank(value, "last_error")
        return require_clean_nonblank(value, info.field_name)

    @field_validator("lease_expires_at", "updated_at")
    @classmethod
    def normalize_timestamp(cls, value: datetime | None, info) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{info.field_name} must be timezone-aware.")
        return value.astimezone(UTC)


class EventWatcherClaim(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    watcher_name: str
    event_id: str
    event_sequence: StrictInt = Field(ge=1, le=MAX_DURABLE_JSON_INTEGER)
    attempt: StrictInt = Field(ge=1, le=MAX_DURABLE_JSON_INTEGER)
    claim_id: str = Field(default_factory=lambda: str(uuid4()))
    lease_expires_at: datetime

    @field_validator("watcher_name", "event_id", "claim_id")
    @classmethod
    def validate_clean_strings(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("lease_expires_at")
    @classmethod
    def normalize_lease_expires_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("lease_expires_at must be timezone-aware.")
        return value.astimezone(UTC)


class EventWatcherDelivery(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    watcher_name: str
    event_id: str
    event_sequence: StrictInt = Field(ge=1, le=MAX_DURABLE_JSON_INTEGER)
    status: EventWatcherDeliveryStatus
    attempt: StrictInt = Field(ge=1, le=MAX_DURABLE_JSON_INTEGER)
    cursor_sequence: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    error: str | None = None

    @field_validator("watcher_name", "event_id", "error")
    @classmethod
    def validate_optional_clean_strings(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        if info.field_name == "error":
            return require_durable_nonblank(value, "error")
        return require_clean_nonblank(value, info.field_name)


class EventWatcherDeadLetter(BaseModel):
    """A durable record of one event that exhausted its delivery attempts.

    Persisting these (rather than only bumping a counter and overwriting a single
    ``last_error`` on the watcher state) keeps every dead-lettered event
    individually inspectable and replayable: the durable event log remains the
    source of truth, and ``event_sequence`` + ``event_id`` point back at the exact
    event a handler can be re-dispatched against.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    watcher_name: str
    event_id: str
    event_sequence: StrictInt = Field(ge=1, le=MAX_DURABLE_JSON_INTEGER)
    attempts: StrictInt = Field(ge=1, le=MAX_DURABLE_JSON_INTEGER)
    error: str
    dead_lettered_at: datetime
    resolved_at: datetime | None = None

    @field_validator("watcher_name", "event_id")
    @classmethod
    def validate_clean_strings(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("error")
    @classmethod
    def validate_error(cls, value: str) -> str:
        return require_durable_nonblank(value, "error")

    @field_validator("dead_lettered_at", "resolved_at")
    @classmethod
    def normalize_timestamp(cls, value: datetime | None, info) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{info.field_name} must be timezone-aware.")
        return value.astimezone(UTC)


class EventWatcherContext(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    watcher_name: str
    record: EventRecord
    attempt: StrictInt = Field(ge=1, le=MAX_DURABLE_JSON_INTEGER)

    @field_validator("watcher_name")
    @classmethod
    def validate_watcher_name(cls, value: str) -> str:
        return require_clean_nonblank(value, "watcher_name")

    @field_validator("record")
    @classmethod
    def copy_record(cls, value: EventRecord) -> EventRecord:
        return copy_event_watcher_record(value)


EventWatcherHandler = Callable[[EventWatcherContext], Awaitable[None] | None]


@dataclass(frozen=True)
class EventWatcher:
    """Trusted app-code handler for durable runtime events."""

    name: str
    query: EventQuery
    handler: EventWatcherHandler
    max_attempts: int = 3
    batch_size: int = 100
    lease_seconds: float = 300.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", require_clean_nonblank(self.name, "name"))
        if not callable(self.handler):
            raise TypeError("handler must be callable.")
        query = copy_event_query(self.query)
        if query.after_sequence is not None:
            raise ValueError("EventWatcher query must not set after_sequence.")
        object.__setattr__(self, "query", query)
        if type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError("max_attempts must be an integer greater than or equal to 1.")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be an integer greater than or equal to 1.")
        object.__setattr__(
            self,
            "lease_seconds",
            require_positive_timedelta_seconds(self.lease_seconds, "lease_seconds"),
        )


class EventWatcherRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    watcher_name: str
    deliveries: list[EventWatcherDelivery] = Field(default_factory=list)
    blocked_by_active_lease: bool = False
    error: str | None = None

    @field_validator("watcher_name")
    @classmethod
    def validate_watcher_name(cls, value: str) -> str:
        return require_clean_nonblank(value, "watcher_name")

    @field_validator("deliveries")
    @classmethod
    def copy_deliveries(
        cls,
        value: list[EventWatcherDelivery],
    ) -> list[EventWatcherDelivery]:
        if type(value) is not list:
            raise TypeError("deliveries must be a list.")
        return [
            delivery.model_copy(deep=True)
            if type(delivery) is EventWatcherDelivery
            else EventWatcherDelivery.model_validate(delivery)
            for delivery in value
        ]


class EventWatcherIdleReason(StrEnum):
    """Why ``run_event_watchers_until_idle`` stopped delivering to a watcher."""

    # A read after the call's last delivery found no event for the watcher.
    NOTHING_WAITING = "nothing_waiting"
    # Another process, or another call in this one, is delivering to the watcher.
    HELD_ELSEWHERE = "held_elsewhere"
    # A delivery, the watcher or a store failed; ``error`` says what.
    FAILED = "failed"
    # Events that arrived during the call, such as ones a handler of this watcher
    # appended, are left for the next call.
    LATER_EVENTS = "later_events"
    # ``stop`` was set or the application is closing; events may be waiting.
    STOPPED = "stopped"


class EventWatcherIdleResult(BaseModel):
    """What ``run_event_watchers_until_idle`` did for one watcher and why it stopped."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    watcher_name: str
    reason: EventWatcherIdleReason
    delivered: StrictInt = Field(default=0, ge=0)
    dead_lettered: StrictInt = Field(default=0, ge=0)
    error: str | None = None


class EventWatcherStore(ABC):
    """Durable delivery state for event watchers."""

    @abstractmethod
    async def load_state(self, watcher_name: str) -> EventWatcherState:
        """Load watcher cursor and pending attempt state."""

    async def register_watcher(self, watcher_name: str, query: EventQuery) -> None:
        """Add what the watcher waits for, so storage retention keeps its events' sessions.

        Runtime calls this before it reads events for a watcher whose ``load_state`` has no
        entry in ``queries`` that covers this query. ``with_event_watcher_query`` returns
        the entries to store. A new watcher starts at cursor 0; an existing one keeps its
        cursor and pending event. A store that Cayu's retention doesn't read has nothing
        to keep.
        """
        return None

    async def list_watchers(self) -> list[EventWatcherState]:
        """Return the state of every watcher the store knows, by name."""
        raise NotImplementedError("This event watcher store doesn't list its watchers.")

    async def forget_watcher(self, watcher_name: str) -> bool:
        """Remove a watcher that no longer runs, with its cursor and dead letters.

        Storage retention then stops keeping sessions for it. Returns False when the store
        doesn't know it. Raises :class:`ValueError` while the watcher delivers an event. One
        that runs afterwards, or still does, starts again from the first event.
        """
        raise NotImplementedError("This event watcher store doesn't forget watchers.")

    async def forget_watcher_query(
        self, watcher_name: str, query_id: str, *, confirm: str | None = None
    ) -> EventWatcherQuery | None:
        """Remove one of a watcher's queries (``EventWatcherQuery.query_id``), in two calls.

        Several versions of an application can share one query. So the first call only marks
        it and returns it with its ``forget_mark``: it still protects its events, and the next
        pass of each process that uses it registers it again. Asking once more changes
        nothing and returns the same mark. Once every version in use has had a pass that
        began after the mark, wasn't stopped and reported no error, a call with that mark as
        ``confirm`` removes what was marked and keeps what was registered since.

        Returns ``None`` when the store doesn't know the query or the mark. Confirming raises
        :class:`ValueError` while the watcher delivers an event, unless the query was
        registered again: the pass that delivers may have begun before the mark.
        """
        raise NotImplementedError("This event watcher store doesn't forget a watcher's query.")

    @abstractmethod
    async def claim_event(
        self,
        *,
        watcher_name: str,
        record: EventRecord,
        lease_seconds: float,
        max_attempts: int = 3,
        read_after: int = 0,
        releases: int | None = None,
    ) -> EventWatcherClaim | EventWatcherDelivery | None:
        """Claim one event for at-least-once processing.

        Returns ``None`` when another live claim owns the watcher or the cursor
        already passed the event. Returns a dead-letter delivery when reclaim
        exhausts the maximum; no handler may run for that result.

        ``read_after`` is the cursor after which the caller read the event. A cursor that is
        behind it belongs to a watcher that was forgotten since: it starts from the first
        event, so the store returns ``None`` instead of skipping what comes before this one.

        ``releases`` is the sequence of a later event that waits for a retry. The query
        matches this one too, since it was changed, so the claim takes its place and the later
        event comes again in its order, its attempts counted anew.

        An event that already has a dead letter under this name isn't delivered again: the
        cursor moves past it and the store returns ``None``.
        """

    async def settle_pending_event(
        self,
        watcher_name: str,
        *,
        event_id: str,
        event_sequence: int,
        reason: EventWatcherSettleReason,
        untouched_seconds: float = 0,
        move_cursor: bool = False,
    ) -> EventWatcherDelivery | None:
        """Dead-letter a pending event that this watcher can't deliver any more.

        Runtime calls this when the session store no longer has the event, or the watcher's
        query no longer matches it. Later events then go on. The cursor stays, because a
        changed query can match events before this one, unless ``move_cursor`` says that
        there are none: then it moves to the event. ``None`` when a live claim holds the
        event, when it is no longer the pending one, or when its state changed within
        ``untouched_seconds``: a version with another query may still be retrying it.
        """
        raise NotImplementedError("This event watcher store can't settle a pending event.")

    async def renew_claim(
        self, claim: EventWatcherClaim, *, lease_seconds: float
    ) -> EventWatcherClaim:
        """Renew a live exact claim under authoritative store time.

        Custom stores must implement this before Runtime dispatches a handler.
        Expired or replaced claims raise EventWatcherLeaseLost.
        """
        raise NotImplementedError("Event watcher lease renewal is required by this store contract.")

    @abstractmethod
    async def mark_success(self, claim: EventWatcherClaim) -> EventWatcherDelivery:
        """Mark a claimed event handled and advance the watcher cursor."""

    @abstractmethod
    async def mark_failure(
        self,
        claim: EventWatcherClaim,
        *,
        error: str,
        max_attempts: int,
    ) -> EventWatcherDelivery:
        """Mark a claimed event failed or dead-lettered.

        When the final attempt is exhausted the store also persists a durable
        :class:`EventWatcherDeadLetter` record for the event (see
        :meth:`list_dead_letters`) so it can be inspected and replayed later.
        """

    async def list_dead_letters(
        self,
        watcher_name: str,
        *,
        include_resolved: bool = False,
        limit: int = 100,
    ) -> list[EventWatcherDeadLetter]:
        """Return persisted dead-letter records for a watcher, oldest first.

        Unresolved records are returned by default; pass ``include_resolved`` to
        also surface ones already marked handled via :meth:`resolve_dead_letter`.
        """
        raise NotImplementedError("Event watcher dead letters are not supported by this store.")

    async def resolve_dead_letter(
        self,
        watcher_name: str,
        event_sequence: int,
    ) -> EventWatcherDeadLetter:
        """Mark a dead-letter record handled (e.g. after a successful replay).

        Raises :class:`ValueError` when no such record exists for the watcher.
        """
        raise NotImplementedError("Event watcher dead letters are not supported by this store.")


class EventWatcherLeaseLost(ValueError):
    """The store can no longer authorize this watcher delivery claim."""


class EventWatcherSettlement(BaseModel):
    """Immutable receipt for one exact handler acknowledgement."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim: EventWatcherClaim
    operation: Literal["success", "failure"]
    error: str | None = None
    max_attempts: StrictInt | None = None
    delivery: EventWatcherDelivery


def replay_event_watcher_settlement(
    receipt: EventWatcherSettlement,
    claim: EventWatcherClaim,
    *,
    error: str | None,
    max_attempts: int | None,
) -> EventWatcherDelivery:
    if (
        receipt.claim.model_dump(exclude={"lease_expires_at"})
        != claim.model_dump(exclude={"lease_expires_at"})
        or receipt.operation != ("success" if error is None else "failure")
        or receipt.error != error
        or receipt.max_attempts != max_attempts
    ):
        raise EventWatcherLeaseLost("Watcher acknowledgement conflicts with its durable receipt.")
    return receipt.delivery.model_copy(deep=True)


@dataclass(frozen=True)
class EventWatcherTransition:
    state: EventWatcherState
    outcome: EventWatcherClaim | EventWatcherDelivery | None
    dead_letter: EventWatcherDeadLetter | None = None


def claim_event_watcher_transition(
    state: EventWatcherState,
    record: EventRecord,
    *,
    now: datetime,
    lease_seconds: float,
    max_attempts: int,
    read_after: int = 0,
    releases: int | None = None,
    settled: bool = False,
) -> EventWatcherTransition:
    """Apply admission/exhaustion under the adapter's transaction and clock."""

    max_attempts = _validate_max_attempts(max_attempts)
    lease_seconds = require_positive_timedelta_seconds(
        lease_seconds, "lease_seconds", relative_to=now
    )
    if state.cursor_sequence < read_after or state.cursor_sequence >= record.sequence:
        return EventWatcherTransition(state, None)
    if _lease_is_live(state, now):
        return EventWatcherTransition(state, None)
    waiting = state.pending_event_sequence
    if settled and (waiting is None or record.sequence < waiting):
        return EventWatcherTransition(
            state.model_copy(update={"cursor_sequence": record.sequence}), None
        )
    pending = state.pending_event_id is not None
    if waiting is not None and waiting == releases and record.sequence < waiting:
        pending = False
    if pending and (
        state.pending_event_id != record.event.id or state.pending_event_sequence != record.sequence
    ):
        raise EventWatcherLeaseLost("An earlier pending watcher event must settle first.")
    if pending and state.pending_attempt >= max_attempts:
        return _dead_letter_pending_transition(
            state,
            now=now,
            error="Event watcher attempt limit exhausted before durable handler acknowledgement.",
        )
    claim = EventWatcherClaim(
        watcher_name=state.watcher_name,
        event_id=record.event.id,
        event_sequence=record.sequence,
        attempt=state.pending_attempt + 1 if pending else 1,
        lease_expires_at=now + timedelta(seconds=lease_seconds),
    )
    return EventWatcherTransition(
        state.model_copy(
            update={
                "pending_event_id": claim.event_id,
                "pending_event_sequence": claim.event_sequence,
                "pending_attempt": claim.attempt,
                "pending_claim_id": claim.claim_id,
                "delivery_status": EventWatcherDeliveryStatus.LEASED,
                "lease_expires_at": claim.lease_expires_at,
                "last_error": None,
                "updated_at": now,
            },
            deep=True,
        ),
        claim,
    )


#: Why a pending event can't be delivered any more.
EventWatcherSettleReason = Literal["deleted", "query changed"]
_SETTLE_ERRORS: dict[EventWatcherSettleReason, str] = {
    "deleted": "The event was deleted, with its session, before it was delivered.",
    "query changed": "The watcher's query was changed and no longer matches this event.",
}


def settle_pending_event_transition(
    state: EventWatcherState,
    *,
    event_id: str,
    event_sequence: int,
    reason: EventWatcherSettleReason,
    untouched_seconds: float,
    move_cursor: bool,
    now: datetime,
) -> EventWatcherTransition:
    """Dead-letter a pending event without a delivery, under the adapter's transaction."""

    if (
        state.pending_event_id != event_id
        or state.pending_event_sequence != event_sequence
        or _lease_is_live(state, now)
        or (untouched_seconds and state.updated_at + timedelta(seconds=untouched_seconds) > now)
    ):
        return EventWatcherTransition(state, None)
    error = _SETTLE_ERRORS[reason]
    if state.last_error is not None:
        error = _clean_error(f"{error} The last attempt failed: {state.last_error}")
    cursor = None if move_cursor else state.cursor_sequence
    return _dead_letter_pending_transition(state, now=now, error=error, cursor=cursor)


def _lease_is_live(state: EventWatcherState, now: datetime) -> bool:
    return (
        state.delivery_status is EventWatcherDeliveryStatus.LEASED
        and state.lease_expires_at is not None
        and state.lease_expires_at > now
    )


def _dead_letter_pending_transition(
    state: EventWatcherState, *, now: datetime, error: str, cursor: int | None = None
) -> EventWatcherTransition:
    """Dead-letter the pending event without another delivery.

    The cursor moves to the event, or to ``cursor`` when it is given.
    """

    assert state.pending_event_id is not None and state.pending_event_sequence is not None
    claim = EventWatcherClaim(
        watcher_name=state.watcher_name,
        event_id=state.pending_event_id,
        event_sequence=state.pending_event_sequence,
        attempt=state.pending_attempt,
        claim_id=state.pending_claim_id or str(uuid4()),
        lease_expires_at=state.lease_expires_at or now,
    )
    status = EventWatcherDeliveryStatus.DEAD_LETTERED
    updated = _terminal_watcher_state(
        state, claim, status=status, error=error, now=now, cursor=cursor
    )
    return EventWatcherTransition(
        updated,
        _delivery_from_claim(
            claim, status=status, cursor_sequence=updated.cursor_sequence, error=error
        ),
        _dead_letter_from_claim(claim, error=error, now=now),
    )


def renew_event_watcher_transition(
    state: EventWatcherState, claim: EventWatcherClaim, *, now: datetime, lease_seconds: float
) -> EventWatcherTransition:
    _matching_claim_state(state, claim, now=now)
    lease_seconds = require_positive_timedelta_seconds(
        lease_seconds, "lease_seconds", relative_to=now
    )
    assert state.lease_expires_at is not None
    expires = max(state.lease_expires_at, now + timedelta(seconds=lease_seconds))
    renewed = claim.model_copy(update={"lease_expires_at": expires}, deep=True)
    return EventWatcherTransition(
        state.model_copy(update={"lease_expires_at": expires, "updated_at": now}, deep=True),
        renewed,
    )


def settle_event_watcher_transition(
    state: EventWatcherState,
    claim: EventWatcherClaim,
    *,
    now: datetime,
    error: str | None,
    max_attempts: int | None,
) -> EventWatcherTransition:
    _matching_claim_state(state, claim, now=now)
    dead_letter = None
    if error is None:
        status = EventWatcherDeliveryStatus.SUCCEEDED
        updated = _terminal_watcher_state(state, claim, status=status, error=None, now=now)
    elif claim.attempt >= _validate_max_attempts(max_attempts):
        status = EventWatcherDeliveryStatus.DEAD_LETTERED
        updated = _terminal_watcher_state(state, claim, status=status, error=error, now=now)
        dead_letter = _dead_letter_from_claim(claim, error=error, now=now)
    else:
        status = EventWatcherDeliveryStatus.FAILED
        updated = state.model_copy(
            update={
                "delivery_status": status,
                "pending_claim_id": None,
                "lease_expires_at": None,
                "last_error": error,
                "updated_at": now,
            },
            deep=True,
        )
    return EventWatcherTransition(
        updated,
        _delivery_from_claim(
            claim, status=status, cursor_sequence=updated.cursor_sequence, error=error
        ),
        dead_letter,
    )


def _terminal_watcher_state(
    state: EventWatcherState,
    claim: EventWatcherClaim,
    *,
    status: EventWatcherDeliveryStatus,
    error: str | None,
    now: datetime,
    cursor: int | None = None,
) -> EventWatcherState:
    return state.model_copy(
        update={
            "cursor_sequence": claim.event_sequence if cursor is None else cursor,
            "pending_event_id": None,
            "pending_event_sequence": None,
            "pending_attempt": 0,
            "pending_claim_id": None,
            "delivery_status": status,
            "lease_expires_at": None,
            "last_error": error,
            "dead_lettered_count": state.dead_lettered_count
            + int(status is EventWatcherDeliveryStatus.DEAD_LETTERED),
            "updated_at": now,
        },
        deep=True,
    )


class InMemoryEventWatcherStore(EventWatcherStore):
    """In-process watcher state for tests, examples, and single-process apps."""

    def __init__(self, *, clock: Callable[[], datetime] | None = None) -> None:
        self._lock = asyncio.Lock()
        self._states: dict[str, EventWatcherState] = {}
        self._dead_letters: dict[str, dict[int, EventWatcherDeadLetter]] = {}
        self._clock = _clock_or_utc_now(clock)
        self._settlements: dict[tuple[str, str], EventWatcherSettlement] = {}

    async def load_state(self, watcher_name: str) -> EventWatcherState:
        watcher_name = require_clean_nonblank(watcher_name, "watcher_name")
        async with self._lock:
            state = self._states.get(watcher_name)
            if state is None:
                return EventWatcherState(watcher_name=watcher_name)
            return state.model_copy(deep=True)

    async def register_watcher(self, watcher_name: str, query: EventQuery) -> None:
        watcher_name = require_clean_nonblank(watcher_name, "watcher_name")
        async with self._lock:
            now = self._clock()
            state = self._states.get(watcher_name) or EventWatcherState(
                watcher_name=watcher_name, updated_at=now
            )
            queries = with_event_watcher_query(state.queries, query, now=now)
            if queries is not None:
                self._states[watcher_name] = state.model_copy(update={"queries": queries})

    async def list_watchers(self) -> list[EventWatcherState]:
        async with self._lock:
            return [state.model_copy(deep=True) for _, state in sorted(self._states.items())]

    async def forget_watcher(self, watcher_name: str) -> bool:
        watcher_name = require_clean_nonblank(watcher_name, "watcher_name")
        async with self._lock:
            state = self._states.get(watcher_name)
            if state is None:
                return False
            refuse_to_forget_a_delivery(state, now=self._clock())
            del self._states[watcher_name]
            self._dead_letters.pop(watcher_name, None)
            for key in [key for key in self._settlements if key[0] == watcher_name]:
                del self._settlements[key]
            return True

    async def forget_watcher_query(
        self, watcher_name: str, query_id: str, *, confirm: str | None = None
    ) -> EventWatcherQuery | None:
        watcher_name = require_clean_nonblank(watcher_name, "watcher_name")
        async with self._lock:
            state = self._states.get(watcher_name)
            if state is None:
                return None
            found = forget_event_watcher_query(state, query_id, confirm=confirm, now=self._clock())
            if found is None:
                return None
            self._states[watcher_name] = state.model_copy(update={"queries": found[0]})
            return found[1]

    async def claim_event(
        self,
        *,
        watcher_name: str,
        record: EventRecord,
        lease_seconds: float,
        max_attempts: int = 3,
        read_after: int = 0,
        releases: int | None = None,
    ) -> EventWatcherClaim | EventWatcherDelivery | None:
        watcher_name = require_clean_nonblank(watcher_name, "watcher_name")
        record = copy_event_watcher_record(record)
        max_attempts = _validate_max_attempts(max_attempts)
        transition = await self._transition(
            watcher_name,
            lambda state, now, settled: claim_event_watcher_transition(
                state,
                record,
                now=now,
                lease_seconds=lease_seconds,
                max_attempts=max_attempts,
                read_after=read_after,
                releases=releases,
                settled=settled,
            ),
            sequence=record.sequence,
        )
        return transition.outcome

    async def settle_pending_event(
        self,
        watcher_name: str,
        *,
        event_id: str,
        event_sequence: int,
        reason: EventWatcherSettleReason,
        untouched_seconds: float = 0,
        move_cursor: bool = False,
    ) -> EventWatcherDelivery | None:
        watcher_name = require_clean_nonblank(watcher_name, "watcher_name")
        transition = await self._transition(
            watcher_name,
            lambda state, now, _settled: settle_pending_event_transition(
                state,
                event_id=event_id,
                event_sequence=event_sequence,
                reason=reason,
                untouched_seconds=untouched_seconds,
                move_cursor=move_cursor,
                now=now,
            ),
        )
        assert not isinstance(transition.outcome, EventWatcherClaim)
        return transition.outcome

    async def _transition(
        self,
        watcher_name: str,
        step: Callable[[EventWatcherState, datetime, bool], EventWatcherTransition],
        *,
        sequence: int | None = None,
    ) -> EventWatcherTransition:
        """Apply ``step``. It is told whether the event ``sequence`` has a dead letter, which
        is looked up only when the watcher ever had one."""

        async with self._lock:
            now = self._clock()
            state = self._states.get(watcher_name)
            if state is None:
                state = EventWatcherState(watcher_name=watcher_name, updated_at=now)
            settled = sequence in self._dead_letters.get(watcher_name, {})
            transition = step(state, max(now, state.updated_at), settled)
            self._states[watcher_name] = transition.state
            letter = transition.dead_letter
            if letter is not None:
                self._dead_letters.setdefault(watcher_name, {})[letter.event_sequence] = letter
            return transition

    async def renew_claim(
        self, claim: EventWatcherClaim, *, lease_seconds: float
    ) -> EventWatcherClaim:
        claim = copy_event_watcher_claim(claim)
        async with self._lock:
            state = self._states.get(claim.watcher_name)
            if state is None:
                raise EventWatcherLeaseLost("Watcher claim not found.")
            transition = renew_event_watcher_transition(
                state, claim, now=max(self._clock(), state.updated_at), lease_seconds=lease_seconds
            )
            self._states[claim.watcher_name] = transition.state
            assert isinstance(transition.outcome, EventWatcherClaim)
            return transition.outcome

    async def mark_success(self, claim: EventWatcherClaim) -> EventWatcherDelivery:
        return await self._settle(claim, error=None, max_attempts=None)

    async def mark_failure(
        self,
        claim: EventWatcherClaim,
        *,
        error: str,
        max_attempts: int,
    ) -> EventWatcherDelivery:
        return await self._settle(
            claim, error=_clean_error(error), max_attempts=_validate_max_attempts(max_attempts)
        )

    async def _settle(
        self,
        claim: EventWatcherClaim,
        *,
        error: str | None,
        max_attempts: int | None,
    ) -> EventWatcherDelivery:
        claim = copy_event_watcher_claim(claim)
        key = (claim.watcher_name, claim.claim_id)
        async with self._lock:
            receipt = self._settlements.get(key)
            if receipt is not None:
                return replay_event_watcher_settlement(
                    receipt, claim, error=error, max_attempts=max_attempts
                )
            state = self._states.get(claim.watcher_name)
            if state is None:
                raise EventWatcherLeaseLost("Watcher claim not found.")
            transition = settle_event_watcher_transition(
                state,
                claim,
                now=max(self._clock(), state.updated_at),
                error=error,
                max_attempts=max_attempts,
            )
            assert isinstance(transition.outcome, EventWatcherDelivery)
            receipt = EventWatcherSettlement(
                claim=claim,
                operation="success" if error is None else "failure",
                error=error,
                max_attempts=max_attempts,
                delivery=transition.outcome,
            )
            self._states[claim.watcher_name] = transition.state
            if transition.dead_letter is not None:
                self._dead_letters.setdefault(claim.watcher_name, {})[claim.event_sequence] = (
                    transition.dead_letter
                )
            self._settlements[key] = receipt
            return transition.outcome.model_copy(deep=True)

    async def list_dead_letters(
        self,
        watcher_name: str,
        *,
        include_resolved: bool = False,
        limit: int = 100,
    ) -> list[EventWatcherDeadLetter]:
        watcher_name = require_clean_nonblank(watcher_name, "watcher_name")
        limit = _validate_dead_letter_limit(limit)
        async with self._lock:
            records = self._dead_letters.get(watcher_name, {})
            selected = [
                record.model_copy(deep=True)
                for _, record in sorted(records.items())
                if include_resolved or record.resolved_at is None
            ]
            return selected[:limit]

    async def resolve_dead_letter(
        self,
        watcher_name: str,
        event_sequence: int,
    ) -> EventWatcherDeadLetter:
        watcher_name = require_clean_nonblank(watcher_name, "watcher_name")
        event_sequence = _validate_event_sequence(event_sequence)
        now = self._clock()
        async with self._lock:
            record = self._dead_letters.get(watcher_name, {}).get(event_sequence)
            if record is None:
                raise ValueError(
                    f"No dead-letter record for watcher {watcher_name!r} "
                    f"at sequence {event_sequence}."
                )
            resolved = record.model_copy(
                update={"resolved_at": record.resolved_at or now},
                deep=True,
            )
            self._dead_letters[watcher_name][event_sequence] = resolved
            return resolved.model_copy(deep=True)


async def run_event_watcher_handler(
    watcher: EventWatcher,
    context: EventWatcherContext,
) -> None:
    if inspect.iscoroutinefunction(watcher.handler) or inspect.iscoroutinefunction(
        type(watcher.handler).__call__
    ):
        result = watcher.handler(context)
    else:
        work = asyncio.create_task(run_thread_to_completion(watcher.handler, context))
        outcome = await await_shielded_task_outcome(work)
        if outcome.cancellation is not None:
            raise outcome.cancellation
        if outcome.error is not None:
            raise outcome.error
        result = outcome.result
    if inspect.isawaitable(result):
        await result


def event_query_after_cursor(
    query: EventQuery,
    cursor_sequence: int,
    *,
    limit: int = 1,
) -> EventQuery:
    query = copy_event_query(query)
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be an integer greater than or equal to 1.")
    return copy_event_query(
        query,
        update={
            "after_sequence": cursor_sequence,
            "limit": min(limit, EVENT_WATCHER_QUERY_PAGE_LIMIT),
            "order_by": EventOrder.SEQUENCE_ASC,
        },
    )


def event_watcher_query_document(query: EventQuery) -> dict[str, Any]:
    """What the watcher waits for, in one spelling. How it reads a page isn't part of it."""

    return copy_event_query(query).model_dump(
        mode="json", exclude_defaults=True, exclude={"limit", "order_by"}
    )


def event_watcher_query(known: EventWatcherQuery) -> EventQuery | None:
    """A registered query, or ``None`` for one with a filter that only a newer version knows."""

    try:
        return EventQuery.model_validate_json(json.dumps(known.query))
    except ValueError:
        return None


def with_event_watcher_query(
    queries: tuple[EventWatcherQuery, ...] | None, query: EventQuery, *, now: datetime
) -> tuple[EventWatcherQuery, ...] | None:
    """The queries with this one added, or ``None`` when one of them covers it already.

    Queries that differ only in how far back or ahead they look become one that looks as
    far as both. Otherwise a watcher whose ``since`` is the time its process started would
    add one with every start.
    """
    document = event_watcher_query_document(query)
    filters, window = _split_window(document)
    others: list[EventWatcherQuery] = []
    for known in queries or ():
        known_filters, known_window = _split_window(known.query)
        # One that a person asked to forget will go, so it covers nothing.
        if known_filters != filters or known.forget_mark is not None:
            others.append(known)
            continue
        both = _widest_window(known_window, window)
        if both == known_window:
            return None
        window = both
    return (*others, EventWatcherQuery(query={**filters, **window}, registered_at=now))


def forget_event_watcher_query(
    state: EventWatcherState, query_id: str, *, confirm: str | None, now: datetime
) -> tuple[tuple[EventWatcherQuery, ...], EventWatcherQuery] | None:
    """The queries with this one marked to go, or without it when ``confirm`` is its mark,
    and the query itself. ``None`` when it, or that mark, isn't there.

    Versions of an application can share one entry, and which of them still run isn't
    known. Once it is marked, the next pass of each that does registers its query again,
    so removing the marked one takes nothing from them.
    """
    known = state.queries or ()
    marked = next((q for q in known if q.query_id == query_id and q.forget_mark), None)
    if confirm is None:
        if marked is not None:  # Asked before: the same mark, however often it is asked.
            return known, marked
        named = next((q for q in known if q.query_id == query_id), None)
        if named is None:
            return None
        asked = named.model_copy(update={"forget_mark": uuid4().hex[:12], "forget_asked_at": now})
        return tuple(asked if q is named else q for q in known), asked
    if marked is None or marked.forget_mark != confirm:
        return None
    if not any(q.forget_mark is None and _covers(q.query, marked.query) for q in known):
        # The pass that delivers may have begun before the mark, and registers after it.
        refuse_to_forget_a_delivery(state, now=now)
    return tuple(q for q in known if q is not marked), marked


def refuse_to_forget_a_delivery(state: EventWatcherState, *, now: datetime) -> None:
    if (
        state.delivery_status is EventWatcherDeliveryStatus.LEASED
        and state.lease_expires_at is not None
        and state.lease_expires_at > now
    ):
        raise ValueError(
            f"Event watcher {state.watcher_name!r} is delivering an event. Stop the process "
            "that runs it first."
        )


_WINDOW_STARTS = frozenset({"since"})
_WINDOW_ENDS = frozenset({"until", "before_sequence"})


def _split_window(document: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    window = _WINDOW_STARTS | _WINDOW_ENDS
    return (
        {name: value for name, value in document.items() if name not in window},
        {name: value for name, value in document.items() if name in window},
    )


def _covers(known: dict[str, Any], query: dict[str, Any]) -> bool:
    known_filters, known_window = _split_window(known)
    filters, window = _split_window(query)
    return known_filters == filters and _widest_window(known_window, window) == known_window


def _widest_window(one: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    # A bound that one of them doesn't have is open.
    def at(name: str) -> Callable[[dict[str, Any]], Any]:
        if name == "before_sequence":
            return lambda window: window[name]
        return lambda window: datetime.fromisoformat(window[name])

    return {
        name: (min if name in _WINDOW_STARTS else max)((one, other), key=at(name))[name]
        for name in one
        if name in other
    }


def dump_event_watcher_queries(queries: tuple[EventWatcherQuery, ...]) -> str:
    return _EVENT_WATCHER_QUERIES.dump_json(queries, exclude_none=True).decode()


def load_event_watcher_queries(stored: str | None) -> tuple[EventWatcherQuery, ...] | None:
    return None if stored is None else _EVENT_WATCHER_QUERIES.validate_json(stored)


_EVENT_WATCHER_QUERIES = TypeAdapter(tuple[EventWatcherQuery, ...])


def copy_event_watcher_record(record: EventRecord) -> EventRecord:
    if type(record) is not EventRecord:
        raise TypeError("record must be an EventRecord.")
    return EventRecord(sequence=record.sequence, event=record.event)


def copy_event_watcher_state(state: EventWatcherState) -> EventWatcherState:
    if type(state) is not EventWatcherState:
        raise TypeError("state must be an EventWatcherState.")
    return EventWatcherState.model_validate(state.model_dump(mode="python"))


def copy_event_watcher_claim(claim: EventWatcherClaim) -> EventWatcherClaim:
    if type(claim) is not EventWatcherClaim:
        raise TypeError("claim must be an EventWatcherClaim.")
    return EventWatcherClaim.model_validate(claim.model_dump(mode="python"))


def copy_event_watcher_delivery(delivery: EventWatcherDelivery) -> EventWatcherDelivery:
    if type(delivery) is not EventWatcherDelivery:
        raise TypeError("delivery must be an EventWatcherDelivery.")
    return EventWatcherDelivery.model_validate(delivery.model_dump(mode="python"))


def copy_event_watcher_dead_letter(
    dead_letter: EventWatcherDeadLetter,
) -> EventWatcherDeadLetter:
    if type(dead_letter) is not EventWatcherDeadLetter:
        raise TypeError("dead_letter must be an EventWatcherDeadLetter.")
    return EventWatcherDeadLetter.model_validate(dead_letter.model_dump(mode="python"))


def event_watcher_error_payload(
    error: BaseException,
    *,
    redactor: SecretRedactor | None = None,
) -> str:
    return exception_diagnostic(
        error,
        empty_message="event watcher failed",
        nonportable_message="Event watcher failed with a non-portable diagnostic.",
        redactor=redactor,
    ).message


def _matching_claim_state(
    state: EventWatcherState | None,
    claim: EventWatcherClaim,
    *,
    now: datetime,
) -> EventWatcherState:
    if state is None:
        raise EventWatcherLeaseLost(f"Watcher claim not found: {claim.watcher_name}")
    if state.pending_claim_id != claim.claim_id:
        raise EventWatcherLeaseLost("Watcher claim is no longer active.")
    if state.pending_event_id != claim.event_id:
        raise EventWatcherLeaseLost("Watcher claim event_id does not match active claim.")
    if state.pending_event_sequence != claim.event_sequence:
        raise EventWatcherLeaseLost("Watcher claim sequence does not match active claim.")
    if state.pending_attempt != claim.attempt:
        raise EventWatcherLeaseLost("Watcher claim attempt does not match active claim.")
    if (
        state.delivery_status is not EventWatcherDeliveryStatus.LEASED
        or state.lease_expires_at is None
        or state.lease_expires_at <= now
    ):
        raise EventWatcherLeaseLost("Watcher claim lease has expired.")
    return state


def _delivery_from_claim(
    claim: EventWatcherClaim,
    *,
    status: EventWatcherDeliveryStatus,
    cursor_sequence: int,
    error: str | None = None,
) -> EventWatcherDelivery:
    return EventWatcherDelivery(
        watcher_name=claim.watcher_name,
        event_id=claim.event_id,
        event_sequence=claim.event_sequence,
        status=status,
        attempt=claim.attempt,
        cursor_sequence=cursor_sequence,
        error=error,
    )


def _dead_letter_from_claim(
    claim: EventWatcherClaim,
    *,
    error: str,
    now: datetime,
) -> EventWatcherDeadLetter:
    return EventWatcherDeadLetter(
        watcher_name=claim.watcher_name,
        event_id=claim.event_id,
        event_sequence=claim.event_sequence,
        attempts=claim.attempt,
        error=error,
        dead_lettered_at=now,
    )


def _validate_dead_letter_limit(value: int) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("limit must be an integer greater than or equal to 1.")
    return value


def _validate_event_sequence(value: int) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("event_sequence must be an integer greater than or equal to 1.")
    return value


def _clock_or_utc_now(clock: Callable[[], datetime] | None) -> Callable[[], datetime]:
    if clock is None:
        return lambda: datetime.now(UTC)
    if not callable(clock):
        raise TypeError("clock must be callable.")

    def wrapped() -> datetime:
        value = clock()
        if not isinstance(value, datetime):
            raise TypeError("clock must return a datetime.")
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("clock must return a timezone-aware datetime.")
        return value.astimezone(UTC)

    return wrapped


def _validate_max_attempts(value: int | None) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("max_attempts must be an integer greater than or equal to 1.")
    return value


def _clean_error(value: str) -> str:
    value = require_durable_nonblank(value, "error")
    encoded = value.encode("utf-8")
    if len(encoded) <= 4096:
        return value
    return (
        encoded[:4096].decode("utf-8", errors="ignore").strip()
        or "Event watcher diagnostic truncated."
    )


_WATCHER_LOOP_LOGGER = logging.getLogger("cayu.observability.watchers")


async def _run_watcher_pass(
    app: CayuApp, watcher: EventWatcher, *, limit: int
) -> EventWatcherRunResult:
    """Run one watcher's batch and log what went wrong; only a sealed application raises."""
    from cayu.runtime.application_lifecycle import ApplicationAdmissionsSealed

    try:
        [result] = await app.run_event_watchers([watcher], limit=limit)
    except ApplicationAdmissionsSealed:
        raise
    except Exception as exc:
        return _failed_watcher_pass(watcher, exc)
    if result.error is not None:
        _WATCHER_LOOP_LOGGER.warning(
            "Event watcher %s did not run: %s", result.watcher_name, result.error
        )
    for delivery in result.deliveries:
        if delivery.status not in SETTLED_DELIVERY_STATUSES and delivery.error is not None:
            _WATCHER_LOOP_LOGGER.warning(
                "Event watcher %s delivery %s: %s",
                result.watcher_name,
                delivery.status.value,
                delivery.error,
            )
    return result


def _failed_watcher_pass(watcher: EventWatcher, exc: Exception) -> EventWatcherRunResult:
    # The type alone: an arbitrary store message may carry secrets.
    error = type(exc).__name__
    _WATCHER_LOOP_LOGGER.warning("Event watcher %s pass failed: %s", watcher.name, error)
    return EventWatcherRunResult(watcher_name=watcher.name, error=error)


async def serve_event_watchers(
    app: CayuApp,
    stop: asyncio.Event,
    *,
    watchers: Iterable[EventWatcher] | None = None,
    poll_interval_seconds: float = 1.0,
    limit: int = 100,
) -> None:
    """Run event watchers until ``stop`` is set or the application shuts down.

    Without ``watchers`` it runs the application's registered watchers, read
    again on every pass. A pass gives each watcher its own
    ``app.run_event_watchers([watcher], limit=limit)`` call, so a backlogged
    watcher cannot use up the budget of the ones after it. A watcher whose call
    failed, lost its lease or met an active lease rests for
    ``poll_interval_seconds`` before its next attempt, so a failing handler is
    retried at that pace until its ``max_attempts`` while the others keep going.
    After a pass that settled nothing the loop waits ``poll_interval_seconds``.
    Watcher and store errors are logged and retried, not raised. The signature
    fits a ``[tool.cayu.workers]`` entrypoint: ``functools.partial`` or a
    two-line ``async def run(app, stop)`` wrapper. Servers built with
    ``create_server`` or ``mount_control_plane`` already run registered watchers.
    """
    from cayu.runtime.application_lifecycle import ApplicationAdmissionsSealed, ReleaseDraining

    if not isinstance(stop, asyncio.Event):
        raise TypeError("stop must be an asyncio.Event.")
    interval = require_positive_timedelta_seconds(poll_interval_seconds, "poll_interval_seconds")
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be an integer greater than or equal to 1.")
    fixed = None if watchers is None else tuple(watchers)
    # Delivery accepts exactly EventWatcher; refuse anything else up front.
    if fixed is not None and any(type(watcher) is not EventWatcher for watcher in fixed):
        raise TypeError("watchers must contain EventWatcher instances.")
    loop = asyncio.get_running_loop()
    resting_until: dict[str, float] = {}
    while not stop.is_set():
        selected = app.event_watchers if fixed is None else fixed
        progressed = False
        for watcher in selected:
            if stop.is_set():
                return
            if resting_until.get(watcher.name, 0.0) > loop.time():
                continue
            try:
                result = await _run_watcher_pass(app, watcher, limit=limit)
            except ReleaseDraining:
                # Server lifetimes can start before selection and survive a
                # cancelled drain. Retry on the ordinary idle cadence.
                break
            except ApplicationAdmissionsSealed:
                return
            failed = result.error is not None or result.blocked_by_active_lease
            for delivery in result.deliveries:
                if delivery.status in SETTLED_DELIVERY_STATUSES:
                    progressed = True
                else:
                    failed = True
            if failed:
                resting_until[watcher.name] = loop.time() + interval
        if progressed:
            continue
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=interval)


@dataclass
class _WatcherTurns:
    """One watcher's progress in a ``run_event_watchers_until_idle`` call."""

    watcher: EventWatcher
    # None while the watcher may still have events to deliver.
    reason: EventWatcherIdleReason | None = None
    delivered: int = 0
    dead_lettered: int = 0
    error: str | None = None

    def record(self, result: EventWatcherRunResult) -> None:
        if result.blocked_by_active_lease:
            self.reason = EventWatcherIdleReason.HELD_ELSEWHERE
        if result.error is not None:
            self.fail(result.error)
        for delivery in result.deliveries:
            if delivery.status not in SETTLED_DELIVERY_STATUSES:
                self.fail(delivery.error)
            elif delivery.status is EventWatcherDeliveryStatus.DEAD_LETTERED:
                self.dead_lettered += 1
            else:
                self.delivered += 1

    def fail(self, error: str | None) -> None:
        self.reason, self.error = EventWatcherIdleReason.FAILED, error


async def run_event_watchers_until_idle(
    app: CayuApp,
    *,
    watchers: Iterable[EventWatcher] | None = None,
    stop: asyncio.Event | None = None,
    limit: int = 100,
) -> list[EventWatcherIdleResult]:
    """Deliver to each event watcher until nothing is waiting, then return.

    For a worker that runs what is due and exits; ``serve_event_watchers`` is
    the one that keeps running. Without ``watchers`` it takes the ones
    registered when it is called. Returns one result per watcher, in order,
    with the ``reason`` its deliveries ended. It never waits or sleeps, and
    watcher and store errors are logged and reported, not raised.

    A watcher whose delivery failed or that is held elsewhere is left for the
    next call while the others go on, so one call tries a failing event once.
    An event that is dead-lettered counts as settled, as everywhere: the
    watcher continues with the next one.

    The watchers take turns. A turn delivers the events that existed when it
    began, and there are as many turns each as there are watchers: enough for
    events that handlers append for other watchers, however they chain, unless
    the chain comes back to a watcher it already went through. Such a watcher,
    or one that others keep feeding, ends as ``later_events``. So
    ``nothing_waiting`` holds for all watchers that report it together: each
    was looked at again after the call's last delivery.

    ``stop`` and the application's shutdown are noticed between passes of at
    most ``limit`` deliveries (fewer with a smaller ``batch_size``); the
    watchers not finished by then report ``stopped``. With nothing waiting a
    call costs one cursor read and one event query per watcher.
    """
    from cayu.runtime._event_watcher_delivery import validate_event_watchers
    from cayu.runtime.application_lifecycle import ApplicationAdmissionsSealed

    if stop is not None and not isinstance(stop, asyncio.Event):
        raise TypeError("stop must be an asyncio.Event.")
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be an integer greater than or equal to 1.")
    selected = validate_event_watchers(
        app.event_watchers if watchers is None else watchers, redactor=app._secret_redactor
    )
    turns = [_WatcherTurns(watcher) for watcher in selected]

    def stopping() -> bool:
        return stop is not None and stop.is_set()

    async def take_turn(turn: _WatcherTurns, *, deliver: bool) -> None:
        # The newest event when the turn began to deliver. Without it a watcher whose
        # handler appends events that match its own query would never end its turn.
        newest: int | None = None
        while turn.reason is None and not stopping():
            waiting = await app._next_event_watcher_sequence(turn.watcher)
            if waiting is None:
                turn.reason = EventWatcherIdleReason.NOTHING_WAITING
                return
            if not deliver:
                turn.reason = EventWatcherIdleReason.LATER_EVENTS
                return
            if newest is None:
                newest = max(waiting, await app._newest_event_sequence())
            elif waiting > newest:
                return
            if stopping():  # It may have been set during the reads.
                return
            result = await _run_watcher_pass(app, _watcher_up_to(turn.watcher, newest), limit=limit)
            turn.record(result)
            if result.deliveries:
                # A handler ran, and even one that failed may have appended events: look again.
                for other in turns:
                    if other.reason is EventWatcherIdleReason.NOTHING_WAITING:
                        other.reason = None

    async def take_reported_turn(turn: _WatcherTurns, *, deliver: bool) -> None:
        try:
            await take_turn(turn, deliver=deliver)
        except ApplicationAdmissionsSealed:
            raise
        except Exception as exc:
            turn.fail(_failed_watcher_pass(turn.watcher, exc).error)

    with contextlib.suppress(ApplicationAdmissionsSealed):
        for _ in turns:
            for turn in turns:
                await take_reported_turn(turn, deliver=True)
        for turn in turns:
            await take_reported_turn(turn, deliver=False)
    return [
        EventWatcherIdleResult(
            watcher_name=turn.watcher.name,
            reason=turn.reason or EventWatcherIdleReason.STOPPED,
            delivered=turn.delivered,
            dead_lettered=turn.dead_lettered,
            error=turn.error,
        )
        for turn in turns
    ]


def _watcher_up_to(watcher: EventWatcher, sequence: int) -> EventWatcher:
    before = watcher.query.before_sequence
    bound = sequence + 1 if before is None else min(before, sequence + 1)
    return replace(
        watcher, query=copy_event_query(watcher.query, update={"before_sequence": bound})
    )
