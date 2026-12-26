"""One time limit for a piece of work that takes several sessions.

A run's own deadline ends with its session, and a task's ``max_elapsed_seconds`` also
counts the time a person takes to answer. ``active_time_limit`` gives the next session
only what the earlier ones left. The earlier sessions' time comes from their own records,
so it needs no counter and survives a restart. Settling a top-level approval or question
gives back the time left at the pause; waiting for a webhook or a timer doesn't extend the
stored deadline.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from cayu.deadlines import (
    ACTIVE_TIME_LIMIT_SOURCE,
    ExecutionDeadline,
    _active_time_limit_scope,
)
from cayu.events import EventType
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.interactions import INTERACTION_TERMINAL_EVENT_TYPES, InteractionSummaryEvidence
from cayu.sessions.queries import SessionOrder, SessionQuery
from cayu.sessions.records import PendingActionKind
from cayu.sessions.store import SessionStore

_PAGE = 100
_AT_WORK = (EventType.INTERACTION_STARTED, EventType.INTERACTION_RESUMED)
_TURN_EVENTS = (
    *_AT_WORK,
    EventType.INTERACTION_PAUSED,
    *sorted(INTERACTION_TERMINAL_EVENT_TYPES),
)
# The pauses that don't use up a run-default deadline (``HUMAN_WAIT_INTERRUPTIONS`` in the
# runtime): settling one, or the wake of a ``sleep_until``, gives the session back the time
# it had left, so its deadline still ends when the item's time does. Any other wait uses up
# the deadline without using the item's time.
_GIVEN_BACK = (
    PendingActionKind.TOOL_APPROVAL,
    PendingActionKind.USER_INPUT,
    PendingActionKind.WAKE,
)


async def active_seconds(store: SessionStore, sessions: SessionQuery) -> float:
    """How long the sessions a query matches were at work on their turns, in seconds.

    It is the active time each turn records: model calls, tools and the runtime's work
    between them. A paused turn (waiting for a person, a subagent's question, a webhook or a
    timer), the time between turns, and closing the environment after one don't count. A turn whose worker
    was lost counts until its session's last event. A subagent's session counts as part of
    its parent's when the query matches both. The query's own page (``limit``, ``offset``,
    ``cursor``) and order are ignored: every match counts.
    """

    return (await _work(store, sessions))[0] / 1000


def _item(sessions: SessionQuery) -> str:
    """A name for the item a query stands for, fit for a deadline's ``scope``.

    Two queries that match the same sessions for the same reason get the same name:
    how a page of them is listed, and the order filters were written in, are left out.
    """
    filters = sessions.model_dump(
        mode="json", exclude={"limit", "offset", "cursor", "order_by", "include_total_count"}
    )
    filters["agent_names"] = sorted(filters["agent_names"])
    filters["label_selectors"] = sorted(
        json.dumps(selector, sort_keys=True) for selector in filters["label_selectors"]
    )
    return hashlib.sha256(json.dumps(filters, sort_keys=True).encode()).hexdigest()[:16]


async def _work(store: SessionStore, sessions: SessionQuery) -> tuple[float, int]:
    """Milliseconds the matching sessions were at work, and the largest limit one of them ran into."""
    query = sessions.model_copy(
        update={
            "limit": _PAGE,
            "offset": 0,
            "cursor": None,
            "order_by": SessionOrder.CREATED_AT_ASC,
        }
    )
    parents: dict[str, str | None] = {}
    while True:
        page = await store.list_sessions(query)
        parents.update((session.id, session.parent_session_id) for session in page.sessions)
        if page.next_cursor is None:
            break
        query = query.model_copy(update={"cursor": page.next_cursor})
    total_ms, reached_ms, item = 0.0, 0, _item(sessions)
    for session_id, parent in parents.items():
        if parent not in parents:
            active, reached = await _session_work(store, session_id, item)
            total_ms += active
            reached_ms = max(reached_ms, reached)
    return total_ms, reached_ms


def _limit_reached(payload: dict, item: str) -> int:
    """The limit, in milliseconds, that an interruption says this item ran into at work; else 0."""
    deadline = payload.get("execution_deadline")
    if (
        payload.get("limit") != "execution_deadline"
        or payload.get("deadline_settlement_only") is True  # its time passed while it waited
        or type(deadline) is not dict
        or deadline.get("source") != ACTIVE_TIME_LIMIT_SOURCE
    ):
        return 0
    named, _, limit_ms = str(deadline.get("scope")).partition(".")
    return int(limit_ms) if named == item and limit_ms.isdecimal() else 0


async def _session_work(store: SessionStore, session_id: str, item: str) -> tuple[float, int]:
    # Each turn's events carry its active time so far, so its latest one has the total.
    turns: dict[str, float] = {}
    working = None
    # Whether the session's deadline can have passed without its item's time being used up.
    waited = False
    reached = 0
    query = EventQuery(
        session_id=session_id,
        event_types=(*_TURN_EVENTS, EventType.SESSION_INTERRUPTED),
        limit=_PAGE,
        order_by=EventOrder.SEQUENCE_ASC,
    )
    while True:
        records = await store.query_events(query)
        for record in records:
            event = record.event
            if event.type is EventType.SESSION_INTERRUPTED:
                if not waited and len(turns) <= 1:
                    reached = max(reached, _limit_reached(event.payload, item))
                continue
            evidence = InteractionSummaryEvidence.model_validate(event.payload)
            turns[evidence.start_event_id] = evidence.active_duration_ms
            working = event.timestamp if event.type in _AT_WORK else None
            waited = waited or (
                event.type is EventType.INTERACTION_PAUSED
                and evidence.pending_action_kind not in _GIVEN_BACK
            )
        if len(records) < _PAGE:
            break
        query = query.model_copy(update={"after_sequence": records[-1].sequence})
    total = sum(turns.values())
    if working is not None:
        [last] = await store.query_events(
            EventQuery(session_id=session_id, limit=1, order_by=EventOrder.SEQUENCE_DESC)
        )
        total += max(0.0, (last.event.timestamp - working).total_seconds() * 1000)
    return total, reached


@asynccontextmanager
async def active_time_limit(
    store: SessionStore, seconds: float, *, sessions: SessionQuery
) -> AsyncIterator[ExecutionDeadline]:
    """Bound new runs by what earlier ``sessions`` left of ``seconds``.

    ``sessions`` names the attempts, usually by a label that every attempt's
    ``RunRequest`` carries. Entering raises ``ExecutionDeadlineExceeded`` when nothing is
    left: the recorded time reaches ``seconds``, or the limit ended a run started inside
    that worked from then on without another turn or a wait whose time isn't given back.
    Starting a session and closing a turn take time no turn records, so the recorded time
    alone would always leave a little. A top-level run started inside, without an ``execution_deadline`` of its own,
    ends when the time is used up; when it pauses for a person, answering gives it back
    the time it had left. A session that continues keeps the deadline it has, and content
    delivered to one whose time is up starts no run, unless it is delivered inside
    ``active_time_limit`` too. The worker's own time limits still apply.

    Run the attempts one after another: two at once each get the whole remainder.
    """

    if isinstance(seconds, bool) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("An active time limit must be a finite number of seconds above 0.")
    limit_ms = math.ceil(seconds * 1000)
    active_ms, reached_ms = await _work(store, sessions)
    left = max(0.0, seconds - max(active_ms, reached_ms) / 1000)
    # A run this deadline ends has used the item up to ``seconds``; its interruption says so.
    deadline = ExecutionDeadline.after(
        left, source=ACTIVE_TIME_LIMIT_SOURCE, scope=f"{_item(sessions)}.{limit_ms}"
    )
    deadline.require_admission(ACTIVE_TIME_LIMIT_SOURCE)
    with _active_time_limit_scope(deadline):
        yield deadline
