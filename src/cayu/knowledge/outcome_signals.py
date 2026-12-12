"""Cayu's own signals counted as rejected work, when the application turns them on.

``CayuApp(knowledge_outcome_signals=KnowledgeOutcomeSignals(denied_approvals=True,
failed_evals=True))`` has Cayu record a tool approval a person denied, and a failed
evaluation of a session's work, as outcomes; each is off until it is turned on. They are
recorded through the same outcome event an application report writes, at the time the
signal happened, and counted by the application's ``RejectedWorkFlags`` like any other
(kinds ``approval_denied`` and ``eval_failed``). ``docs/memory-foundation.md`` says what
counts, what doesn't, and what makes two signals the same.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Protocol, cast

from cayu.events import EventType
from cayu.knowledge.outcomes import (
    KNOWLEDGE_OUTCOME_EVENT_TYPE,
    EventReader,
    KnowledgeOutcome,
    KnowledgeOutcomeSignal,
    OutcomeReporter,
    _events,
    _outcome,
    _record_outcome,
    knowledge_shown_in_session,
)
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.records import EventRecord

if TYPE_CHECKING:
    from cayu.observability.watchers import EventWatcher, EventWatcherContext
    from cayu.sessions.records import Session

#: The outcome kind of a tool approval a person denied.
APPROVAL_DENIED_KIND = "approval_denied"
#: The outcome kind of a failed evaluation of the session's work.
EVAL_FAILED_KIND = "eval_failed"
#: The name of the event watcher that counts denied approvals.
DENIED_APPROVALS_WATCHER = "cayu.knowledge-outcomes.denied-approvals"

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class KnowledgeOutcomeSignals:
    """Which of Cayu's own signals count as rejected work; none unless turned on."""

    denied_approvals: bool = False
    failed_evals: bool = False

    def __post_init__(self) -> None:
        for name in ("denied_approvals", "failed_evals"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a bool.")


class EvalResultSummary(Protocol):
    """What a failed eval is read from: a stored result's ``EvalResultRecord``."""

    @property
    def revision(self) -> str: ...

    @property
    def status(self) -> str: ...

    @property
    def created_at(self) -> datetime: ...


class SignalSessions(EventReader, Protocol):
    """The session store a signal reads: its events and the session itself."""

    async def load(self, session_id: str) -> Session | None: ...


class SignalReporter(OutcomeReporter, Protocol):
    """What records a signal: a ``CayuApp``, which holds which signals are on."""

    @property
    def session_store(self) -> SignalSessions: ...

    @property
    def knowledge_outcome_signals(self) -> KnowledgeOutcomeSignals: ...


def denied_approvals_watcher(app: SignalReporter) -> EventWatcher:
    """The event watcher that records each denied approval of ``app``'s sessions.

    ``CayuApp`` registers it when ``denied_approvals`` is on, so it runs wherever the
    application's watchers run (``cayu serve``, ``serve_event_watchers``).
    """

    from cayu.observability.watchers import EventWatcher

    async def record(context: EventWatcherContext) -> None:
        await record_denied_approval(app, context.record)

    return EventWatcher(
        name=DENIED_APPROVALS_WATCHER,
        query=EventQuery(event_type=EventType.TOOL_CALL_APPROVAL_DENIED),
        handler=record,
    )


async def record_denied_approval(
    app: SignalReporter, record: EventRecord
) -> KnowledgeOutcome | None:
    """Record the outcome of one ``tool.call.approval_denied`` event, once.

    ``record`` is the event as a watcher hands it, projected for exposure. Returns the
    outcome, the one already recorded for the same approval, or ``None`` when the signal
    is off, the denial was not a person's or expired, the session is an eval trial, or
    it was shown no knowledge since its previous approval decision.
    """

    if not app.knowledge_outcome_signals.denied_approvals:
        return None
    # The stored event at the record's sequence, which is unique across the whole store.
    # What the record names can be public aliases: its session id when the id holds a
    # registered secret, its approval id when its keys rotate. Everything below reads the
    # stored event's own ids.
    stored = await _stored(app.session_store, record.sequence)
    if stored is None:
        # Gone since it was delivered, as when its session was deleted: nothing is left
        # to count, and a retry could not bring it back.
        _LOGGER.warning(
            "Denied approval at event sequence %d is no longer stored.", record.sequence
        )
        return None
    event = stored.event
    payload = event.payload
    approval_id = payload.get("approval_id")
    if type(approval_id) is not str or not _denied_by_a_person(payload):
        return None
    # The call as the record names it in public. A record that was not projected names
    # the stored id, which is never kept.
    tool_call_id = record.event.payload.get("tool_call_id")
    if type(tool_call_id) is not str or tool_call_id == payload.get("tool_call_id"):
        tool_call_id = None
    # The work the person judged, by event sequence: what the session was shown since its
    # newest decision before this approval was requested, or since its newest denial
    # before this one if later. A sibling approved first doesn't hide what the round used,
    # and a second denial in the round counts nothing again. With the request no longer
    # stored, the window starts at the newest decision before the denial.
    requested = await _requested(app.session_store, stored)
    decided = (EventType.TOOL_CALL_APPROVED, EventType.TOOL_CALL_APPROVAL_DENIED)
    marks = [await _newest(app.session_store, stored, decided, (requested or stored).sequence)]
    if requested is not None:
        denied = (EventType.TOOL_CALL_APPROVAL_DENIED,)
        marks.append(await _newest(app.session_store, stored, denied, stored.sequence))
    after = max((mark for mark in marks if mark is not None), default=None)
    return await _record_signal(
        app,
        event.session_id,
        APPROVAL_DENIED_KIND,
        KnowledgeOutcomeSignal(
            signal="approval_denied", at=_utc(event.timestamp), tool_call_id=tool_call_id
        ),
        identity=approval_id,
        evidence="A person denied a tool call in work that relied on it.",
        before_sequence=stored.sequence,
        after_sequence=after,
    )


async def record_failed_eval(
    app: SignalReporter, *, session_id: str, result: EvalResultSummary
) -> KnowledgeOutcome | None:
    """Record that a stored evaluation of ``session_id``'s work failed, once per piece of
    work.

    The work is what the session was shown up to its newest lookup before the result
    was stored, and the outcome counts only what it was shown since the previous failed
    eval's. Returns the outcome, the one already recorded for the same work, or ``None``
    when the signal is off, the evaluation did not fail, the session is an eval trial,
    or it was shown nothing new.
    """

    if not app.knowledge_outcome_signals.failed_evals or result.status != "failed":
        return None
    sessions = app.session_store
    newest = await sessions.query_events(
        EventQuery(
            session_id=session_id,
            event_type=EventType.KNOWLEDGE_LOOKUP,
            until=result.created_at,
            order_by=EventOrder.SEQUENCE_DESC,
            limit=1,
        )
    )
    if not newest:
        return None
    through = newest[0].sequence
    # Editing, saving again, launching or scoring an evaluation of the same work, or a
    # second suite failing it, finds the same newest lookup and so the same outcome.
    key = knowledge_signal_key(EVAL_FAILED_KIND, session_id, str(through))
    outcomes = await _session_outcomes(sessions, session_id)
    if key in outcomes:
        return outcomes[key]
    marks = [
        o.signal.through_sequence
        for o in outcomes.values()
        if o.signal is not None and o.signal.through_sequence is not None
    ]
    if any(mark > through for mark in marks):
        # A later failed eval already counted this work.
        return None
    after = max(marks, default=None)
    return await _record_signal(
        app,
        session_id,
        EVAL_FAILED_KIND,
        KnowledgeOutcomeSignal(
            signal="eval_failed",
            at=_utc(result.created_at),
            eval_result=result.revision,
            through_sequence=through,
        ),
        identity=str(through),
        evidence="An evaluation of work that relied on it failed.",
        before_sequence=through + 1,
        after_sequence=after,
    )


async def count_failed_eval(
    app: SignalReporter, *, session_id: str, result: EvalResultSummary
) -> None:
    """``record_failed_eval`` for a route that already saved the result: a failure to
    record is logged, not raised, and the outcome is recorded when the request is
    retried or replayed."""

    try:
        await record_failed_eval(app, session_id=session_id, result=result)
    except Exception as exc:
        # The result and the type alone: a session id or a store message may hold a
        # secret the redactor would have caught.
        _LOGGER.warning(
            "Could not record failed evaluation %s as a knowledge outcome: %s",
            result.revision,
            type(exc).__name__,
        )


def knowledge_signal_key(kind: str, session_id: str, identity: str) -> str:
    """The outcome key of one signal: its kind, then a digest of the session and the
    signal's own identity, so the key stays within the outcome key's limit."""

    digest = hashlib.sha256(json.dumps([session_id, identity]).encode("utf-8")).hexdigest()
    return f"{kind}:{digest}"


async def _record_signal(
    app: SignalReporter,
    session_id: str,
    kind: str,
    signal: KnowledgeOutcomeSignal,
    *,
    identity: str,
    evidence: str,
    before_sequence: int,
    after_sequence: int | None = None,
) -> KnowledgeOutcome | None:
    # Each read is of this one session: its outcomes, the session and its lookups.
    key = knowledge_signal_key(kind, session_id, identity)
    recorded = (await _session_outcomes(app.session_store, session_id)).get(key)
    if recorded is not None:
        return recorded
    session = await app.session_store.load(session_id)
    if session is None or _eval_trial(session):
        return None
    refs = await knowledge_shown_in_session(
        app.session_store,
        session_id,
        after_sequence=after_sequence,
        before_sequence=before_sequence,
    )
    if not refs:
        return None
    return await _record_outcome(app, session_id, key, kind, refs, evidence, signal)


def _eval_trial(session: Session) -> bool:
    from cayu.sessions._run_identity import is_eval_trial

    return is_eval_trial(session)


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


async def _stored(sessions: EventReader, sequence: int) -> EventRecord | None:
    found = await sessions.query_events(
        EventQuery(
            event_type=EventType.TOOL_CALL_APPROVAL_DENIED,
            after_sequence=sequence - 1,
            before_sequence=sequence + 1,
            limit=2,
        )
    )
    return found[0] if len(found) == 1 else None


async def _requested(sessions: EventReader, denial: EventRecord) -> EventRecord | None:
    """The request of the denied approval: its model step's requests read back from the
    denial, as many as the step asked about, until the one with its approval id."""

    payload = denial.event.payload
    step = payload.get("model_step_id")
    if type(step) is not str:
        return None
    query = EventQuery(
        session_id=denial.event.session_id,
        event_type=EventType.TOOL_CALL_APPROVAL_REQUESTED,
        model_step_id=step,
        before_sequence=denial.sequence,
        order_by=EventOrder.SEQUENCE_DESC,
    )
    while True:
        page = await sessions.query_events(query)
        for record in page:
            if record.event.payload.get("approval_id") == payload.get("approval_id"):
                return record
        if len(page) < query.limit:
            return None
        query = query.model_copy(update={"before_sequence": page[-1].sequence})


async def _newest(
    sessions: EventReader, denial: EventRecord, kinds: tuple[EventType, ...], before: int
) -> int | None:
    """The sequence of the session's newest event of ``kinds`` before ``before``."""

    found = await sessions.query_events(
        EventQuery(
            session_id=denial.event.session_id,
            event_types=kinds,
            before_sequence=before,
            order_by=EventOrder.SEQUENCE_DESC,
            limit=1,
        )
    )
    return found[0].sequence if found else None


def _denied_by_a_person(payload: dict[str, object]) -> bool:
    # An expiry closes its calls through the denial path, each marked ``expired``.
    if payload.get("expired") is True:
        return False
    actor = payload.get("resolved_by")
    source = cast("dict[str, object]", actor).get("source") if isinstance(actor, dict) else None
    return source != "system"


async def _session_outcomes(sessions: EventReader, session_id: str) -> dict[str, KnowledgeOutcome]:
    """The session's recorded outcomes by key, the first of each."""

    query = EventQuery(session_id=session_id, event_type=KNOWLEDGE_OUTCOME_EVENT_TYPE)
    found: dict[str, KnowledgeOutcome] = {}
    for record in await _events(sessions, query):
        outcome = _outcome(record.event)
        if outcome is not None:
            found.setdefault(outcome.key, outcome)
    return found


__all__ = [
    "APPROVAL_DENIED_KIND",
    "DENIED_APPROVALS_WATCHER",
    "EVAL_FAILED_KIND",
    "EvalResultSummary",
    "KnowledgeOutcomeSignals",
    "SignalReporter",
    "SignalSessions",
    "count_failed_eval",
    "denied_approvals_watcher",
    "knowledge_signal_key",
    "record_denied_approval",
    "record_failed_eval",
]
