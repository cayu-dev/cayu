"""Outcomes of work that relied on kept knowledge, and the flags they raise.

An entry that was used in work a person then rejected is probably wrong. Cayu records which
exact revisions each session was shown, and how (the ``shown_*`` fields of its
``knowledge.lookup`` events); the application says when a piece of work was rejected or
corrected::

    from cayu.knowledge.outcomes import RejectedWorkFlags, report_knowledge_outcome

    outcome = await report_knowledge_outcome(
        app,
        session_id=session_id,       # the session that did the work
        key="order-1042",            # what makes it one separate outcome
        evidence="The reviewer overrode the recommended discount.",
    )
    await overrides.flag(outcome.refs)  # a RejectedWorkFlags the application configured

Nothing is inferred: with no outcome reported, nothing here runs and nothing is read.
An application can also have Cayu record outcomes from its own signals, a tool approval a
person denied or a failed eval of the session, each off until it is turned on
(``cayu.knowledge.outcome_signals``).

By default an outcome counts against the revisions whose text or a preview of it the
model was shown (``KNOWLEDGE_RELIED_ON``): what it read, what a search answered with and
what automatic recall admitted. Revisions only listed by title (``find_knowledge``)
count when the application asks with ``shown=``.

An outcome is a ``custom.cayu.knowledge.outcome`` event on the session that did the work,
so it needs no storage of its own and goes when the session's events go. Its ``key`` says
what counts as one outcome: reports with the same key count once, however many sessions
they name. ``kind`` is a code of the application's (``rejected`` by default), so different
rules can count different outcomes.

:class:`RejectedWorkFlags` holds the application's rule: how many separate outcomes on one
exact revision raise a flag on it (no default; the application decides), for its reason
code, with the outcomes as the flag's evidence. It raises them when asked (``flag``) and
from the flag maintenance pass (``producer``), which also resolves its flags once the
revision is no longer current. A new revision starts with no outcomes.

"Still correct" on the flag (acknowledging it) keeps the outcomes counted so far from
raising it again on that revision. Outcomes reported after the acknowledgement are added
to its evidence, and once they alone reach the rule's number, the flag opens again: the
person answered the evidence they saw, and the same amount of new evidence asks again.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Iterator, Sequence
from contextlib import aclosing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from cayu._resource_access_errors import ResourceAccessDenied
from cayu._validation import (
    MAX_SESSION_ID_BYTES,
    require_durable_clean_nonblank,
    require_durable_nonblank,
)
from cayu.events import Event, EventType, event_with_runtime_envelope_authority
from cayu.knowledge.base import KnowledgeStore
from cayu.knowledge.flag_maintenance import (
    KnowledgeFlagFinding,
    KnowledgeFlagProducer,
    KnowledgeFlagScan,
)
from cayu.knowledge.flags import (
    KnowledgeFlag,
    NoticeWriter,
    current_knowledge_flags,
    knowledge_flag_reason,
    raise_knowledge_flag,
)
from cayu.knowledge.records import KnowledgeRevisionRef, KnowledgeStatus
from cayu.knowledge.scopes import KnowledgeAccessDenied, KnowledgeAccessScope
from cayu.knowledge.usage import KNOWLEDGE_SHOWN_AS, KnowledgeShownAs
from cayu.notices import NoticeStore
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.records import EventRecord

#: The session event that records one reported outcome.
KNOWLEDGE_OUTCOME_EVENT_TYPE = "custom.cayu.knowledge.outcome"
#: The reason code of a ``RejectedWorkFlags`` flag unless the application names its own.
REJECTED_WORK_REASON = "rejected_work"
#: Longest outcome key, in UTF-8 bytes: an identifier of the application's, bounded like the
#: session ids and notice keys it sits beside.
KNOWLEDGE_OUTCOME_KEY_MAX_BYTES = MAX_SESSION_ID_BYTES
#: What work relied on unless the application says otherwise: revisions whose text, or a
#: preview of it, was in front of the model. A listing by title only shows a title among
#: many, which the model may only have passed over.
KNOWLEDGE_RELIED_ON: frozenset[KnowledgeShownAs] = frozenset({"text", "preview"})
#: How many of a session's newest lookups :func:`knowledge_revision_shown` looks through.
KNOWLEDGE_SHOWN_LOOKBACK = 2000


class KnowledgeOutcomeSignal(BaseModel):
    """Which of Cayu's own signals recorded an outcome (``cayu.knowledge.outcome_signals``).

    ``at`` is when the signal happened, and is the outcome's ``reported_at`` (never
    later than the outcome event itself), so a late or repeated recording counts at the
    signal's own time. ``tool_call_id`` is the denial event's public reference to the
    call, so an outcome counted per session can be attributed to the call later.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: ``approval_denied``: a person denied a tool approval; ``eval_failed``: an
    #: evaluation of the session's work failed.
    signal: Literal["approval_denied", "eval_failed"]
    at: datetime
    tool_call_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The revision of the stored eval result that failed first.
    eval_result: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The sequence of the session's newest lookup the failed eval judged: what it
    #: counts runs from the previous failed eval's ``through_sequence`` to this one.
    through_sequence: StrictInt | None = Field(
        default=None, ge=1, exclude_if=lambda value: value is None
    )

    @field_validator("at")
    @classmethod
    def validate_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("at must be timezone-aware.")
        return value.astimezone(UTC)


class KnowledgeOutcome(BaseModel):
    """One reported outcome: the work a session did was rejected or corrected."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    kind: str
    session_id: str
    #: The exact revisions the work relied on.
    refs: tuple[KnowledgeRevisionRef, ...]
    evidence: str | None = None
    reported_at: datetime
    #: Set when Cayu recorded it from one of its own signals; ``None`` when the
    #: application reported it.
    signal: KnowledgeOutcomeSignal | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @field_validator("key")
    @classmethod
    def validate_key(cls, value: str) -> str:
        return knowledge_outcome_key(value)

    @field_validator("kind")
    @classmethod
    def validate_kind(cls, value: str) -> str:
        return knowledge_flag_reason(value)


def knowledge_outcome_key(value: object) -> str:
    """Validate an outcome key: nonblank text of at most the session id limit."""

    if type(value) is not str:
        raise TypeError("key must be a string.")
    value = require_durable_clean_nonblank(value, "key")
    if len(value.encode("utf-8")) > KNOWLEDGE_OUTCOME_KEY_MAX_BYTES:
        raise ValueError(f"key must not exceed {KNOWLEDGE_OUTCOME_KEY_MAX_BYTES} UTF-8 bytes.")
    return value


class EventReader(Protocol):
    """What outcomes are read from: a ``SessionStore``."""

    async def query_events(self, query: EventQuery | None = None) -> list[EventRecord]: ...


class OutcomeReporter(Protocol):
    """What reports an outcome: a ``CayuApp``, which redacts and stores the event."""

    @property
    def session_store(self) -> EventReader: ...

    async def emit_event(self, event: Event) -> Event: ...


async def _events(sessions: EventReader, query: EventQuery) -> list[EventRecord]:
    """Every retained event ``query`` matches, a page (``EventQuery``'s default) at a time."""

    found: list[EventRecord] = []
    while True:
        page = await sessions.query_events(query)
        found += page
        if len(page) < query.limit:
            return found
        query = query.model_copy(update={"after_sequence": page[-1].sequence})


def knowledge_shown_as(values: Collection[str]) -> frozenset[KnowledgeShownAs]:
    """Validate the ways of showing an outcome counts: at least one of ``text``,
    ``preview`` and ``listed``."""

    if isinstance(values, str) or not values:
        raise ValueError("shown must name at least one of text, preview and listed.")
    unknown = sorted(set(values) - KNOWLEDGE_SHOWN_AS)
    if unknown:
        raise ValueError(f"shown must be text, preview or listed, not {unknown[0]!r}.")
    return cast("frozenset[KnowledgeShownAs]", frozenset(values))


def _shown_items(payload: dict[str, object]) -> list[tuple[object, object, object]]:
    """The ``(entry_id, revision, shown_as)`` items one lookup payload names."""

    if "shown_ids" in payload:
        ids = payload.get("shown_ids")
        revisions = payload.get("shown_revisions")
        ways = payload.get("shown_as")
        if not (isinstance(ids, list) and isinstance(revisions, list) and isinstance(ways, list)):
            return []
        if not len(ids) == len(revisions) == len(ways):
            return []
        return list(zip(ids, revisions, ways, strict=True))
    # Recorded before lookups said what they showed, or by an application tool that
    # didn't say: what it returned counts as shown as previews, as it always has.
    ids = payload.get("entry_ids")
    revisions = payload.get("revisions")
    if not isinstance(ids, list) or not isinstance(revisions, list):
        return []
    if len(ids) != len(revisions):
        return []
    return [
        (entry_id, revision, "preview") for entry_id, revision in zip(ids, revisions, strict=True)
    ]


async def knowledge_shown_in_session(
    sessions: EventReader,
    session_id: str,
    *,
    shown: Collection[str] = KNOWLEDGE_RELIED_ON,
    after_sequence: int | None = None,
    before_sequence: int | None = None,
) -> tuple[KnowledgeRevisionRef, ...]:
    """The exact revisions the session was shown in one of the ways ``shown`` names,
    first seen first.

    Read from its ``knowledge.lookup`` events. A lookup recorded before lookups carried
    revisions names none; one recorded before they said what was shown counts each
    revision it returned as shown as a preview.
    ``after_sequence`` and ``before_sequence`` read only lookups recorded between those
    event sequences.
    """

    wanted = knowledge_shown_as(shown)
    refs: dict[KnowledgeRevisionRef, None] = {}
    query = EventQuery(
        session_id=session_id,
        event_type=EventType.KNOWLEDGE_LOOKUP,
        after_sequence=after_sequence,
        before_sequence=before_sequence,
    )
    for record in await _events(sessions, query):
        for entry_id, revision, way in _shown_items(record.event.payload):
            if way not in wanted:
                continue
            try:
                refs.setdefault(
                    KnowledgeRevisionRef.model_validate(
                        {"entry_id": entry_id, "revision": revision}
                    )
                )
            except (TypeError, ValueError):
                continue
    return tuple(refs)


async def knowledge_revision_shown(
    sessions: EventReader,
    session_id: str,
    ref: KnowledgeRevisionRef,
    *,
    shown: Collection[str] = KNOWLEDGE_RELIED_ON,
    lookback: int = KNOWLEDGE_SHOWN_LOOKBACK,
) -> bool:
    """Whether the session was shown ``ref`` in one of the ways ``shown`` names, among its
    ``lookback`` newest ``knowledge.lookup`` events, read newest first and stopping at the
    first match. A revision shown only before them counts as not shown: read it again."""

    wanted = knowledge_shown_as(shown)
    query = EventQuery(session_id=session_id, event_type=EventType.KNOWLEDGE_LOOKUP)
    async with aclosing(_newest_first(sessions, query, lookback)) as records:
        async for record in records:
            for entry_id, revision, way in _shown_items(record.event.payload):
                if way in wanted and (entry_id, revision) == (ref.entry_id, ref.revision):
                    return True
    return False


async def _newest_first(
    sessions: EventReader, query: EventQuery, lookback: int
) -> AsyncGenerator[EventRecord, None]:
    """The events ``query`` matches, newest first, at most ``lookback`` of them, read a
    page of at most 500 at a time; a caller that stops early reads no further page."""

    if type(lookback) is not int or lookback < 1:
        raise ValueError("lookback must be a whole number of at least 1.")
    query = query.model_copy(
        update={"order_by": EventOrder.SEQUENCE_DESC, "limit": min(500, lookback)}
    )
    read = 0
    while True:
        page = await sessions.query_events(query)
        for record in page:
            yield record
        read += len(page)
        if len(page) < query.limit or read >= lookback:
            return
        query = query.model_copy(
            update={"before_sequence": page[-1].sequence, "limit": min(500, lookback - read)}
        )


class _KnowledgeSessionReads:
    """What a knowledge tool may read of the session it runs in, and nothing more.

    The runtime binds one per tool call (``_knowledge_session_scope``), for that session
    and that tool's name. It holds the session store, but each read builds its own query,
    pinned to this session's id and one event type, and completed calls to the calling
    tool's own name, so a tool can't ask it about another session, another tool or any
    other event. Reads go through as the runtime's own bookkeeping, as recording a lookup
    does.
    """

    __slots__ = ("__session_id", "__sessions", "__tool_name")

    def __init__(self, sessions: EventReader, session_id: str, tool_name: str) -> None:
        self.__sessions = sessions
        self.__session_id = require_durable_clean_nonblank(session_id, "session_id")
        self.__tool_name = require_durable_clean_nonblank(tool_name, "tool_name")

    async def _query(self, query: EventQuery) -> list[EventRecord]:
        from cayu.resource_access import _runtime_owned_store_access

        # Only this session's own lookups and completed tool calls, however it is asked.
        if (
            query.session_id != self.__session_id
            or query.session_ids
            or query.event_types
            or query.event_type not in _SESSION_READ_TYPES
            or (
                query.event_type == EventType.TOOL_CALL_COMPLETED
                and query.tool_name != self.__tool_name
            )
        ):
            raise PermissionError("A tool reads only its own session's lookups and calls.")
        async with _runtime_owned_store_access():
            return await self.__sessions.query_events(query)

    async def was_shown(
        self, ref: KnowledgeRevisionRef, shown: Collection[str] = KNOWLEDGE_RELIED_ON
    ) -> bool:
        """Whether this session was recently shown ``ref`` (:func:`knowledge_revision_shown`)."""

        return await knowledge_revision_shown(
            _PinnedReader(self._query), self.__session_id, ref, shown=shown
        )

    async def completed_since(
        self,
        since: datetime,
        *,
        limit: int,
        structured: dict[str, object],
        at: str = "at",
        lookback: int = KNOWLEDGE_SHOWN_LOOKBACK,
    ) -> tuple[datetime, ...]:
        """When this session's completed calls of the calling tool, whose structured
        result has every item of ``structured``, happened, newest first, from ``since`` on:
        at most ``limit`` of them, among the newest ``lookback`` completed calls of the tool.

        The time is the one the tool recorded in its result under ``at`` (an ISO 8601
        time), so ``since`` must come from the same clock the tool wrote it with; a result
        without one isn't counted. Reading stops at the first call from before ``since``.
        """

        found: list[datetime] = []
        query = EventQuery(
            session_id=self.__session_id,
            event_type=EventType.TOOL_CALL_COMPLETED,
            tool_name=self.__tool_name,
        )
        records = _newest_first(_PinnedReader(self._query), query, lookback)
        async with aclosing(records):
            async for record in records:
                result = record.event.payload.get("result")
                values = result.get("structured") if isinstance(result, dict) else None
                if not isinstance(values, dict):
                    continue
                when = _recorded_time(values.get(at))
                if when is None:
                    continue
                if when < since:
                    break
                if all(values.get(key) == value for key, value in structured.items()):
                    found.append(when)
                    if len(found) >= limit:
                        break
        return tuple(found)


_SESSION_READ_TYPES = (EventType.KNOWLEDGE_LOOKUP, EventType.TOOL_CALL_COMPLETED)


class _PinnedReader:
    """An ``EventReader`` over a session reads object's own pinned query."""

    __slots__ = ("_read",)

    def __init__(self, read: Callable[[EventQuery], Awaitable[list[EventRecord]]]) -> None:
        self._read = read

    async def query_events(self, query: EventQuery | None = None) -> list[EventRecord]:
        assert query is not None
        return await self._read(query)


def _recorded_time(value: object) -> datetime | None:
    if type(value) is not str:
        return None
    try:
        at = datetime.fromisoformat(value)
    except ValueError:
        return None
    return at.replace(tzinfo=UTC) if at.tzinfo is None else at.astimezone(UTC)


_SESSION_READS: ContextVar[_KnowledgeSessionReads | None] = ContextVar(
    "cayu_knowledge_session_reads", default=None
)


@contextmanager
def _knowledge_session_scope(reads: _KnowledgeSessionReads | None) -> Iterator[None]:
    """Bind what a tool may read of the running session. The runtime binds it while tools
    run; outside a session nothing is bound, and what it was shown can't be told."""

    token = _SESSION_READS.set(reads)
    try:
        yield
    finally:
        _SESSION_READS.reset(token)


def _current_knowledge_session_reads() -> _KnowledgeSessionReads | None:
    return _SESSION_READS.get()


async def report_knowledge_outcome(
    app: OutcomeReporter,
    *,
    session_id: str,
    key: str,
    kind: str = "rejected",
    refs: Sequence[KnowledgeRevisionRef] | None = None,
    evidence: str | None = None,
    shown: Collection[str] | None = None,
) -> KnowledgeOutcome:
    """Record that the work ``session_id`` did was rejected or corrected.

    ``refs`` names the revisions the work relied on; by default, every revision the
    session was shown in one of the ways ``shown`` names (``KNOWLEDGE_RELIED_ON``: its
    text or a preview of it). ``key`` says what counts as one outcome: reports with the same key
    count once. ``evidence`` is shown on the flag it raises, so it should say what happened
    without copying private content. The session must exist. This records the outcome
    only; ``RejectedWorkFlags.flag`` or the flag maintenance pass raises the flags.
    """

    key = knowledge_outcome_key(key)
    kind = knowledge_flag_reason(kind)
    session_id = require_durable_clean_nonblank(session_id, "session_id")
    if evidence is not None:
        evidence = require_durable_nonblank(evidence, "evidence")
    if refs is not None and shown is not None:
        raise ValueError("Give refs or shown, not both: shown chooses among what was shown.")
    if refs is None:
        chosen = await knowledge_shown_in_session(
            app.session_store,
            session_id,
            shown=KNOWLEDGE_RELIED_ON if shown is None else shown,
        )
    else:
        chosen = tuple(dict.fromkeys(KnowledgeRevisionRef.model_validate(ref) for ref in refs))
    return await _record_outcome(app, session_id, key, kind, chosen, evidence)


async def _record_outcome(
    app: OutcomeReporter,
    session_id: str,
    key: str,
    kind: str,
    chosen: Sequence[KnowledgeRevisionRef],
    evidence: str | None,
    signal: KnowledgeOutcomeSignal | None = None,
) -> KnowledgeOutcome:
    """Record one outcome event: what every report, the application's or Cayu's own
    signal's (``cayu.knowledge.outcome_signals``), goes through."""

    payload: dict[str, object] = {
        "key": key,
        "kind": kind,
        "refs": [ref.model_dump() for ref in chosen],
    }
    if evidence is not None:
        payload["evidence"] = evidence
    event = Event(type=KNOWLEDGE_OUTCOME_EVENT_TYPE, session_id=session_id, payload=payload)
    if signal is not None:
        payload["signal"] = signal.model_dump(mode="json")
        # A signal's session id was read from the store, past any caller's input, so it
        # is attested like the runtime's own events: a session whose id holds a secret
        # registered after it was created still takes its outcome.
        event = event_with_runtime_envelope_authority(
            event.model_copy(update={"payload": payload}), "session_id"
        )
    event = await app.emit_event(event)
    outcome = _outcome(event)
    if outcome is None:
        raise RuntimeError("The recorded outcome could not be read back.")
    return outcome


def _outcome(event: Event) -> KnowledgeOutcome | None:
    """The outcome an event records, or ``None`` for any other or malformed event."""

    if event.type != KNOWLEDGE_OUTCOME_EVENT_TYPE:
        return None
    payload = event.payload
    refs = payload.get("refs")
    if not isinstance(refs, list):
        return None
    at = event.timestamp
    recorded = at.replace(tzinfo=UTC) if at.tzinfo is None else at.astimezone(UTC)
    signal = _signal(payload.get("signal"))
    try:
        return KnowledgeOutcome.model_validate(
            {
                "key": payload.get("key"),
                "kind": payload.get("kind"),
                "session_id": event.session_id,
                "refs": refs,
                "evidence": payload.get("evidence"),
                # A signal's own time, but never later than the event: a time ahead of
                # it would count as new evidence after every confirmation.
                "reported_at": recorded if signal is None else min(signal.at, recorded),
                "signal": signal,
            }
        )
    except (TypeError, ValueError):
        return None


def _signal(value: object) -> KnowledgeOutcomeSignal | None:
    """The signal an outcome event names; one this version can't read (a later kind or
    field) reads as none, and the outcome still counts."""

    if value is None:
        return None
    try:
        return KnowledgeOutcomeSignal.model_validate(value)
    except (TypeError, ValueError):
        return None


async def knowledge_outcomes(
    sessions: EventReader,
    *,
    entry_id: str | None = None,
    kinds: Collection[str] | None = None,
) -> list[KnowledgeOutcome]:
    """The retained outcomes, oldest first: on any revision of ``entry_id``, or all.

    Every report is listed, repeats of one key included. Outcomes go with their session's
    events (retention, deletion).
    """

    wanted = None if kinds is None else frozenset(kinds)
    found = []
    for record in await _events(sessions, EventQuery(event_type=KNOWLEDGE_OUTCOME_EVENT_TYPE)):
        outcome = _outcome(record.event)
        if outcome is None or (wanted is not None and outcome.kind not in wanted):
            continue
        if entry_id is None or any(ref.entry_id == entry_id for ref in outcome.refs):
            found.append(outcome)
    return found


@dataclass(frozen=True)
class _Decision:
    ref: KnowledgeRevisionRef
    outcomes: tuple[KnowledgeOutcome, ...]
    #: The acknowledged occurrence to ask about again: the flag was confirmed still correct,
    #: and enough outcomes came after it. ``None`` to raise or update as usual.
    reopen: int | None


class RejectedWorkFlags:
    """Flag a revision once ``outcomes`` separate outcomes rejected work that relied on it.

    ``outcomes`` is the application's number; Cayu has none. Only outcomes of ``kinds``
    count (every kind by default), and only revisions in ``namespace`` that are current
    and active are flagged. Each rule needs its own ``reason`` code, since the code is what
    tells its flags apart.

    ``within``, when the application sets it, counts only outcomes that fall inside one
    span of that length, wherever in their history that span lies: the number reached
    over a longer time is not due. ``None`` counts every retained outcome.
    """

    def __init__(
        self,
        knowledge: KnowledgeStore,
        sessions: EventReader,
        notices: NoticeStore,
        *,
        outcomes: int,
        namespace: str,
        access_scope: KnowledgeAccessScope,
        kinds: Collection[str] | None = None,
        reason: str = REJECTED_WORK_REASON,
        writer: NoticeWriter | None = None,
        within: timedelta | None = None,
    ) -> None:
        if type(outcomes) is not int or outcomes < 1:
            raise ValueError("outcomes must be a whole number of at least 1.")
        if within is not None and (not isinstance(within, timedelta) or within <= timedelta(0)):
            raise ValueError("within must be a positive timedelta, or None for no window.")
        if not isinstance(notices, NoticeStore):
            raise TypeError("notices must be a NoticeStore.")
        if kinds is not None and (isinstance(kinds, str) or not kinds):
            raise ValueError("kinds must name at least one outcome kind, or be None for all.")
        self._knowledge = knowledge
        self._sessions = sessions
        self._notices = notices
        self._writer: NoticeWriter = writer or notices
        self.outcomes = outcomes
        self.namespace = require_durable_clean_nonblank(namespace, "namespace")
        self._scope = access_scope
        self.kinds = None if kinds is None else frozenset(knowledge_flag_reason(k) for k in kinds)
        self.reason = knowledge_flag_reason(reason)
        self.within = within

    async def flag(
        self, refs: Collection[KnowledgeRevisionRef] | None = None
    ) -> tuple[KnowledgeFlag, ...]:
        """Raise the flags due on ``refs`` (every revision with outcomes by default) that
        are current and active in the namespace; returns the flags raised or updated."""

        wanted = None if refs is None else set(refs)
        if wanted is not None and not wanted:
            return ()
        raised = []
        for decision in await self._decisions(wanted):
            if not await self._current(decision.ref):
                continue
            raised.append(await self._raise(decision))
        return tuple(raised)

    def producer(
        self, *, id: str = "cayu.rejected-work", version: str = "1"
    ) -> KnowledgeFlagProducer:
        """This rule as a producer for ``KnowledgeFlagMaintenance`` in the same namespace.

        Each pass reads the retained outcomes and finds every revision that reached the
        number; the pass confirms the revision is current and resolves this rule's flags
        it no longer finds, such as one on a revision that was edited.
        """

        async def scan() -> KnowledgeFlagScan:
            findings = []
            for decision in await self._decisions(None):
                # The pass only raises and updates, so the scan opens the flag again itself,
                # for a revision that is still current; the pass's raise then updates it.
                if decision.reopen is not None and await self._current(decision.ref):
                    await self._raise(decision)
                findings.append(self._finding(decision))
            return KnowledgeFlagScan(findings=tuple(findings))

        return KnowledgeFlagProducer(
            id=id, version=version, reasons=frozenset({self.reason}), scan=scan
        )

    async def _decisions(self, wanted: set[KnowledgeRevisionRef] | None) -> list[_Decision]:
        # The first report of each key counts, so a repeat neither adds to the count nor
        # moves it after a confirmation.
        by_ref: dict[KnowledgeRevisionRef, dict[str, KnowledgeOutcome]] = {}
        for outcome in await knowledge_outcomes(self._sessions, kinds=self.kinds):
            for ref in outcome.refs:
                if wanted is None or ref in wanted:
                    by_ref.setdefault(ref, {}).setdefault(outcome.key, outcome)
        due: dict[KnowledgeRevisionRef, tuple[KnowledgeOutcome, ...]] = {}
        counted: dict[KnowledgeRevisionRef, tuple[KnowledgeOutcome, ...]] = {}
        for ref, keys in by_ref.items():
            since = self._due_since(keys.values())
            if since is not None:
                counted[ref] = tuple(keys.values())
                # What made it due and everything after; older outcomes are left out.
                due[ref] = tuple(o for o in counted[ref] if o.reported_at >= since)
        if not due:
            return []
        flags = await current_knowledge_flags(
            self._notices, list(due), statuses=("open", "acknowledged")
        )
        decisions = []
        for ref, outcomes in due.items():
            mine = next((flag for flag in flags.get(ref, []) if flag.reason == self.reason), None)
            confirmed_at = (
                mine.notice.acknowledged_at
                if mine is not None and mine.status == "acknowledged"
                else None
            )
            reopen = (
                mine.notice.occurrence
                if mine is not None
                and confirmed_at is not None
                and self._due_since([o for o in counted[ref] if o.reported_at > confirmed_at])
                is not None
                else None
            )
            decisions.append(_Decision(ref, outcomes, reopen=reopen))
        return decisions

    def _due_since(self, outcomes: Collection[KnowledgeOutcome]) -> datetime | None:
        """Where the outcomes that make ``outcomes`` due begin, or ``None`` when they are
        not due: the oldest of them with no window, else the start of the newest span of
        ``within`` that holds the number, read from their own times, never the clock's."""

        times = sorted(o.reported_at for o in outcomes)
        if self.within is None:
            return times[0] if len(times) >= self.outcomes else None
        for end in range(len(times) - 1, self.outcomes - 2, -1):
            if times[end] - times[end - self.outcomes + 1] <= self.within:
                # The first within one window of the end; subtracting the window from a
                # time could pass the calendar's end for a very long window.
                return next(t for t in times if times[end] - t <= self.within)
        return None

    async def _raise(self, decision: _Decision) -> KnowledgeFlag:
        # Reopening is conditional on the acknowledged occurrence this decision read, in
        # the notice's own transaction: of two callers that both decided to ask again, the
        # second finds the occurrence the first opened and only updates it.
        finding = self._finding(decision)
        return await raise_knowledge_flag(
            self._writer,
            finding.ref,
            finding.reason,
            finding.title,
            text=finding.text,
            reopen=decision.reopen,
        )

    def _finding(self, decision: _Decision) -> KnowledgeFlagFinding:
        count = len(decision.outcomes)
        lines = [
            f"{o.kind} {o.key} ({o.reported_at.date().isoformat()})"
            + ("" if o.evidence is None else f": {o.evidence}")
            # Newest first, so a notice cut to fit keeps the latest evidence.
            for o in sorted(decision.outcomes, key=lambda o: o.reported_at, reverse=True)
        ]
        return KnowledgeFlagFinding(
            ref=decision.ref,
            reason=self.reason,
            title=f"Work relying on it was rejected in {count} separate outcomes",
            text="\n".join(lines),
        )

    async def _current(self, ref: KnowledgeRevisionRef) -> bool:
        try:
            entry = await self._knowledge.get_entry(ref.entry_id, access_scope=self._scope)
        except (KnowledgeAccessDenied, ResourceAccessDenied, KeyError):
            return False
        return (
            entry is not None
            and entry.id == ref.entry_id
            and entry.revision == ref.revision
            and entry.status is KnowledgeStatus.ACTIVE
            and entry.namespace == self.namespace
        )


__all__ = [
    "KNOWLEDGE_OUTCOME_EVENT_TYPE",
    "KNOWLEDGE_OUTCOME_KEY_MAX_BYTES",
    "KNOWLEDGE_RELIED_ON",
    "KNOWLEDGE_SHOWN_LOOKBACK",
    "REJECTED_WORK_REASON",
    "EventReader",
    "KnowledgeOutcome",
    "KnowledgeOutcomeSignal",
    "OutcomeReporter",
    "RejectedWorkFlags",
    "knowledge_outcome_key",
    "knowledge_outcomes",
    "knowledge_revision_shown",
    "knowledge_shown_as",
    "knowledge_shown_in_session",
    "report_knowledge_outcome",
]
