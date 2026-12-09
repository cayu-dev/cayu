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

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol, cast

from pydantic import BaseModel, ConfigDict, field_validator

from cayu._resource_access_errors import ResourceAccessDenied
from cayu._validation import (
    MAX_SESSION_ID_BYTES,
    require_durable_clean_nonblank,
    require_durable_nonblank,
)
from cayu.events import Event, EventType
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
from cayu.sessions.event_queries import EventQuery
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
) -> tuple[KnowledgeRevisionRef, ...]:
    """The exact revisions the session was shown in one of the ways ``shown`` names,
    first seen first.

    Read from its ``knowledge.lookup`` events. A lookup recorded before lookups carried
    revisions names none; one recorded before they said what was shown counts each
    revision it returned as shown as a preview.
    """

    wanted = knowledge_shown_as(shown)
    refs: dict[KnowledgeRevisionRef, None] = {}
    query = EventQuery(session_id=session_id, event_type=EventType.KNOWLEDGE_LOOKUP)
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
    payload: dict[str, object] = {
        "key": key,
        "kind": kind,
        "refs": [ref.model_dump() for ref in chosen],
    }
    if evidence is not None:
        payload["evidence"] = evidence
    event = await app.emit_event(
        Event(type=KNOWLEDGE_OUTCOME_EVENT_TYPE, session_id=session_id, payload=payload)
    )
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
    try:
        return KnowledgeOutcome.model_validate(
            {
                "key": payload.get("key"),
                "kind": payload.get("kind"),
                "session_id": event.session_id,
                "refs": refs,
                "evidence": payload.get("evidence"),
                "reported_at": at.replace(tzinfo=UTC) if at.tzinfo is None else at.astimezone(UTC),
            }
        )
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
    ) -> None:
        if type(outcomes) is not int or outcomes < 1:
            raise ValueError("outcomes must be a whole number of at least 1.")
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
        due = {
            ref: tuple(keys.values()) for ref, keys in by_ref.items() if len(keys) >= self.outcomes
        }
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
                and sum(o.reported_at > confirmed_at for o in outcomes) >= self.outcomes
                else None
            )
            decisions.append(_Decision(ref, outcomes, reopen=reopen))
        return decisions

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
    "REJECTED_WORK_REASON",
    "EventReader",
    "KnowledgeOutcome",
    "OutcomeReporter",
    "RejectedWorkFlags",
    "knowledge_outcome_key",
    "knowledge_outcomes",
    "knowledge_shown_as",
    "knowledge_shown_in_session",
    "report_knowledge_outcome",
]
