"""``CayuApp.propose_tool_call_once``: one live proposal about each subject.

The proposals about a subject are sessions with numbered IDs under a prefix that only this
agent, tool and subject give. The next one is raised only after the last one ended for good,
so the last is the current one and no other record is needed. A session ID is used once, so
two callers who both find the last one ended raise one proposal. The last one is the greatest
number of the sessions and of the receipts that deleted ones left. When that is a receipt, the
subject is refused: the call may have run, and nothing says so. An ``ask_again`` isn't asked
about it, since it is never given a call that completed or was denied.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from cayu._validation import canonical_durable_json_bytes
from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
from cayu.approvals.proposals import (
    ToolCallProposalOutcome,
    ToolCallProposalStatus,
    _require_secret_free_subject,
)
from cayu.runtime._session_abandonment import held_work
from cayu.runtime._tool_call_once import _TASK_FIELDS, read_or_continue
from cayu.session_metadata import MAX_SESSION_TITLE_LENGTH
from cayu.sessions._numbered_ids import numbered_session_id, session_number
from cayu.sessions._tool_call_proposal_record import session_tool_call_proposal
from cayu.sessions.idempotent_runs import RunOnceSessionDeleted
from cayu.sessions.queries import TOOL_PROPOSAL_PROVIDER_NAMES
from cayu.sessions.records import Session, SessionStatus, SessionStatusConflict
from cayu.sessions.recovery import SessionExecutionInProgress

if TYPE_CHECKING:
    from cayu.applications import CayuApp

# Closed by this actor means: to be asked again, whoever finds it. A process that died
# between the close and the next proposal leaves that to the next caller.
_CLOSER = ResolutionActor(
    subject="cayu:propose-tool-call-once", source=ResolutionActorSource.SYSTEM
)
_NEVER_ANSWERED = "The proposal stopped, and nobody can answer it any more."
_ASKED_TWICE = "The subject has a later proposal."
_ENDED = frozenset({SessionStatus.COMPLETED, SessionStatus.FAILED})


@dataclass(frozen=True, slots=True)
class _Subject:
    """The numbered session IDs of one agent's proposals of one tool about one subject."""

    agent_name: str
    tool_name: str
    prefix: str

    @classmethod
    def of(cls, agent_name: str, tool_name: str, subject: str) -> _Subject:
        named = canonical_durable_json_bytes([agent_name, tool_name, subject], "subject")
        return cls(agent_name, tool_name, f"tool-proposal-{sha256(named).hexdigest()}-")

    def session_id(self, number: int) -> str:
        return numbered_session_id(self.prefix, number)

    def number(self, session_id: str) -> int | None:
        return session_number(self.prefix, session_id)

    async def last(self, app: CayuApp, before: int | None = None) -> Session | None:
        """The last proposal, or the last one before a number.

        A session that took an ID of the row without being one of these proposals is passed
        over.
        """

        store = app.session_store
        while (
            session := await store.load_last_numbered_session(self.prefix, before=before)
        ) is not None and not self.owns(session):
            before = self.number(session.id)
        return session

    async def refuse_deleted(self, app: CayuApp, after: int) -> None:
        """Refuse the subject when a proposal later than number ``after`` was deleted."""

        number = await app.session_store.last_retired_session_number(self.prefix)
        if number is not None and number > after:
            session_id = self.session_id(number)
            raise RunOnceSessionDeleted(
                session_id,
                f"The last proposal of {self.tool_name!r} about this subject, session "
                f"{session_id!r}, was deleted, so what became of it is unknown; nothing was "
                "asked. Use another subject to ask again.",
            )

    def owns(self, session: Session) -> bool:
        record = session_tool_call_proposal(session.metadata)
        return (
            session.provider_name in TOOL_PROPOSAL_PROVIDER_NAMES
            and self.number(session.id) is not None
            and record is not None
            and (session.agent_name, record["tool_name"]) == (self.agent_name, self.tool_name)
        )


def _title(subject: str) -> str | None:
    """The subject as the title that names its sessions, whose IDs hold only a digest."""

    line = "".join(char if char.isprintable() else " " for char in subject)
    return " ".join(line.split())[:MAX_SESSION_TITLE_LENGTH] or None


async def propose_tool_call_once(
    app: CayuApp,
    agent_name: str,
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    *,
    subject: str,
    ask_again: Callable[[ToolCallProposalOutcome], bool] | None,
    fields: Mapping[str, Any],
) -> ToolCallProposalOutcome:
    if type(subject) is not str or not subject.strip():
        raise ValueError("subject must be a non-blank string.")
    if ask_again is not None and not callable(ask_again):
        raise TypeError("ask_again must be a function of the ended proposal's outcome.")
    if owned := sorted({"session_id", *_TASK_FIELDS}.intersection(fields)):
        raise ValueError(
            f"propose_tool_call_once doesn't take {', '.join(owned)}: subject names the "
            "sessions, and propose_tool_call attaches a call to a task."
        )
    # It is recorded as the sessions' title.
    title = _title(subject)
    _require_secret_free_subject(app._secret_redactor, subject, title)
    fields = {"title": title, **fields}
    # Before a proposal is closed for one that can't be raised.
    app._get_registered_agent(agent_name)
    row = _Subject.of(agent_name, tool_name, subject)
    session = await row.last(app)
    last = 0 if session is None else row.number(session.id) or 0
    # After the sessions: one deleted since they were read has its receipt.
    await row.refuse_deleted(app, last)
    if session is not None:
        outcome, stopped = await read_or_continue(app, session, fields)
        outcome, ended = await _end(app, session.id, outcome, stopped, ask_again or _unanswered)
        if not ended:
            return outcome
    number = last + 1
    while True:
        session_id = row.session_id(number)
        try:
            outcome = await app.propose_tool_call(
                agent_name, tool_name, arguments, session_id=session_id, **fields
            )
        except ValueError:
            session = await app.session_store.load(session_id)
            if session is None:
                # Another caller's, deleted already.
                await row.refuse_deleted(app, number - 1)
                raise
            if not row.owns(session):
                # Something else took the ID.
                number += 1
                continue
            # Another caller asked first; theirs is the current proposal.
            outcome, _ = await read_or_continue(app, session, fields)
            return outcome
        return await _keep_the_last(app, row, session_id, outcome, fields)


async def _keep_the_last(
    app: CayuApp,
    row: _Subject,
    session_id: str,
    outcome: ToolCallProposalOutcome,
    fields: Mapping[str, Any],
) -> ToolCallProposalOutcome:
    """Leave one proposal waiting when an ended one was deleted while callers asked again.

    They then count from different sessions and can ask under different numbers. Whoever
    asks later sees the other's proposal, before or after its own.
    """

    last = await row.last(app)
    if last is not None and last.id != session_id:
        outcome = await _close(app, session_id, _ASKED_TWICE)
        if outcome.status is not ToolCallProposalStatus.CLOSED:
            return outcome
        outcome, _ = await read_or_continue(app, last, fields)
        return outcome
    earlier = await row.last(app, before=row.number(session_id))
    if earlier is not None and earlier.status not in _ENDED:
        await _close(app, earlier.id, _ASKED_TWICE)
    return outcome


def _unanswered(outcome: ToolCallProposalOutcome) -> bool:
    """What is asked again by default: a call no person approved and that can't have run."""

    if outcome.status is ToolCallProposalStatus.EXPIRED:
        return True  # Decided too, by the runtime.
    if outcome.decided_at is not None:
        return False
    if outcome.status is ToolCallProposalStatus.UNSETTLED:
        return not outcome.abandoned
    # One that waited for a person and then failed was answered, whatever its events say.
    return outcome.status is ToolCallProposalStatus.CLOSED or outcome.approval_id is None


async def _end(
    app: CayuApp,
    session_id: str,
    outcome: ToolCallProposalOutcome,
    stopped: Exception | None,
    ask_again: Callable[[ToolCallProposalOutcome], bool],
) -> tuple[ToolCallProposalOutcome, bool]:
    """The outcome, and whether it ended so that the subject is to be asked about again."""

    if outcome.status is ToolCallProposalStatus.PENDING_APPROVAL:
        if outcome.approval_refusal is not None:
            outcome = await _close(app, session_id, outcome.approval_refusal)
    elif outcome.status is ToolCallProposalStatus.UNSETTLED and not outcome.abandoned:
        # A call raised without asking a person may have started.
        never_answered = outcome.decided_at is None and (
            outcome.tool_call_id is None or outcome.approval_id is not None
        )
        if (
            not never_answered
            or isinstance(stopped, SessionExecutionInProgress)
            or held_work(await app.session_store.load_checkpoint(session_id))
            or not ask_again(outcome)
        ):
            return outcome, False
        session = await app.session_store.load(session_id)
        if session is not None and session.status is SessionStatus.FAILED:
            return outcome, True
        # Closed, so that nothing raises this call beside the next one.
        outcome = await _close(app, session_id, _NEVER_ANSWERED)
    if outcome.status in {
        ToolCallProposalStatus.PENDING_APPROVAL,
        ToolCallProposalStatus.COMPLETED,
        ToolCallProposalStatus.DENIED,
    } or (outcome.status is ToolCallProposalStatus.UNSETTLED and not outcome.abandoned):
        return outcome, False
    if outcome.status is ToolCallProposalStatus.CLOSED and outcome.closed_by == _CLOSER:
        return outcome, True
    return outcome, bool(ask_again(outcome))


async def _close(
    app: CayuApp, session_id: str, reason: str, *, closed_by: ResolutionActor = _CLOSER
) -> ToolCallProposalOutcome:
    """Close the proposal unless a person or another process got there first, and read it."""

    # The session comes first: a decision made after it moves the epoch or is held.
    session = await app.session_store.load(session_id)
    current = await app.read_tool_call_proposal(session_id)
    if session is not None and current is not None:
        with suppress(SessionStatusConflict):
            await app._session_abandonment.close_unanswered(
                session,
                reason=reason,
                closed_by=closed_by,
                waiting_on=current.approval_id
                if current.status is ToolCallProposalStatus.PENDING_APPROVAL
                else None,
            )
        current = await app.read_tool_call_proposal(session_id)
    if current is None:
        raise RunOnceSessionDeleted(
            session_id,
            f"Session {session_id!r} was deleted while it was closed, so what became of its "
            "call is unknown.",
        )
    return current
