"""Where a proposed call stands, for ``CayuApp.read_tool_call_proposal``.

The session's events say what happened to the call. Ending the session, by a close, a
stop or a denial that can't continue it, is written to its checkpoint before the events
that say so, and a process can die in between. Until they are all there, only the
checkpoint says how the session ended.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

from cayu.approvals.proposals import ToolCallProposalOutcome, ToolCallProposalStatus
from cayu.resource_access import _runtime_owned_store_access
from cayu.runtime._approval_refusal import approval_refusal
from cayu.runtime._approval_support import claimed_approval_decision
from cayu.runtime._session_abandonment import (
    abandoned_session_from_checkpoint,
    with_recorded_ending,
)
from cayu.runtime._session_queries import query_all_event_records
from cayu.sessions._pending_approval_reader import (
    PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,
    ApprovalResolutionIntent,
    approval_resolution_intent_from_checkpoint,
    pending_approval_from_checkpoint,
)
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.queries import TOOL_PROPOSAL_PROVIDER_NAMES
from cayu.sessions.records import Session, SessionStatus

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.events import Event


async def _public_events(app: CayuApp, session_id: str) -> list[Event]:
    records = await query_all_event_records(
        app.session_store, EventQuery(session_id=session_id, limit=1000)
    )
    if not records:
        raise ValueError(f"Session {session_id} has no events, so nothing says what it proposes.")
    return [app._project_persisted_event_record_for_exposure(record).event for record in records]


async def read_tool_call_proposal(app: CayuApp, session_id: str) -> ToolCallProposalOutcome | None:
    """See ``CayuApp.read_tool_call_proposal``."""

    if type(session_id) is not str or not session_id.strip():
        raise ValueError("session_id must be a non-blank string.")
    session = await app.session_store.load(session_id)
    if session is None:
        return None
    try:
        return await _read(app, session)
    except Exception:
        # A deletion between two reads leaves the later one nothing, or refuses it.
        if await app.session_store.load(session_id) is None:
            return None
        raise


async def _read(app: CayuApp, session: Session) -> ToolCallProposalOutcome:
    session_id = session.id
    if session.provider_name not in TOOL_PROPOSAL_PROVIDER_NAMES:
        raise ValueError(f"Session {session_id} is not a tool-call proposal.")
    events = await _public_events(app, session_id)
    outcome = ToolCallProposalOutcome.from_events(events)
    pending = outcome.status is ToolCallProposalStatus.PENDING_APPROVAL
    # Who denied it is in the record, when the denial's own event isn't written yet.
    unnamed = outcome.status is ToolCallProposalStatus.DENIED and outcome.decided_at is None
    if (
        outcome.status is not ToolCallProposalStatus.UNSETTLED
        and not unnamed
        and (outcome.abandoned or session.status is SessionStatus.COMPLETED)
    ):
        # The events tell all of it: what a settled call ordinarily reads as.
        return outcome
    # Before the checkpoint: when the wait ends during this, that says so, not the refusal.
    refusal = None
    if pending:
        # The caller has read the session; what it runs under is the runtime's to compare.
        async with _runtime_owned_store_access():
            refusal = await approval_refusal(app, session)
    checkpoint = await app.session_store.load_checkpoint(session_id) or {}
    intent = None
    if PENDING_TOOL_APPROVAL_CHECKPOINT_KEY in checkpoint:
        # The approval stays there while its decision is carried out, the tool's run included,
        # and after a stop that leaves the decision to be carried out again.
        intent = approval_resolution_intent_from_checkpoint(checkpoint)
        if pending and intent is None:
            return outcome.model_copy(update={"approval_refusal": refusal})
    record = abandoned_session_from_checkpoint(checkpoint)
    if record is not None:
        session = await app.session_store.load(session_id) or session
    if record is not None or pending:
        # The wait ended after the events were read, or its events aren't all written yet.
        events = await _public_events(app, session_id)
        if record is not None:
            events = [
                event.model_copy(update={"payload": app.redact_json(event.payload)})
                for event in with_recorded_ending(events, session, record)
            ]
        outcome = ToolCallProposalOutcome.from_events(events)
    if record is not None:
        outcome = outcome.model_copy(update={"abandoned": True})
    if outcome.status is ToolCallProposalStatus.PENDING_APPROVAL:
        outcome = outcome.model_copy(update={"status": ToolCallProposalStatus.UNSETTLED})
    if (
        outcome.status is ToolCallProposalStatus.UNSETTLED
        and outcome.decision is None
        and outcome.decided_at is None
        and intent is not None
    ):
        # The checkpoint keeps what was decided and when. Who did comes with the event.
        return outcome.model_copy(update=_claimed_decision(checkpoint, intent, app._clock()))
    return outcome


def _claimed_decision(
    checkpoint: dict[str, Any], intent: ApprovalResolutionIntent, now: datetime
) -> dict[str, Any]:
    """What the stored decision says before any event does.

    An approval that had expired by the time it was answered is ``expired`` with no
    ``decided_at`` yet, because an expiry is nobody's decision until its event says so.
    """

    approval = pending_approval_from_checkpoint(checkpoint)
    if approval is None:
        return {}
    decision = claimed_approval_decision(approval, intent, now)
    decided_at = None if decision == "expired" else intent.pause_resolved_at
    return {"decision": decision, "decided_at": decided_at}


__all__ = ["read_tool_call_proposal"]
