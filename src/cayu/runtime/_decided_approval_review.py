"""Read back what a decided tool approval was about, under the human review policy of now."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from cayu._event_schema import private_event_linkage_value
from cayu._validation import copy_json_value
from cayu.approvals._recorded_decision import (
    APPROVAL_DECISION_EVENT_TYPES,
    ApprovalDecision,
    closed_approval_decision,
    recorded_approval_decision,
)
from cayu.approvals.review import (
    DecidedApprovalUnavailable,
    DecidedApprovalView,
    HumanReviewCall,
    HumanReviewContext,
    HumanReviewPlannedRun,
    HumanReviewSource,
    build_review,
    require_review_authority,
)
from cayu.approvals.tools import (
    PendingToolCallApproval,
)
from cayu.events import Event, EventType
from cayu.runtime._approval_support import claimed_approval_decision
from cayu.runtime._event_projection import public_event_linkage_sequence
from cayu.runtime._recovery_coordinator import _refuse_controller_fork
from cayu.runtime._session_abandonment import stranded_approval_denial
from cayu.runtime._tool_execution import APPROVED_ARGUMENTS_TERMINAL_FIELD
from cayu.sessions import _pending_approval_reader as pending_approval_reader
from cayu.sessions._pending_tool_round import PENDING_TOOL_ROUND_CHECKPOINT_KEY, PendingToolRound
from cayu.sessions.event_queries import EventQuery

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.sessions.store import SessionStore

_ENDS = (EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED, EventType.TOOL_CALL_BLOCKED)


class _Decided(NamedTuple):
    asked: Event | None
    decision: ApprovalDecision | None
    changed: bool


async def inspect_decided_approval(
    app: CayuApp, session_id: str, approval_id: str, context: HumanReviewContext
) -> DecidedApprovalView:
    """See ``CayuApp.inspect_decided_approval``. Both ids may be the public ones."""

    view = await _inspect(app, session_id, approval_id, context)
    return view.model_copy(update={"session_id": session_id, "approval_id": approval_id})


async def _inspect(
    app: CayuApp, session_id: str, approval_id: str, context: HumanReviewContext
) -> DecidedApprovalView:
    store = app._runtime_session_store
    try:
        session_id = await app._resolve_public_session_id(session_id)
    except ValueError:
        # Nothing stored has this public id, or not any more.
        session = None
    else:
        session = await store.load(session_id)
    # The policy decides before the approval is looked for, and is asked about a missing
    # session too, so nobody it refuses learns what exists.
    policy = require_review_authority(
        app._recovery_coordinator._human_review_policy,
        context,
        session_id=session_id,
        session_metadata={} if session is None else session.metadata,
        action="inspect",
    )

    def unavailable(reason: DecidedApprovalUnavailable, **known: Any) -> DecidedApprovalView:
        return DecidedApprovalView(
            status="unavailable",
            reason=reason,
            session_id=session_id,
            approval_id=approval_id,
            **known,
        )

    if session is None:
        return unavailable("session_not_found")
    _refuse_controller_fork(session)
    approval_id = await _private_approval_id(store, session_id, approval_id)
    checkpoint = await store.load_checkpoint(session_id)
    waiting = pending_approval_reader.pending_approval_from_checkpoint(
        checkpoint, redactor=app._secret_redactor
    )
    claim = claimed = None
    if waiting is not None and waiting.approval_id == approval_id:
        # It stays in the checkpoint while its decision is carried out.
        claim = pending_approval_reader.approval_resolution_intent_from_checkpoint(
            checkpoint, redactor=app._secret_redactor
        )
        if claim is None:
            return unavailable("still_open")
        claimed = claimed_approval_decision(waiting, claim, app._clock())
    asked, decision, changed = await _events(store, session_id, approval_id)
    # The first record of the decision wins: the claim, its events, and for a denial that
    # couldn't continue its session, the ending, written before its events.
    decision = claimed or decision
    changed = changed or (claim is not None and claim.approved_arguments is not None)
    if decision is None and stranded_approval_denial(checkpoint, approval_id) is not None:
        decision = "denied"
    if asked is None:
        return unavailable("approval_not_found")
    proposed = await _proposed_round(store, session_id, asked)
    if proposed is None:
        return unavailable("arguments_not_stored", decision=decision, changed_by_approver=changed)
    shown = {call["tool_call_id"]: call for call in asked.payload["approval"]["tool_calls"]}
    calls = tuple(
        HumanReviewCall(
            tool_call_id=call.tool_call_id,
            tool_name=call.tool_name,
            on_grant=pending_approval_reader.call_on_grant(
                PendingToolCallApproval(
                    tool_call_id=call.tool_call_id,
                    tool_name=call.tool_name,
                    policy_evidence=shown[call.tool_call_id].get("policy_evidence"),
                    policy_decision=shown[call.tool_call_id].get("policy_decision"),
                )
            ),
            # The approval's event has them without their arguments, which nothing keeps.
            planned_runs=tuple(
                HumanReviewPlannedRun(tool_name=run["tool_name"], place=run["place"])
                for run in shown[call.tool_call_id].get("planned_runs", ())
            ),
        )
        for call in proposed.tool_calls
    )
    publication = proposed.assistant_publication
    view = build_review(
        policy=policy,
        context=context,
        source=HumanReviewSource(
            kind="tool_approval",
            interaction_id=approval_id,
            tool_round_id=proposed.tool_round_id,
            tool_call_id=asked.payload["tool_call_id"],
            secret_resolution_scope=(
                "unknown" if publication is None else publication.secret_resolution_scope
            ),
            calls=calls,
            arguments_by_call={
                call.tool_call_id: copy_json_value(call.arguments, "review arguments")
                for call in proposed.tool_calls
            },
            decided=True,
        ),
        session_id=session.id,
        session_instance_id=session.instance_id,
        authoritative_content=None,
        redactor=app._secret_redactor,
        now=app._clock(),
    )
    policy.audit(action="inspect", status=view.status)
    if view.status != "permitted":
        # A tool can name a place after an argument, so a plan is withheld with the arguments.
        calls = tuple(call.model_copy(update={"planned_runs": ()}) for call in calls)
    # Its reference is left out: nothing can be decided from this.
    return DecidedApprovalView(
        status=view.status,
        reason=None if view.status == "permitted" else "withheld_by_policy",
        session_id=session_id,
        approval_id=approval_id,
        decision=decision,
        changed_by_approver=changed,
        calls=calls,
        fields=view.fields,
        summary=view.summary,
    )


async def _private_approval_id(store: SessionStore, session_id: str, approval_id: str) -> str:
    """The stored id behind a public one, which names the event it was shown on."""

    sequence = public_event_linkage_sequence(approval_id, field_name="approval_id")
    if sequence is None:
        return approval_id
    query = EventQuery(session_id=session_id, after_sequence=sequence - 1, limit=1)
    records = await store.query_events(query)
    if not records or records[0].sequence != sequence:
        return approval_id
    private = private_event_linkage_value(records[0].event, field_name="approval_id")
    return private or approval_id


async def _events(store: SessionStore, session_id: str, approval_id: str) -> _Decided:
    asked, decision, changed = None, None, False
    query = EventQuery(
        session_id=session_id,
        event_types=(
            EventType.TOOL_CALL_APPROVAL_REQUESTED,
            *APPROVAL_DECISION_EVENT_TYPES,
            *_ENDS,
        ),
    )
    records = await store.query_events(query)
    while records:
        more = query.model_copy(update={"after_sequence": records[-1].sequence})
        records += (page := await store.query_events(more))
        if not page:
            break
    for event in (record.event for record in records):
        if event.payload.get("approval_id") != approval_id:
            continue
        if event.type == EventType.TOOL_CALL_APPROVAL_REQUESTED:
            asked = event
        decision = decision or recorded_approval_decision(event)
        changed = changed or event.payload.get(APPROVED_ARGUMENTS_TERMINAL_FIELD) is True
        changed = changed or "arguments_revision" in event.payload
        closed = closed_approval_decision(event)
        changed = changed or (closed is not None and closed.get("changed_by_approver") is True)
    return _Decided(asked, decision, changed)


async def _proposed_round(
    store: SessionStore, session_id: str, asked: Event
) -> PendingToolRound | None:
    """The round as the model's completed step stored it, privately, with its arguments."""

    step, attempt = asked.payload["model_step_id"], 0
    while True:
        stage = await store.load_model_completion_stage(session_id, f"{step}:dispatch:{attempt}")
        if stage is None:
            return None
        for change in () if stage.publication is None else stage.publication.mutation.operations:
            if change.key == PENDING_TOOL_ROUND_CHECKPOINT_KEY and change.action == "set":
                proposed = PendingToolRound.model_validate(change.value)
                if proposed.tool_round_id == asked.payload["tool_round_id"]:
                    return proposed
        attempt += 1
