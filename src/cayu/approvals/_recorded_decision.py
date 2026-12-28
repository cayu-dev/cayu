"""What one stored event says was decided about a tool approval, or that it ended undecided."""

from __future__ import annotations

from typing import Any, Literal, get_args

from cayu.events import Event, EventType

ApprovalDecision = Literal["approved", "denied", "expired"]

APPROVAL_DECISION_EVENT_TYPES = (
    EventType.SESSION_RESUMED,
    EventType.TOOL_CALL_APPROVED,
    EventType.TOOL_CALL_APPROVAL_DENIED,
    EventType.TOOL_CALL_APPROVAL_EXPIRED,
    EventType.SESSION_FAILED,
)
# In a close: what somebody had decided about the approval before the session was closed.
CLOSED_APPROVAL_DECISION_FIELD = "approval_decision"
APPROVAL_END_EVENT_TYPES = (EventType.SESSION_FAILED, EventType.SESSION_INTERRUPTED)


def recorded_approval_decision(event: Event) -> ApprovalDecision | None:
    """The decision ``event`` records about its ``approval_id``, or ``None``.

    An approval is decided once, for its whole round, and its first event says how: the
    session's resumption, or the denial when the session couldn't continue. The ones that
    follow carry it out. An expiry is carried out as a denial, marked ``expired``.
    """

    payload = event.payload
    if type(payload.get("approval_id")) is not str:
        return None
    if event.type == EventType.TOOL_CALL_APPROVAL_EXPIRED:
        return "expired"
    if event.type == EventType.TOOL_CALL_APPROVED:
        return "approved"
    if event.type == EventType.TOOL_CALL_APPROVAL_DENIED:
        return "expired" if payload.get("expired") is True else "denied"
    if event.type == EventType.SESSION_RESUMED and type(payload.get("decision")) is str:
        if payload.get("expired") is True:
            return "expired"
        return "approved" if payload["decision"] == "approve" else "denied"
    if event.type == EventType.SESSION_FAILED and payload.get("abandoned") is True:
        # Only two endings name an approval: a close, and a denial that ended its session.
        if payload.get("closed") is not True:
            return "denied"
        closed = closed_approval_decision(event)
        return None if closed is None else closed["decision"]
    return None


def closed_approval_decision(event: Event) -> dict[str, Any] | None:
    """What a close says was decided before it: the decision, who, when and why.

    A decision is stored before the session's resumption is published. When its process
    died in between, no event says it, and the close carries it.
    """

    closed = event.payload.get(CLOSED_APPROVAL_DECISION_FIELD)
    if event.type != EventType.SESSION_FAILED or type(closed) is not dict:
        return None
    return closed if closed.get("decision") in get_args(ApprovalDecision) else None


def approval_ended_with_session(event: Event) -> str | None:
    """The approval that ``event`` ended by closing or stopping its session, or ``None``.

    When neither it nor an event before it records a decision, nobody decided.
    """

    ended: object = None
    if event.type == EventType.SESSION_FAILED:
        if event.payload.get("abandoned") is True and event.payload.get("closed") is True:
            ended = event.payload.get("approval_id")
    elif event.type == EventType.SESSION_INTERRUPTED:
        # Only a stop has it: an ordinary pause names its approval without closing it.
        intent = event.payload.get("approval_close_intent")
        ended = intent.get("approval_id") if type(intent) is dict else None
    return ended if type(ended) is str else None
