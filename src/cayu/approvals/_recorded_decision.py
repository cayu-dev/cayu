"""What one stored event says was decided about a tool approval."""

from __future__ import annotations

from typing import Literal

from cayu.events import Event, EventType

ApprovalDecision = Literal["approved", "denied", "expired"]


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
    return None
