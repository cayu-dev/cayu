"""The doubts an approval covers, read before its claim (``cayu.knowledge._approved_call_check``)."""

from __future__ import annotations

from typing import Any

from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.deadlines import current_execution_deadline, effective_deadline


async def approval_knowledge_coverage_for(
    coordinator: Any,
    request: ToolApprovalRequest,
    decision: ToolApprovalDecision,
    session: Any,
    *,
    claimed: bool,
) -> dict[str, Any] | None:
    """The covered-doubts record for approving ``request``, read with the application's
    stores (``RecoveryCoordinator.approval_knowledge``), or ``None``: a denial, or an
    application that reads none. The claim's transform can't wait, so this runs before
    it; a doubt raised in between isn't covered and stops the call at dispatch. The
    request carries what its route knows about the person approving. When it says what
    their card showed and it would no longer show it, ``KnowledgeChangedSinceSeen`` is
    raised and nothing is claimed, so the call still waits. ``claimed`` is a retry of a
    decision already accepted, which is not judged again.

    The read gets the time the approval's own deadline leaves. That is the deadline the
    continuation runs under, which an application renews when the approval settles (a
    request's new deadline, or the time a top-level session had left when it paused); it
    is the current one here, and the session as loaded may still hold the expired one
    from before the pause. Only when nothing bounds the continuation does the session's
    stored deadline count. With none at all, the read isn't bounded; past it, what wasn't
    read isn't covered."""

    read = coordinator.approval_knowledge
    if read is None or decision is not ToolApprovalDecision.APPROVE:
        return None
    deadline = current_execution_deadline()
    if request.execution_deadline is not None:
        deadline = effective_deadline(request.execution_deadline, deadline)
    elif deadline.expires_at is None:
        deadline = session.execution_deadline
    return await read(
        request.session_id,
        request.approval_id,
        request._knowledge_withheld,
        deadline.remaining_seconds(),
        None if claimed else request._knowledge_as_seen,
    )
