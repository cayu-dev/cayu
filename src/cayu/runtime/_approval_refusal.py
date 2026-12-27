"""Whether this application could run a waiting tool call once a person approves it.

A paused call keeps the execution profile it started with, so approving it after a
deploy can be refused, and so can approving it after the session's deadline. This answers that beforehand, read-only, by the rules
``RecoveryCoordinator`` applies to an approval that asks for no profile adoption.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from cayu.deadlines import ExecutionDeadlineReport, task_event_deadline_from_metadata
from cayu.execution_profiles import (
    EgressAuthorityChangeKind,
    ExecutionProfileAdmissionBoundary,
    ExecutionProfileComponentClass,
    changed_execution_profile_components,
    execution_profile_egress_authority_change,
)
from cayu.runtime._approval_support import decided_too_late
from cayu.runtime._execution_profile_comparison import (
    ComparedSessionNotFound,
    SessionExecutionProfileUnavailable,
    SessionRegistrationMissing,
)
from cayu.runtime._pending_profile_adoption import approval_deferred_component_classes
from cayu.sessions._pending_approval_reader import (
    approval_resolution_intent_from_checkpoint,
    pending_approval_from_checkpoint,
)

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.sessions.records import Session


async def approval_refusal(app: CayuApp, session: Session) -> str | None:
    """Why approving the call ``session`` waits on would be refused here, or ``None``.

    ``None`` also covers what can't be told without running application code: an
    environment this process has not registered, which an approval may rebuild, and a
    change the application's ``ExecutionProfilePolicy`` may adopt without being asked.
    """

    session_id = session.id
    deadline = ExecutionDeadlineReport.from_metadata(
        session.metadata, top_level=session.parent_session_id is None
    )
    if deadline is not None and deadline.passed():
        if task_event_deadline_from_metadata(session.metadata).expired:
            return (
                "The deadline of the task event this session belongs to passed. "
                "A new execution_deadline can't extend it."
            )
        return (
            f"The session's execution deadline passed at {deadline.expires_at.isoformat()}. "
            "An approval can continue it only with a new execution_deadline."
        )
    try:
        compared = await app._compare_session_execution_profile(session_id)
    except SessionRegistrationMissing as missing:
        return None if missing.kind == "environment" else f"{missing.message}."
    except (ComparedSessionNotFound, SessionExecutionProfileUnavailable):
        return None
    if compared.boundary is not ExecutionProfileAdmissionBoundary.CONTINUATION:
        return None
    changed = changed_execution_profile_components(
        compared.stored_profile, compared.candidate_profile
    )
    if not changed:
        return None
    checkpoint = await app.session_store.load_checkpoint(session_id)
    approval = pending_approval_from_checkpoint(checkpoint, redactor=app._secret_redactor)
    if approval is None:
        # It was settled after the caller read that it waits.
        return None
    if app.execution_profile_policy_identity is None:
        if changed == (ExecutionProfileComponentClass.RUNTIME,):
            # An approval adopts a change of only Cayu itself.
            return None
    elif changed == (ExecutionProfileComponentClass.EGRESS_AUTHORITY,) and (
        execution_profile_egress_authority_change(
            compared.stored_profile, compared.candidate_profile
        )
        is EgressAuthorityChangeKind.NARROWER
    ):
        return None
    agent = app._get_registered_agent(compared.session.agent_name)
    # Approving an expired approval denies it, and a denial defers no class.
    intent = approval_resolution_intent_from_checkpoint(checkpoint, redactor=app._secret_redactor)
    if not decided_too_late(approval, intent, app._clock()) and approval_deferred_component_classes(
        approval, agent
    ).issuperset(changed):
        return None
    return (
        f"The execution profile changed in: {', '.join(changed)}. This application can't run "
        "the call under the profile it was proposed with."
    )


__all__ = ["approval_refusal"]
