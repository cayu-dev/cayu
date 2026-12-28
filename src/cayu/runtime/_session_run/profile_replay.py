"""Execution-profile admission and replay checks."""

from __future__ import annotations

from cayu._request_refusals import never_starts
from cayu.approvals.tools import ResolutionActor, resolution_actor_payload
from cayu.egress.authority import EgressAuthorityChangeKind, EgressAuthorityTransitionState
from cayu.egress.transitions import EgressAuthorityTransitionRecord
from cayu.events import Event
from cayu.execution_profiles import (
    ExecutionProfileAdoptionIntent,
    ExecutionProfileAuthorityDecision,
    ExecutionProfileComponentClass,
    ExecutionProfileDecision,
    ExecutionProfileDecisionKind,
    ExecutionProfileIdentity,
    changed_execution_profile_components,
)
from cayu.sessions.records import Session


def _active_transition_matches_profile_decision(
    *,
    transition: EgressAuthorityTransitionRecord | None,
    session: Session,
    decision: ExecutionProfileDecision,
) -> bool:
    """Verify the complete durable activation tuple for profile admission."""

    return bool(
        transition is not None
        and transition.state is EgressAuthorityTransitionState.ACTIVE
        and transition.session_id == session.id
        and transition.environment_name == session.environment_name
        and transition.expected_authority == decision.expected_profile.egress_authority
        and transition.target_authority == decision.candidate_profile.egress_authority
        and transition.receipt is not None
    )


def _validate_replayed_profile_decision(
    *,
    event: Event,
    session: Session,
    candidate_profile: ExecutionProfileIdentity,
    intent: ExecutionProfileAdoptionIntent,
    adoption_request_fingerprint: str,
) -> tuple[
    ExecutionProfileDecisionKind,
    ExecutionProfileIdentity,
    ExecutionProfileIdentity,
    tuple[ExecutionProfileComponentClass, ...],
]:
    """Decode and authenticate one stored execution-profile adoption event."""
    payload = event.payload
    try:
        kind = ExecutionProfileDecisionKind(payload["decision"])
        expected_profile = ExecutionProfileIdentity.model_validate(payload["expected_profile"])
        persisted_candidate = ExecutionProfileIdentity.model_validate(payload["candidate_profile"])
        changed = tuple(
            ExecutionProfileComponentClass(component)
            for component in payload["changed_component_classes"]
        )
        authority_decision = ExecutionProfileAuthorityDecision(payload["authority_decision"])
        persisted_egress_authority_change = (
            None
            if "egress_authority_change" not in payload
            else EgressAuthorityChangeKind(payload["egress_authority_change"])
        )
        persisted_actor = payload["actor"]
        policy_identity = payload["policy_identity"]
        policy_reason = payload["policy_reason"]
        reason = payload["reason"]
        idempotency_identity = payload["idempotency_identity"]
        persisted_request_fingerprint = payload["adoption_request_fingerprint"]
    except (KeyError, TypeError, ValueError):
        raise RuntimeError("Durable execution-profile adoption evidence is malformed.") from None
    if (
        event.session_id != session.id
        or event.agent_name != session.agent_name
        or event.environment_name != session.environment_name
        or persisted_candidate != candidate_profile
        or changed != changed_execution_profile_components(expected_profile, persisted_candidate)
        or persisted_actor != resolution_actor_payload(intent.requested_by)
        or reason != intent.reason
        or idempotency_identity != intent.idempotency_key
        or persisted_request_fingerprint != adoption_request_fingerprint
        or type(policy_identity) is not str
        or not policy_identity.strip()
        or type(policy_reason) is not str
    ):
        raise never_starts(
            ValueError(
                "Execution-profile adoption idempotency key was already used for a different request."
            )
        )
    replayed = ExecutionProfileDecision(
        kind=kind,
        expected_profile=expected_profile,
        candidate_profile=persisted_candidate,
        changed_component_classes=changed,
        policy_identity=policy_identity,
        policy_reason=policy_reason,
        authority_decision=authority_decision,
        egress_authority_change=persisted_egress_authority_change,
        idempotency_identity=idempotency_identity,
        adoption_request_fingerprint=persisted_request_fingerprint,
        actor=ResolutionActor.model_validate(persisted_actor),
        reason=reason,
        event=event,
    )
    return replayed.kind, expected_profile, persisted_candidate, changed
