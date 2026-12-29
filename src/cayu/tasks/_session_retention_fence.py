"""Invocation ordering for provisional task-retention claims."""

from hashlib import sha256
from uuid import uuid4

from cayu._validation import require_clean_nonblank
from cayu.sessions.invocation import SessionInvocationBinding
from cayu.tasks.records import TaskSessionClosureClaim


class RetentionEpochConflict(ValueError):
    """The predecessor changed after the caller checked session authority."""


def retention_epoch(
    session_id: str, session_instance_id: str, run_epoch: int
) -> tuple[str, str, int]:
    session_id = require_clean_nonblank(session_id, "session_id")
    SessionInvocationBinding.validate_session_instance_id(session_instance_id)
    if type(run_epoch) is not int or run_epoch < 0:
        raise ValueError("Retention epoch must be a non-negative integer.")
    return session_id, session_instance_id, run_epoch


def require_retention_predecessor(
    floor: tuple[str, int] | None,
    session_instance_id: str,
    expected_session_instance_id: str | None,
) -> None:
    if expected_session_instance_id is not None:
        SessionInvocationBinding.validate_session_instance_id(expected_session_instance_id)
    current = None if floor is None else floor[0]
    if current != session_instance_id and current != expected_session_instance_id:
        raise RetentionEpochConflict("Task retention incarnation changed before epoch admission.")


def require_current_retention_claim(
    claim: TaskSessionClosureClaim, floor: tuple[str, int] | None
) -> None:
    if floor is not None and retention_claim_superseded(claim, floor[0], floor[1]):
        raise ValueError("Task retention claim belongs to a superseded invocation.")


def retention_claim_superseded(
    claim: TaskSessionClosureClaim,
    instance_id: str,
    run_epoch: int,
) -> bool:
    return claim.retention_run_epoch is not None and (
        claim.retention_instance_id != instance_id or claim.retention_run_epoch < run_epoch
    )


def _plan_digest(session_id: str, version: str) -> str:
    return sha256(f"cayu:session-abandonment:{version}:{session_id}".encode()).hexdigest()


def new_abandonment_plan(session_id: str) -> str:
    # A failed attempt may release only its own plan, even if cleanup is delayed.
    return _plan_digest(session_id, "attempt")[:32] + uuid4().hex


def is_abandonment_plan(session_id: str, plan_id: str) -> bool:
    return plan_id.startswith(_plan_digest(session_id, "attempt")[:32]) or plan_id in {
        _plan_digest(session_id, "v1"),
    }


def admit_retained_claim(
    existing: TaskSessionClosureClaim, claim: TaskSessionClosureClaim, *, plan_release: bool
) -> TaskSessionClosureClaim:
    """Join an identical abandonment under the store lock, preserving every release identity."""
    if existing == claim:
        return existing
    if (
        plan_release
        and claim.purpose == "retention"
        and claim.retention_run_epoch is not None
        and not claim.additional_plan_ids
        and is_abandonment_plan(claim.session_id, claim.plan_id)
        and is_abandonment_plan(claim.session_id, existing.plan_id)
        and existing.model_copy(update={"plan_id": claim.plan_id, "additional_plan_ids": ()})
        == claim
    ):
        if claim.plan_id in (existing.plan_id, *existing.additional_plan_ids):
            return existing
        return existing.model_copy(
            update={"additional_plan_ids": (*existing.additional_plan_ids, claim.plan_id)}
        )
    raise ValueError("Task closure claim conflicts with its retained authority.")


def remaining_retention_claim(
    claim: TaskSessionClosureClaim,
    instance_id: str,
    run_epoch: int,
    *,
    release_plan_id: str | None,
) -> TaskSessionClosureClaim | None:
    """A later invocation supersedes every holder. A failed close drops only its own."""
    if retention_claim_superseded(claim, instance_id, run_epoch):
        return None
    if release_plan_id is None or claim.retention_run_epoch != run_epoch:
        return claim
    plans = (claim.plan_id, *claim.additional_plan_ids)
    if release_plan_id not in plans:
        return claim
    remaining = tuple(plan for plan in plans if plan != release_plan_id)
    if not remaining:
        return None
    return claim.model_copy(update={"plan_id": remaining[0], "additional_plan_ids": remaining[1:]})
