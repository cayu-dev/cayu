"""Human-review inspection, long-field reads, and decision binding for RecoveryCoordinator."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from cayu.approvals.review import (
    HumanReviewConflict,
    HumanReviewContext,
    HumanReviewDenied,
    HumanReviewLongFieldView,
    HumanReviewPolicy,
    HumanReviewReference,
    HumanReviewSource,
    HumanReviewView,
    build_long_field,
    build_review,
    require_current_review,
    require_review_authority,
)
from cayu.approvals.tools import ToolPolicyEvidence
from cayu.approvals.user_input import user_input_lifecycle_authority_from_checkpoint
from cayu.runtime import _approval_support as approval_support
from cayu.runtime._approval_support import _pending_approval_and_round_for_atomic_claim
from cayu.runtime._pending_profile_adoption import PausedCallRevalidationResult
from cayu.sessions import _pending_approval_reader as pending_approval_reader
from cayu.sessions.fork_overlays import carries_fork_overlay
from cayu.sessions.records import Session, SessionStatus

if TYPE_CHECKING:
    from cayu.runtime._recovery_coordinator import RecoveryCoordinator

_SKIP_PAUSED_CALL_REVALIDATION: ContextVar[bool] = ContextVar(
    "_skip_paused_call_revalidation", default=False
)


@contextmanager
def skip_paused_call_revalidation() -> Iterator[None]:
    """Skip paused-call policy revalidation for list-summary human-review reads."""

    token = _SKIP_PAUSED_CALL_REVALIDATION.set(True)
    try:
        yield
    finally:
        _SKIP_PAUSED_CALL_REVALIDATION.reset(token)


def refuse_controller_fork(session: Session) -> None:
    """No person reviews or decides a fork controller's overlay fork.

    Its gates wait for the controller that owns it, and deciding one would run
    the tool or continue the fork outside that controller. A malformed overlay
    record is refused the same way.
    """

    if carries_fork_overlay(session.metadata):
        raise HumanReviewDenied()


def review_view(
    coordinator: RecoveryCoordinator,
    session: Session,
    policy: HumanReviewPolicy,
    source: HumanReviewSource,
    content: object,
    context: HumanReviewContext,
) -> HumanReviewView:
    return build_review(
        policy=policy,
        context=context,
        source=source,
        session_id=session.id,
        session_instance_id=session.instance_id,
        authoritative_content=content,
        redactor=coordinator._secret_redactor,
        now=coordinator._clock(),
    )


def human_review_source(
    coordinator: RecoveryCoordinator,
    session: Session,
    checkpoint: dict[str, Any] | None,
    *,
    revalidation: PausedCallRevalidationResult | None = None,
) -> tuple[HumanReviewPolicy, HumanReviewSource, object]:
    policy = coordinator._human_review_policy
    if policy is None:
        raise HumanReviewDenied()
    approval = pending_approval_reader.pending_approval_from_checkpoint(
        checkpoint,
        redactor=coordinator._secret_redactor,
    )
    if approval is not None:
        approval, pending_round = _pending_approval_and_round_for_atomic_claim(
            checkpoint,
            approval_id=approval.approval_id,
            tool_round_id=approval.tool_round_id,
            gating_tool_call_id=approval.tool_call_id,
            redactor=coordinator._secret_redactor,
            runtime_session=session,
        )
        pending = approval
        kind = "tool_approval"
        interaction_id = approval.approval_id
        scope = approval.secret_resolution_scope
        content: object = [
            approval.model_dump(mode="json"),
            pending_round.model_dump(mode="json"),
        ]
        resolution_intent = pending_approval_reader.approval_resolution_intent_from_checkpoint(
            checkpoint, redactor=coordinator._secret_redactor
        )
        question, options = None, ()
        expires_at = approval.expires_at
    else:
        pending, resolution_intent = user_input_lifecycle_authority_from_checkpoint(
            checkpoint,
            redactor=coordinator._secret_redactor,
            current_run_epoch=session.run_epoch,
            runtime_session=session,
        )
        if (
            pending is None
            or pending.session_id != session.id
            or pending.session_instance_id != session.instance_id
        ):
            raise HumanReviewConflict()
        kind = "user_input"
        interaction_id = pending.input_id
        scope = (
            "unknown"
            if pending.assistant_publication is None
            else pending.assistant_publication.secret_resolution_scope
        )
        content = pending.model_dump(mode="json")
        question, options = pending.question, tuple(pending.options)
        expires_at = None
    if resolution_intent is not None:
        # Publication progress can change the checkpoint after a decision
        # was accepted. Bind a fresh recovery view to that exact progress
        # and claim; it must never become a new grant to execute the round.
        content = [content, resolution_intent.model_dump(mode="json")]
    reviewed = approval_support.reviewed_calls(pending.tool_calls, revalidation=revalidation)
    if len(reviewed.calls) > 128:
        raise HumanReviewConflict()
    executable = resolution_intent is None and all(
        pending_approval_reader.effective_tool_policy_evidence(call)
        is not ToolPolicyEvidence.AMBIGUOUS
        for call in pending.tool_calls
    )
    source = HumanReviewSource(
        kind=kind,
        interaction_id=interaction_id,
        tool_round_id=pending.tool_round_id,
        tool_call_id=pending.tool_call_id,
        secret_resolution_scope=scope,
        calls=reviewed.calls,
        arguments_by_call=reviewed.arguments_by_call,
        planned_arguments_by_call=reviewed.planned_arguments_by_call,
        question=question,
        options=options,
        expires_at=expires_at,
        executable=executable,
    )
    return policy, source, content


def build_human_review(
    coordinator: RecoveryCoordinator,
    session: Session,
    checkpoint: dict[str, Any] | None,
    context: HumanReviewContext,
    *,
    revalidation: PausedCallRevalidationResult | None = None,
) -> HumanReviewView:
    policy, source, content = human_review_source(
        coordinator, session, checkpoint, revalidation=revalidation
    )
    return review_view(coordinator, session, policy, source, content, context)


async def inspect_human_review(
    coordinator: RecoveryCoordinator,
    session_id: str,
    context: HumanReviewContext,
    *,
    revalidate_paused_calls: bool = True,
) -> HumanReviewView:
    session = await coordinator._session_store.load(session_id)
    if session is None:
        raise HumanReviewDenied()
    refuse_controller_fork(session)
    policy = require_review_authority(
        coordinator._human_review_policy,
        context,
        session_id=session.id,
        session_metadata=session.metadata,
        action="inspect",
    )
    unavailable = HumanReviewView(
        status="unavailable",
        session_id=session_id,
        guidance="No current review is available; refresh pending interactions.",
    )
    try:
        checkpoint = await coordinator._session_store.load_checkpoint(session_id)
        if session.status in {
            SessionStatus.COMPLETED,
            SessionStatus.INTERRUPTING,
        }:
            return unavailable
        approval_intent = pending_approval_reader.approval_resolution_intent_from_checkpoint(
            checkpoint, redactor=coordinator._secret_redactor
        )
        _pending, intent = user_input_lifecycle_authority_from_checkpoint(
            checkpoint,
            redactor=coordinator._secret_redactor,
            current_run_epoch=session.run_epoch,
            runtime_session=session,
        )
        if session.status is SessionStatus.FAILED and approval_intent is None and intent is None:
            return unavailable
        revalidation = (
            await coordinator.inspect_paused_call_adoption(session, checkpoint)
            if revalidate_paused_calls and not _SKIP_PAUSED_CALL_REVALIDATION.get()
            else None
        )
        result = build_human_review(
            coordinator, session, checkpoint, context, revalidation=revalidation
        )
        # Never return a view read across incarnation, claim or checkpoint changes.
        current = await coordinator._session_store.load(session_id)
        if (
            current != session
            or await coordinator._session_store.load_checkpoint(session_id) != checkpoint
        ):
            return unavailable
        policy.audit(action="inspect", status=result.status)
        return result
    except Exception:
        return unavailable


async def read_human_review_long_field(
    coordinator: RecoveryCoordinator,
    session_id: str,
    reference: HumanReviewReference,
    key: str,
) -> HumanReviewLongFieldView:
    session = await coordinator._session_store.load(session_id)
    if session is None:
        raise HumanReviewDenied()
    refuse_controller_fork(session)
    for action in ("inspect", "decide"):
        require_review_authority(
            coordinator._human_review_policy,
            reference.context,
            session_id=session.id,
            session_metadata=session.metadata,
            action=action,
        )
    checkpoint = await coordinator._session_store.load_checkpoint(session_id)
    if session.status in {SessionStatus.COMPLETED, SessionStatus.INTERRUPTING}:
        raise HumanReviewConflict()
    try:
        revalidation = await coordinator.inspect_paused_call_adoption(session, checkpoint)
        policy, source, content = human_review_source(
            coordinator, session, checkpoint, revalidation=revalidation
        )
        current = review_view(coordinator, session, policy, source, content, reference.context)
    except Exception:
        raise HumanReviewConflict() from None
    # Only the exact current, permitted view the approver holds opens its long fields.
    require_current_review(reference, current, denying=False)
    result = build_long_field(
        policy=policy,
        context=reference.context,
        source=source,
        view=current,
        key=key,
        redactor=coordinator._secret_redactor,
    )
    if (
        await coordinator._session_store.load(session_id) != session
        or await coordinator._session_store.load_checkpoint(session_id) != checkpoint
    ):
        raise HumanReviewConflict()
    try:
        policy.audit(action="inspect", status=f"long_field_{result.status}")
    except Exception:
        raise HumanReviewDenied() from None
    return result


async def require_human_review_resolution_authority(
    coordinator: RecoveryCoordinator,
    session_id: str,
    reference: HumanReviewReference | None,
) -> None:
    session = await coordinator._session_store.load(session_id)
    if session is not None:
        refuse_controller_fork(session)
    if coordinator._human_review_policy is None and reference is None:
        return
    if reference is None or session is None:
        raise HumanReviewDenied()
    require_review_authority(
        coordinator._human_review_policy,
        reference.context,
        session_id=session_id,
        session_metadata=session.metadata,
        action="decide",
    )


def require_human_review_decision(
    coordinator: RecoveryCoordinator,
    reference: HumanReviewReference | None,
    session: Session,
    checkpoint: dict[str, Any] | None,
    *,
    denying: bool,
    accepted_request: bool = False,
    revalidation: PausedCallRevalidationResult | None = None,
) -> None:
    if reference is None and coordinator._human_review_policy is None:
        return
    if reference is None:
        raise HumanReviewDenied()
    policy = require_review_authority(
        coordinator._human_review_policy,
        reference.context,
        session_id=session.id,
        session_metadata=session.metadata,
        action="decide",
    )
    # Callers may reuse an accepted decision only after matching its exact
    # durable request digest inside this same atomic claim. Its original
    # view is not a new decision against mutable publication progress.
    if not accepted_request:
        current = build_human_review(
            coordinator, session, checkpoint, reference.context, revalidation=revalidation
        )
        require_current_review(reference, current, denying=denying)
    try:
        policy.audit(action="decide", status="denied" if denying else "accepted")
    except Exception:
        raise HumanReviewDenied() from None
