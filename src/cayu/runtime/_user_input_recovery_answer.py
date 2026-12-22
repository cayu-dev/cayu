"""Check a user-input recovery's answer against the round's claimed resolution."""

from __future__ import annotations

from cayu.approvals.user_input import (
    PendingUserInput,
    UserInputRecoveryRequest,
    UserInputResolutionIntent,
    user_input_answer_request_digest,
)
from cayu.runtime._recovery_wakes import _user_input_recovery_answer_request
from cayu.sessions._checkpoint_mutations import SessionRuntimePublicationConflict
from cayu.sessions.records import Session, SessionStatus


def recovery_answer_digest(
    request: UserInputRecoveryRequest, pending: PendingUserInput, *, claimed: str | None = None
) -> str:
    """The digest of the answer a user-input recovery resumes the round with."""

    return user_input_answer_request_digest(
        _user_input_recovery_answer_request(request, pending), claimed=claimed
    )


def admitted_recovery_answer_digest(
    request: UserInputRecoveryRequest,
    pending: PendingUserInput,
    candidate_intent: UserInputResolutionIntent | None,
    *,
    session: Session,
    resolution_request_digest: str,
) -> str:
    """Return the recovery's answer digest once it agrees with any claimed resolution."""

    answer_request_digest = recovery_answer_digest(
        request,
        pending,
        claimed=None if candidate_intent is None else candidate_intent.answer_request_digest,
    )
    if request.accepted_answer is not None and candidate_intent is None:
        # An accepted answer is one the round already resumed with, never a new one.
        raise SessionRuntimePublicationConflict(
            "accepted_answer names an answer this question never received."
        )
    if candidate_intent is not None and (
        candidate_intent.answer_request_digest != answer_request_digest
        or (
            candidate_intent.resolution_stage == "manual-recovery"
            and candidate_intent.resolution_request_digest != resolution_request_digest
        )
        or (
            candidate_intent.resolution_stage == "answer"
            and session.status is not SessionStatus.INTERRUPTED
        )
    ):
        raise SessionRuntimePublicationConflict(
            "User input was already claimed with a different resolution request."
        )
    return answer_request_digest
