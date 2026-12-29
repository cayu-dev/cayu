"""Admission rules for resumable session checkpoints."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from cayu.approvals.user_input import (
    user_input_lifecycle_authority_from_checkpoint,
)
from cayu.approvals.wakes import require_no_pending_wake
from cayu.deadlines import (
    ExecutionDeadline,
    current_execution_deadline,
    deadline_from_metadata,
    effective_deadline,
)
from cayu.egress.transitions import (
    EgressAuthorityTransitionConflict,
    SessionCheckpointEgressAuthorityTransitionStore,
)
from cayu.runtime import _prompt_transition, _session_operation_state
from cayu.runtime._failure_ownership import live_run_holds
from cayu.runtime._interruption_coordinator import (
    _PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY,
)
from cayu.runtime._tool_effect_state import ToolEffectStateOwner
from cayu.runtime._transcript_view import (
    DurableTranscript,
    effective_projection_cursor,
    model_transcript_view,
)
from cayu.runtime.provider_operations import (
    pending_provider_operation_disposition_from_checkpoint,
)
from cayu.sessions import _pending_approval_reader as pending_approval_reader
from cayu.sessions import _pending_tool_round_reader as pending_round_reader
from cayu.sessions._checkpoint_publication import _initial_transcript_pending_interaction_id
from cayu.sessions._completion_finalization import (
    DISCARD_KEY,
    pending_completion_finalization_from_checkpoint,
)
from cayu.sessions._execution_profile_checkpoint import (
    ActiveInvocationExecutionProfile,
    active_invocation_execution_profile_from_checkpoint,
    active_invocation_execution_profile_is_released,
)
from cayu.sessions._foreground_child_checkpoint import foreground_child_state_from_checkpoint
from cayu.sessions._invocation_lifecycle import invocation_lifecycle_receipt_history_present
from cayu.sessions._model_failover_rules import model_failover_admission_route
from cayu.sessions._terminal_evidence import _session_run_operation_from_checkpoint
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.records import (
    Session,
    SessionApprovalCheckpointPending,
    SessionInputCheckpointPending,
    SessionInterruptionCascadePending,
    SessionStatus,
    SessionToolEffectPending,
    SessionWakeCheckpointPending,
)
from cayu.sessions.recovery import SessionRunEnding
from cayu.vaults.redaction import SecretRedactor

if TYPE_CHECKING:
    from cayu.egress.transitions import EgressAuthorityTransitionRecord
    from cayu.events import Event
    from cayu.execution_profiles import ExecutionProfileIdentity
    from cayu.runtime._runtime_records import RegisteredAgentState
    from cayu.runtime._session_engine import SessionEngine
    from cayu.runtime._session_run.resume_preparation import _ResumePreparation
    from cayu.sessions._model_failover import (
        ModelFailoverPlan,
        ModelFailoverProgress,
        ModelFailoverSelection,
    )
    from cayu.sessions.store import SessionStore


class _ExpiredIncompleteRecoveryClaim(Exception):
    def __init__(self, claim_id: str) -> None:
        self.claim_id = claim_id
        super().__init__("Fence an expired incomplete-session recovery owner.")


class _PredecessorNotReleased(SessionRunFenced):
    """The previous run ended, but its hooks or cleanup still hold the session."""


_RESUMABLE_SESSION_STATUSES = {
    SessionStatus.COMPLETED,
    SessionStatus.FAILED,
    SessionStatus.INTERRUPTED,
}


async def _failover_admission_position_map(
    store: SessionStore,
    session: Session,
    previous: ModelFailoverProgress | ModelFailoverSelection | None,
    plan: ModelFailoverPlan,
) -> dict[int, int] | None:
    """Replacing a chain can move a selected fallback back to the unchanged primary."""
    _, target_changed = model_failover_admission_route(previous, plan)
    if not target_changed:
        return None
    transcript = DurableTranscript.from_snapshot(await store.load_transcript_snapshot(session.id))
    current = model_transcript_view(transcript, effective_projection_cursor(session, previous))
    return current.position_map_to(model_transcript_view(transcript, transcript.cursor))


def _require_released_predecessor(session: Session, checkpoint: dict[str, Any] | None) -> None:
    profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
    if profile is None and invocation_lifecycle_receipt_history_present(checkpoint):
        raise SessionRunFenced("Session resume lost its durable predecessor invocation authority.")
    if profile is not None and not active_invocation_execution_profile_is_released(
        profile, session_id=session.id, run_epoch=session.run_epoch
    ):
        raise _PredecessorNotReleased(
            "The previous invocation still owns terminal hooks or trailing cleanup."
        )
    marker = pending_completion_finalization_from_checkpoint(checkpoint)
    if marker is not None and DISCARD_KEY in marker:
        # A turn that began now would fail, because it can't replace that sandbox.
        raise SessionRunFenced(
            "The session's files were given up, and its sandbox is still to be removed. "
            "Recover it first: recover_incomplete_session, or `cayu session discard-sandbox`."
        )


async def _require_predecessor_let_go(
    engine: SessionEngine,
    session: Session,
    checkpoint: dict[str, Any] | None,
    *,
    expected_run_epoch: int | None,
) -> None:
    """``_require_released_predecessor``, and say so if waiting is all a failed turn takes."""
    try:
        _require_released_predecessor(session, checkpoint)
    except _PredecessorNotReleased as unreleased:
        # Without a live owner it isn't released by waiting, so then the fence stands. It also
        # stands for a caller that names the run epoch, since letting go moves the epoch.
        if (
            session.status is SessionStatus.FAILED
            and expected_run_epoch is None
            and await live_run_holds(
                engine.session_store, session, environment_lifecycle=engine._environment_lifecycle
            )
        ):
            raise SessionRunEnding(session.id, session.status) from unreleased
        raise


async def _require_waiting_helps(
    engine: SessionEngine,
    session: Session,
    ending: SessionRunEnding,
    *,
    expected_run_epoch: int | None,
) -> None:
    """Refuse a message for good if it can't go on once the last run has let go either.

    Letting go moves the run epoch, so a caller that names it is fenced then too. And a
    session that waits for a decision takes no message before it.
    """
    if expected_run_epoch is not None:
        raise _PredecessorNotReleased(
            "The previous invocation still owns terminal hooks or trailing cleanup."
        ) from ending
    checkpoint = await engine.session_store.load_checkpoint(session.id)
    _reject_unresumable_session_checkpoint(
        session,
        checkpoint,
        redactor=engine._secret_redactor,
        allow_active_operation=True,
        allow_pending_tool_round=True,
    )


def _newer_resume_profile(
    session: Session,
    checkpoint: dict[str, Any] | None,
    repair_fence: SessionRunFenced | None = None,
) -> ActiveInvocationExecutionProfile | None:
    """Identify a newer owner before interpreting its tool round or approval."""
    profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
    if profile is None or profile.run_epoch <= session.run_epoch:
        return None
    if profile.session_id != session.id or _session_run_operation_from_checkpoint(checkpoint):
        raise repair_fence or SessionRunFenced("A newer run claimed the session during resume.")
    return profile


async def _check_resume_owner(
    engine: SessionEngine,
    preparation: _ResumePreparation,
    session: Session,
    checkpoint: dict[str, Any] | None,
    candidate: ExecutionProfileIdentity | None,
    repair_fence: SessionRunFenced | None,
) -> Event | None:
    """Before egress cutover, only a released winner can supply a replay."""
    newer = _newer_resume_profile(session, checkpoint, repair_fence)
    if newer is None:
        return None
    decision = await _replay_after_conflict(engine, preparation, candidate, None, newer)
    if decision is None:
        raise repair_fence or SessionRunFenced("A newer run claimed the session during resume.")
    return decision


async def _replay_after_conflict(
    engine: SessionEngine,
    preparation: _ResumePreparation,
    candidate: ExecutionProfileIdentity | None,
    egress: EgressAuthorityTransitionRecord | None,
    newer: ActiveInvocationExecutionProfile | None = None,
) -> Event | None:
    """Require the original instance and proof of release for a newer checkpoint."""
    original = preparation.loaded_session
    store = engine.session_store
    if egress is not None:
        transition = await SessionCheckpointEgressAuthorityTransitionStore(store).load(original.id)
        if transition != egress:
            raise EgressAuthorityTransitionConflict(
                "The exact egress authority transition changed before invocation admission."
            )
    intent = preparation.request.profile_adoption
    if intent is None or candidate is None:
        return None
    current = await store.load(original.id)
    if current is None or current.instance_id != original.instance_id:
        return None
    if newer is not None and not active_invocation_execution_profile_is_released(
        newer, session_id=current.id, run_epoch=current.run_epoch
    ):
        return None
    return await engine._replay_execution_profile_decision(
        session=current,
        candidate_profile=candidate,
        intent=intent,
        adoption_request_fingerprint=preparation.adoption_request_fingerprint,
        expected_session_instance_id=original.instance_id,
        expected_run_epoch=current.run_epoch if newer is not None else None,
        participant_context=preparation.participant_context,
    )


async def _refuse_message_behind_unknown_effect(
    store: SessionStore,
    session: Session,
    checkpoint: dict[str, Any] | None,
    registered_agent: RegisteredAgentState,
) -> None:
    """Refuse a message that no turn could read while a call's outside effect is unknown.

    A call that recovers its own outcome, or that waits for a child session, is left to
    the run: it may confirm the outcome and then read the message.
    """
    pending_round = pending_round_reader.pending_tool_round_from_checkpoint(checkpoint)
    if pending_round is None or foreground_child_state_from_checkpoint(checkpoint)[0] is not None:
        return
    effects = ToolEffectStateOwner(store)
    for call in pending_round.tool_calls:
        tool = registered_agent.executable_tool(call.tool_name)
        if (
            tool is None
            or tool.durable_tool_recovery is not None
            or tool.child_session_recovery is not None
        ):
            continue
        effect = await effects.resolve_call(
            session, tool_round_id=pending_round.tool_round_id, tool_call_id=call.tool_call_id
        )
        if effect is not None and effect.state in {"executing", "outcome_unknown"}:
            raise SessionToolEffectPending(tool_name=call.tool_name, tool_call_id=call.tool_call_id)


def _reject_pending_provider_operation_disposition(
    checkpoint: dict[str, Any] | None,
) -> None:
    if pending_provider_operation_disposition_from_checkpoint(checkpoint) is not None:
        raise RuntimeError(
            "Session has an accepted provider-operation resolution pending. "
            "Recover that disposition before starting other session work."
        )


def _reject_unresumable_session_checkpoint(
    session: Session,
    checkpoint: dict[str, Any] | None,
    *,
    redactor: SecretRedactor,
    allow_active_operation: bool = False,
    allow_pending_tool_round: bool = False,
    allowed_initial_transcript_interaction_id: str | None = None,
) -> None:
    _prompt_transition._reject_prepared_prompt_transition_intent(checkpoint)
    _reject_pending_provider_operation_disposition(checkpoint)
    pending_initial_interaction_id = _initial_transcript_pending_interaction_id(checkpoint)
    if pending_initial_interaction_id is not None and (
        allowed_initial_transcript_interaction_id is None
        or pending_initial_interaction_id != allowed_initial_transcript_interaction_id
    ):
        raise RuntimeError(
            "Session setup did not publish its authoritative initial transcript; "
            "resume, fork, and compaction fail closed. Start a new session."
        )
    if (
        pending_approval_reader.pending_approval_from_checkpoint(
            checkpoint,
            redactor=redactor,
            consume_on_rejection=True,
        )
        is not None
    ):
        raise SessionApprovalCheckpointPending("Session has a pending tool approval.")
    require_no_pending_wake(checkpoint, error_type=SessionWakeCheckpointPending)
    pending_user_input, _ = user_input_lifecycle_authority_from_checkpoint(
        checkpoint,
        redactor=redactor,
        consume_on_rejection=True,
        current_run_epoch=session.run_epoch,
        runtime_session=session,
    )
    if pending_user_input is not None:
        error_type = (
            SessionWakeCheckpointPending
            if pending_user_input.wake is not None
            else SessionInputCheckpointPending
        )
        raise error_type("Session is awaiting user input.")
    if not allow_pending_tool_round and (
        pending_round_reader.pending_tool_round_from_checkpoint(
            checkpoint,
            redactor=redactor,
            consume_on_rejection=True,
            runtime_session=session,
        )
        is not None
    ):
        raise RuntimeError("Session has a pending tool round.")
    if checkpoint is not None and _PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY in checkpoint:
        raise SessionInterruptionCascadePending(
            "Session has an incomplete background interruption cascade."
        )
    if checkpoint is not None and not allow_active_operation:
        operations = _session_operation_state._session_operation_state(checkpoint)
        active_operation_id = operations.get("active_operation_id")
        if active_operation_id is not None:
            raise RuntimeError(f"Session has an active durable operation: {active_operation_id}")


def _resume_cascade_wait_deadline(
    loaded_session: Session,
    preparation: _ResumePreparation,
) -> ExecutionDeadline:
    if preparation.deadline_admission is not None:
        target_deadline = deadline_from_metadata(preparation.deadline_admission.target_metadata)
    elif preparation.request.execution_deadline is not None:
        target_deadline = preparation.request.execution_deadline
    else:
        target_deadline = loaded_session.execution_deadline
    return effective_deadline(current_execution_deadline(), target_deadline)


async def _load_resume_checkpoint(
    engine: SessionEngine,
    preparation: _ResumePreparation,
    loaded_session: Session,
    check_resume_owner: Callable[[dict[str, Any] | None], Awaitable[Event | None]],
) -> tuple[dict[str, Any] | None, Event | None]:
    """Load the resume checkpoint, waiting for any in-flight interruption cascade."""
    checkpoint = await engine.session_store.load_checkpoint(loaded_session.id)
    if (replay := await check_resume_owner(checkpoint)) is not None:
        return checkpoint, replay
    if checkpoint is not None and _PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY in checkpoint:
        coordinator = engine._session_finalization._background_interruption_coordinator
        cascade_state = await coordinator.wait_for_pending_interruption_cascade(
            loaded_session.id,
            deadline=_resume_cascade_wait_deadline(loaded_session, preparation),
        )
        if cascade_state == "pending":
            raise SessionInterruptionCascadePending(
                "Session has an incomplete background interruption cascade still in progress."
            )
        if cascade_state == "none":
            checkpoint = await engine.session_store.load_checkpoint(loaded_session.id)
            if (replay := await check_resume_owner(checkpoint)) is not None:
                return checkpoint, replay
    return checkpoint, None
