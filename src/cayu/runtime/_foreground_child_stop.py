"""Settle the foreground subagent calls of a tool round that a stop closes.

A subagent runs in a session of its own, so a call that waits for one has no unknown
outside effect: what the subagent did, and still does, is recorded there. A stop ends the
wait. The call takes the result the subagent it started has finished with, and otherwise an
interrupted result that names the subagent. A call with no
authenticated subagent keeps its unknown outcome, and its round stays open.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from cayu._validation import canonical_durable_json_bytes
from cayu.approvals.user_input import (
    PENDING_USER_INPUT_CHECKPOINT_KEY,
    USER_INPUT_RESOLUTION_INTENT_CHECKPOINT_KEY,
    user_input_lifecycle_authority_from_checkpoint,
)
from cayu.events import EventType
from cayu.runtime import _approval_support as approval_support
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime._foreground_child_wait import (
    ForegroundChildSpawnConflict,
    foreground_child_has_ended,
    load_matching_foreground_child,
    project_authenticated_child_result,
)
from cayu.runtime._interruption_coordinator import (
    _INTERRUPTION_TYPE_OPERATOR_REQUESTED,
    _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY,
)
from cayu.runtime._model_completion_publication import model_step_publication_from_checkpoint
from cayu.runtime._tool_effect_state import ToolEffectRecord, ToolEffectStateOwner
from cayu.sessions import _pending_approval_reader as pending_approval_reader
from cayu.sessions._execution_profile_checkpoint import (
    ActiveInvocationExecutionProfile,
    active_invocation_execution_profile_from_checkpoint,
)
from cayu.sessions._foreground_child_checkpoint import (
    FOREGROUND_CHILD_TERMINAL_KEY,
    ForegroundChildTerminal,
    ForegroundChildWait,
    foreground_child_state_from_checkpoint,
)
from cayu.sessions._pending_tool_round import (
    PENDING_TOOL_ROUND_CHECKPOINT_KEY,
    PendingToolRound,
)
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.pending_actions import pending_action_evidence_round_from_checkpoint
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.store import SessionStore
from cayu.tools.base import ToolResult
from cayu.vaults.redaction import SecretRedactor


async def stop_ends_round(
    store: SessionStore, session: Session, checkpoint: dict[str, Any] | None
) -> bool:
    """Whether the session's open round is a stop's to close.

    That is while a person's stop is being finished, and after an interrupted session's
    interaction closed: nothing can continue a round whose interaction has ended.
    """

    current = await store.load(session.id)
    if current is None or current.instance_id != session.instance_id or checkpoint is None:
        return False
    if current.status is SessionStatus.INTERRUPTING:
        payload = checkpoint.get(_PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY)
        return (
            type(payload) is dict
            and payload.get("interruption_type") == _INTERRUPTION_TYPE_OPERATOR_REQUESTED
        )
    return await round_outlived_interaction(store, current, checkpoint) is not None


async def round_outlived_interaction(
    store: SessionStore, session: Session, checkpoint: dict[str, Any] | None
) -> ActiveInvocationExecutionProfile | None:
    """The invocation of an interrupted session that kept work its interaction closed over.

    That is an open round, or the message held behind a round that a lost recovery closed.
    """

    if session.status is not SessionStatus.INTERRUPTED or checkpoint is None:
        return None
    profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
    if profile is None:
        return None
    [*latest] = await store.query_latest_interaction_events(session.id, limit=1)
    if (
        not latest
        or latest[0].event.type != EventType.INTERACTION_INTERRUPTED
        or latest[0].event.interaction_id != profile.interaction_id
    ):
        return None
    if pending_action_evidence_round_from_checkpoint(checkpoint) is None:
        held = await store.load_deferred_interaction_input(session.id)
        if held is None or held.interaction_id != profile.interaction_id:
            return None
    return profile


def checkpoint_with_round_of_accepted_gate(
    checkpoint: dict[str, Any], *, session: Session, redactor: SecretRedactor
) -> dict[str, Any]:
    """Retire a gate that was already answered and leave the round it admitted open.

    The answer holds nothing a stopped session can still use. Results the answered round
    already has stay with the round.
    """

    approval = pending_approval_reader.pending_approval_from_checkpoint(checkpoint)
    if approval is not None:
        return approval_support.checkpoint_without_exact_pending_approval(
            checkpoint, approval=approval, redactor=redactor, runtime_session=session
        )
    answered, _ = user_input_lifecycle_authority_from_checkpoint(checkpoint)
    if answered is None:
        return checkpoint
    pending_round = pending_action_evidence_round_from_checkpoint(checkpoint)
    assert pending_round is not None
    step = model_step_publication_from_checkpoint(checkpoint)
    if (
        step is not None
        and answered.model_step is not None
        and step.tool_round_id == pending_round.tool_round_id
    ):
        # Recovery checks an open round against the model step that asked for it.
        pending_round = pending_round.model_copy(
            update={
                "source_model_step_id": step.logical_step_id,
                "source_transcript_cursor": step.source_transcript_cursor,
                "model_step": answered.model_step,
            }
        )
    updated = {
        **checkpoint,
        PENDING_TOOL_ROUND_CHECKPOINT_KEY: pending_round.model_dump(mode="json"),
    }
    updated.pop(PENDING_USER_INPUT_CHECKPOINT_KEY)
    updated.pop(USER_INPUT_RESOLUTION_INTENT_CHECKPOINT_KEY, None)
    return updated


async def drop_selected_child_terminal(store: SessionStore, session_id: str) -> None:
    """Forget the child outcome chosen to continue the parent, which no longer continues."""

    checkpoint = await store.load_checkpoint(session_id)
    if checkpoint is None or FOREGROUND_CHILD_TERMINAL_KEY not in checkpoint:
        return

    def drop(_session: Session, current: dict[str, Any] | None) -> dict[str, Any]:
        updated = dict(current or {})
        updated.pop(FOREGROUND_CHILD_TERMINAL_KEY, None)
        return updated

    await store.transform_checkpoint(session_id, drop)


@dataclass(frozen=True)
class StoppedChildCall:
    """An unfinished call that holds a subagent, and the result a stop ends it with."""

    effect: ToolEffectRecord
    result: ToolResult
    #: Whether the result is what the subagent finished with, not an interruption.
    finished: bool


async def stopped_child_calls(
    store: SessionStore,
    *,
    session: Session,
    checkpoint: dict[str, Any] | None,
    pending_round: PendingToolRound,
    registered_agent: runtime_records.RegisteredAgentState,
) -> dict[str, StoppedChildCall]:
    """The unfinished calls that hold a subagent, with the result each one ends with."""

    wait, selected = foreground_child_state_from_checkpoint(checkpoint)
    settled: dict[str, StoppedChildCall] = {}
    for call in pending_round.tool_calls:
        effect = await ToolEffectStateOwner(store).resolve_call(
            session, tool_round_id=pending_round.tool_round_id, tool_call_id=call.tool_call_id
        )
        registered = registered_agent.tools.get(call.tool_name)
        if (
            effect is None
            or effect.state not in {"executing", "outcome_unknown"}
            or effect.child_recovery_arguments is None
            or registered is None
            or registered.child_session_recovery is None
        ):
            continue
        matcher = registered.child_session_recovery
        try:
            child = await load_matching_foreground_child(
                store,
                parent=session,
                intent=effect.intent,
                matcher=matcher,
                arguments=effect.child_recovery_arguments,
            )
        except ForegroundChildSpawnConflict:
            continue
        waits = wait is not None and wait.parent_effect == effect.intent
        if child is None:
            if waits:
                # The wait authenticated its subagent, which someone deleted since.
                settled[call.tool_call_id] = StoppedChildCall(
                    effect, _stopped_wait_result(effect, wait.child_session_id), finished=False
                )
            continue
        result = None
        # Someone may continue or delete the subagent just now, a wait of its own may be
        # broken, or its tool can't read the result back. The parent has authenticated the
        # subagent, so the stop goes on, and the result names it.
        with contextlib.suppress(RuntimeError, KeyError):
            if await _ended_as_the_call_left_it(
                store, child, wait=wait if waits else None, selected=selected if waits else None
            ):
                projected = await project_authenticated_child_result(
                    matcher,
                    child,
                    tool_call_id=call.tool_call_id,
                    tool_name=call.tool_name,
                    tool_round_id=pending_round.tool_round_id,
                )
                if await store.load(child.id) == child:
                    result = projected
        settled[call.tool_call_id] = StoppedChildCall(
            effect,
            _stopped_wait_result(effect, child.id) if result is None else result,
            finished=result is not None and child.status is not SessionStatus.INTERRUPTED,
        )
    return settled


async def _ended_as_the_call_left_it(
    store: SessionStore,
    child: Session,
    *,
    wait: ForegroundChildWait | None,
    selected: ForegroundChildTerminal | None,
) -> bool:
    """Whether what the subagent now ends with is the outcome of the call that started it.

    A subagent can be resumed on its own after it finished. Its latest answer is then
    another interaction's, and nothing reads the call's own back.
    """

    if not await foreground_child_has_ended(store, child):
        return False
    if wait is not None:
        interaction_id = wait.child_interaction_id
    else:
        [*first] = await store.query_events(
            EventQuery(session_id=child.id, event_type=EventType.INTERACTION_STARTED, limit=1)
        )
        interaction_id = first[0].event.interaction_id if first else None
    profile = active_invocation_execution_profile_from_checkpoint(
        await store.load_checkpoint(child.id)
    )
    if profile is None or profile.interaction_id != interaction_id:
        return False
    if selected is None:
        return True
    outcome = await store.summarize_outcome(child.id)
    ended = None if outcome.terminal_event is None else outcome.terminal_event.event
    return (
        ended is not None
        and child.run_epoch == selected.child_released_run_epoch
        and ended.id == selected.event_id
        and sha256(
            canonical_durable_json_bytes(ended.model_dump(mode="json"), "foreground_child_terminal")
        ).hexdigest()
        == selected.event_digest
    )


async def stop_settled_the_wait(
    store: SessionStore,
    session: Session,
    checkpoint: dict[str, Any] | None,
    pending_round: PendingToolRound,
) -> bool:
    """Whether a lost stop stored the waiting call's end and only the round is left.

    A stop forgets the chosen outcome before it ends the call. Delivery to a parent that
    goes on keeps it.
    """

    wait, selected = foreground_child_state_from_checkpoint(checkpoint)
    if (
        wait is None
        or selected is not None
        or wait.parent_effect.tool_round_id != pending_round.tool_round_id
    ):
        return False
    effect = await ToolEffectStateOwner(store).resolve_call(
        session,
        tool_round_id=pending_round.tool_round_id,
        tool_call_id=wait.parent_effect.tool_call_id,
    )
    return (
        effect is not None
        and effect.intent == wait.parent_effect
        and effect.state in {"completed", "failed"}
    )


def _stopped_wait_result(effect: ToolEffectRecord, child_session_id: str) -> ToolResult:
    intent = effect.intent
    return ToolResult(
        content=(
            f"A stop ended the wait for subagent {child_session_id}. What it did is in its own "
            "session."
        ),
        structured={
            "interrupted": True,
            "tool_call_id": intent.tool_call_id,
            "tool_name": intent.tool_name,
            "model_step_id": intent.model_step_id,
            "model_attempt_id": intent.model_attempt_id,
            "tool_round_id": intent.tool_round_id,
            "mode": "foreground",
            "child_session_id": child_session_id,
        },
        is_error=True,
    )
