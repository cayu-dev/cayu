"""Rules for resuming a session that sleeps on a wake, used by the recovery coordinator."""

from __future__ import annotations

from datetime import datetime

from cayu.approvals.user_input import (
    PendingUserInput,
    UserInputRecoveryRequest,
    UserInputResponse,
    session_wake_tool_result,
)
from cayu.approvals.wakes import WAKE_SCHEDULED_INTERRUPTION_TYPE
from cayu.runtime._foreground_gate_continuation import GateReplay
from cayu.sessions._checkpoint_mutations import SessionRuntimePublicationConflict
from cayu.sessions._terminal_evidence import _INTERRUPTION_TYPE_USER_INPUT_REQUIRED


def _user_input_recovery_answer_request(
    request: UserInputRecoveryRequest, pending: PendingUserInput
) -> UserInputRecoveryRequest:
    """Keep a timer's accepted answer separate from new recovery authorization."""

    if pending.wake is not None and request.answer_review_reference is None:
        # A durable wake was answered by its timer without a human review reference.
        # The original request still authorizes recovery and binds its replay digest.
        return request.model_copy(update={"review_reference": None})
    return request


def _resumed_pause_type(pending: PendingUserInput) -> str:
    """A woken sleep resumes as a wake, never as a person's answer."""

    return (
        _INTERRUPTION_TYPE_USER_INPUT_REQUIRED
        if pending.wake is None
        else WAKE_SCHEDULED_INTERRUPTION_TYPE
    )


def _replays_wake_delivery(foreground_gate: GateReplay | None, pending: PendingUserInput) -> bool:
    """A subagent in the woken round paused and ended; its replay is this pause's wake.

    The store-resolved replay carries the request the wake delivery itself
    retained when it continued the round, so it keeps that authority. Nothing
    a person sends reaches this path.
    """

    return (
        foreground_gate is not None
        and pending.wake is not None
        and foreground_gate.record.get("kind") == "input"
        and foreground_gate.record.get("action_id") == pending.input_id
    )


def _require_wake_authority(
    pending: PendingUserInput,
    response: UserInputResponse | UserInputRecoveryRequest,
    *,
    wake_delivery: bool,
    claimed: bool,
    now: datetime,
    early: bool = False,
) -> None:
    """Only a due (or tool-allowed early) wake delivery with its timer result answers a sleep."""

    if pending.wake is None:
        if wake_delivery:
            raise SessionRuntimePublicationConflict("The pending pause is not a session wake.")
        return
    if isinstance(response, UserInputRecoveryRequest):
        if not claimed:
            raise ValueError("A sleeping session resumes only when its wake task runs.")
    elif not wake_delivery:
        raise ValueError(
            "This tool call belongs to a sleep_until wake; only its wake task "
            "continues it. Interrupt the session to stop waiting."
        )
    if response.answer != session_wake_tool_result(pending):
        raise SessionRuntimePublicationConflict("Session wake result conflicts with its pause.")
    if now < pending.wake.deadline and not early:
        raise SessionRuntimePublicationConflict("Session wake is not due yet.")
