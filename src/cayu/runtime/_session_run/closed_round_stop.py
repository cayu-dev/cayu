"""Detecting when a closed tool round already ended its turn by limit or loop policy."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from cayu._validation import copy_json_value
from cayu.events import Event, EventType
from cayu.execution_units import ToolRoundIdentity
from cayu.failure_evidence import FailureEvidence
from cayu.messages import ToolResultPart
from cayu.runtime._loop_policy_closure import LOOP_POLICY_BLOCKED_BY, LOOP_POLICY_STOPPED
from cayu.runtime.loop_policies import BeforeStopDecision
from cayu.runtime.stop_policy import StopLimit
from cayu.sessions._terminal_evidence import _INTERRUPTION_TYPE_LIMIT_REACHED
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.records import Session

if TYPE_CHECKING:
    from cayu.runtime._model_completion_contracts import ModelCompletionBoundaryReconciliation
    from cayu.sessions._model_completion_publication import ModelStepPublicationCheckpoint
    from cayu.sessions.store import SessionStore

#: Turn limits that only grow nearer. A budget can be raised or start a new period.
TURN_LIMITS: frozenset[StopLimit] = frozenset(
    {
        StopLimit.INPUT_TOKENS,
        StopLimit.OUTPUT_TOKENS,
        StopLimit.TOTAL_TOKENS,
        StopLimit.TOOL_CALLS,
        StopLimit.MODEL_STEPS,
        StopLimit.ELAPSED_SECONDS,
        StopLimit.EXECUTION_DEADLINE,
    }
)

_BEFORE_TOOL_ROUND_SELECTED = "custom.loop.before_tool_round.selected"
_BEFORE_TOOL_ROUND_FAILED = "custom.loop.before_tool_round.failed"


@dataclass(frozen=True, slots=True)
class ClosedRoundStop:
    """Durable evidence that a closed tool round ended its turn before the next step."""

    kind: Literal["limit", "policy_interrupt", "policy_failed"]
    limit_payload: dict[str, Any] | None = None
    policy_reason: str | None = None
    policy_metadata: dict[str, Any] = field(default_factory=dict)
    error_message: str | None = None


async def detect_closed_tool_round_stop(
    store: SessionStore,
    *,
    session_id: str,
    interaction_id: str,
    pointer: ModelStepPublicationCheckpoint | None,
    completion_sequence: int,
) -> ClosedRoundStop | None:
    """Return the durable stop that closed ``pointer``'s tool round, or ``None``.

    Only turn-ending limits (or ``finish_up=True``) and ``before_tool_round`` stops
    corroborated by the committed tool-result message are returned. Recoverable
    budget limits, ``on_limit="finish"`` reserve cutoffs, and ``before_tool_round``
    answers all return ``None``.
    """

    if pointer is None or pointer.tool_round_id is None:
        return None
    cursor_sequence = completion_sequence
    policy_event: Event | None = None
    policy_blocked = False
    while True:
        query = EventQuery(
            session_id=session_id,
            interaction_id=interaction_id,
            event_types=(
                EventType.SESSION_LIMIT_REACHED,
                EventType.TOOL_CALL_BLOCKED,
                _BEFORE_TOOL_ROUND_SELECTED,
                _BEFORE_TOOL_ROUND_FAILED,
            ),
            after_sequence=cursor_sequence,
            order_by=EventOrder.SEQUENCE_ASC,
        )
        page = await store.query_events(query)
        for record in page:
            event = record.event
            payload = event.payload
            if event.type is EventType.SESSION_LIMIT_REACHED:
                if payload.get("limit") in TURN_LIMITS or payload.get("finish_up") is True:
                    return ClosedRoundStop(
                        kind="limit",
                        limit_payload=copy_json_value(payload, "limit_payload"),
                    )
            elif (
                event.type is EventType.TOOL_CALL_BLOCKED
                and payload.get("tool_round_id") == pointer.tool_round_id
                and payload.get("blocked_by") == LOOP_POLICY_BLOCKED_BY
                and payload.get("reason") == LOOP_POLICY_STOPPED
            ):
                policy_blocked = True
            elif (
                policy_event is None
                and payload.get("tool_round_id") == pointer.tool_round_id
                and (
                    event.type == _BEFORE_TOOL_ROUND_FAILED
                    or (
                        event.type == _BEFORE_TOOL_ROUND_SELECTED
                        and payload.get("action") == "interrupt"
                    )
                )
            ):
                policy_event = event
        if len(page) < query.limit:
            break
        cursor_sequence = page[-1].sequence

    if not policy_blocked:
        return None

    tool_result_index = pointer.transcript_end_cursor + int(pointer.assistant_message_deferred)
    window = await store.load_transcript_window(
        session_id,
        start_index=pointer.transcript_end_cursor,
        limit=2,
    )
    stopped_part = next(
        (
            part
            for record in window.records
            if record.index == tool_result_index
            for part in record.message.content
            if type(part) is ToolResultPart
            and (part.structured or {}).get("reason") == LOOP_POLICY_STOPPED
            and (part.structured or {}).get("tool_round_id") == pointer.tool_round_id
        ),
        None,
    )
    if stopped_part is None:
        return None

    if policy_event is not None and policy_event.type == _BEFORE_TOOL_ROUND_FAILED:
        error_text = policy_event.payload.get("error")
        return ClosedRoundStop(
            kind="policy_failed",
            policy_reason="loop_policy_failed",
            error_message=error_text if isinstance(error_text, str) and error_text else None,
        )
    reason = None if policy_event is None else policy_event.payload.get("reason")
    if not isinstance(reason, str) or not reason:
        fallback = (stopped_part.structured or {}).get("policy_reason")
        reason = fallback if isinstance(fallback, str) and fallback else LOOP_POLICY_STOPPED
    raw_metadata = None if policy_event is None else policy_event.payload.get("metadata")
    metadata = (
        copy_json_value(raw_metadata, "policy_metadata") if isinstance(raw_metadata, dict) else {}
    )
    return ClosedRoundStop(
        kind="policy_interrupt",
        policy_reason=reason,
        policy_metadata=metadata,
    )


async def detect_boundary_closed_tool_round_stop(
    store: SessionStore,
    *,
    session_id: str,
    interaction_id: str,
    boundary: ModelCompletionBoundaryReconciliation,
) -> ClosedRoundStop | None:
    """Detect a closed-round stop on ``boundary`` when it belongs to ``interaction_id``."""

    pointer = boundary.pointer
    completion = boundary.completion_event
    if (
        pointer is None
        or pointer.tool_round_id is None
        or completion is None
        or completion.interaction_id != interaction_id
    ):
        return None
    records = await store.query_events(
        EventQuery(
            session_id=session_id,
            interaction_id=interaction_id,
            event_id=pointer.completion_event_id,
            limit=1,
        )
    )
    if not records:
        return None
    return await detect_closed_tool_round_stop(
        store,
        session_id=session_id,
        interaction_id=interaction_id,
        pointer=pointer,
        completion_sequence=records[0].sequence,
    )


def closed_round_limit_interruption_event(
    stop: ClosedRoundStop,
    *,
    session: Session,
    agent_name: str,
    environment_name: str | None,
    boundary: ModelCompletionBoundaryReconciliation,
) -> Event:
    """Build ``SESSION_INTERRUPTED`` from a durable closed-round ``SESSION_LIMIT_REACHED``."""

    assert stop.limit_payload is not None
    terminal_payload: dict[str, Any] = {
        "interruption_type": _INTERRUPTION_TYPE_LIMIT_REACHED,
        **stop.limit_payload,
        "failure_evidence": FailureEvidence(
            classification="interruption",
            session_id=session.id,
            run_epoch=session.run_epoch,
        ).model_dump(mode="json"),
    }
    pointer = boundary.pointer
    if pointer is not None and pointer.tool_round_id is not None:
        attempt_id = (
            None
            if boundary.completion_event is None
            else boundary.completion_event.payload.get("model_attempt_id")
        )
        if not isinstance(attempt_id, str) and boundary.closed_tool_receipt is not None:
            attempt_id = boundary.closed_tool_receipt.intent.get("model_attempt_id")
        if isinstance(attempt_id, str) and attempt_id:
            terminal_payload.update(
                ToolRoundIdentity(
                    tool_round_id=pointer.tool_round_id,
                    model_step_id=pointer.logical_step_id,
                    model_attempt_id=attempt_id,
                ).payload()
            )
    return Event(
        type=EventType.SESSION_INTERRUPTED,
        session_id=session.id,
        agent_name=agent_name,
        environment_name=environment_name,
        payload=terminal_payload,
    )


async def closed_tool_round_stop_stream(
    store: SessionStore,
    *,
    session: Session,
    interaction_id: str,
    agent_name: str,
    environment_name: str | None,
    boundary: ModelCompletionBoundaryReconciliation,
    active_run: Any,
    publish_limit_interruption: Callable[[Event, bool], AsyncGenerator[Event, None]],
    publish_stop_interruption: Callable[[BeforeStopDecision], AsyncGenerator[Event, None]],
) -> AsyncGenerator[Event, None] | None:
    """Return the settlement stream when ``boundary``'s closed round already ended the turn."""

    stop = await detect_boundary_closed_tool_round_stop(
        store,
        session_id=session.id,
        interaction_id=interaction_id,
        boundary=boundary,
    )
    if stop is None:
        return None
    if stop.kind == "policy_failed":
        raise RuntimeError(stop.error_message or "Loop policy failed.")
    if stop.kind == "limit":
        pending_flag = (stop.limit_payload or {}).get("structured_output_pending")
        if active_run is not None and isinstance(pending_flag, bool):
            active_run.structured_output_pending = pending_flag
        return publish_limit_interruption(
            closed_round_limit_interruption_event(
                stop,
                session=session,
                agent_name=agent_name,
                environment_name=environment_name,
                boundary=boundary,
            ),
            False,
        )
    return publish_stop_interruption(
        BeforeStopDecision.interrupt(
            stop.policy_reason or LOOP_POLICY_STOPPED,
            metadata=stop.policy_metadata,
        )
    )
