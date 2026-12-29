from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from cayu._event_schema import private_event_linkage_value
from cayu._validation import (
    EXECUTION_UNIT_ID_MAX_CHARS,
    JsonUtf8SizeCounter,
    copy_durable_json_object,
    copy_durable_json_value,
)
from cayu.approvals.tools import (
    _PENDING_TOOL_APPROVAL_EVENT_PROJECTION_KEYS,
    ApprovalContext,
    PendingToolApproval,
    PendingToolApprovalEventView,
    ToolPolicyEvidence,
)
from cayu.approvals.user_input import (
    USER_INPUT_SUPERSESSION_INTENT_KEY,
    PendingUserInput,
    pause_belongs_to_invocation,
    public_pending_user_input_prompt,
    user_input_lifecycle_authority_from_checkpoint,
)
from cayu.context.structured_output import public_structured_output_payload
from cayu.events import Event, EventType
from cayu.execution_units import ToolRoundIdentity
from cayu.sessions import _pending_approval_reader as pending_approval_reader
from cayu.sessions import _pending_tool_round as pending_rounds
from cayu.sessions import _pending_tool_round_reader as pending_round_reader
from cayu.sessions import _staged_tool_terminal_reader as staged_terminal_reader
from cayu.sessions import _tool_call_evidence as tool_call_evidence
from cayu.sessions._decided_approvals import (
    DECIDED_APPROVAL_FLAG,
    STORED_DECISION_KEY,
    stored_decision,
)
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
)
from cayu.sessions.pending_action_contracts import (
    _SOURCE_LINKAGE_FIELDS,
    MAX_PENDING_ACTION_LEDGER_EVENTS_PER_CALL,
    MAX_PENDING_ACTION_RESULT_BYTES,
    MAX_PENDING_ACTION_TOOL_CALLS,
    PENDING_ACTION_EVENT_TYPE_VALUES,
    DelegatedActionReference,
    PendingActionDecision,
    PendingActionQuery,
    PendingActionRecord,
    PendingApprovalCall,
    _PendingActionSourceLinkage,
)
from cayu.sessions.records import (
    EventRecord,
    PendingActionKind,
    PendingActionSession,
    SessionStatus,
)

if TYPE_CHECKING:
    from cayu.sessions.store import SessionStore

PENDING_ACTION_SESSION_STATUSES = frozenset(
    {SessionStatus.INTERRUPTED, SessionStatus.FAILED, SessionStatus.COMPLETED}
)
_PENDING_ACTION_TOOL_STATE_KEYS = (
    "pending_tool_approval",
    "pending_user_input",
    "pending_tool_round",
)
PENDING_ACTION_CHECKPOINT_KEYS = frozenset(
    (*_PENDING_ACTION_TOOL_STATE_KEYS, "foreground_child_wait", "pending_wake")
)
_TOOL_ROUND_IDENTITY_PAYLOAD_KEYS = frozenset(
    {"model_step_id", "model_attempt_id", "tool_round_id"}
)
_APPROVAL_EVENT_PROJECTION_KEYS = frozenset(_PENDING_TOOL_APPROVAL_EVENT_PROJECTION_KEYS)
_TOOL_EVENT_EVIDENCE_PAYLOAD_KEYS = (
    frozenset({"tool_call_id", "manual_recovery"}) | _TOOL_ROUND_IDENTITY_PAYLOAD_KEYS
)

_PENDING_ACTION_EVENT_PAYLOAD_KEYS: dict[str, frozenset[str]] = {
    "tool.call.approval_requested": frozenset({"approval", "approval_id", "tool_call_id"})
    | _TOOL_ROUND_IDENTITY_PAYLOAD_KEYS,
    "session.awaiting_user_input": frozenset({"input_id", "tool_call_id", "question", "options"})
    | _TOOL_ROUND_IDENTITY_PAYLOAD_KEYS,
    "session.interrupted": frozenset(
        {
            "interruption_type",
            "child_session_id",
            "action_kind",
            "action_id",
            "status",
            "manual_recovery_required",
            "approval_id",
            "tool_call_id",
            "tool_round_id",
            "error",
            "message",
            "tool_name",
            "approval",
            "user_input",
            "wake_id",
            "wake",
            tool_call_evidence.TOOL_EVIDENCE_CONFLICT_PAYLOAD_KEY,
        }
    )
    | _TOOL_ROUND_IDENTITY_PAYLOAD_KEYS,
    "session.delegated_action.updated": frozenset(
        {
            "interruption_type",
            "child_session_id",
            "action_kind",
            "action_id",
            "status",
            "tool_call_id",
        }
    )
    | _TOOL_ROUND_IDENTITY_PAYLOAD_KEYS,
    # ``simulated``: a simulated call's start, which recovery answers itself.
    "tool.call.started": _TOOL_EVENT_EVIDENCE_PAYLOAD_KEYS
    | frozenset({"arguments", "arguments_state", "simulated"}),
    "tool.call.completed": _TOOL_EVENT_EVIDENCE_PAYLOAD_KEYS,
    "tool.call.failed": _TOOL_EVENT_EVIDENCE_PAYLOAD_KEYS,
    "tool.call.blocked": _TOOL_EVENT_EVIDENCE_PAYLOAD_KEYS,
    "tool.call.approval_denied": _TOOL_EVENT_EVIDENCE_PAYLOAD_KEYS,
    "session.resumed": _TOOL_ROUND_IDENTITY_PAYLOAD_KEYS,
    "session.completed": frozenset(),
    "session.failed": frozenset(
        {
            "tool_call_id",
            tool_call_evidence.TOOL_EVIDENCE_CONFLICT_PAYLOAD_KEY,
        }
    )
    | _TOOL_ROUND_IDENTITY_PAYLOAD_KEYS,
}
_OVERSIZED_EVENT_PROJECTION_BYTES_KEY = "__cayu_pending_action_projection_bytes__"
_OVERSIZED_EVENT_PROJECTION_REFERENCE = "cayu_oversized_pending_action_projection"
_TERMINAL_RESULT_VALID_KEY = "__cayu_terminal_result_valid__"
_SOURCE_LINKAGE_KEY = "__cayu_pending_source_linkage__"
_TERMINAL_EVENT_TYPES = frozenset(
    {
        EventType.TOOL_CALL_COMPLETED,
        EventType.TOOL_CALL_FAILED,
        EventType.TOOL_CALL_BLOCKED,
        EventType.TOOL_CALL_APPROVAL_DENIED,
    }
)
_LEDGER_EVENT_TYPES = frozenset({EventType.TOOL_CALL_STARTED} | set(_TERMINAL_EVENT_TYPES))
_LEDGER_EVENT_TYPE_VALUES = frozenset(str(event_type) for event_type in _LEDGER_EVENT_TYPES)


def pending_action_event_retains_history(event_type: str) -> bool:
    """Whether every projected event is needed to classify recovery evidence."""
    return event_type in _LEDGER_EVENT_TYPE_VALUES


def pending_action_evidence_round_from_checkpoint(
    checkpoint: dict[str, Any] | None,
) -> pending_rounds.PendingToolRound | None:
    """Return the one tool round represented by any pending control checkpoint."""

    if checkpoint is None:
        return None
    candidates = _pending_checkpoint_candidates(checkpoint)
    evidence = _pending_action_evidence_round(*candidates)
    pending_input = candidates[1]
    if evidence is None or pending_input is None:
        return evidence
    active = active_invocation_execution_profile_from_checkpoint(checkpoint)
    if active is None or not pause_belongs_to_invocation(pending_input, active):
        return evidence
    # The pause keeps the profile it opened under, which its receipts bind. Its round
    # runs under the one its invocation has since adopted, as an approval's does.
    return evidence.model_copy(update={"execution_profile_fingerprint": active.profile.fingerprint})


def _pending_checkpoint_candidates(
    checkpoint: dict[str, Any],
) -> tuple[
    PendingToolApproval | None, PendingUserInput | None, pending_rounds.PendingToolRound | None
]:
    """The checkpoint's approval, question and tool round, parsed from one owned copy."""

    # All three readers share this one call-local snapshot. Public reader entry
    # points still validate and detach complete documents independently.
    from cayu.approvals.user_input import _user_input_lifecycle_authority_from_owned_checkpoint

    owned = copy_durable_json_object(checkpoint, "checkpoint")
    approval = pending_approval_reader._pending_approval_from_owned_checkpoint(checkpoint, owned)
    pending_input, _ = _user_input_lifecycle_authority_from_owned_checkpoint(checkpoint, owned)
    pending_round = pending_round_reader._pending_tool_round_from_owned_checkpoint(
        checkpoint, owned
    )
    return approval, pending_input, pending_round


def _pending_tool_action_kind(
    *,
    approval: PendingToolApproval | None,
    user_input: PendingUserInput | None,
    tool_round: pending_rounds.PendingToolRound | None,
) -> PendingActionKind | None:
    """Classify parsed candidates: approval, then input, then tool recovery.

    This is a headline, not recovery authority. Callers retain conflict, epoch
    and event validation. A tool round is only a recovery candidate: its ledger
    may prove automatic replay safe without a manual action.
    """
    if approval is not None:
        return PendingActionKind.TOOL_APPROVAL
    if user_input is not None:
        return PendingActionKind.USER_INPUT
    if tool_round is not None:
        return PendingActionKind.MANUAL_RECOVERY
    return None


def _pending_action_evidence_round(
    approval: PendingToolApproval | None,
    pending_input: PendingUserInput | None,
    pending_round: pending_rounds.PendingToolRound | None,
) -> pending_rounds.PendingToolRound | None:
    """Resolve already parsed candidates without changing conflict semantics."""
    if approval is not None and pending_round is not None:
        if (
            pending_input is not None
            or pending_round.policy_state != "planned"
            or pending_round.tool_round_id != approval.tool_round_id
            or pending_round.model_step_id != approval.model_step_id
            or pending_round.model_attempt_id != approval.model_attempt_id
            or not pending_approval_reader.pending_approval_scope_matches_round(
                approval,
                pending_round,
            )
            or [call.model_dump(mode="json") for call in pending_round.tool_calls]
            != [call.model_dump(mode="json") for call in approval.tool_calls]
        ):
            raise ValueError("Checkpoint contains conflicting paired approval state.")
        return pending_round
    candidates = [
        candidate for candidate in (approval, pending_input, pending_round) if candidate is not None
    ]
    if len(candidates) > 1:
        raise ValueError("Checkpoint contains more than one pending tool-round state.")
    kind = _pending_tool_action_kind(
        approval=approval, user_input=pending_input, tool_round=pending_round
    )
    if kind is None:
        return None
    if kind is PendingActionKind.MANUAL_RECOVERY:
        assert type(pending_round) is pending_rounds.PendingToolRound
        return pending_round
    if kind is PendingActionKind.TOOL_APPROVAL:
        assert type(approval) is PendingToolApproval
        return pending_approval_reader.planned_tool_round_from_pending_approval(approval)
    if type(pending_input) is not PendingUserInput:
        raise AssertionError("Pending-action candidate has an unsupported type.")
    candidate = pending_input
    return pending_rounds.PendingToolRound(
        tool_round_id=candidate.tool_round_id,
        model_step_id=candidate.model_step_id,
        model_attempt_id=candidate.model_attempt_id,
        agent_name=candidate.agent_name,
        environment_name=candidate.environment_name,
        task_id=candidate.task_id,
        interaction_id=candidate.interaction_id,
        execution_profile_fingerprint=candidate.execution_profile_fingerprint,
        tool_exposure=candidate.tool_exposure,
        tool_calls=candidate.tool_calls,
        policy_state="planned",
        policy_context_version=1,
        assistant_message_state=candidate.assistant_message_state,
        quarantined_assistant_message=candidate.quarantined_assistant_message,
        assistant_publication=candidate.assistant_publication,
        staged_terminals=candidate.staged_terminals,
        structured_output=candidate.structured_output,
    )


def pending_action_event_matches_tool_round(
    event: Event,
    pending_round: pending_rounds.PendingToolRound,
) -> bool:
    return event.payload.get("tool_round_id") == pending_round.tool_round_id or (
        event.payload.get("model_step_id") == pending_round.model_step_id
        and event.payload.get("model_attempt_id") == pending_round.model_attempt_id
    )


def pending_action_event_is_from_different_tool_round(
    event: Event,
    pending_round: pending_rounds.PendingToolRound,
) -> bool:
    """Whether complete valid evidence belongs to a genuinely different round.

    Missing, malformed, or internally contradictory identity remains in the
    active projection so publication and recovery fail closed. Only a complete
    identity whose round and originating model attempt are both different is
    safely classified as stale evidence for a reused provider tool-call id.
    """

    try:
        identity = ToolRoundIdentity.model_validate(
            {
                "model_step_id": event.payload.get("model_step_id"),
                "model_attempt_id": event.payload.get("model_attempt_id"),
                "tool_round_id": event.payload.get("tool_round_id"),
            }
        )
    except (TypeError, ValueError):
        return False
    return identity.tool_round_id != pending_round.tool_round_id and (
        identity.model_step_id,
        identity.model_attempt_id,
    ) != (
        pending_round.model_step_id,
        pending_round.model_attempt_id,
    )


def pending_action_event_has_unknown_round_call(
    event: Event,
    pending_round: pending_rounds.PendingToolRound,
) -> bool:
    """Whether current-round ledger evidence names no known checkpoint call."""

    if event.type not in _LEDGER_EVENT_TYPES or not pending_action_event_matches_tool_round(
        event,
        pending_round,
    ):
        return False
    tool_call_id = event.payload.get("tool_call_id")
    return type(tool_call_id) is not str or all(
        call.tool_call_id != tool_call_id for call in pending_round.tool_calls
    )


def retain_pending_action_index_record(
    records_by_key: dict[str, EventRecord],
    record: EventRecord,
) -> None:
    """Retain one latest action source or a bounded current-ledger history."""
    event_type = str(record.event.type)
    if not pending_action_event_retains_history(event_type):
        records_by_key[event_type] = record
        return

    records_by_key[f"{event_type}:{record.sequence}"] = record
    ledger_records = [
        (key, retained)
        for key, retained in records_by_key.items()
        if retained.event.type in _LEDGER_EVENT_TYPES
    ]
    maximum = MAX_PENDING_ACTION_LEDGER_EVENTS_PER_CALL + 1
    if len(ledger_records) <= maximum:
        return
    oldest_key, _ = min(ledger_records, key=lambda item: item[1].sequence)
    records_by_key.pop(oldest_key)


def checkpoint_has_pending_action_candidate(checkpoint: dict[str, Any] | None) -> bool:
    return checkpoint is not None and any(
        checkpoint.get(key) is not None for key in PENDING_ACTION_CHECKPOINT_KEYS
    )


def project_pending_action_checkpoint(
    checkpoint: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if checkpoint is None:
        return None
    projected = {
        key: copy_durable_json_value(checkpoint[key], key)
        for key in PENDING_ACTION_CHECKPOINT_KEYS
        if checkpoint.get(key) is not None
    }
    if projected and (decision := stored_decision(checkpoint)) is not None:
        projected[STORED_DECISION_KEY] = decision
    return projected or None


def pending_action_checkpoint_tool_call_count(
    checkpoint: dict[str, Any] | None,
) -> int:
    """Return the largest call array that bounded inspection may expand.

    A valid checkpoint contains exactly one pending tool state. Inspect every
    candidate defensively so malformed multi-state checkpoints cannot hide an
    over-complex approval or user-input round from SQL preflight.
    """

    maximum = 0
    if checkpoint is None:
        return maximum
    for key in _PENDING_ACTION_TOOL_STATE_KEYS:
        state = checkpoint.get(key)
        tool_calls = state.get("tool_calls") if type(state) is dict else None
        if type(tool_calls) is list:
            maximum = max(maximum, len(tool_calls))
    return maximum


def pending_action_checkpoint_metrics(
    checkpoint: dict[str, Any] | None,
) -> tuple[int | None, int, int]:
    """Return persisted bounded-query metadata for one checkpoint.

    ``None`` means the checkpoint has no pending-action key. Over-complex tool
    rounds use a zero byte sentinel because the call-count guard rejects them
    first. Otherwise the byte count is computed without serializing or copying
    the projected values; stores persist it beside the checkpoint in the same
    write transaction so read-side guards never have to materialize an oversized
    projection merely to measure it.
    """
    if not checkpoint_has_pending_action_candidate(checkpoint):
        return None, 0, 0
    assert checkpoint is not None
    # A wake, asleep or handed over to the shared pause, sets only its own bit:
    # it never counts as input a person is waited on for.
    wake = checkpoint.get("pending_wake") is not None or _checkpoint_wake_id(checkpoint) is not None
    decided = (
        checkpoint.get(pending_approval_reader.APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY)
        is not None
    )
    flags = (
        (1 if checkpoint.get("pending_tool_approval") is not None else 0)
        | (2 if checkpoint.get("pending_user_input") is not None and not wake else 0)
        | (4 if checkpoint.get("pending_tool_round") is not None else 0)
        | (8 if checkpoint.get("foreground_child_wait") is not None else 0)
        | (16 if wake else 0)
        # An approval whose decision is stored: a process that starts looks for these.
        | (
            DECIDED_APPROVAL_FLAG
            if checkpoint.get("pending_tool_approval") is not None and decided
            else 0
        )
    )
    projected = {
        key: checkpoint[key]
        for key in PENDING_ACTION_CHECKPOINT_KEYS
        if checkpoint.get(key) is not None
    }
    tool_call_count = pending_action_checkpoint_tool_call_count(projected)
    if tool_call_count > MAX_PENDING_ACTION_TOOL_CALLS:
        return 0, tool_call_count, flags
    counter = JsonUtf8SizeCounter(2**63 - 1)
    if not counter.value(projected):  # pragma: no cover - in-memory JSON cannot reach int64 bytes.
        raise ValueError("Pending-action checkpoint projection is too large to measure.")
    return (2**63 - 1) - counter.remaining, tool_call_count, flags


def pending_action_checkpoint_lookup_ids(
    checkpoint: dict[str, Any] | None,
) -> frozenset[str]:
    """Return the durable identifiers needed to resolve one current action."""
    identifiers, _ = _pending_action_checkpoint_index_state(checkpoint)
    return identifiers


def _pending_action_checkpoint_index_state(
    checkpoint: dict[str, Any] | None,
) -> tuple[frozenset[str], pending_rounds.PendingToolRound | None]:
    """Read lookup IDs and evidence once for one checkpoint indexing operation.

    Invalid individual candidates still permit independent lookup IDs, but
    cannot produce compound round evidence. Never retain the owned snapshot.
    """
    from cayu.approvals.user_input import _user_input_lifecycle_authority_from_owned_checkpoint

    if checkpoint is None:
        return frozenset(), None
    try:
        owned = copy_durable_json_object(checkpoint, "checkpoint")
    except (TypeError, ValueError):
        return frozenset(), None
    invalid = False
    try:
        approval = pending_approval_reader._pending_approval_from_owned_checkpoint(
            checkpoint, owned
        )
    except (TypeError, ValueError):
        approval = None
        invalid = True
    try:
        pending_input, _ = _user_input_lifecycle_authority_from_owned_checkpoint(checkpoint, owned)
    except (TypeError, ValueError):
        pending_input = None
        invalid = True
    try:
        pending_round = pending_round_reader._pending_tool_round_from_owned_checkpoint(
            checkpoint, owned
        )
    except (TypeError, ValueError):
        pending_round = None
        invalid = True
    evidence_round = None
    if not invalid:
        with suppress(TypeError, ValueError):
            evidence_round = _pending_action_evidence_round(approval, pending_input, pending_round)

    identifiers: set[str] = set()
    wake_id = _checkpoint_wake_id(checkpoint)
    if wake_id is not None:
        identifiers.add(wake_id)
    if approval is not None:
        identifiers.add(approval.approval_id)
    if pending_input is not None:
        identifiers.add(pending_input.input_id)
    if evidence_round is not None:
        identifiers.add(evidence_round.tool_round_id)
        identifiers.update(call.tool_call_id for call in evidence_round.tool_calls)
    return frozenset(identifiers), evidence_round


def pending_action_event_lookup_id(event: Event) -> str | None:
    """Project the same one event identifier indexed by SQLite and PostgreSQL.

    Tool ledger evidence is owned by the call even when a resumed call also
    carries its approval or user-input pause id. Pause checkpoints are cleared
    before the enclosing tool round, so indexing ledger evidence by the pause
    would make it unreachable from the surviving round checkpoint.
    """
    payload = event.payload
    approval = _object_payload(payload.get("approval"))
    user_input = _object_payload(payload.get("user_input"))
    user_input_supersession = _object_payload(payload.get(USER_INPUT_SUPERSESSION_INTENT_KEY))
    if event.type in _LEDGER_EVENT_TYPES:
        tool_call_id = _optional_payload_string(payload, "tool_call_id")
        if tool_call_id is not None:
            return tool_call_id
    for value in (
        _optional_payload_string(user_input_supersession, "input_id"),
        _optional_payload_string(payload, "approval_id"),
        _optional_payload_string(approval, "approval_id"),
        _optional_payload_string(payload, "input_id"),
        _optional_payload_string(user_input, "input_id"),
        _optional_payload_string(payload, "wake_id"),
        _optional_payload_string(payload, "tool_call_id"),
        _optional_payload_string(payload, "tool_round_id"),
    ):
        if value is not None:
            return value
    return None


def pending_action_lookup_key(value: str) -> str:
    """Return the fixed-size durable lookup key for an action identifier."""
    if type(value) is not str:
        raise TypeError("Pending-action lookup identifiers must be strings.")
    return sha256(value.encode("utf-8")).hexdigest()


def pending_action_event_storage_values(
    event: Event,
) -> tuple[str | None, str | None, int | None]:
    """Return the fixed-size lookup key and compact durable event projection.

    SQL stores persist these values with the event so bounded control-plane
    reads never parse or detoast the original, potentially arbitrary payload.
    Non-pending-action event types have no projection metadata.
    """
    if str(event.type) not in PENDING_ACTION_EVENT_TYPE_VALUES:
        return None, None, None
    lookup_id = pending_action_event_lookup_id(event)
    lookup_key = pending_action_lookup_key(lookup_id) if lookup_id is not None else None
    payload_view = _pending_action_event_payload_view(event)
    projection_view = {
        "type": str(event.type),
        "session_id": event.session_id,
        "interaction_id": event.interaction_id,
        "id": event.id,
        "timestamp": event.timestamp,
        "agent_name": event.agent_name,
        "environment_name": event.environment_name,
        "workflow_name": event.workflow_name,
        "tool_name": event.tool_name,
        "payload": payload_view,
    }
    counter = JsonUtf8SizeCounter(MAX_PENDING_ACTION_RESULT_BYTES)
    if not counter.value(projection_view):
        projected = _oversized_pending_action_event_projection(event)
        projection = projected.model_dump(mode="json")
        projection_json = json.dumps(
            projection,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return (
            lookup_key,
            projection_json,
            MAX_PENDING_ACTION_RESULT_BYTES + 1,
        )
    projected = _project_pending_action_event(event, payload_view=payload_view)
    projection = projected.model_dump(mode="json")
    projection_json = json.dumps(projection, ensure_ascii=False, separators=(",", ":"))
    return (
        lookup_key,
        projection_json,
        len(projection_json.encode("utf-8")),
    )


def _oversized_pending_action_event_projection(event: Event) -> Event:
    """Retain only bounded identity needed to scope an oversized event.

    The byte marker prevents callers from materializing the event as a normal
    action source. Keeping canonical-sized execution identifiers lets every
    store exclude stale evidence for a reused provider tool-call id before
    applying that size failure to the current round.
    """

    identity_payload = {
        key: value
        for key in ("model_step_id", "model_attempt_id", "tool_round_id")
        if type(value := event.payload.get(key)) is str
        and len(value) <= EXECUTION_UNIT_ID_MAX_CHARS
    }
    return Event(
        type=event.type,
        session_id=_OVERSIZED_EVENT_PROJECTION_REFERENCE,
        id=_OVERSIZED_EVENT_PROJECTION_REFERENCE,
        timestamp=event.timestamp,
        payload={
            **identity_payload,
            _OVERSIZED_EVENT_PROJECTION_BYTES_KEY: (MAX_PENDING_ACTION_RESULT_BYTES + 1),
        },
    )


def _pending_action_event_payload_view(event: Event) -> dict[str, Any]:
    keys = _PENDING_ACTION_EVENT_PAYLOAD_KEYS.get(str(event.type), frozenset())
    payload: dict[str, Any] = {}
    for key in keys:
        if key not in event.payload:
            continue
        value = event.payload[key]
        if key == "approval":
            projected = _project_payload_object_view(
                value,
                _APPROVAL_EVENT_PROJECTION_KEYS,
            )
            if projected is not None:
                payload[key] = projected
        elif key == "user_input":
            projected = _project_payload_object_view(
                value,
                frozenset({"input_id", "tool_call_id", "tool_name", "question", "options", "wake"}),
            )
            if projected is not None:
                # A handed-over sleep keeps only when it is due: its timer's other
                # fields restate the call's arguments, which stay private.
                timer = _object_payload(projected.pop("wake", None))
                if timer is not None and type(timer.get("deadline")) is str:
                    projected["wake"] = {"deadline": timer["deadline"]}
                payload[key] = projected
        else:
            payload[key] = value
    # Resolve against the original event before dropping arbitrary result data.
    # Recompute this internal projection field; caller payload markers are never
    # evidence. The fixed field set shares the projection's existing byte bound.
    payload[_SOURCE_LINKAGE_KEY] = {
        field: private_event_linkage_value(event, field_name=field)
        for field in _SOURCE_LINKAGE_FIELDS
    }
    if event.type in _TERMINAL_EVENT_TYPES:
        payload[_TERMINAL_RESULT_VALID_KEY] = _terminal_result_payload_is_valid(event.payload)
    return payload


def _terminal_result_payload_is_valid(payload: dict[str, Any]) -> bool:
    """Validate the bounded ToolResult envelope without copying its arbitrary JSON data."""
    result = payload.get("result")
    if type(result) is not dict:
        return False
    if set(result) - {"content", "structured", "artifacts", "is_error", "no_outside_content"}:
        return False
    if type(result.get("no_outside_content", False)) is not bool:
        return False
    if "content" in result and type(result["content"]) is not str:
        return False
    if (
        "structured" in result
        and result["structured"] is not None
        and type(result["structured"]) is not dict
    ):
        return False
    artifacts = result.get("artifacts", [])
    if type(artifacts) is not list or any(type(item) is not dict for item in artifacts):
        return False
    return "is_error" not in result or type(result["is_error"]) is bool


def _project_pending_action_event(
    event: Event,
    *,
    payload_view: dict[str, Any] | None = None,
) -> Event:
    return Event(
        type=event.type,
        session_id=event.session_id,
        interaction_id=event.interaction_id,
        id=event.id,
        timestamp=event.timestamp,
        agent_name=event.agent_name,
        environment_name=event.environment_name,
        workflow_name=event.workflow_name,
        tool_name=event.tool_name,
        payload=(
            _pending_action_event_payload_view(event) if payload_view is None else payload_view
        ),
    )


def project_pending_action_event_record(record: EventRecord) -> EventRecord:
    """Copy only event payload fields used to derive a pending action.

    Tool results and unrelated lifecycle payloads can be arbitrarily large. They
    are deliberately excluded: pending-action recovery only needs their durable
    event type and current round/call identifiers.
    """
    _lookup_key, projection_json, projection_bytes = pending_action_event_storage_values(
        record.event
    )
    if projection_json is None:
        if projection_bytes is None:
            raise ValueError("Pending-action event projection metadata is missing.")
        event = Event(
            type=record.event.type,
            session_id=record.event.session_id,
            interaction_id=record.event.interaction_id,
            id=record.event.id,
            timestamp=record.event.timestamp,
            agent_name=record.event.agent_name,
            environment_name=record.event.environment_name,
            workflow_name=record.event.workflow_name,
            tool_name=record.event.tool_name,
            payload={_OVERSIZED_EVENT_PROJECTION_BYTES_KEY: projection_bytes},
        )
    else:
        event = Event.model_validate_json(projection_json)
    return EventRecord(sequence=record.sequence, event=event)


def _project_payload_object_view(value: Any, keys: frozenset[str]) -> dict[str, Any] | None:
    if type(value) is not dict:
        return None
    return {key: value[key] for key in keys if key in value}


def _approval_event_matches_checkpoint(
    event_pending: PendingToolApprovalEventView,
    checkpoint_pending: PendingToolApproval | None,
    *,
    arguments_quarantined: bool,
) -> bool:
    """Compare approval authority while permitting bounded audit metadata."""

    if checkpoint_pending is None:
        return False
    # A request event leaves its arguments out whether or not the tool lets them be
    # published later. One that carries them can't belong to a call that withholds them.
    if checkpoint_pending.publish_arguments is False and not arguments_quarantined:
        return False

    def authority_view(
        approval: PendingToolApproval | PendingToolApprovalEventView,
        *,
        omit_arguments: bool,
    ) -> dict[str, Any]:
        payload = approval.model_dump(mode="json")
        payload.pop("metadata", None)
        payload.pop("reason", None)
        payload.pop("arguments_state", None)
        payload.pop("publish_arguments", None)
        payload.pop("secret_resolution_scope", None)
        payload.pop("run_limit_accounting", None)
        payload.pop("max_steps_unbounded", None)
        payload.pop("execution_profile_fingerprint", None)
        # Events leave it out. The run continues with the checkpoint's own.
        payload["structured_output"] = public_structured_output_payload(approval.structured_output)
        if omit_arguments:
            payload.pop("arguments", None)
        tool_calls = payload.get("tool_calls")
        if type(tool_calls) is not list:
            raise TypeError("Pending approval tool calls must be a list.")
        for pending_call in tool_calls:
            if type(pending_call) is not dict:
                raise TypeError("Pending approval tool calls must be objects.")
            pending_call.pop("model_tool_name", None)
            pending_call.pop("targeted_tool_grant_id", None)
            pending_call.pop("targeted_tool_invocation", None)
            pending_call.pop("targeted_tool_rejection", None)
            pending_call.pop("literal_redaction_marker", None)
            pending_call.pop("metadata", None)
            pending_call.pop("reason", None)
            pending_call.pop("arguments_state", None)
            for run in pending_call.get("planned_runs", ()):
                run.pop("reason", None)
                if omit_arguments:
                    run.pop("arguments", None)
            if omit_arguments:
                pending_call.pop("arguments", None)
        return payload

    return authority_view(
        event_pending,
        omit_arguments=arguments_quarantined,
    ) == authority_view(
        checkpoint_pending,
        omit_arguments=arguments_quarantined,
    )


def pending_action_event_projection_bytes(record: EventRecord) -> int | None:
    value = record.event.payload.get(_OVERSIZED_EVENT_PROJECTION_BYTES_KEY)
    return value if type(value) is int and value > 0 else None


def _pending_action_source_reference(record: EventRecord) -> EventRecord:
    """Keep stable source identity without duplicating its arbitrary payload."""
    return EventRecord(sequence=record.sequence, event=record.event._copy_without_payload())


def _pending_action_source_linkage(
    session: PendingActionSession, record: EventRecord
) -> dict[str, _PendingActionSourceLinkage]:
    """Retain only schema-proven linkage before bounding the source event."""

    linkage: dict[str, _PendingActionSourceLinkage] = {}
    if record.event.session_id != session.id or session.instance_id is None:
        return linkage
    proof = record.event.payload.get(_SOURCE_LINKAGE_KEY)
    if type(proof) is not dict:
        return linkage
    for field_name in _SOURCE_LINKAGE_FIELDS:
        value = proof.get(field_name)
        if type(value) is str and value.strip():
            linkage[field_name] = _PendingActionSourceLinkage(
                session_id=session.id,
                session_instance_id=session.instance_id,
                sequence=record.sequence,
                value=value,
            )
    return linkage


def select_pending_action_indexed_records(
    checkpoint: dict[str, Any] | None,
    records_by_lookup_key: Mapping[str, Mapping[str, EventRecord]],
    latest_barrier: EventRecord | None,
) -> tuple[list[EventRecord], bool]:
    """Select bounded current-action records from identifier/event-type indexes."""
    selected: dict[int, EventRecord] = {}
    lookup_ids, evidence_round = _pending_action_checkpoint_index_state(checkpoint)
    ledger_too_complex = False
    for lookup_id in lookup_ids:
        lookup_key = pending_action_lookup_key(lookup_id)
        ledger_count = 0
        for record in records_by_lookup_key.get(lookup_key, {}).values():
            if record.event.type in _LEDGER_EVENT_TYPES:
                if evidence_round is None or not pending_action_event_matches_tool_round(
                    record.event,
                    evidence_round,
                ):
                    continue
                ledger_count += 1
                if ledger_count > MAX_PENDING_ACTION_LEDGER_EVENTS_PER_CALL:
                    ledger_too_complex = True
                    continue
            selected[record.sequence] = record
    if latest_barrier is not None:
        selected[latest_barrier.sequence] = latest_barrier
    return (
        [selected[sequence] for sequence in sorted(selected, reverse=True)],
        ledger_too_complex,
    )


def _object_payload(value: Any) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


@dataclass(frozen=True, slots=True)
class ManualRecoveryIdentity:
    """The exact call a manual-recovery interruption names.

    A sibling call that crashed in an ``ask_user`` round is named by the
    interruption's own ``tool_call_id``, not the question's.
    """

    approval_id: str | None
    input_id: str | None
    round_id: str | None
    tool_call_id: str


def manual_recovery_identity(payload: dict[str, Any]) -> ManualRecoveryIdentity | None:
    """Read a ``manual_recovery_required`` interruption as pending-action reads do."""

    approval = _object_payload(payload.get("approval"))
    user_input = _object_payload(payload.get("user_input"))
    approval_id = _optional_payload_string(payload, "approval_id") or _optional_payload_string(
        approval, "approval_id"
    )
    input_id = _optional_payload_string(user_input, "input_id")
    tool_call_id = _optional_payload_string(payload, "tool_call_id") or (
        _optional_payload_string(user_input, "tool_call_id")
    )
    round_id = _optional_payload_string(payload, "tool_round_id")
    if tool_call_id is None or (approval_id is None and input_id is None and round_id is None):
        return None
    return ManualRecoveryIdentity(approval_id, input_id, round_id, tool_call_id)


def pending_action_id(
    session_id: str,
    record: EventRecord,
    kind: PendingActionKind,
    *,
    approval_id: str | None,
    input_id: str | None,
    tool_call_id: str | None,
) -> str:
    """The id a pending-action read gives the action its source event opened."""

    discriminator = approval_id or input_id or tool_call_id or record.event.id
    return f"{session_id}:{record.sequence}:{kind}:{discriminator}"


def manual_recovery_action_id(
    session_id: str, record: EventRecord, identity: ManualRecoveryIdentity
) -> str:
    """The attention discriminator of a manual-recovery action: its round, else its id."""

    return identity.round_id or pending_action_id(
        session_id,
        record,
        PendingActionKind.MANUAL_RECOVERY,
        approval_id=identity.approval_id,
        input_id=identity.input_id,
        tool_call_id=identity.tool_call_id,
    )


def _optional_payload_string(payload: dict[str, Any] | None, key: str) -> str | None:
    if payload is None:
        return None
    value = payload.get(key)
    return value if isinstance(value, str) and value.strip() else None


def _payload_string_list(payload: dict[str, Any] | None, key: str) -> list[str]:
    if payload is None:
        return []
    value = payload.get(key)
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item.strip()]


def pending_action_matches_query(action: PendingActionRecord, q: str | None) -> bool:
    if q is None:
        return True
    needle = q.casefold()
    values = (
        action.id,
        str(action.kind),
        action.title,
        action.detail,
        action.tool_name,
        action.approval_id,
        action.input_id,
        action.round_id,
        action.tool_call_id,
        action.question,
        action.session.id,
        action.session.agent_name,
        action.session.provider_name,
        action.session.model,
        action.session.environment_name,
    )
    return any(value is not None and needle in value.casefold() for value in values)


def _action_from_record(
    *,
    session: PendingActionSession,
    record: EventRecord,
    action_kind: PendingActionKind,
    title: str,
    detail: str | None = None,
    tool_name: str | None = None,
    approval_id: str | None = None,
    input_id: str | None = None,
    round_id: str | None = None,
    tool_call_id: str | None = None,
    policy_evidence: ToolPolicyEvidence | None = None,
    question: str | None = None,
    options: list[str] | None = None,
    arguments: dict[str, Any] | None = None,
    delegated_action: DelegatedActionReference | None = None,
    source_linkage: dict[str, _PendingActionSourceLinkage] | None = None,
    wake_id: str | None = None,
    wake_at: datetime | None = None,
    approval_context: ApprovalContext | None = None,
    decision: PendingActionDecision | None = None,
    approval_calls: tuple[PendingApprovalCall, ...] | None = None,
    question_calls: tuple[PendingApprovalCall, ...] | None = None,
) -> PendingActionRecord:
    # Pending actions are public control-plane projections. Their private
    # checkpoints retain executable arguments, but no invocation has yet
    # established a complete secret scope for public display.
    arguments = None
    return PendingActionRecord(
        id=pending_action_id(
            session.id,
            record,
            action_kind,
            approval_id=approval_id,
            input_id=input_id,
            tool_call_id=tool_call_id,
        ),
        kind=action_kind,
        session=session,
        event=_pending_action_source_reference(record),
        title=title,
        detail=detail,
        tool_name=tool_name,
        approval_id=approval_id,
        input_id=input_id,
        round_id=round_id,
        tool_call_id=tool_call_id,
        source_linkage=(
            _pending_action_source_linkage(session, record)
            if source_linkage is None
            else source_linkage
        ),
        policy_evidence=policy_evidence,
        question=question,
        options=options or [],
        arguments=arguments,
        delegated_action=delegated_action,
        wake_id=wake_id,
        wake_at=wake_at,
        approval_context=approval_context,
        decision=decision,
        approval_calls=approval_calls,
        question_calls=question_calls,
    )


def _pending_approval_checkpoint_call(
    checkpoint: dict[str, Any] | None,
    *,
    approval_id: str,
    tool_call_id: str | None = None,
    identity_payload: Mapping[str, Any] | None = None,
    gating_only: bool = False,
) -> dict[str, Any] | None:
    try:
        pending = pending_approval_reader.pending_approval_from_checkpoint(checkpoint)
    except (TypeError, ValueError, ValidationError):
        return None
    if pending is None or pending.approval_id != approval_id:
        return None
    if identity_payload is not None and any(
        identity_payload.get(key) != value
        for key, value in (
            ("model_step_id", pending.model_step_id),
            ("model_attempt_id", pending.model_attempt_id),
            ("tool_round_id", pending.tool_round_id),
        )
    ):
        return None
    if tool_call_id is None:
        return {
            "tool_name": pending.tool_name,
            "arguments": pending.arguments if pending.publish_arguments else {},
            "tool_call_id": pending.tool_call_id,
            "tool_round_id": pending.tool_round_id,
            "reason": pending_approval_reader.public_pending_approval_reason(pending),
            "policy_evidence": pending_approval_reader.effective_tool_policy_evidence(
                next(
                    call for call in pending.tool_calls if call.tool_call_id == pending.tool_call_id
                )
            ),
            "approval_context": pending.approval_context,
            "approval_calls": pending_approval_reader.approval_calls(pending),
        }
    if gating_only and pending.tool_call_id != tool_call_id:
        return None
    for call in pending.tool_calls:
        if call.tool_call_id == tool_call_id:
            return {
                "tool_name": call.tool_name,
                "arguments": call.arguments if pending.publish_arguments else {},
                "tool_call_id": call.tool_call_id,
                "tool_round_id": pending.tool_round_id,
                "reason": pending_approval_reader.public_pending_approval_reason(
                    pending,
                    tool_call_id=call.tool_call_id,
                ),
                "policy_evidence": pending_approval_reader.effective_tool_policy_evidence(call),
                # The context describes the gating call only.
                "approval_context": (
                    pending.approval_context if call.tool_call_id == pending.tool_call_id else None
                ),
                "approval_calls": pending_approval_reader.approval_calls(pending),
            }
    return None


def _pending_user_input_checkpoint_call(
    checkpoint: dict[str, Any] | None,
    *,
    input_id: str,
    tool_call_id: str | None = None,
    identity_payload: Mapping[str, Any] | None = None,
    gating_only: bool = False,
) -> dict[str, Any] | None:
    try:
        pending, _ = user_input_lifecycle_authority_from_checkpoint(checkpoint)
    except (TypeError, ValueError, ValidationError):
        return None
    if pending is None or pending.input_id != input_id:
        return None
    public_question, public_options = public_pending_user_input_prompt(pending)
    if identity_payload is not None and any(
        identity_payload.get(key) != value
        for key, value in (
            ("model_step_id", pending.model_step_id),
            ("model_attempt_id", pending.model_attempt_id),
            ("tool_round_id", pending.tool_round_id),
        )
    ):
        return None
    if tool_call_id is None:
        return {
            "tool_name": pending.tool_name,
            "arguments": pending.arguments,
            "tool_call_id": pending.tool_call_id,
            "tool_round_id": pending.tool_round_id,
            "question": public_question,
            "options": public_options,
            "question_calls": pending_approval_reader.question_calls(pending),
        }
    if gating_only and pending.tool_call_id != tool_call_id:
        return None
    for call in pending.tool_calls:
        if call.tool_call_id == tool_call_id:
            return {
                "tool_name": call.tool_name,
                "arguments": call.arguments,
                "tool_call_id": call.tool_call_id,
                "tool_round_id": pending.tool_round_id,
                "question": (
                    public_question if call.tool_call_id == pending.tool_call_id else None
                ),
                "options": (public_options if call.tool_call_id == pending.tool_call_id else []),
                "question_calls": pending_approval_reader.question_calls(pending),
            }
    return None


def _pending_tool_round_checkpoint_call(
    checkpoint: dict[str, Any] | None,
    *,
    round_id: str,
    tool_call_id: str,
    identity_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    try:
        pending = pending_round_reader.pending_tool_round_from_checkpoint(checkpoint)
    except (TypeError, ValueError, ValidationError):
        return None
    if pending is None or pending.tool_round_id != round_id:
        return None
    if identity_payload is not None and any(
        identity_payload.get(key) != value
        for key, value in (
            ("model_step_id", pending.model_step_id),
            ("model_attempt_id", pending.model_attempt_id),
            ("tool_round_id", pending.tool_round_id),
        )
    ):
        return None
    for call in pending.tool_calls:
        if call.tool_call_id == tool_call_id:
            return {
                "tool_name": call.tool_name,
                "arguments": call.arguments,
            }
    return None


def _pending_tool_round_evidence(
    records_desc: list[EventRecord],
    pending_round: pending_rounds.PendingToolRound,
) -> tool_call_evidence.ToolCallEvidenceLedger:
    identity = pending_rounds.pending_tool_round_identity(pending_round)
    events = [record.event for record in reversed(records_desc)]
    published_calls = {
        call_id
        for event in events
        if type(call_id := event.payload.get("tool_call_id")) is str
        and event.type in _TERMINAL_EVENT_TYPES
        and pending_action_event_matches_tool_round(event, pending_round)
    }
    # A worker may die after staging a completed sibling but before publishing
    # the round. That retained result is available to automatic recovery. Do
    # not turn it into an unknown effect or duplicate an already public result;
    # malformed public evidence must still require reconciliation.
    events.extend(
        _project_pending_action_event(event)
        for event in staged_terminal_reader.staged_terminal_events(pending_round)
        if event.payload.get("tool_call_id") not in published_calls
    )
    return tool_call_evidence.scan_projected_tool_call_evidence(
        events=events,
        pending_calls=pending_round.tool_calls,
        in_scope=lambda event: identity.matches_payload(event.payload),
        candidate_scope=lambda event: pending_action_event_matches_tool_round(event, pending_round),
        terminal_event_types=_TERMINAL_EVENT_TYPES,
        terminal_result_is_valid=lambda event: (
            event.payload.get(_TERMINAL_RESULT_VALID_KEY) is True
        ),
    )


def round_evidence_record(
    record: EventRecord, pending_round: pending_rounds.PendingToolRound
) -> EventRecord | None:
    """One stored event as round evidence: its compact projection, if it is the round's.

    A caller scanning a session's history keeps only these, so a tool result's
    payload is never held beyond its page.
    """

    projected = project_pending_action_event_record(record)
    return (
        projected
        if pending_action_event_matches_tool_round(projected.event, pending_round)
        else None
    )


def unresolved_round_call_ids(
    records: list[EventRecord], pending_round: pending_rounds.PendingToolRound
) -> set[str]:
    """The round's calls a manual recovery would still hold.

    ``records`` are the round's tool-call lifecycle events from ``round_evidence_record``,
    in sequence order. A call that started without a valid terminal result, or whose
    evidence is malformed or contradictory (such as two terminal results), is
    unresolved, as the pending-action read classifies it.
    """

    evidence = _pending_tool_round_evidence(list(reversed(records)), pending_round)
    unresolved = evidence.started_without_terminal_ids | evidence.conflicting_ids
    return (evidence.started_ids | unresolved) if evidence.scope_conflicting else unresolved


def _manual_recovery_source_linkage(
    session: PendingActionSession,
    source: EventRecord,
    records_desc: list[EventRecord],
    checkpoint: dict[str, Any] | None,
    *,
    tool_call_id: str | None,
    round_id: str | None,
) -> dict[str, _PendingActionSourceLinkage]:
    """Bind missing recovery fields to one exact durable start, never display order."""
    linkage = _pending_action_source_linkage(session, source)
    try:
        pending_round = pending_action_evidence_round_from_checkpoint(checkpoint)
    except (TypeError, ValueError, ValidationError):
        return linkage
    if pending_round is None or pending_round.tool_round_id != round_id:
        return linkage
    evidence = _pending_tool_round_evidence(records_desc, pending_round)
    if evidence.scope_conflicting or tool_call_id not in evidence.started_without_terminal_ids:
        return linkage
    identity = pending_rounds.pending_tool_round_identity(pending_round)
    starts = [
        record
        for record in records_desc
        if record.event.session_id == session.id
        and record.event.type is EventType.TOOL_CALL_STARTED
        and identity.matches_payload(record.event.payload)
        and record.event.payload.get("tool_call_id") == tool_call_id
    ]
    if len(starts) != 1:
        return linkage
    start_linkage = _pending_action_source_linkage(session, starts[0])
    for field, expected in (("tool_call_id", tool_call_id), ("tool_round_id", round_id)):
        reference = linkage.get(field)
        if reference is not None and reference.value == expected:
            continue
        candidate = start_linkage.get(field)
        if candidate is not None and candidate.value == expected:
            linkage[field] = candidate
    return linkage


def _tool_round_manual_recovery_action(
    session: PendingActionSession,
    records_desc: list[EventRecord],
    checkpoint: dict[str, Any] | None,
) -> PendingActionRecord | None:
    try:
        pending_round = pending_round_reader.pending_tool_round_from_checkpoint(checkpoint)
    except (TypeError, ValueError, ValidationError):
        return None
    if pending_round is None:
        return None

    identity = pending_rounds.pending_tool_round_identity(pending_round)
    evidence = _pending_tool_round_evidence(records_desc, pending_round)
    if evidence.scope_conflicting:
        return None
    unresolved_ids = _unresolved_real_starts(records_desc, pending_round, evidence)
    unresolved_calls = [
        call for call in pending_round.tool_calls if call.tool_call_id in unresolved_ids
    ]
    if not unresolved_calls:
        return None

    pending_call = unresolved_calls[0]
    source_record = next(
        (
            record
            for record in records_desc
            if record.event.type in {EventType.SESSION_INTERRUPTED, EventType.SESSION_FAILED}
            and identity.matches_payload(record.event.payload)
        ),
        None,
    )
    if source_record is None:
        source_record = next(
            (
                record
                for record in records_desc
                if record.event.type in _LEDGER_EVENT_TYPES
                and pending_action_event_matches_tool_round(record.event, pending_round)
                and record.event.payload.get("tool_call_id") == pending_call.tool_call_id
            ),
            None,
        )
    if source_record is None:
        return None

    if pending_call.tool_call_id in evidence.conflicting_ids:
        detail = (
            "Tool execution has malformed or contradictory durable evidence; "
            "its outcome must be reconciled manually."
        )
    else:
        detail = (
            "Tool started but no terminal result was recorded before the session failed."
            if session.status == SessionStatus.FAILED
            else "Tool started but no terminal result was recorded."
        )
    return _action_from_record(
        session=session,
        record=source_record,
        action_kind=PendingActionKind.MANUAL_RECOVERY,
        title="Manual recovery required",
        detail=detail,
        tool_name=pending_call.tool_name,
        round_id=pending_round.tool_round_id,
        tool_call_id=pending_call.tool_call_id,
        arguments=pending_call.arguments,
        source_linkage=_manual_recovery_source_linkage(
            session,
            source_record,
            records_desc,
            checkpoint,
            tool_call_id=pending_call.tool_call_id,
            round_id=pending_round.tool_round_id,
        ),
    )


def _checkpoint_wake_id(checkpoint: dict[str, Any] | None) -> str | None:
    """Name the sleeping call, asleep or handed over but not yet continued."""

    if checkpoint is None:
        return None
    wake = _object_payload(checkpoint.get("pending_wake"))
    pending = (
        _object_payload(wake.get("continuation"))
        if wake is not None
        else _object_payload(checkpoint.get("pending_user_input"))
    )
    if pending is None or (wake is None and _object_payload(pending.get("wake")) is None):
        return None
    return _optional_payload_string(pending, "input_id")


def _payload_datetime(value: str | None) -> datetime | None:
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def woken_round_needs_manual_recovery(records_desc: list[EventRecord], wake_id: str) -> bool:
    """Whether the woken round last stopped on a tool a person must settle.

    A handed-over wake whose continuation started a tool without a terminal
    result no longer waits on its timer: it is a manual recovery of that tool.
    """

    for record in records_desc:
        if str(record.event.type) != "session.interrupted":
            continue
        payload = record.event.payload
        round_pause = _object_payload(payload.get("user_input"))
        return (
            round_pause is not None
            and round_pause.get("input_id") == wake_id
            and payload.get("manual_recovery_required") is True
        )
    return False


async def woken_round_awaits_manual_recovery(
    store: SessionStore, session_id: str, wake_id: str
) -> bool:
    """Whether a session's woken round stopped on a tool a person must settle.

    Its pending action is then that tool's manual recovery, not its timer.
    """

    page = await store.query_pending_actions(
        PendingActionQuery(
            session_id=session_id,
            kind=PendingActionKind.MANUAL_RECOVERY,
            statuses=frozenset({SessionStatus.INTERRUPTED}),
        )
    )
    return any(action.input_id == wake_id for action in page.actions)


def _wake_action_from_records(
    session: PendingActionSession,
    records_desc: list[EventRecord],
    wake_id: str,
) -> PendingActionRecord | None:
    """A sleeping session waits on its timer, never on a person."""

    if session.status != SessionStatus.INTERRUPTED:
        return None
    for record in records_desc:
        event = record.event
        payload = event.payload
        if str(event.type) != "session.interrupted":
            continue
        # The sleep's own stop, or a later stop of its handed-over round, such
        # as a woken continuation whose environment could not reconnect.
        wake = _object_payload(payload.get("wake"))
        round_pause = _object_payload(payload.get("user_input"))
        if wake is not None and wake.get("wake_id") == wake_id:
            timer = wake
        elif round_pause is not None and round_pause.get("input_id") == wake_id:
            timer = _object_payload(round_pause.get("wake")) or {}
            wake = round_pause
        else:
            continue
        deadline = _payload_datetime(_optional_payload_string(timer, "deadline"))
        return _action_from_record(
            session=session,
            record=record,
            action_kind=PendingActionKind.WAKE,
            title="Sleeping",
            detail=None if deadline is None else f"Continues on its own at {deadline.isoformat()}.",
            tool_name=_optional_payload_string(wake, "tool_name") or event.tool_name,
            round_id=_optional_payload_string(payload, "tool_round_id"),
            tool_call_id=_optional_payload_string(wake, "tool_call_id"),
            wake_id=wake_id,
            wake_at=deadline,
        )
    return None


def pending_action_from_records(
    session: PendingActionSession,
    records_desc: list[EventRecord],
    checkpoint: dict[str, Any] | None,
) -> PendingActionRecord | None:
    """Project one current action from bounded action-specific event records.

    An approval or a question whose round went on to start a call that recorded no
    result (its worker died, or its outcome is unknown) waits on that call's manual
    recovery, which keeps the pause's identity: the pause stays until the call is
    settled.
    """
    action = _current_action_from_records(session, records_desc, checkpoint)
    if action is None or action.kind not in {
        PendingActionKind.TOOL_APPROVAL,
        PendingActionKind.USER_INPUT,
    }:
        return action
    return _paused_round_manual_recovery(session, action, records_desc, checkpoint) or action


def _paused_round_manual_recovery(
    session: PendingActionSession,
    pause: PendingActionRecord,
    records_desc: list[EventRecord],
    checkpoint: dict[str, Any] | None,
) -> PendingActionRecord | None:
    """The manual recovery of a call the pause's round started without a result."""

    try:
        pending_round = pending_action_evidence_round_from_checkpoint(checkpoint)
    except (TypeError, ValueError, ValidationError):
        return None
    if pending_round is None or pending_round.tool_round_id != pause.round_id:
        return None
    evidence = _pending_tool_round_evidence(records_desc, pending_round)
    if evidence.scope_conflicting:
        return None
    unresolved_ids = _unresolved_real_starts(records_desc, pending_round, evidence)
    call = next(
        (call for call in pending_round.tool_calls if call.tool_call_id in unresolved_ids), None
    )
    if call is None:
        return None
    # A recovery that left the call unknown interrupts the session again, naming the
    # call: the latest such interruption raises the item anew, with the pause's identity.
    source = next(
        (
            record
            for record in records_desc
            if record.sequence == pause.event.sequence
            or (
                record.sequence > pause.event.sequence
                and record.event.type is EventType.SESSION_INTERRUPTED
                and record.event.payload.get("tool_round_id") == pending_round.tool_round_id
                and record.event.payload.get("tool_call_id") == call.tool_call_id
            )
        ),
        None,
    )
    if source is None:
        return None
    return _action_from_record(
        session=session,
        record=source,
        action_kind=PendingActionKind.MANUAL_RECOVERY,
        title="Manual recovery required",
        detail="Tool started but no terminal result was recorded.",
        tool_name=call.tool_name,
        approval_id=pause.approval_id,
        input_id=pause.input_id,
        round_id=pending_round.tool_round_id,
        tool_call_id=call.tool_call_id,
        question=pause.question,
        options=pause.options,
        source_linkage=_manual_recovery_source_linkage(
            session,
            source,
            records_desc,
            checkpoint,
            tool_call_id=call.tool_call_id,
            round_id=pending_round.tool_round_id,
        ),
    )


def _validated_stored_decision(
    checkpoint: dict[str, Any] | None,
) -> tuple[PendingActionDecision | None, bool]:
    if checkpoint is None:
        return None, True
    raw = stored_decision(checkpoint, projected=True)
    if raw is None:
        return None, True
    try:
        return PendingActionDecision.model_validate(raw), True
    except (TypeError, ValueError, ValidationError):
        return None, False


def _resumed_event_continues_decided_approval(
    event: Event,
    checkpoint: dict[str, Any] | None,
    *,
    decision: PendingActionDecision | None,
    decision_valid: bool,
) -> bool:
    if not decision_valid or decision is None:
        return False
    try:
        pending_approval = pending_approval_reader.pending_approval_from_checkpoint(checkpoint)
    except (TypeError, ValueError, ValidationError):
        return False
    if pending_approval is None:
        return False
    payload = event.payload
    return (
        payload.get("model_step_id") == pending_approval.model_step_id
        and payload.get("model_attempt_id") == pending_approval.model_attempt_id
        and payload.get("tool_round_id") == pending_approval.tool_round_id
    )


def _current_action_from_records(
    session: PendingActionSession,
    records_desc: list[EventRecord],
    checkpoint: dict[str, Any] | None,
) -> PendingActionRecord | None:
    delegated = _delegated_action_from_records(session, records_desc, checkpoint)
    if delegated is not None:
        return delegated
    wake_id = _checkpoint_wake_id(checkpoint)
    if wake_id is not None and not woken_round_needs_manual_recovery(records_desc, wake_id):
        return _wake_action_from_records(session, records_desc, wake_id)
    if session.status == SessionStatus.INTERRUPTED:
        decision, decision_valid = _validated_stored_decision(checkpoint)
        for record in records_desc:
            event = record.event
            event_type = str(event.type)
            if event_type in {"session.completed", "session.failed"}:
                break
            if event_type == "session.resumed":
                if _resumed_event_continues_decided_approval(
                    event,
                    checkpoint,
                    decision=decision,
                    decision_valid=decision_valid,
                ):
                    continue
                break

            payload = event.payload
            interruption_type = _optional_payload_string(payload, "interruption_type")
            manual_recovery_required = payload.get("manual_recovery_required") is True

            if event_type == "tool.call.approval_requested":
                approval = _object_payload(payload.get("approval"))
                approval_id = _optional_payload_string(payload, "approval_id")
                tool_call_id = _optional_payload_string(payload, "tool_call_id")
                try:
                    event_pending = PendingToolApprovalEventView.from_event(event)
                    arguments_quarantined = event_pending.arguments_state == "quarantined"
                    checkpoint_pending = pending_approval_reader.pending_approval_from_checkpoint(
                        checkpoint
                    )
                except (TypeError, ValueError, ValidationError):
                    event_pending = None
                    checkpoint_pending = None
                if (
                    event_pending is not None
                    and _approval_event_matches_checkpoint(
                        event_pending,
                        checkpoint_pending,
                        arguments_quarantined=arguments_quarantined,
                    )
                    and approval_id is not None
                    and tool_call_id is not None
                ):
                    checkpoint_call = _pending_approval_checkpoint_call(
                        checkpoint,
                        approval_id=approval_id,
                        tool_call_id=tool_call_id,
                        identity_payload=payload,
                        gating_only=True,
                    )
                    if checkpoint_call is not None:
                        if not decision_valid:
                            return None
                        return _action_from_record(
                            session=session,
                            record=record,
                            action_kind=PendingActionKind.TOOL_APPROVAL,
                            title="Tool approval required",
                            detail=_optional_payload_string(checkpoint_call, "reason")
                            or "Approval required",
                            tool_name=_optional_payload_string(checkpoint_call, "tool_name")
                            or event.tool_name,
                            approval_id=approval_id,
                            round_id=_optional_payload_string(checkpoint_call, "tool_round_id"),
                            tool_call_id=tool_call_id,
                            policy_evidence=checkpoint_call.get("policy_evidence"),
                            arguments=_object_payload(checkpoint_call.get("arguments")) or {},
                            approval_context=checkpoint_call.get("approval_context"),
                            decision=decision,
                            approval_calls=checkpoint_call.get("approval_calls"),
                        )

            if event_type == "session.awaiting_user_input":
                input_id = _optional_payload_string(payload, "input_id")
                tool_call_id = _optional_payload_string(payload, "tool_call_id")
                if input_id is not None and tool_call_id is not None:
                    checkpoint_call = _pending_user_input_checkpoint_call(
                        checkpoint,
                        input_id=input_id,
                        tool_call_id=tool_call_id,
                        identity_payload=payload,
                        gating_only=True,
                    )
                    if checkpoint_call is not None:
                        question = _optional_payload_string(checkpoint_call, "question")
                        return _action_from_record(
                            session=session,
                            record=record,
                            action_kind=PendingActionKind.USER_INPUT,
                            title="User input required",
                            detail=question or "Input required",
                            tool_name=event.tool_name
                            or _optional_payload_string(checkpoint_call, "tool_name"),
                            input_id=input_id,
                            round_id=_optional_payload_string(
                                checkpoint_call,
                                "tool_round_id",
                            ),
                            tool_call_id=tool_call_id,
                            question=question,
                            options=_payload_string_list(checkpoint_call, "options"),
                            arguments=_object_payload(checkpoint_call.get("arguments")),
                            question_calls=checkpoint_call.get("question_calls"),
                        )

            if event_type != "session.interrupted":
                continue

            if manual_recovery_required:
                approval = _object_payload(payload.get("approval"))
                identity = manual_recovery_identity(payload)
                if identity is None:
                    continue
                approval_id = identity.approval_id
                input_id = identity.input_id
                tool_call_id = identity.tool_call_id
                round_id = identity.round_id
                if input_id is not None:
                    checkpoint_call = _pending_user_input_checkpoint_call(
                        checkpoint,
                        input_id=input_id,
                        tool_call_id=tool_call_id,
                        identity_payload=payload,
                    )
                elif approval_id is not None:
                    checkpoint_call = _pending_approval_checkpoint_call(
                        checkpoint,
                        approval_id=approval_id,
                        tool_call_id=tool_call_id,
                        identity_payload=payload,
                    )
                else:
                    checkpoint_call = _pending_tool_round_checkpoint_call(
                        checkpoint,
                        round_id=round_id or "",
                        tool_call_id=tool_call_id,
                        identity_payload=payload,
                    )
                if checkpoint_call is None:
                    continue
                arguments = _object_payload(approval.get("arguments")) if approval else None
                if arguments is None:
                    arguments = _object_payload(checkpoint_call.get("arguments"))
                return _action_from_record(
                    session=session,
                    record=record,
                    action_kind=PendingActionKind.MANUAL_RECOVERY,
                    title="Manual recovery required",
                    detail=_optional_payload_string(payload, "error")
                    or _optional_payload_string(payload, "message")
                    or "A previously started tool result must be reconciled before the session can continue.",
                    tool_name=_optional_payload_string(payload, "tool_name")
                    or _optional_payload_string(approval, "tool_name")
                    or event.tool_name
                    or _optional_payload_string(checkpoint_call, "tool_name"),
                    approval_id=approval_id,
                    input_id=input_id,
                    round_id=round_id,
                    tool_call_id=tool_call_id,
                    question=_optional_payload_string(checkpoint_call, "question"),
                    options=_payload_string_list(checkpoint_call, "options"),
                    arguments=arguments,
                    source_linkage=_manual_recovery_source_linkage(
                        session,
                        record,
                        records_desc,
                        checkpoint,
                        tool_call_id=tool_call_id,
                        round_id=round_id,
                    ),
                )

            if interruption_type == "tool_approval_required":
                approval = _object_payload(payload.get("approval"))
                approval_id = _optional_payload_string(approval, "approval_id")
                if approval is not None and approval_id is not None:
                    checkpoint_call = _pending_approval_checkpoint_call(
                        checkpoint,
                        approval_id=approval_id,
                        identity_payload=payload,
                    )
                    if checkpoint_call is not None:
                        if not decision_valid:
                            return None
                        return _action_from_record(
                            session=session,
                            record=record,
                            action_kind=PendingActionKind.TOOL_APPROVAL,
                            title="Tool approval required",
                            detail=_optional_payload_string(checkpoint_call, "reason")
                            or "Approval required",
                            tool_name=_optional_payload_string(checkpoint_call, "tool_name")
                            or event.tool_name,
                            approval_id=approval_id,
                            round_id=_optional_payload_string(checkpoint_call, "tool_round_id"),
                            tool_call_id=_optional_payload_string(checkpoint_call, "tool_call_id"),
                            arguments=_object_payload(checkpoint_call.get("arguments")) or {},
                            approval_context=checkpoint_call.get("approval_context"),
                            decision=decision,
                            approval_calls=checkpoint_call.get("approval_calls"),
                        )

            if interruption_type == "user_input_required":
                user_input = _object_payload(payload.get("user_input"))
                input_id = _optional_payload_string(user_input, "input_id")
                tool_call_id = _optional_payload_string(user_input, "tool_call_id")
                if user_input is not None and input_id is not None and tool_call_id is not None:
                    checkpoint_call = _pending_user_input_checkpoint_call(
                        checkpoint,
                        input_id=input_id,
                        tool_call_id=tool_call_id,
                        identity_payload=payload,
                        gating_only=True,
                    )
                    if checkpoint_call is not None:
                        question = _optional_payload_string(checkpoint_call, "question")
                        return _action_from_record(
                            session=session,
                            record=record,
                            action_kind=PendingActionKind.USER_INPUT,
                            title="User input required",
                            detail=question or "Input required",
                            tool_name=event.tool_name
                            or _optional_payload_string(checkpoint_call, "tool_name"),
                            input_id=input_id,
                            round_id=_optional_payload_string(
                                checkpoint_call,
                                "tool_round_id",
                            ),
                            tool_call_id=tool_call_id,
                            question=question,
                            options=_payload_string_list(checkpoint_call, "options"),
                            arguments=_object_payload(checkpoint_call.get("arguments")),
                            question_calls=checkpoint_call.get("question_calls"),
                        )

    return _tool_round_manual_recovery_action(session, records_desc, checkpoint)


def _delegated_action_from_records(
    session: PendingActionSession,
    records_desc: list[EventRecord],
    checkpoint: dict[str, Any] | None,
) -> PendingActionRecord | None:
    from cayu.sessions._foreground_child_checkpoint import ForegroundChildWait

    if session.status is not SessionStatus.INTERRUPTED or checkpoint is None:
        return None
    raw = checkpoint.get("foreground_child_wait")
    if raw is None:
        return None
    try:
        wait = ForegroundChildWait.model_validate(raw)
        pending = pending_action_evidence_round_from_checkpoint(checkpoint)
        if (
            pending is None
            or wait.parent_effect.session_id != session.id
            or wait.parent_effect.tool_round_id != pending.tool_round_id
            or wait.parent_effect.model_step_id != pending.model_step_id
            or wait.parent_effect.model_attempt_id != pending.model_attempt_id
            or not any(
                call.tool_call_id == wait.parent_effect.tool_call_id for call in pending.tool_calls
            )
        ):
            return None
        reference = DelegatedActionReference.model_validate(wait.delegated_action_reference())
    except (TypeError, ValueError):
        return None
    for record in records_desc:
        event = record.event
        if event.type in {"session.resumed", "session.completed", "session.failed"}:
            return None
        if event.type not in {"session.interrupted", "session.delegated_action.updated"}:
            continue
        if event.payload.get("interruption_type") != "waiting_on_child_action":
            return None
        if any(event.payload.get(key) != value for key, value in reference.model_dump().items()):
            return None
        return _action_from_record(
            session=session,
            record=record,
            action_kind=PendingActionKind.DELEGATED_ACTION,
            title="Child action required",
            detail="Resolve the pending action on the child session.",
            delegated_action=reference,
        )
    return None


def _unresolved_real_starts(
    records_desc: list[EventRecord],
    pending_round: pending_rounds.PendingToolRound,
    evidence: tool_call_evidence.ToolCallEvidenceLedger,
) -> frozenset[str]:
    """Started calls with no terminal, less simulated ones.

    A simulated call ran nothing: recovery answers it without a person, so its
    start without a terminal is no unknown effect.
    """

    simulated = {
        record.event.payload.get("tool_call_id")
        for record in records_desc
        if record.event.type == EventType.TOOL_CALL_STARTED
        and record.event.payload.get("simulated") is True
        and pending_action_event_matches_tool_round(record.event, pending_round)
    }
    return frozenset(evidence.started_without_terminal_ids) - simulated


def pending_action_source_is_invalid(
    session: PendingActionSession,
    checkpoint: dict[str, Any] | None,
    action: PendingActionRecord | None,
    records_desc: list[EventRecord],
) -> bool:
    """Whether a non-null pending checkpoint cannot be resolved safely.

    A valid pending tool round without a manual-recovery action is intentionally
    resumable: all started calls have terminal records, or no call started.
    Approval and user-input state, however, must always have a matching action
    source because generic resume rejects both states.
    """
    if not checkpoint_has_pending_action_candidate(checkpoint):
        return False
    _, decision_valid = _validated_stored_decision(checkpoint)
    if not decision_valid:
        return True
    if any(
        record.event.payload.get(tool_call_evidence.TOOL_EVIDENCE_CONFLICT_PAYLOAD_KEY) is True
        for record in records_desc
    ):
        return True
    if session.status == SessionStatus.COMPLETED:
        return True
    latest_interruption = next(
        (
            record.event
            for record in records_desc
            if record.event.type in {"session.interrupted", "session.delegated_action.updated"}
        ),
        None,
    )
    if (
        latest_interruption is not None
        and latest_interruption.payload.get("interruption_type") == "waiting_on_child_action"
        and (action is None or action.kind is not PendingActionKind.DELEGATED_ACTION)
    ):
        # A contradictory/missing child link is not evidence that an ordinary
        # manual tool replay is appropriate. Keep it diagnostically fail-closed.
        return True
    assert checkpoint is not None
    try:
        pending_approval, pending_input, pending_round = _pending_checkpoint_candidates(checkpoint)
        evidence_round = _pending_action_evidence_round(
            pending_approval, pending_input, pending_round
        )
    except (TypeError, ValueError, ValidationError):
        return True
    if evidence_round is not None:
        evidence = _pending_tool_round_evidence(records_desc, evidence_round)
        if evidence.scope_conflicting:
            return True
        if _unresolved_real_starts(records_desc, evidence_round, evidence):
            if action is not None and action.kind is PendingActionKind.WAKE:
                # A woken round that died inside a tool still waits on its wake
                # (projected from this checkpoint): the next attempt settles it as
                # manual recovery, never runs it again.
                return False
            return action is None or action.kind not in {
                PendingActionKind.MANUAL_RECOVERY,
                PendingActionKind.DELEGATED_ACTION,
            }
    if action is not None:
        return False
    if pending_approval is not None or pending_input is not None:
        return True
    return pending_round is None
