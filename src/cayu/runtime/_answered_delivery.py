"""Authenticate each pause in a retained delivery without resuming the interaction."""

from __future__ import annotations

import re
from collections import deque
from typing import TYPE_CHECKING, Any

from cayu.approvals.actors import expiry_resolution_actor, resolution_actor_payload
from cayu.approvals.tools import (
    PendingToolApprovalEventView,
    PendingToolCallApprovalEventView,
    ToolPolicyEvidence,
    pending_tool_call_for_approval_event,
)
from cayu.approvals.wakes import WAKE_SCHEDULED_INTERRUPTION_TYPE
from cayu.events import Event, event_payload_authority_is_runtime_generated
from cayu.events import EventType as E
from cayu.execution_profiles import (
    ExecutionProfileComponentClass,
    direct_tool_capability_ceiling_component,
)
from cayu.runtime import _tool_call_replay
from cayu.runtime._approval_support import _APPROVAL_TERMINAL_EVENT_TYPES as _TERMINALS
from cayu.runtime._event_projection import (
    _matches_runtime_tool_idempotency_key,
    _recognize_policy_block_controls,
)
from cayu.runtime._fork_tool_call_limit import _proves_no_dispatch
from cayu.runtime._tool_effect_state import (
    ToolEffectRecord,
    ToolEffectStateOwner,
    _validate_selected_terminal,
    is_command_policy_refusal_terminal,
)
from cayu.runtime._user_input_recovery_evidence import UserInputRecoveryEvidence
from cayu.sessions._checkpoint_mutations import (
    runtime_publication_checkpoint_value_digest as digest,
)
from cayu.sessions._execution_profile_checkpoint import ActiveInvocationExecutionProfile as Profile
from cayu.sessions._interaction_receipts import (
    _interaction_transition_spec_from_receipt,
    _load_invocation_terminal_event_receipt,
)
from cayu.sessions._invocation_lifecycle import (
    InvocationLifecycleCommandKind as Command,
)
from cayu.sessions._invocation_lifecycle import (
    ReleaseInvocationCommand,
    _invocation_lifecycle_command_sha256,
    _invocation_lifecycle_receipt_ledger_from_checkpoint,
    _InvocationLifecycleCommandReceipt,
    require_invocation_rebind_lineage,
)
from cayu.sessions._invocation_terminal_decision import (
    invocation_terminal_decision_matches_active_profile,
)
from cayu.sessions._paired_writes import owed_decision_from_install_mutation
from cayu.sessions._runtime_publication import (
    RuntimePublicationReceipt,
    _runtime_publication_event_digest,
    runtime_publication_event_reference,
)
from cayu.sessions.authority import _runtime_publication_json_equal
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.interactions import INTERACTION_LIFECYCLE_EVENT_TYPES, InteractionSummaryEvidence
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.recovery import _incomplete_recovery_claim_from_checkpoint
from cayu.tools._replaced_result_schema import REPLACED_RESULT_DIGEST_FIELD
from cayu.tools._terminal_controls import runtime_terminal_controls
from cayu.tools.base import ToolEffect, ToolResult
from cayu.tools.exposure import ToolExposure, unexposed_tool_result

if TYPE_CHECKING:
    from cayu._command_diagnostics import CommandDenialCode
    from cayu.applications import CayuApp
    from cayu.sessions._interaction_receipts import _InteractionTransitionReceipt
    from cayu.sessions.store import SessionStore

_UNCERTAIN = {
    E.TOOL_EFFECT_OUTCOME_UNKNOWN,
    E.TOOL_EFFECT_RECONCILIATION_STARTED,
    E.TOOL_EFFECT_RECONCILIATION_OBSERVED,
    E.TOOL_EFFECT_RECONCILIATION_CONFLICT,
    E.RECOVERY_PLAN_ITEM_EXECUTED,
}
_BOUNDARIES = (*INTERACTION_LIFECYCLE_EVENT_TYPES, E.SESSION_RESUMED)
_STATUSES: dict[str, str] = {
    E.INTERACTION_STARTED: "active",
    E.INTERACTION_PAUSED: "paused",
    E.INTERACTION_RESUMED: "active",
    E.INTERACTION_COMPLETED: "completed",
    E.INTERACTION_FAILED: "failed",
}
_ACTION_IDS = {"approval_id", "input_id", "wake_id"}
_MARKERS = {"manual_recovery", "manual_recovery_required", "recovered", "recovery_claim_id"}
_ROUND = ("tool_round_id", "model_step_id", "model_attempt_id", "tool_call_id")
_HOOKS = (E.HOOK_STARTED, E.HOOK_COMPLETED, E.HOOK_FAILED)


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("Incomplete or conflicting delivery continuation evidence.")


def _check_exposure(event: Event, source: Event, session: Session, origin: Profile) -> None:
    exposure = ToolExposure.model_validate(source.payload)
    _require(
        source.agent_name == event.agent_name
        and source.environment_name == event.environment_name
        and exposure.execution_profile_fingerprint == origin.profile.fingerprint
        and all(
            event_payload_authority_is_runtime_generated(
                source, field_name=k, value=source.payload[k]
            )
            for k in ("profile_id", "exposure_fingerprint", "model_step_id")
        )
    )
    if event.type == E.TOOL_CALL_STARTED:
        # Absence from a narrowed ceiling cannot establish non-registration.
        names = session.tool_capability_ceiling.tool_names
        _require(
            exposure.registered_count == exposure.ceiling_count == len(names)
            and origin.profile.component(ExecutionProfileComponentClass.TOOL_VIEW_GRANTS)
            == direct_tool_capability_ceiling_component(names)
            and event.tool_name is not None
            and event.tool_name not in names
        )
    else:
        _require(
            exposure.exposed_count < exposure.registered_count
            and event.payload["profile_id"] == exposure.profile_id
            and event.payload["exposure_fingerprint"] == exposure.exposure_fingerprint
        )


def _replaced_result_digest(terminal: Event) -> str | None:
    """The digest of the result that an ``after_tool_call`` hook replaced, if one did."""

    payload = terminal.payload
    if REPLACED_RESULT_DIGEST_FIELD not in payload:
        return None
    replaced = payload[REPLACED_RESULT_DIGEST_FIELD]
    _require(
        terminal.type in {E.TOOL_CALL_COMPLETED, E.TOOL_CALL_FAILED}
        and type(replaced) is str
        and re.fullmatch(r"[0-9a-f]{64}", replaced) is not None
        and payload["result"]["is_error"] is (terminal.type == E.TOOL_CALL_FAILED)
    )
    return replaced


def _hook_block(event: Event) -> bool:
    return event.type == E.TOOL_CALL_BLOCKED and event.payload.get("blocked_by") in {
        "before_tool_call_hook",
        "tool_policy_reauthorization",
    }


def _check_hook(start: Event, hooks: list[Event], terminal: Event) -> None:
    """A later failed hook preserves earlier argument changes for reauthorization."""
    for opened, closed in zip(hooks[::2], hooks[1::2], strict=True):
        _require(
            opened.type == E.HOOK_STARTED
            and closed.type in {E.HOOK_COMPLETED, E.HOOK_FAILED}
            and opened.payload["scope"] in {"app", "agent"}
            and opened.payload["scope"] == closed.payload["scope"]
            and bool(opened.payload["hook_name"])
            and opened.payload["hook_name"] == closed.payload["hook_name"]
        )
    if terminal.payload.get("blocked_by") == "tool_policy_reauthorization":
        _require(any(hook.type == E.HOOK_COMPLETED for hook in hooks))
    else:
        _require(hooks[-1].type == E.HOOK_COMPLETED)
    for hook in hooks:
        _require(
            hook.agent_name == start.agent_name
            and hook.environment_name == start.environment_name
            and hook.payload["terminal_event_id"] == start.id
            and hook.payload["terminal_event_type"] == E.TOOL_CALL_STARTED
            and hook.payload["tool_name"] == start.tool_name
            and hook.payload["tool_call_id"] == start.payload["tool_call_id"]
            and hook.payload["execution_profile_fingerprint"]
            == start.payload["execution_profile_fingerprint"]
        )


async def _history(
    store: SessionStore, session: Session, origin: Profile, commitments: list[str]
) -> tuple[deque[Event], dict[str, int]]:
    query = EventQuery(
        session_id=origin.session_id,
        interaction_id=origin.interaction_id,
        event_types=(
            *_BOUNDARIES,
            *_UNCERTAIN,
            *_TERMINALS,
            *_HOOKS,
            E.SESSION_CHECKPOINTED,
            E.SESSION_AWAITING_USER_INPUT,
            E.TOOL_EXPOSURE_RECORDED,
            E.TOOL_CALL_STARTED,
            E.TOOL_CALL_APPROVAL_REQUESTED,
            E.TOOL_CALL_APPROVAL_EXPIRED,
            E.TOOL_CALL_APPROVED,
        ),
    )
    events: deque[Event] = deque()
    exposures: dict[str, Event] = {}
    starts: dict[tuple[str, str], Event] = {}
    hooks: dict[str, list[Event]] = {}
    sequence = 0
    start = None
    seen: dict[str, int] = {}
    while True:
        page = await store.query_events(query)
        for record in page:
            event = record.event
            _require(
                record.sequence > sequence
                and event.session_id == origin.session_id
                and event.interaction_id == origin.interaction_id
                and event.type not in _UNCERTAIN
                and _MARKERS.isdisjoint(event.payload)
            )
            sequence = record.sequence
            _require(event.id not in seen)
            seen[event.id] = sequence
            if event.type in _HOOKS:
                if event.payload.get("phase") == "before_tool_call":
                    anchor = event.payload.get("terminal_event_id")
                    if type(anchor) is str and anchor in seen:
                        hooks.setdefault(anchor, []).append(event)
                        commitments.append(digest(record.model_dump(mode="json")))
                continue
            if event.type == E.TOOL_EXPOSURE_RECORDED:
                step = event.payload["model_step_id"]
                _require(step not in exposures)
                exposures[step] = event
                commitments.append(digest(record.model_dump(mode="json")))
                continue
            if event.type == E.TOOL_CALL_STARTED:
                key = (event.payload["tool_round_id"], event.payload["tool_call_id"])
                _require(key not in starts)
                starts[key] = event
            if "short_circuited_by" in event.payload or _hook_block(event):
                if "short_circuited_by" in event.payload:
                    _require(event.type in {E.TOOL_CALL_COMPLETED, E.TOOL_CALL_FAILED})
                call = starts[event.payload["tool_round_id"], event.payload["tool_call_id"]]
                _require("effect" in call.payload)
                _check_hook(call, hooks[call.id], event)
            if (event.type == E.TOOL_CALL_STARTED and "effect" not in event.payload) or (
                event.type == E.TOOL_CALL_BLOCKED
                and event.payload.get("blocked_by") == "tool_exposure"
            ):
                _check_exposure(event, exposures[event.payload["model_step_id"]], session, origin)
            if event.type in INTERACTION_LIFECYCLE_EVENT_TYPES:
                summary = InteractionSummaryEvidence.model_validate(event.payload)
                _require(
                    summary.status == _STATUSES[event.type]
                    and summary.tool_call_count == len(starts)
                )
                if event.type == E.INTERACTION_STARTED:
                    _require(
                        start is None
                        and summary.start_event_sequence is None
                        and summary.start_event_id == event.id
                        and summary.started_at == event.timestamp
                    )
                    start = (event.id, sequence, event.timestamp)
                else:
                    _require(
                        (summary.start_event_id, summary.start_event_sequence, summary.started_at)
                        == start
                    )
            if event.type != E.SESSION_CHECKPOINTED or _ACTION_IDS.intersection(event.payload):
                events.append(event)
                commitments.append(digest(record.model_dump(mode="json")))
        if len(page) < query.limit:
            return events, seen
        query = query.model_copy(update={"after_sequence": sequence})


async def _publication(
    store: SessionStore, events: list[Event], kind: str, action: str, epoch: int
) -> RuntimePublicationReceipt:
    receipt = await store.load_runtime_publication_receipt(events[0].session_id, f"{kind}:{action}")
    return _check_publication(receipt, events, kind, action, epoch)


def _check_publication(
    receipt: RuntimePublicationReceipt | None,
    events: list[Event],
    kind: str,
    action: str,
    epoch: int,
) -> RuntimePublicationReceipt:
    first = events[0]
    appended = [] if kind == "tool-round" else events
    if receipt is None:
        raise ValueError("Missing action publication.")
    status = SessionStatus.INTERRUPTED if kind == "wake-close" else SessionStatus.RUNNING
    _require(
        receipt.session_id == first.session_id
        and receipt.publication_id == f"{kind}:{action}"
        and receipt.kind == kind
        and receipt.interaction_id == first.interaction_id
        and receipt.source_run_epoch == epoch
        and receipt.source_status is status
        and receipt.intent["schema_version"] == 1
        and (
            kind == "tool-round" or receipt.intent["event_ids"] == list(receipt.appended_event_ids)
        )
        and list(receipt.appended_event_ids) == [e.id for e in appended]
        and receipt.events_digest == digest([e.model_dump(mode="json") for e in appended])
    )
    if kind.endswith("-open") or kind == "wake-close":
        _require(
            not receipt.referenced_events
            and receipt.transcript_start_cursor == receipt.transcript_end_cursor
        )
    return receipt


def _check_block(
    terminal: Event, *, started: bool, hidden: bool | None, effect: ToolEffectRecord | None
) -> None:
    """A command refusal needs a failed effect. A started policy denial must prove no dispatch."""
    payload = terminal.payload
    controls: dict[str, Any] = {}
    _recognize_policy_block_controls(terminal, controls=controls)
    _require(payload["result"]["is_error"] is True)
    exposure_block = controls.get("blocked_by") == "tool_exposure"
    if hidden is not None:
        _require(exposure_block == hidden)
    if exposure_block:
        _require(
            not started
            and payload["arguments_state"] == "unavailable"
            and "arguments" not in payload
            and "effective_arguments" not in payload
            and payload["result"] == unexposed_tool_result().model_dump(mode="json")
        )
    if is_command_policy_refusal_terminal(terminal):
        _require(started and effect is not None and effect.state == "failed")
    else:
        _require(effect is None and controls.get("decision") != "ambiguous")
        if started:
            _require(_proves_no_dispatch(terminal))


def _check_command_descriptor(item: dict[str, Any]) -> None:
    if "command_denial_code" in item:
        _require(
            type(item["command_denial_code"]) is str
            and item["arguments_state"] == "quarantined"
            and "arguments" not in item
            and item.keys() <= PendingToolCallApprovalEventView.model_fields.keys()
        )


def _check_planned_denial(terminal: Event, code: CommandDenialCode) -> None:
    """A coded planning refusal closes before dispatch, even if the gate was denied."""
    payload = terminal.payload
    key = payload["idempotency_key"]
    result = ToolResult.model_validate(payload["result"])
    detail = result.structured
    _require(
        _proves_no_dispatch(terminal)
        and type(key) is str
        and _matches_runtime_tool_idempotency_key(terminal, key)
        and payload["tool_name"] == terminal.tool_name
        and payload["decision"] == "deny"
        and "approval_required" not in payload
        and "requested_decision" not in payload
        and result.is_error
        and not result.artifacts
        and detail is not None
        and detail["decision"] == "deny"
        # Only compare the writer's diagnostics after proving the plan and refusal.
        and payload["metadata"]["command_denial_code"]
        == detail["metadata"]["command_denial_code"]
        == code.value
    )


async def _check_started_call(
    store: SessionStore,
    session: Session,
    start: Event,
    terminal: Event,
    effect: ToolEffectRecord | None,
    *,
    ordinary: bool,
) -> None:
    payload = terminal.payload
    key = payload["idempotency_key"]
    _require(
        start.tool_name == terminal.tool_name
        and start.agent_name == terminal.agent_name
        and start.environment_name == terminal.environment_name
        and type(key) is str
        and start.payload["idempotency_key"] == key
        and _matches_runtime_tool_idempotency_key(terminal, key)
    )
    if "effect" not in start.payload:
        # _history also proved the tool was outside the full registered catalogue.
        allowed_results = tuple(
            ToolResult(
                content=f"Tool not registered: {terminal.tool_name}",
                structured=structured,
                is_error=True,
            ).model_dump(mode="json")
            for structured in (None, {"error": "tool_not_registered"})
        )
        _require(
            ordinary
            and terminal.type == E.TOOL_CALL_FAILED
            and effect is None
            and payload["result"] in allowed_results
        )
        return
    declared = ToolEffect(start.payload["effect"])
    controls = runtime_terminal_controls(payload)
    if controls:
        # The controls say how the tool ended. A hook may have made a success of that.
        _require(
            (terminal.type == E.TOOL_CALL_FAILED or _replaced_result_digest(terminal) is not None)
            and controls["tool_effect"] == declared
        )
    else:
        _require(
            {"outcome_unknown", "tool_effect", "manual_reconciliation_required"}.isdisjoint(payload)
        )
    if "short_circuited_by" in payload or _hook_block(terminal):
        # The publication binds this exact terminal to the start checked in _history.
        # Hook actions and application result fields do not attest a skipped dispatch.
        _require(
            effect is None
            and "terminal_outcome" not in payload
            and "tool_execution_boundary" not in payload
            and "effect_reconciled" not in payload
            and "requested_decision" not in payload
            and "replayed_after_recovery" not in payload
            and "simulated" not in payload
        )
        # A hook can stop a replay before body entry without marking its terminal.
        if declared is not ToolEffect.EXTERNAL:
            _require(
                await _tool_call_replay.load_record(store, session, payload["tool_round_id"])
                is None
            )
        result = ToolResult.model_validate(payload["result"])
        if terminal.type == E.TOOL_CALL_BLOCKED:
            _require(
                result.is_error
                and not result.artifacts
                and type(payload["reason"]) is str
                and bool(payload["reason"].strip())
            )
            _recognize_policy_block_controls(terminal, controls={})
            if payload["blocked_by"] == "tool_policy_reauthorization":
                _require(
                    payload["denied_by"] == "tool_policy"
                    and payload["tool_name"] == terminal.tool_name
                )
            else:
                _require("denied_by" not in payload and "decision" not in payload)
        else:
            _require(
                payload["short_circuited_by"] == "before_tool_call_hook"
                and "blocked_by" not in payload
                and "denied_by" not in payload
                and result.is_error == (terminal.type == E.TOOL_CALL_FAILED)
            )
    elif declared is ToolEffect.EXTERNAL and terminal.type != E.TOOL_CALL_BLOCKED:
        _require(effect is not None)


def _check_unregistered_sibling(
    event: Event, approval: PendingToolApprovalEventView | None, decision: str | None
) -> None:
    """A paused round closes an unregistered sibling without ever starting it."""
    payload = event.payload
    key = payload["idempotency_key"]
    result = ToolResult.model_validate(payload["result"])
    detail = result.structured
    if detail is None:
        raise ValueError("Missing structured sibling outcome.")
    action = "approval_id" if approval is not None else "input_id"
    _require(
        type(key) is str
        and _matches_runtime_tool_idempotency_key(event, key)
        and result.is_error
        and not result.artifacts
        and detail["tool_name"] == event.tool_name
        and all(detail[k] == payload[k] for k in (*_ROUND, action))
    )
    if decision == "deny" and approval is not None:
        _require(
            event.type == E.TOOL_CALL_APPROVAL_DENIED
            and detail["decision"] == "deny"
            and detail["approval_required"] is detail["denied_by_approval"] is False
            and detail["skipped_due_to_approval_denial"] is True
            and detail["denied_tool_call_id"] == approval.tool_call_id
            and detail["denied_tool_name"] == approval.tool_name
            and "registration_state" not in payload
            and "registration_state" not in detail
        )
    else:
        base_keys = {*_ROUND, action, "tool_name", "registration_state"}
        detail_keys = set(detail)
        _require(
            event.type == E.TOOL_CALL_FAILED
            and payload["registration_state"]
            == detail["registration_state"]
            == "unregistered_at_policy_plan"
            and payload.get("requested_decision") == decision
            and "approval_required" not in payload
            and (
                detail_keys == base_keys
                or (
                    detail_keys == base_keys | {"error"}
                    and detail["error"] == "tool_not_registered"
                )
            )
        )


async def _outcomes(
    store: SessionStore,
    session: Session,
    close: RuntimePublicationReceipt,
    events: list[Event],
    approval: PendingToolApprovalEventView | None = None,
    input_plan: tuple[Event, dict[str, Any]] | None = None,
    *,
    expired: bool = False,
) -> list[str]:
    intent = close.intent
    calls = intent["tool_call_ids"]
    _require(type(calls) is list and bool(calls) and len(set(calls)) == len(calls))
    decision = intent.get("decision")
    gated: set[str] = set()
    hidden: set[str] = set()
    unregistered: set[str] = set()
    coded: dict[str, CommandDenialCode] = {}
    plan: list[PendingToolCallApprovalEventView] = []
    if approval is not None:
        plan = approval.tool_calls
        for event in events:
            pending_tool_call_for_approval_event(event=event, approval=approval)
    else:
        _require(
            decision is None and "approval_id" not in intent and close.kind != "approval-close"
        )
        if input_plan is not None:
            input_open, pending_input = input_plan
            descriptors = pending_input["tool_calls"]
            _require(type(descriptors) is list)
            for item in descriptors:
                _check_command_descriptor(item)
                _require(item["arguments_state"] == "quarantined" and "arguments" not in item)
                plan.append(
                    PendingToolCallApprovalEventView.model_validate({**item, "arguments": None})
                )
            names = {c.tool_call_id: c.tool_name for c in plan}
            _require(names[intent["tool_call_id"]] == input_open.tool_name)
            for event in events:
                _require(
                    names[event.payload["tool_call_id"]] == event.tool_name
                    and event.agent_name == input_open.agent_name
                    and event.environment_name == input_open.environment_name
                )
    if approval is not None or input_plan is not None:
        _require([c.tool_call_id for c in plan] == calls)
        for pending in plan:
            if pending.command_denial_code is not None:
                _require(
                    pending.policy_evidence is ToolPolicyEvidence.AUTHORITATIVE
                    and pending.policy_decision == "deny"
                    and pending.tool_call_id != intent["tool_call_id"]
                )
                coded[pending.tool_call_id] = pending.command_denial_code
            if pending.policy_evidence is ToolPolicyEvidence.AUTHORITATIVE:
                if pending.policy_decision == "require_approval":
                    gated.add(pending.tool_call_id)
                else:
                    _require(pending.policy_decision in {"allow", "deny"})
                    if pending.tool_call_id == intent["tool_call_id"]:
                        _require(pending.policy_decision == "allow")
                continue
            _require(
                pending.policy_decision is None and pending.tool_call_id != intent["tool_call_id"]
            )
            if pending.policy_evidence is ToolPolicyEvidence.UNEXPOSED:
                hidden.add(pending.tool_call_id)
            else:
                _require(pending.policy_evidence is ToolPolicyEvidence.UNREGISTERED)
                unregistered.add(pending.tool_call_id)
        _require(approval.tool_call_id in gated if approval is not None else not gated)
    histories: dict[str, list[Event]] = {call: [] for call in calls}
    for event in events:
        _require(event.type != E.TOOL_CALL_APPROVAL_EXPIRED)
        histories[event.payload["tool_call_id"]].append(event)
    if close.kind == "tool-round":
        # Ordinary publications reference calls in plan order, even for concurrent starts.
        lifecycle = [e for history in histories.values() for e in history]
    else:
        _require(intent["tool_call_id"] in calls)
        lifecycle = [e for e in events if e.type != E.TOOL_CALL_APPROVED]
        _require(intent["referenced_event_ids"] == [e.id for e in lifecycle])
    _require(
        close.referenced_events == tuple(runtime_publication_event_reference(e) for e in lifecycle)
    )
    effects = ToolEffectStateOwner(store)
    commitments = [close.publication_digest]
    for call, history in histories.items():
        terminal = history.pop()
        _require(
            terminal.type in _TERMINALS
            and terminal.payload.get("outcome_unknown") is not True
            and terminal.payload.get("interrupted") is not True
        )
        if decision == "approve" and call in gated:
            _require(history.pop(0).type == E.TOOL_CALL_APPROVED)
        if decision == "deny":
            _require(terminal.type in {E.TOOL_CALL_APPROVAL_DENIED, E.TOOL_CALL_BLOCKED})
            _require(not _hook_block(terminal))
            if call in gated:
                _require(terminal.type == E.TOOL_CALL_APPROVAL_DENIED)
            if terminal.type == E.TOOL_CALL_APPROVAL_DENIED:
                _require(
                    terminal.payload["approval_required"] is (call in gated)
                    and terminal.payload["expired"] is expired
                )
        else:
            _require(terminal.type != E.TOOL_CALL_APPROVAL_DENIED)
        simulated = close.kind == "user-input-close" and call == intent["tool_call_id"]
        effect = await effects.resolve_call(
            session, tool_round_id=intent["tool_round_id"], tool_call_id=call
        )
        if expired:
            _require(not history and effect is None)
        if call in coded:
            _require(not history and effect is None)
            _check_planned_denial(terminal, coded[call])
        if call in unregistered:
            _require(not history and effect is None)
            _check_unregistered_sibling(terminal, approval, decision)
            continue
        _require("registration_state" not in terminal.payload)
        if simulated:
            _require(
                terminal.type == E.TOOL_CALL_COMPLETED
                and effect is None
                and "short_circuited_by" not in terminal.payload
            )
        if terminal.type == E.TOOL_CALL_BLOCKED and not _hook_block(terminal):
            _check_block(
                terminal,
                started=bool(history),
                hidden=call in hidden if plan else None,
                effect=effect,
            )
            if not history:
                continue
        else:
            _require(call not in hidden)
            if terminal.type == E.TOOL_CALL_APPROVAL_DENIED:
                _require(not history and effect is None)
                continue
        _require(len(history) == 1 and history[0].type == E.TOOL_CALL_STARTED)
        if not simulated:
            await _check_started_call(
                store, session, history[0], terminal, effect, ordinary=close.kind == "tool-round"
            )
        if effect is not None:
            _require(
                effect.state in {"completed", "failed"}
                and effect.terminal is not None
                and effect.intent.source_run_epoch == close.source_run_epoch
                and effect.intent.execution_profile_fingerprint
                == terminal.payload["execution_profile_fingerprint"]
                and effect.intent.interaction_id == close.interaction_id
                and effect.terminal.reconciliation_request_digest is None
            )
            _validate_selected_terminal(
                effect,
                None,
                (terminal,),
                replaced_result_digest=_replaced_result_digest(terminal),
            )
            commitments.append(digest(effect.model_dump(mode="json")))
    return commitments


async def _ordinary_rounds(
    app: CayuApp, session: Session, source: Profile, events: deque[Event]
) -> list[str]:
    store = app._runtime_session_store
    commitments = []
    while events and (events[0].type in _TERMINALS or events[0].type == E.TOOL_CALL_STARTED):
        round_id = events[0].payload["tool_round_id"]
        group = []
        while events and events[0].payload.get("tool_round_id") == round_id:
            group.append(events.popleft())
        receipt = await _publication(store, group, "tool-round", round_id, source.run_epoch)
        _require(receipt.intent["round_id"] == round_id)
        for event in group:
            _require(
                _ACTION_IDS.isdisjoint(event.payload)
                and event.payload["execution_profile_fingerprint"] == source.profile.fingerprint
                and all(event.payload[k] == receipt.intent[k] for k in _ROUND[:-1])
            )
        commitments.extend(await _outcomes(store, session, receipt, group))
    return commitments


async def _wake_handover(
    store: SessionStore,
    proof: _InteractionTransitionReceipt,
    release: _InvocationLifecycleCommandReceipt,
    opened: RuntimePublicationReceipt,
    woke: Event,
    resumed: Event,
    order: dict[str, int],
) -> tuple[RuntimePublicationReceipt, dict[str, Any], str]:
    """Authenticate the installed wake and the interrupted state that handed it over."""
    source = release.active_profile
    start = opened.intent
    if proof.checkpoint_mutation is None:
        raise ValueError("Missing wake decision.")
    decision = owed_decision_from_install_mutation(
        proof.checkpoint_mutation, event=proof.event, to_status=proof.to_status
    )
    _require(
        invocation_terminal_decision_matches_active_profile(
            decision,
            session_id=source.session_id,
            session_instance_id=proof.session.instance_id,
            run_epoch=source.run_epoch,
            interaction_id=source.interaction_id,
            execution_profile_fingerprint=source.profile.fingerprint,
        )
    )
    payload = decision.terminal_payload
    keys = (*_ROUND, "wake_id", "pause_digest", "source_run_epoch", "execution_profile_fingerprint")
    _require(
        payload["interruption_type"] == WAKE_SCHEDULED_INTERRUPTION_TYPE
        and all(payload[k] == start[k] for k in keys)
    )
    wake, continuation = payload["wake"], payload["continuation"]
    _require(
        wake["wake_id"] == continuation["input_id"] == start["wake_id"]
        and wake["tool_call_id"] == start["tool_call_id"]
        and wake["tool_name"] == woke.tool_name
        and all(continuation[k] == start[k] for k in (*_ROUND, "source_run_epoch"))
        and continuation["tool_name"] == woke.tool_name
        and continuation["agent_name"] == woke.agent_name
        and continuation["environment_name"] == woke.environment_name
    )
    # The owed session interruption has no interaction ID, so it is outside _history.
    sid = source.session_id
    event_id = decision.terminal_event_id
    [record] = await store.query_events(EventQuery(session_id=sid, event_id=event_id, limit=2))
    event = record.event
    terminal = _load_invocation_terminal_event_receipt(
        await store._load_historical_interaction_settlement_record(sid, event_id, terminal=True)
    )
    released = release.result_session
    _require(
        event.id == event_id
        and event.type is E.SESSION_INTERRUPTED
        and event.session_id == terminal.session_id == sid
        and event.interaction_id is None
        and event.timestamp == decision.observed_at
        and terminal.session_instance_id == released.instance_id == proof.session.instance_id
        and terminal.active_profile == source
        and _runtime_publication_event_digest(terminal.event)
        == _runtime_publication_event_digest(event)
        # Finalization may add fields, but every field frozen by the decision
        # must survive unchanged, including both nested wake descriptors.
        and _runtime_publication_json_equal({k: event.payload[k] for k in payload}, payload)
        and order[proof.event.id] < record.sequence < order[resumed.id]
        and record.sequence != order[woke.id]
        and proof.session.run_epoch == source.run_epoch
        and released.run_epoch == source.run_epoch + 1
    )
    transition = _interaction_transition_spec_from_receipt(proof)
    for publication, settlement in ((event, None), (None, transition)):
        command = ReleaseInvocationCommand(
            session_id=sid,
            expected_session_instance_id=released.instance_id,
            expected_run_epoch=source.run_epoch,
            expected_active_profile=source,
            terminal_session_event=publication,
            settlement_transition=settlement,
        )
        if _invocation_lifecycle_command_sha256(command) == release.command_sha256:
            break
    else:
        raise ValueError("Wake release has no matching settlement.")

    action = start["wake_id"]
    handover = await store.load_runtime_publication_receipt(sid, f"wake-close:{action}")
    if handover is None:
        raise ValueError("Missing wake handover.")
    _require(
        handover.publication_digest
        == digest(handover.model_dump(mode="json", exclude={"publication_digest"}))
    )
    # The store captured the source epoch under the session lock. Release
    # requires the owed interruption, but can race the wake after that event.
    epoch = handover.source_run_epoch
    _require(
        type(epoch) is int
        and (
            epoch == source.run_epoch
            or (record.sequence < order[woke.id] and epoch == released.run_epoch)
        )
    )
    _check_publication(handover, [woke], "wake-close", action, epoch)
    _require(
        handover.transcript_start_cursor == opened.transcript_end_cursor
        and handover.intent["source_run_epoch"]
        == woke.payload["source_run_epoch"]
        == source.run_epoch
        and handover.intent["session_instance_id"] == released.instance_id
        and handover.intent["source_interaction_id"] == source.interaction_id
        and handover.intent["execution_profile_fingerprint"] == source.profile.fingerprint
    )
    return handover, continuation, digest([record.sequence, terminal.record_digest])


async def _action(
    app: CayuApp,
    session: Session,
    release: _InvocationLifecycleCommandReceipt,
    events: deque[Event],
    start_id: str,
    order: dict[str, int],
) -> list[str]:
    source = release.active_profile
    store = app._runtime_session_store
    epoch = source.run_epoch
    # A wake hands over to user input between pause and resume.
    first = events.popleft()
    wake = first.payload.get("checkpoint") == "pending_wake"
    if wake:
        pause, second = events.popleft(), events.popleft()
    else:
        second, pause = events.popleft(), events.popleft()
    resumed, resume = events.popleft(), events.popleft()
    _require(
        pause.type == E.INTERACTION_PAUSED
        and resumed.type == E.INTERACTION_RESUMED
        and resume.type == E.SESSION_RESUMED
        and pause.payload["start_event_id"] == resumed.payload["start_event_id"] == start_id
    )
    proof = await store._load_historical_interaction_settlement_receipt(
        session.id,
        expected_session_instance_id=session.instance_id,
        expected_event=pause,
        expected_profile=source.profile,
    )
    _require(
        proof.event == pause
        and proof.invocation_active_profile == source
        and proof.recovery_claim_id is None
        and proof.invocation_authority_state in {None, "active"}
        and proof.status_changed
        and proof.to_status is proof.session.status is SessionStatus.INTERRUPTED
        and proof.terminal_event is None
    )
    kind = pause.payload["pending_action_kind"]
    _require(wake == (kind == "wake"))
    opening = {"tool_approval": "approval", "user_input": "user-input", "wake": "wake"}[kind]
    approval = opening == "approval"
    key = "approval_id" if approval else "input_id"
    data = resume.payload
    action = data[key]
    fingerprint = source.profile.fingerprint
    _require(
        type(action) is str
        and bool(action)
        and data["run_epoch"] == epoch + 2
        and data["execution_profile_fingerprint"] == fingerprint
    )
    call = {k: data[k] for k in _ROUND}
    outcomes = []
    while events[0].type != E.SESSION_CHECKPOINTED:
        outcomes.append(events.popleft())
    cleared = events.popleft()
    _require(first.type == E.SESSION_CHECKPOINTED)
    wake_evidence = []
    if wake:
        _require(
            second.type == E.SESSION_CHECKPOINTED
            and second.payload["checkpoint"] == "pending_wake"
            and first.payload["transition"] == "asleep"
            and second.payload["transition"] == "woke"
            and first.payload["wake_id"] == second.payload["wake_id"] == action
        )
    else:
        request = E.TOOL_CALL_APPROVAL_REQUESTED if approval else E.SESSION_AWAITING_USER_INPUT
        _require(
            second.type == request
            and second.payload[key] == action
            and second.payload["execution_profile_fingerprint"] == fingerprint
        )
    opened = await _publication(
        store, [first] if wake else [first, second], opening + "-open", action, epoch
    )
    closed = await _publication(
        store, [cleared], "approval-close" if approval else "user-input-close", action, epoch + 2
    )
    start, end = opened.intent, closed.intent
    for payload in (first.payload, second.payload, cleared.payload, start, end):
        _require(call.items() <= payload.items())
    _require(end[key] == action and opened.transcript_end_cursor == closed.transcript_start_cursor)
    view = None
    input_plan = None
    expired = False
    if approval:
        view = PendingToolApprovalEventView.from_event(second)
        for item in second.payload["approval"]["tool_calls"]:
            _check_command_descriptor(item)
        _require(view.execution_profile_fingerprint == fingerprint)
        _require(
            start[key] == first.payload[key] == cleared.payload[key] == action
            and first.payload["checkpoint"]
            == cleared.payload["checkpoint"]
            == "pending_tool_approval"
            and start["approval_digest"] == end["approval_digest"]
            and start["tool_call_ids"] == end["tool_call_ids"]
            and end["decision"] == data["decision"]
            and data["decision"] in {"approve", "deny"}
            and cleared.payload["cleared"] is True
        )
        expired = data["expired"]
        if expired is True:
            # The close references the denials. The preceding notice records the original request.
            notice = outcomes.pop(0)
            pending_tool_call_for_approval_event(event=notice, approval=view)
            actor = resolution_actor_payload(expiry_resolution_actor())
            _require(
                notice.type == E.TOOL_CALL_APPROVAL_EXPIRED
                and call.items() <= notice.payload.items()
                and notice.payload[key] == action
                and notice.payload["execution_profile_fingerprint"] == fingerprint
                and view.expires_at is not None
                and notice.payload["expires_at"] == view.expires_at.isoformat()
                and notice.payload["requested_decision"] == end["requested_decision"]
                and end["requested_decision"] in {"approve", "deny"}
                and end["decision"] == "deny"
                and notice.payload["resolved_by"] == data["resolved_by"] == actor
                and all(
                    event.payload["resolved_by"] == actor
                    for event in outcomes
                    if event.type == E.TOOL_CALL_APPROVAL_DENIED
                )
            )
        else:
            _require(expired is False and end["requested_decision"] == end["decision"])
        for field in ("approval_digest", "resolution_request_digest"):
            _require(re.fullmatch("[a-f0-9]{64}", end[field]) is not None)
    else:
        evidence = UserInputRecoveryEvidence(store, app._secret_redactor)
        answered = await evidence.exact_user_input_close_event(
            session=session, input_id=action, receipt=closed
        )
        _require(
            answered == cleared
            and start["source_run_epoch"] == end["source_run_epoch"] == epoch
            and start["execution_profile_fingerprint"]
            == end["execution_profile_fingerprint"]
            == fingerprint
            and data["interruption_type"]
            == (WAKE_SCHEDULED_INTERRUPTION_TYPE if wake else "user_input_required")
        )
        if wake:
            handover, continuation, interruption = await _wake_handover(
                store, proof, release, opened, second, resumed, order
            )
            wake_evidence = [handover.publication_digest, interruption]
            link = handover.intent
            _require(call.items() <= link.items() and link["input_id"] == action)
            _require(
                link["transition"] == "woke"
                and start["wake_id"] == action
                and start["session_instance_id"] == session.instance_id
                and start["source_interaction_id"] == source.interaction_id
                and start["pause_digest"]
                == link["wake_pause_digest"]
                == first.payload["pause_digest"]
                and start["continuation_pause_digest"]
                == link["pause_digest"]
                == end["pause_digest"]
            )
            if len(end["tool_call_ids"]) > 1:
                input_plan = second, continuation
        else:
            input_plan = second, second.payload
    del call["tool_call_id"]
    call.update({key: action, "execution_profile_fingerprint": fingerprint})
    for event in outcomes:
        _require(
            call.items() <= event.payload.items()
            and event.payload["tool_call_id"] in end["tool_call_ids"]
        )
    return [
        proof.record_digest,
        opened.publication_digest,
        *wake_evidence,
        *await _outcomes(store, session, closed, outcomes, view, input_plan, expired=expired),
    ]


def _answered_lineage(
    session: Session, checkpoint: dict[str, Any] | None, original: Profile, endpoint: Profile
) -> list[_InvocationLifecycleCommandReceipt]:
    if original != endpoint:
        _require(_incomplete_recovery_claim_from_checkpoint(checkpoint) is None)
    require_invocation_rebind_lineage(
        checkpoint, session_instance_id=session.instance_id, original=original, current=endpoint
    )
    ledger = _invocation_lifecycle_receipt_ledger_from_checkpoint(checkpoint)
    epochs = range(original.run_epoch, endpoint.run_epoch + 1)
    chain = [r for r in ledger.receipts if r.active_profile.run_epoch in epochs]
    chain.sort(key=lambda r: r.result_session.run_epoch)
    _require(len(chain) % 2 == 0 and len(chain) == len(epochs) + 1)
    if original == endpoint:
        # Equal epochs need no rebind, so the rebind validator returns before reading the ledger.
        _require(
            chain[1].kind == Command.RELEASE
            and chain[1].result_session.status is SessionStatus.COMPLETED
            and all(
                r.session_id == session.id
                and r.session_instance_id == session.instance_id
                and r.active_profile == original
                for r in chain
            )
        )
    _require(
        chain[0].kind in {Command.CREATE, Command.ADMIT} and chain[0].active_profile == original
    )
    return chain


async def _answered_chain(
    app: CayuApp,
    session: Session,
    checkpoint: dict[str, Any] | None,
    original: Profile,
    endpoint: Profile,
    terminal: Event,
) -> tuple[tuple[str, ...], list[str]]:
    """Every hop must release an interrupted epoch, then rebind two epochs later."""
    chain = _answered_lineage(session, checkpoint, original, endpoint)
    commitments: list[str] = []
    store = app._runtime_session_store
    # A later admission can change the tool ceiling used to verify exposure.
    events, order = await _history(store, chain[0].result_session, original, commitments)
    started = events.popleft()
    _require(
        started.type == E.INTERACTION_STARTED and terminal.payload["start_event_id"] == started.id
    )
    if chain[0].kind == Command.ADMIT:
        admission = events.popleft()
        _require(
            admission.type == E.SESSION_RESUMED
            and admission.payload["run_epoch"] == original.run_epoch
        )
    for i in range(0, len(chain) - 2, 2):
        entry, released, rebound = chain[i : i + 3]
        _require(
            released.kind == Command.RELEASE
            and released.active_profile == entry.active_profile
            and released.result_session.status is SessionStatus.INTERRUPTED
            and rebound.kind == Command.REBIND
            and rebound.result_session.status is SessionStatus.RUNNING
            and rebound.active_profile.run_epoch == original.run_epoch + i + 2
        )
        commitments.extend(await _ordinary_rounds(app, session, entry.active_profile, events))
        commitments.extend(await _action(app, session, released, events, started.id, order))
    commitments.extend(await _ordinary_rounds(app, session, endpoint, events))
    _require(list(events) == [terminal])
    return tuple(r.record_sha256 for r in chain), commitments
