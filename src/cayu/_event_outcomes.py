"""What each event says of the step it belongs to: one table that every reader shares.

A class is content-free: it says how something went, never what it was about.
"""

from __future__ import annotations

from typing import Literal

from cayu.events import Event, EventType
from cayu.tools.outcomes import (
    _TOOL_CALL_TERMINAL_DISPOSITIONS,
    held_tool_call_ran,
    tool_call_held,
)

EventOutcome = Literal[
    "started",
    "progress",
    "completed",
    "failed",
    "blocked",
    "waiting",
    "interrupted",
    "unknown",
    "recorded",
]

_TYPES: dict[EventOutcome, tuple[EventType, ...]] = {
    "started": (
        EventType.SESSION_STARTED,
        EventType.SESSION_RESUMED,
        EventType.INTERACTION_STARTED,
        EventType.INTERACTION_RESUMED,
        EventType.TASK_STARTED,
        EventType.MODEL_STARTED,
        EventType.MODEL_AUXILIARY_ATTEMPT_STARTED,
        EventType.PROVIDER_OPERATION_STARTING,
        EventType.PROVIDER_OPERATION_STARTED,
        EventType.PROVIDER_OPERATION_RECONNECT_STARTED,
        EventType.STRUCTURED_OUTPUT_VALIDATING,
        EventType.CONTEXT_COMPACTION_STARTED,
        EventType.AUTOMATIC_RECALL_STARTED,
        EventType.ENVIRONMENT_BINDING_STARTED,
        EventType.ENVIRONMENT_BINDING_FINALIZE_STARTED,
        EventType.ENVIRONMENT_FACTORY_STARTED,
        EventType.ENVIRONMENT_MATERIALIZATION_STARTED,
        EventType.HOOK_STARTED,
        EventType.TOOL_CALL_STARTED,
        EventType.TOOL_PLACE_STARTED,
        EventType.TOOL_EFFECT_RECONCILIATION_STARTED,
        EventType.WORKFLOW_STARTED,
        EventType.WORKFLOW_STEP_STARTED,
        EventType.RUNNER_EXEC_STARTED,
    ),
    # More of a step that is still going, a retry included.
    "progress": (
        EventType.SESSION_INTERRUPTION_CASCADE_RETRY_REQUESTED,
        EventType.EGRESS_AUTHORITY_REQUESTED,
        EventType.EGRESS_AUTHORITY_AUTHORIZED,
        EventType.EGRESS_AUTHORITY_INSTALLING,
        EventType.MODEL_TEXT_DELTA,
        EventType.MODEL_THINKING_DELTA,
        EventType.MODEL_RETRY,
        EventType.MODEL_FAILOVER_SELECTED,
        EventType.PROVIDER_OPERATION_PROGRESS,
        EventType.PROVIDER_OPERATION_CANCEL_REQUESTED,
        EventType.PROVIDER_OPERATION_RECONNECT_SCHEDULED,
        EventType.STRUCTURED_OUTPUT_RETRY,
        EventType.CONTEXT_OVERFLOW_RECOVERING,
        EventType.ENVIRONMENT_LIFECYCLE_PROGRESS,
    ),
    "completed": (
        EventType.SESSION_COMPLETED,
        EventType.SESSION_INTERRUPTION_CASCADE_COMPLETED,
        EventType.INTERACTION_COMPLETED,
        EventType.TASK_COMPLETED,
        EventType.EGRESS_AUTHORITY_ACTIVATED,
        EventType.MODEL_COMPLETED,
        EventType.STRUCTURED_OUTPUT_VALIDATED,
        EventType.CONTEXT_COMPACTION_COMPLETED,
        EventType.KNOWLEDGE_LOOKUP,
        EventType.AUTOMATIC_RECALL_COMPLETED,
        EventType.ENVIRONMENT_BINDING_COMPLETED,
        EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED,
        EventType.ENVIRONMENT_FACTORY_COMPLETED,
        EventType.ENVIRONMENT_MATERIALIZATION_COMPLETED,
        EventType.HOOK_COMPLETED,
        EventType.TOOL_CALL_COMPLETED,
        EventType.TOOL_CALL_APPROVED,
        EventType.WORKFLOW_COMPLETED,
    ),
    "failed": (
        EventType.SESSION_FAILED,
        EventType.SESSION_INTERRUPTION_CASCADE_FAILED,
        EventType.INTERACTION_FAILED,
        EventType.BUDGET_RESERVATION_FAILED,
        EventType.TASK_FAILED,
        EventType.MODEL_ERROR,
        EventType.MODEL_FAILOVER_EXHAUSTED,
        EventType.STRUCTURED_OUTPUT_FAILED,
        EventType.CONTEXT_COMPACTION_FAILED,
        EventType.CONTEXT_COUNT_FAILED,
        EventType.CONTEXT_OVERFLOW_FAILED,
        EventType.AUTOMATIC_RECALL_FAILED,
        EventType.ENVIRONMENT_BINDING_FAILED,
        EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED,
        EventType.ENVIRONMENT_FACTORY_FAILED,
        EventType.ENVIRONMENT_MATERIALIZATION_FAILED,
        EventType.HOOK_FAILED,
        EventType.TOOL_CALL_FAILED,
        EventType.RUNTIME_SINK_FAILED,
        EventType.RUNTIME_INTERACTION_TRANSITION_ACKNOWLEDGEMENT_FAILED,
    ),
    # Refused by a rule, a person or a limit.
    "blocked": (
        EventType.SESSION_LIMIT_REACHED,
        EventType.SESSION_EXECUTION_PROFILE_REJECTED,
        EventType.BUDGET_LIMIT_REACHED,
        EventType.EGRESS_REQUEST_DENIED,
        EventType.EGRESS_AUTHORITY_REFUSED,
        EventType.MCP_MANIFEST_BLOCKED,
        EventType.TARGETED_TOOL_REFERENCE_REJECTED,
        EventType.TOOL_CALL_BLOCKED,
        EventType.TOOL_PLACE_NOT_STARTED,
        EventType.TOOL_CALL_APPROVAL_DENIED,
        EventType.TOOL_CALL_APPROVAL_EXPIRED,
    ),
    "waiting": (
        EventType.SESSION_AWAITING_USER_INPUT,
        EventType.INTERACTION_PAUSED,
        EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED,
        EventType.TOOL_CALL_APPROVAL_REQUESTED,
    ),
    "interrupted": (
        EventType.SESSION_INTERRUPTED,
        EventType.SESSION_RUN_FENCED,
        EventType.INTERACTION_INTERRUPTED,
        EventType.TASK_CANCELLED,
        EventType.TASK_INTERRUPTED_HANDOFF,
    ),
    # Nobody can say how it went, or only the payload does and `event_outcome` reads it there.
    "unknown": (
        EventType.TURN_COMPLETED,
        EventType.EGRESS_AUTHORITY_AMBIGUOUS,
        EventType.TOOL_EFFECT_OUTCOME_UNKNOWN,
        EventType.TOOL_EFFECT_RECONCILIATION_CONFLICT,
        EventType.WORKFLOW_STEP_COMPLETED,
        EventType.RUNNER_EXEC_COMPLETED,
        EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED,
    ),
    # A fact beside the steps. Its payload may name an outcome of its own, which isn't read.
    "recorded": (
        EventType.WORKSPACE_CHECKPOINT_UPDATED,
        EventType.EXECUTION_SNAPSHOT_UPDATED,
        EventType.SERVER_MUTATION_ACCEPTED,
        EventType.RECOVERY_PLAN_ITEM_EXECUTED,
        EventType.SESSION_DELEGATED_ACTION_UPDATED,
        EventType.SESSION_CHECKPOINTED,
        EventType.SESSION_FORKED,
        EventType.SESSION_EXPORT_PUBLISHED,
        EventType.SESSION_EXPORT_RELEASED,
        EventType.SESSION_EXPORT_RETIRED,
        EventType.SESSION_MESSAGE_QUEUED,
        EventType.SESSION_MESSAGE_DELIVERED,
        EventType.SESSION_MESSAGE_WITHDRAWN,
        EventType.SESSION_MESSAGE_QUARANTINED,
        EventType.SESSION_MESSAGE_STALE,
        EventType.SESSION_MESSAGE_EXPIRED,
        EventType.SESSION_MODEL_SWITCHED,
        EventType.SESSION_EXECUTION_PROFILE_DECIDED,
        EventType.BUDGET_CHECKED,
        EventType.BUDGET_RESERVED,
        EventType.BUDGET_RECONCILED,
        EventType.BUDGET_RESERVATION_RELEASED,
        EventType.CREDENTIAL_PROXY_CHECKED,
        EventType.CREDENTIAL_MODE_SELECTED,
        EventType.EGRESS_GRANT_MINTED,
        EventType.EGRESS_GRANT_REVOKED,
        EventType.EGRESS_REQUEST_AUTHORIZED,
        EventType.MCP_MANIFEST_CHECKED,
        EventType.TASK_CREATED,
        EventType.TASK_COMPLETION_RESULT_RESOLVED,
        EventType.MODEL_HOSTED_TOOL_CALL,
        EventType.MODEL_CITATION,
        EventType.MODEL_HTTP_CLEANUP,
        EventType.MODEL_ATTEMPT_DISCARDED,
        EventType.PROVIDER_OPERATION_CANCEL_RESOLVED,
        EventType.PROVIDER_OPERATION_RESOLVED,
        EventType.PROVIDER_OPERATION_RECONCILED,
        EventType.REQUEST_FOOTPRINT_RECORDED,
        EventType.TOOL_EXPOSURE_RECORDED,
        EventType.TARGETED_TOOL_GRANT_ISSUED,
        EventType.TARGETED_TOOL_GRANT_REUSED,
        EventType.TARGETED_TOOL_GRANT_RECONSTRUCTED,
        EventType.TARGETED_TOOL_GRANT_EXPIRED,
        EventType.TARGETED_TOOL_GRANT_REVOKED,
        EventType.TARGETED_TOOL_GRANT_FORK_RESET,
        EventType.TARGETED_TOOL_REFERENCE_CONSUMED,
        EventType.TARGETED_TOOL_REFERENCE_REJOINED,
        EventType.CONTEXT_COUNTED,
        EventType.CONTEXT_COUNT_RECONCILED,
        EventType.CONTEXT_PRESSURE_ESTIMATED,
        EventType.CONTEXT_PRESSURE_RECONCILED,
        EventType.CONTEXT_OVERFLOW_DETECTED,
        EventType.AUTOMATIC_RECALL_ADMITTED,
        EventType.ENVIRONMENT_LIFECYCLE_TRANSITION,
        EventType.ENVIRONMENT_ALLOCATION,
        EventType.ENVIRONMENT_DEFERRED,
        EventType.WORKSPACE_REVISION_OBSERVED,
        EventType.WORKSPACE_MUTATION_RECORDED,
        EventType.WORKSPACE_OBSERVATION_FINALIZED,
        EventType.TOOL_EFFECT_RECONCILIATION_OBSERVED,
        EventType.TOOL_EFFECT_CLEANUP_OBSERVED,
        EventType.TOOL_EFFECT_RECEIPT_VALIDATED,
        EventType.MEMORY_SEARCH,
        EventType.RUNTIME_EVENT_LOOP_LAGGED,
    ),
}
EVENT_OUTCOMES: dict[str, EventOutcome] = {
    event_type: outcome for outcome, event_types in _TYPES.items() for event_type in event_types
}
_TURN_STATUSES: dict[str, EventOutcome] = {
    "completed": "completed",
    "failed": "failed",
    "interrupted": "interrupted",
}
_AUXILIARY_OUTCOMES: dict[str, EventOutcome] = {
    "completed": "completed",
    "failed": "failed",
    "timed_out": "failed",
    "cancelled": "interrupted",
}


def event_outcome(event: Event) -> EventOutcome:
    """How the step ``event`` belongs to went, from its type and a few payload members.

    An application's own event is ``recorded``: only the application knows what it means.
    """

    payload = event.payload
    if event.type in _TOOL_CALL_TERMINAL_DISPOSITIONS and payload.get("interrupted") is True:
        return "interrupted"
    if event.type == EventType.TOOL_CALL_BLOCKED and tool_call_held(payload):
        return "completed" if held_tool_call_ran(payload) else "waiting"
    if event.type == EventType.TURN_COMPLETED:
        status = payload.get("status")
        return _TURN_STATUSES.get(status, "unknown") if type(status) is str else "unknown"
    if event.type == EventType.WORKFLOW_STEP_COMPLETED:
        # Only a step that is checked says how it went; any other one just ended.
        if payload.get("kind") == "command" and payload.get("cancelled") is True:
            return "interrupted"
        return "failed" if payload.get("passed") is False else "completed"
    if event.type == EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED:
        settled = payload.get("auxiliary_outcome")
        return _AUXILIARY_OUTCOMES.get(settled, "unknown") if type(settled) is str else "unknown"
    if event.type == EventType.BUDGET_LIMIT_REACHED and payload.get("action") == "notify":
        # The limit only tells somebody, and the work goes on.
        return "recorded"
    if event.type == EventType.CREDENTIAL_PROXY_CHECKED and payload.get("allowed") is False:
        return "blocked"
    if event.type == EventType.RUNNER_EXEC_COMPLETED:
        error, exit_code = payload.get("error_type"), payload.get("exit_code")
        if payload.get("cancelled") is True:
            return "interrupted"
        if payload.get("timed_out") is True or (type(error) is str and error.strip()):
            return "failed"
        if type(exit_code) is int:
            return "failed" if exit_code else "completed"
    return EVENT_OUTCOMES.get(event.type, "recorded")
