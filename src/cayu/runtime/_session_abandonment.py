"""Abandon sessions stopped on unknown tool outcomes, and their durable record."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple
from uuid import UUID, uuid5

from cayu._application_provider_registry import ProviderNotRegistered
from cayu._validation import copy_durable_metadata
from cayu.approvals._recorded_decision import CLOSED_APPROVAL_DECISION_FIELD
from cayu.approvals.actors import ResolutionActor, resolution_actor_payload
from cayu.approvals.user_input import (
    PENDING_USER_INPUT_CHECKPOINT_KEY,
    pending_user_input_from_checkpoint,
)
from cayu.approvals.wakes import PENDING_WAKE_CHECKPOINT_KEY
from cayu.deadlines import current_execution_deadline
from cayu.events import (
    Event,
    EventType,
    event_with_runtime_envelope_authority,
    event_with_runtime_generated_id,
    event_with_runtime_payload_authority,
)
from cayu.runtime import _closed_subagent_calls, _sandbox_discard
from cayu.runtime._abandoned_session_recovery import _abandoned_execution
from cayu.runtime._durable_subagents import DURABLE_SUBAGENT_RECEIPT_RECORD_TYPE
from cayu.runtime._event_projection import PUBLIC_EVENT_ID_PREFIX
from cayu.runtime._failed_session_debts import (
    FAILED_SESSION_RULES,
    a_subagent_call_is_open,
    owes_by_checkpoint,
)
from cayu.runtime._held_tool_call_stop import taken_calls
from cayu.runtime._inline_dispatch import nothing_pruned_since
from cayu.runtime._interruption_coordinator import (
    _PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY,
    _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY,
)
from cayu.runtime._run_limits import ModelCompletionBudgetSettlementPending
from cayu.runtime._terminal_evidence_reader import ended_before_pruning
from cayu.runtime._tool_effect_state import ToolEffectStateOwner
from cayu.runtime.execution_profiles import (
    ExecutionProfileIdentityStrength,
    ExecutionProfileMismatchError,
)
from cayu.sessions import _page_reads as page_reads
from cayu.sessions._abandonment_checkpoint import (
    ABANDONED_SESSION_CHECKPOINT_KEY,
    NEXT_SESSION_FIELD,
    OPEN_BELOW_FIELD,
    abandonment_checkpoint_publication,
    next_session_of,
)
from cayu.sessions._completion_finalization import (
    PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY,
    UNSAVED_BIND_CHECKPOINT_KEY,
    files_out_of_reach,
    lost_run_owes_files,
    out_of_reach,
    pending_completion_finalization_from_checkpoint,
    settled_by_ended_marker,
    unsaved_bind_from_checkpoint,
)
from cayu.sessions._decided_approvals import DecidedApproval, decided_approval
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
    active_invocation_execution_profile_is_released,
)
from cayu.sessions._foreground_child_checkpoint import FOREGROUND_CHILD_WAIT_KEY
from cayu.sessions._invocation_terminal_decision import (
    InvocationTerminalOutcome,
    invocation_terminal_decision_from_checkpoint,
    invocation_terminal_decision_matches_active_profile,
    settled_invocation_terminal_decision_from_checkpoint,
)
from cayu.sessions._paired_writes import OWED_OUTCOME_STATUSES, owed_decision_of_status
from cayu.sessions._pending_approval_reader import (
    APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY,
    PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,
    pending_approval_from_checkpoint,
)
from cayu.sessions._pending_tool_round import PENDING_TOOL_ROUND_CHECKPOINT_KEY
from cayu.sessions._pending_tool_round_reader import pending_tool_round_from_checkpoint
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.interactions import (
    INTERACTION_LIFECYCLE_EVENT_TYPES,
    INTERACTION_TERMINAL_EVENT_TYPES,
)
from cayu.sessions.invocation import SessionExecutionSource
from cayu.sessions.queries import SessionOrder, SessionQuery
from cayu.sessions.records import Session, SessionStatus, SessionStatusConflict
from cayu.sessions.recovery import (
    _INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY,
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
    IncompleteSessionRecoveryResult,
    IncompleteSessionsRecoveryRequest,
)
from cayu.tasks.queries import TaskOrder, TaskQuery
from cayu.tasks.records import _TERMINAL_TASK_STATUSES

if TYPE_CHECKING:
    from cayu.external_wait_tasks import ClosingWaits
    from cayu.runtime._environment_lifecycle import EnvironmentLifecycle
    from cayu.runtime._held_tool_calls import HeldToolCalls
    from cayu.runtime._incomplete_session_recovery import IncompleteSessionRecovery
    from cayu.runtime._pending_tool_round_recovery import RegisteredEnvironmentResolver
    from cayu.runtime._session_recovery import SessionRecovery
    from cayu.runtime.human_attention import HumanAttentionReference
    from cayu.sessions.external_waits import ExternalWaitRegistration
    from cayu.sessions.store import SessionStore
    from cayu.tasks.store import TaskStore


# The abandonment reason a session closed by a person fails with; the person and
# their reason are its metadata.
SESSION_CLOSED_REASON = "session_closed"
# The abandonment reason a running session whose owner was provably gone fails with
# when its environment isn't registered where it was reconciled.
ORPHANED_SESSION_RECONCILED_REASON = "orphaned_session_reconciled"
STRANDED_APPROVAL_DENIAL_REASON = "tool_approval_denied_after_profile_change"
# The session's execution deadline passed while its approval waited, so the
# denied round could not continue either.
EXPIRED_APPROVAL_DENIAL_REASON = "tool_approval_denied_after_deadline"
_STRANDED_DENIAL_ERRORS = {
    STRANDED_APPROVAL_DENIAL_REASON: (
        "The pending approval was denied after the application's execution profile "
        "changed. The session ended without continuing, because the paused round "
        "could not continue under the changed profile."
    ),
    EXPIRED_APPROVAL_DENIAL_REASON: (
        "The pending approval was denied after the session's execution deadline "
        "passed. The session ended without continuing, because the paused round "
        "could not continue past its deadline."
    ),
}


def stranded_approval_failure_event(session: Session, record: dict[str, Any]) -> Event:
    """Use one terminal event for direct denial publication and crash recovery."""
    denial = record["denied_approval"]
    return event_with_runtime_payload_authority(
        event_with_runtime_envelope_authority(
            event_with_runtime_generated_id(
                Event(
                    id=str(
                        uuid5(
                            UUID("951440b9-3a08-4b67-b436-b5310cc4c832"),
                            f"{session.id}\0failed\0{denial['approval_id']}",
                        )
                    ),
                    type=EventType.SESSION_FAILED,
                    session_id=session.id,
                    timestamp=datetime.fromisoformat(denial["denied_at"]),
                    agent_name=session.agent_name,
                    payload=abandoned_session_failure_payload(record),
                )
            ),
            "session_id",
        ),
        "approval_id",
        "tool_call_id",
        "tool_round_id",
    )


def abandoned_session_record(
    *,
    reason: str,
    metadata: dict[str, Any],
    tool_round: dict[str, Any],
    unknown_tool_calls: list[dict[str, str]],
    published_tool_calls: list[dict[str, str]] | None = None,
    denied_approval: dict[str, Any] | None = None,
    closed: dict[str, Any] | None = None,
    approval_decision: dict[str, Any] | None = None,
    model_call: dict[str, Any] | None = None,
    provider_operation_disposition: dict[str, Any] | None = None,
    after_failure: dict[str, str] | None = None,
    stop_requested: bool | None = None,
    next_session_id: str | None = None,
    open_below: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "schema_version": 1,
        "reason": reason,
        "metadata": metadata,
        "tool_round": tool_round,
        "unknown_tool_calls": unknown_tool_calls,
    }
    if published_tool_calls:
        # Results the lost run had staged, each with its durable terminal event:
        # published as the round was retired, or appended by the run just before it
        # died. ``result`` is ``recorded``, or ``withheld`` when the result's
        # after-tool hooks hadn't run.
        record["published_tool_calls"] = published_tool_calls
    if denied_approval is not None:
        # A person denied the round's approval, but the round could not continue:
        # the application's execution profile had changed, or the session's
        # execution deadline had passed (``reason`` says which).
        record["denied_approval"] = denied_approval
    if closed is not None:
        if open_below is None:
            raise ValueError("The record of a close names what is open below the session.")
        # A person closed the session while it waited; names what it waited on.
        record["closed"] = closed
    if approval_decision is not None:
        # Somebody had decided the approval that ``closed`` names, and nothing had
        # published that yet. Beside it, because an earlier release refuses a field it
        # doesn't know inside ``closed``.
        record[CLOSED_APPROVAL_DECISION_FIELD] = approval_decision
    if model_call is not None:
        # The model call the lost run was making, abandoned with it: its stage and
        # purpose, whether it reached the provider, and how it settled (``outcome``:
        # unknown, not dispatched, its recorded answer published, or its background
        # provider operation cancelled, which ``provider_operation`` details).
        record["model_call"] = model_call
    if provider_operation_disposition is not None:
        # Retire an accepted disposition with its source call charged.
        record["provider_operation_disposition"] = provider_operation_disposition
    if after_failure is not None:
        # Preserve the prior terminal evidence without a second session.failed.
        record["after_failure"] = after_failure
    if stop_requested is not None:
        # Whether someone had asked the lost run to stop: the session fails instead of
        # publishing that interruption. A record without the field can't say.
        record["stop_requested"] = stop_requested
    if next_session_id is not None:
        # The session where the work goes on. Only ``run_once`` writes it: ``reason`` and
        # ``metadata`` are a caller's own words, so nothing is decided from them.
        record[NEXT_SESSION_FIELD] = next_session_id
    if open_below is not None:
        # What this close owes: the sessions that were open below it, as they were when it
        # began. It's emptied once each is closed or was taken up again.
        record[OPEN_BELOW_FIELD] = [dict(one) for one in open_below]
    return record


def _model_call_outcome(call: dict[str, Any]) -> str:
    """How an abandoned model call settled; an older record has no outcome field."""

    return call.get("outcome", "unknown" if call["dispatched"] else "not_dispatched")


def abandoned_after_failure(record: dict[str, Any] | None) -> bool:
    """Whether an abandonment retired the round of a session that had already failed."""

    return record is not None and "after_failure" in record


def _unknown_model_calls(record: dict[str, Any]) -> list[dict[str, Any]]:
    call = record.get("model_call")
    if call is None or _model_call_outcome(call) != "unknown":
        return []
    unknown: dict[str, Any] = {key: call[key] for key in _MODEL_CALL_STRING_FIELDS}
    if "purpose" in call:
        unknown["purpose"] = call["purpose"]
    if "provider_operation" in call:
        unknown["provider_operation"] = dict(call["provider_operation"])
    return [unknown]


def abandoned_session_from_checkpoint(
    checkpoint: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if checkpoint is None:
        return None
    record = checkpoint.get(ABANDONED_SESSION_CHECKPOINT_KEY)
    if record is None:
        return None
    if (
        type(record) is not dict
        or record.get("schema_version") != 1
        or type(record.get("reason")) is not str
        or type(record.get("metadata")) is not dict
        or type(record.get("tool_round")) is not dict
        or type(record.get("unknown_tool_calls")) is not list
        or any(type(call) is not dict for call in record["unknown_tool_calls"])
        or (
            "published_tool_calls" in record
            and not _valid_published_tool_calls(record["published_tool_calls"])
        )
        or ("denied_approval" in record and not _valid_denied_approval(record["denied_approval"]))
        or ("closed" in record and not _valid_closed(record["closed"]))
        or type(record.get(CLOSED_APPROVAL_DECISION_FIELD, {})) is not dict
        or ("model_call" in record and not _valid_model_call(record["model_call"]))
        or (
            "provider_operation_disposition" in record
            and not _valid_disposition(record["provider_operation_disposition"])
        )
        or ("after_failure" in record and not _valid_after_failure(record["after_failure"]))
        or type(record.get("stop_requested", False)) is not bool
        or (NEXT_SESSION_FIELD in record and next_session_of(record) is None)
        or not _valid_open_below(record.get(OPEN_BELOW_FIELD, []))
    ):
        raise RuntimeError("Session retains malformed abandonment evidence.")
    return record


_DENIED_APPROVAL_STRING_FIELDS = (
    "approval_id",
    "tool_round_id",
    "tool_call_id",
    "tool_name",
    "model_step_id",
    "model_attempt_id",
    "resolution_request_digest",
    "denied_at",
)


_PUBLISHED_TOOL_CALL_FIELDS = frozenset(
    {"tool_round_id", "tool_call_id", "tool_name", "event_id", "result"}
)


def _valid_published_tool_calls(calls: Any) -> bool:
    return type(calls) is list and all(
        type(call) is dict
        and set(call) == _PUBLISHED_TOOL_CALL_FIELDS
        and all(type(value) is str for value in call.values())
        and call["result"] in {"recorded", "withheld"}
        for call in calls
    )


def _moved(current: Session, read: Session) -> bool:
    return (current.instance_id, current.run_epoch, current.status) != (
        read.instance_id,
        read.run_epoch,
        read.status,
    )


def _valid_open_below(below: Any) -> bool:
    return type(below) is list and all(
        type(one) is dict
        and set(one) == {"session_id", "instance_id", "run_epoch", "last_start"}
        and type(one["session_id"]) is str
        and type(one["instance_id"]) in {str, type(None)}
        and type(one["run_epoch"]) is int
        and type(one["last_start"]) is int
        for one in below
    )


# Each begins a turn. Nothing else that moves a session's run epoch, such as the release of a
# paused turn or a recovery's claim, writes one.
_START_EVENT_TYPES = (
    EventType.SESSION_STARTED,
    EventType.SESSION_RESUMED,
    EventType.INTERACTION_STARTED,
    EventType.INTERACTION_RESUMED,
)


_CLOSED_FIELDS = frozenset({"tool_round_id", "approval_id", "input_id"})
_MODEL_CALL_STRING_FIELDS = ("stage_id", "model_step_id", "model_attempt_id", "provider_name")


_MODEL_CALL_OPTIONAL_FIELDS = frozenset({"purpose", "outcome", "provider_operation"})
_MODEL_CALL_OUTCOMES = frozenset({"unknown", "not_dispatched", "published", "cancelled"})


def _valid_model_call(call: Any) -> bool:
    if type(call) is not dict:
        return False
    operation = call.get("provider_operation")
    return (
        {*_MODEL_CALL_STRING_FIELDS, "dispatched"}
        <= set(call)
        <= {*_MODEL_CALL_STRING_FIELDS, "dispatched", *_MODEL_CALL_OPTIONAL_FIELDS}
        and all(type(call[field]) is str for field in _MODEL_CALL_STRING_FIELDS)
        and type(call["dispatched"]) is bool
        and type(call.get("purpose", "")) is str
        and call.get("outcome", "unknown") in _MODEL_CALL_OUTCOMES
        and (
            operation is None
            or (
                type(operation) is dict
                and set(operation) == {"operation_id", "cancellation"}
                and type(operation["operation_id"]) in {str, type(None)}
                and type(operation["cancellation"]) is str
            )
        )
    )


def _valid_disposition(disposition: Any) -> bool:
    return (
        type(disposition) is dict
        and set(disposition) == {"stage_id", "resolution_id", "action"}
        and all(type(value) is str for value in disposition.values())
    )


def _unresumed_close(
    session_id: str, action: IncompleteSessionRecoveryAction, message: str
) -> IncompleteSessionRecoveryResult:
    return IncompleteSessionRecoveryResult(
        session_id=session_id,
        previous_status=SessionStatus.FAILED,
        status=SessionStatus.FAILED,
        actions=(action,),
        message=message,
    )


def _valid_after_failure(after_failure: Any) -> bool:
    return (
        type(after_failure) is dict
        and set(after_failure) == {"abandoned_at"}
        and type(after_failure["abandoned_at"]) is str
    )


def _valid_closed(closed: Any) -> bool:
    return (
        type(closed) is dict
        and set(closed) <= _CLOSED_FIELDS
        and all(type(value) is str for value in closed.values())
    )


def _valid_denied_approval(denial: Any) -> bool:
    return (
        type(denial) is dict
        and all(type(denial.get(field)) is str for field in _DENIED_APPROVAL_STRING_FIELDS)
        and (denial.get("reason") is None or type(denial.get("reason")) is str)
        and (denial.get("resolved_by") is None or type(denial.get("resolved_by")) is dict)
        and type(denial.get("metadata", {})) is dict
        and type(denial.get("metadata_truncated", False)) is bool
        and type(denial.get("result")) is dict
    )


def stranded_approval_denial(
    checkpoint: dict[str, Any] | None, approval_id: str
) -> dict[str, Any] | None:
    """The recorded denial of ``approval_id`` that ended its session, if any."""

    record = abandoned_session_from_checkpoint(checkpoint)
    denial = None if record is None else record.get("denied_approval")
    if denial is None or denial["approval_id"] != approval_id:
        return None
    return denial


def abandoned_session_failure_payload(record: dict[str, Any]) -> dict[str, Any]:
    """Terminal ``session.failed`` payload for an abandoned session."""

    if "denied_approval" in record:
        denial = record["denied_approval"]
        return {
            "error": _STRANDED_DENIAL_ERRORS.get(
                record["reason"], _STRANDED_DENIAL_ERRORS[STRANDED_APPROVAL_DENIAL_REASON]
            ),
            "error_type": "SessionAbandoned",
            "abandoned": True,
            "reason": record["reason"],
            "metadata": copy_durable_metadata(record["metadata"]),
            "approval_id": denial["approval_id"],
            "tool_round_id": denial["tool_round_id"],
            "tool_call_id": denial["tool_call_id"],
            "tool_name": denial["tool_name"],
            "tool_effect_outcome_unknown": [],
            "recovered": True,
        }
    if "closed" in record:
        return {
            "error": "Session was closed without continuing.",
            "error_type": "SessionAbandoned",
            "abandoned": True,
            "closed": True,
            "reason": record["reason"],
            "metadata": copy_durable_metadata(record["metadata"]),
            **record["closed"],
            **{
                key: dict(record[key]) for key in (CLOSED_APPROVAL_DECISION_FIELD,) if key in record
            },
            "tool_effect_outcome_unknown": [dict(call) for call in record["unknown_tool_calls"]],
            **_model_call_payload(record),
            "recovered": True,
        }
    return {
        "error": "Session was abandoned with unknown tool outcomes.",
        "error_type": "SessionAbandoned",
        "abandoned": True,
        "reason": record["reason"],
        "metadata": copy_durable_metadata(record["metadata"]),
        "tool_effect_outcome_unknown": [dict(call) for call in record["unknown_tool_calls"]],
        **_model_call_payload(record),
        "recovered": True,
    }


def abandonment_settles(payload: dict[str, Any], reference: HumanAttentionReference) -> bool:
    """Whether an abandoned session's failure ``payload`` ended what ``reference`` asked a
    person for: the approval or question it was closed on, or a call it left unknown."""

    if payload.get("error_type") != "SessionAbandoned":
        return False
    if reference.kind == "manual_recovery":
        unknown = payload.get("tool_effect_outcome_unknown")
        return isinstance(unknown, list) and any(
            isinstance(call, dict)
            and call.get("tool_round_id") == reference.round_id
            and call.get("tool_call_id") == reference.tool_call_id
            for call in unknown
        )
    field = "approval_id" if reference.kind == "tool_approval" else "input_id"
    return payload.get("closed") is True and payload.get(field) == reference.action_id


def _model_call_payload(record: dict[str, Any]) -> dict[str, Any]:
    """How the model work of a run abandoned inside it settled.

    ``model_call_outcome_unknown`` lists a call that reached its provider and has no
    known outcome, ``model_call_settled`` one that settled otherwise (its answer
    published, or its background operation cancelled), and
    ``provider_operation_disposition`` a retired disposition. Each is absent
    otherwise, so abandonments recorded before them keep their payload.
    """

    payload: dict[str, Any] = {}
    unknown = _unknown_model_calls(record)
    if unknown:
        payload["model_call_outcome_unknown"] = unknown
    call = record.get("model_call")
    if call is not None and _model_call_outcome(call) in {"published", "cancelled"}:
        settled = dict(call)
        if "provider_operation" in call:
            settled["provider_operation"] = dict(call["provider_operation"])
        payload["model_call_settled"] = [settled]
    if "provider_operation_disposition" in record:
        payload["provider_operation_disposition"] = dict(record["provider_operation_disposition"])
    return payload


# What holds a round for a person or a timer rather than leaving it to recovery.
_GATE_CHECKPOINT_KEYS = (
    PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,
    PENDING_USER_INPUT_CHECKPOINT_KEY,
    PENDING_WAKE_CHECKPOINT_KEY,
)


# Every key the runtime keeps in a session's checkpoint is in one of the next three tables.
# At rest: a stopped session keeps it although nobody answers, stops or continues it. Beside
# each is why it keeps nothing that a resume would have to finish or free.
_AT_REST_CHECKPOINT_KEYS = frozenset(
    {
        "checkpoint_schema_version",  # The format of the checkpoint.
        # Records of the last run, which the next run replaces:
        "active_invocation_execution_profile",  # its build, settings and models,
        "invocation_configuration",  # what the caller chose for it,
        "invocation_lifecycle_receipt",  # that it was admitted and released,
        "model_failover",  # which of its models it had moved on to,
        "settled_invocation_terminal_decision",  # its ending, already published,
        "last_model_step_publication",  # its last step; a step not in the transcript has a round,
        "provider_operation_fallback_dispatch_ordinals",  # how often a request was sent again.
        # It stopped before its first input reached the transcript. The input is in the
        # request, and no model was called.
        "initial_transcript_pending",
        # What the context was built from. It is about messages that the transcript holds.
        "automatic_recall",  # What the last recall chose.
        "automatic_recall_history",  # What earlier ones chose.
        "before_stop_continuations",  # Which messages a policy added instead of stopping.
        "context_compaction",  # The summary that stands for older messages.
        "runtime_authored_user_message",  # Which message the runtime wrote, not a person.
        "held_tool_call_asked",  # In a held call's own session: whether it came to ask a person.
        "held_tool_calls_closed",  # The last round whose held calls nobody is asked about.
        "held_tool_calls_waiting",  # Which held calls of the open round came to ask a person.
        "held_tool_calls_untold",  # Held calls whose outcome the next turn may tell.
        "usage_triggered_context",  # Up to where usage was already acted on.
        # What one approval rests on and what its decision covered. Each names its approval,
        # so readers ignore it once that is gone. Beside a waiting or claimed approval, the
        # approval's own keys are the work.
        "pending_tool_approval_knowledge",
        "approval_resolution_knowledge",
        "approval_resolution_request",
        "approval_automatic_attempt",
        # Its environments. A sandbox may be kept for a resume, but these keys can't say:
        # they stay when it is removed. Who ends a session for good frees it, or reads in the
        # events that it is gone (``_own_ending``). The rest is for recovery, which cleans up
        # after an ended session too.
        "environment_factory_allocation_generations",  # How many were allocated.
        "environment_factory_allocation_identity",  # Which one the reconnect data is for.
        "environment_factory_allocation_identity_binding",  # A digest of that data.
        "environment_factory_allocation_intents",  # What the provider was asked for.
        "environment_factory_allocation_owner",  # Whose it is.
        "environment_factory_allocation_receipts",  # What the provider answered.
        "environment_factory_pending_disposals",  # A removal that recovery finishes.
        "environment_factory_reconnect",  # How to reach it.
        "environment_factory_retired_disposals",  # Removals that are finished.
        "settled_copy_back",  # Which copy-back was the last to end, and how.
        "shared_environment_allocations",  # Those it shares with sessions below.
    }
)


def _workspace_revisions_are_durable(value: Any) -> bool:
    # A baseline is recorded before any call; a call that changes files moves the phase.
    return type(value) is dict and all(
        type(record) is dict and record.get("phase") == "durable" for record in value.values()
    )


def _no_operation_is_active(value: Any) -> bool:
    # Finished operations stay as records.
    return type(value) is dict and value.get("active_operation_id", value) is None


def _submissions_are_settled(value: Any) -> bool:
    # A submission that reached its queue, or was refused, stays as a receipt.
    return type(value) is dict and all(
        type(record) is dict and record.get("record_type") == DURABLE_SUBAGENT_RECEIPT_RECORD_TYPE
        for record in value.values()
    )


def _saves_nothing_after_a_stop(value: Any) -> bool:
    """Whether a lost run's binding copies nothing back for a run that didn't complete."""

    return type(value) is dict and value.get("owed_after_stop") is False


class _Look(NamedTuple):
    """What a look at a failed session found."""

    owes: bool
    #: The environments without which nothing here can go on with it. Empty when there is
    #: something else to do, or to wait for.
    missing: frozenset[str] = frozenset()


OWES_NOTHING, OWES = _Look(owes=False), _Look(owes=True)


def _waits_for_environments(session: Session, checkpoint: dict[str, Any] | None) -> dict[str, str]:
    """Which keys only an application with the environment that they name can settle."""

    waits: dict[str, str] = {}
    unsaved = unsaved_bind_from_checkpoint(checkpoint)
    if unsaved is not None and lost_run_owes_files(session.status, checkpoint):
        waits[UNSAVED_BIND_CHECKPOINT_KEY] = unsaved["environment_name"]
    marker = pending_completion_finalization_from_checkpoint(checkpoint)
    # One that is only kept for its task needs no environment any more.
    if marker is not None and (
        settled_by_ended_marker(marker) is None or _sandbox_discard.DISCARD_KEY in marker
    ):
        waits[PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY] = marker["environment_name"]
    return waits


# At rest or not by what the record says.
_AT_REST_WHEN: dict[str, Callable[[Any], bool]] = {
    "durable_subagent_submissions": _submissions_are_settled,
    "session_operations": _no_operation_is_active,
    "unsaved_bind": _saves_nothing_after_a_stop,
    "workspace_checkpoints": _workspace_revisions_are_durable,
}
# Work: somebody may still answer, stop, publish, settle or continue something. ``held_work``
# counts a key that is in no table as work too; this one says that it was considered.
_WORK_CHECKPOINT_KEYS = frozenset(
    {
        # Waits for a person, a timer or a child session, or was just answered.
        "ambiguous_pending_user_input",
        "approval_resolution_intent",
        "foreground_child_post_action_continuation",
        "foreground_child_terminal",
        "foreground_child_wait",
        "foreground_parent_continuation",
        "pending_tool_approval",
        "pending_tool_round",
        "pending_user_input",
        "pending_wake",
        "user_input_resolution_intent",
        # Is being stopped, recovered or ended. An ending's events can still be owed.
        "abandoned_session",
        "incomplete_session_recovery_claim",
        "invocation_terminal_decision",
        "pending_interruption_cascade",
        "pending_session_interrupt",
        "recovery_plan_execution",
        "work_attempt_recovery_authority",
        # Its calls may have taken effect, or its files may not be copied back.
        "abandoned_unreplayable_tool_round",
        "pending_completion_finalization",
        "workspace_observations",
        # A provider, a queue or a publisher hasn't finished with it.
        "__cayu_provider_operation_cancellation_claim_v1__",
        "completion_result_event_publications",
        "provider_operation_pending_resolution_disposition",
        "queued_dispatch_terminal_receipts",
        "session_run_operation",
        # Other sessions, services or a person can still act through it.
        "browser_controls",
        "cayu:egress_authority_transition",
        "durable_subagent_submission_seeds",
        "execution_snapshots",
        "held_tool_calls_taken",  # Somebody may still be asked about them.
        "producer_output_owner",
        "prompt_anatomy_transition_intents",
        "session_continuations",
        "session_exports",
    }
)


def held_work(checkpoint: dict[str, Any] | None) -> set[str]:
    """The checkpoint keys that may mean somebody still answers or continues the session."""

    return {
        key
        for key, value in (checkpoint or {}).items()
        if key not in _AT_REST_CHECKPOINT_KEYS
        and not (key in _AT_REST_WHEN and _AT_REST_WHEN[key](value))
    }


def _retains_failed_round(session: Session, checkpoint: dict[str, Any] | None) -> bool:
    """Whether a failed session still holds a plain round, gated by nothing a person answers.

    Its failure left the round in its checkpoint, so its unknown calls are still recovery
    items. A round held by an approval, a question or a wake goes through recovery, which
    interrupts such a session again before it can be abandoned.
    """

    return (
        session.status is SessionStatus.FAILED
        and checkpoint is not None
        and PENDING_TOOL_ROUND_CHECKPOINT_KEY in checkpoint
        and not any(key in checkpoint for key in _GATE_CHECKPOINT_KEYS)
    )


def _abandonable_tool_round(
    checkpoint: dict[str, Any] | None,
) -> tuple[str, tuple[str, ...], str | None] | None:
    """The round abandonment would end, as its ID, tool call IDs and attached task.

    An approval or user-input gate holds its round while the approved or
    answered calls run, so an unknown outcome can be retained under either.
    """

    held = (
        pending_approval_from_checkpoint(checkpoint)
        or pending_user_input_from_checkpoint(checkpoint)
        or pending_tool_round_from_checkpoint(checkpoint)
    )
    if held is None:
        return None
    return (
        held.tool_round_id,
        tuple(call.tool_call_id for call in held.tool_calls),
        held.task_id,
    )


logger = logging.getLogger(__name__)
# A child in one of these statuses still runs, so its parent can't be closed.
_CLOSE_BLOCKING_STATUSES = frozenset({SessionStatus.RUNNING, SessionStatus.INTERRUPTING})
# How far back the reconciliation sweep looks for a committed abandonment or
# interruption that stopped before publishing its terminal evidence.
_UNFINISHED_TERMINAL_LOOKBACK = timedelta(days=7)
# What the reconciliation sweep's first step looks at.
_ORPHAN_STATUSES = (
    SessionStatus.RUNNING,
    SessionStatus.INTERRUPTING,
    SessionStatus.INTERRUPTED,
)


def _surely_owes_nothing(session: Session, checkpoint: dict[str, Any] | None) -> bool:
    try:
        return owes_by_checkpoint(session, checkpoint) is False
    except Exception:
        return False  # Whoever finishes it says what is wrong with it.


class StagedRetirementConflict(SessionStatusConflict):
    """A closer advanced the epoch itself and then failed its retirement checks."""


def _repair_actions(events: list[Event]) -> tuple[IncompleteSessionRecoveryAction, ...]:
    if any(event.type is EventType.WORKSPACE_OBSERVATION_FINALIZED for event in events):
        return (IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_OBSERVATION,)
    return ()


class InterruptionUnfinished(SessionStatusConflict):
    """Somebody else is finishing the session's interruption, so it can't be closed yet."""

    def __init__(self) -> None:
        super().__init__(
            "The session was interrupted, and that isn't finished yet; close it again once it "
            "is. If the process that was finishing it is gone, that takes a few minutes."
        )


class _ClosedSessionChildRunning(SessionStatusConflict):
    """What a closed session still owes below it runs, or is being finished by somebody else.

    So its close can't be finished yet.
    """


def _passes(refused: BaseException | None) -> bool:
    """Whether what refused a session's close ends by itself."""

    return isinstance(refused, (_ClosedSessionChildRunning, InterruptionUnfinished))


def _where_below(session: Session, session_id: str) -> str:
    return "a child session" if session.parent_session_id == session_id else "below the session"


class _NamedRefusal(SessionStatusConflict):
    """A refusal that already names the session below that it is about."""


def _has_unreleased_invocation(session: Session, checkpoint: dict[str, Any] | None) -> bool:
    """Whether the session still holds an invocation profile not yet released."""

    profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
    return profile is not None and not active_invocation_execution_profile_is_released(
        profile, session_id=session.id, run_epoch=session.run_epoch
    )


def _close_record(checkpoint: dict[str, Any] | None) -> dict[str, Any] | None:
    """The abandonment record of a session ``close`` ended, if it has one."""

    record = abandoned_session_from_checkpoint(checkpoint)
    if record is not None and (
        OPEN_BELOW_FIELD in record  # Only a close names what it owes.
        or (record["reason"] == SESSION_CLOSED_REASON and "closed" in record)
    ):
        return record
    return None


def _owed_below(record: dict[str, Any]) -> list[dict[str, Any]]:
    """What a close still owes. Its own write named that: nothing adds to it later."""

    return record.get(OPEN_BELOW_FIELD, [])


def _recorded_close(record: dict[str, Any]) -> tuple[str, ResolutionActor | None]:
    """The reason and person a close recorded, to close its children with."""

    metadata = record["metadata"]
    reason = metadata.get("reason")
    actor = metadata.get("resolved_by")
    return (
        reason if type(reason) is str and reason.strip() else "Parent closed.",
        ResolutionActor.model_validate(actor) if type(actor) is dict else None,
    )


def with_recorded_ending(
    events: list[Event], session: Session, record: dict[str, Any]
) -> list[Event]:
    """``events`` of an ended session, with all that its record says was still to publish.

    Abandoning a session ends it in one write and publishes the events in later ones: a
    denial that could not continue its session has two, and whoever finishes for a process
    that died may write the second one first. Whichever are there count, once, in the order
    of the ending. Those added here are never stored. They leave out private identifiers,
    and the denial's result that holds them. ``session`` is read after ``record``.
    """

    if abandoned_after_failure(record):
        # Its earlier failure stays its last event.
        return events
    ending = [
        Event(
            type=EventType.SESSION_FAILED,
            session_id=session.id,
            timestamp=session.updated_at,
            payload=abandoned_session_failure_payload(record),
        )
    ]
    denial = record.get("denied_approval")
    if denial is not None:
        denied = Event(
            type=EventType.TOOL_CALL_APPROVAL_DENIED,
            session_id=session.id,
            timestamp=datetime.fromisoformat(denial["denied_at"]),
            payload={key: denial.get(key) for key in ("reason", "resolved_by")},
        )
        ending.insert(0, denied)

    def publishes(event: Event, recorded: Event) -> bool:
        if event.type != recorded.type:
            return False
        if event.type == EventType.SESSION_FAILED:
            return event.payload.get("abandoned") is True
        return event.timestamp == recorded.timestamp

    before = [event for event in events if not any(publishes(event, end) for end in ending)]
    return before + [
        next((event for event in events if publishes(event, end)), end) for end in ending
    ]


# The session belongs to somebody else, who finishes what this pass left.
_SKIPPED_FOR_AN_OWNER = frozenset(
    {
        IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,
        IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,
    }
)


def has_stored_opaque_difference(mismatch: ExecutionProfileMismatchError) -> bool:
    """Whether any changed component class was stored with a process-local identity."""

    return any(
        difference.expected_strength is ExecutionProfileIdentityStrength.PROCESS_LOCAL
        for difference in mismatch.differences
    )


def _merged_recovery_results(
    results: list[IncompleteSessionRecoveryResult],
) -> IncompleteSessionRecoveryResult:
    """Report consecutive recovery passes of one session as one result."""

    if len(results) == 1:
        return results[0]
    last = results[-1]
    message = last.message
    if IncompleteSessionRecoveryAction.FAILED not in last.actions:
        message = next(
            (
                result.message
                for result in results
                if IncompleteSessionRecoveryAction.ABANDONED_TOOL_EFFECT in result.actions
                or IncompleteSessionRecoveryAction.ABANDONED_ORPHANED_RUN in result.actions
                or IncompleteSessionRecoveryAction.CLOSED in result.actions
            ),
            message,
        )
    return _sandbox_discard.with_answer(
        last.model_copy(
            update={
                "previous_status": results[0].previous_status,
                "actions": tuple(action for result in results for action in result.actions),
                "events": tuple(event for result in results for event in result.events),
                "message": message,
            }
        )
    )


_DECIDED_APPROVAL_CHECKPOINT_KEYS = (
    PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,
    APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY,
    _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY,
)
_ON_DECIDED_APPROVAL: ContextVar[Callable[[DecidedApproval], None] | None] = ContextVar(
    "cayu_on_decided_approval", default=None
)
_PRIORITY_RECOVERY_SESSION_IDS: ContextVar[tuple[str, ...]] = ContextVar(
    "cayu_priority_recovery_session_ids", default=()
)
_ON_PRIORITY_RECOVERY_DONE: ContextVar[Callable[[str], None] | None] = ContextVar(
    "cayu_on_priority_recovery_done", default=None
)
_PREPARE_STARTUP_PRIORITY_IDS: ContextVar[Callable[[], Awaitable[tuple[str, ...]]] | None] = (
    ContextVar(
        "cayu_prepare_startup_priority_ids",
        default=None,
    )
)
_UNRECOVERED_ACTIONS = frozenset(
    {
        IncompleteSessionRecoveryAction.FAILED,
        IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,
        IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,
        IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,
        IncompleteSessionRecoveryAction.SKIPPED_UNREGISTERED_AGENT,
    }
)


class SessionAbandonment:
    """End sessions stopped on unknown tool outcomes through ordinary recovery."""

    def __init__(
        self,
        *,
        session_store: SessionStore,
        task_store: TaskStore | None,
        session_recovery: SessionRecovery,
        environment_lifecycle: EnvironmentLifecycle,
        resolve_registered_environment: RegisteredEnvironmentResolver,
        incomplete_recovery: IncompleteSessionRecovery,
        held_calls: HeldToolCalls,
        agent_registered: Callable[[str], bool],
        resolve_action_linkage: Callable[..., Awaitable[str]],
        expose_session_id: Callable[[str], str],
        external_waits: ClosingWaits,
    ) -> None:
        self._expose_session_id = expose_session_id
        self._external_waits = external_waits
        self._resolve_action_linkage = resolve_action_linkage
        #: The decisions the latest ``reconcile_orphaned`` met in the checkpoints it read.
        self.decided_approvals: list[DecidedApproval] = []
        self._incomplete_recovery = incomplete_recovery
        self._held_calls = held_calls
        self._agent_registered = agent_registered
        self._session_store = session_store
        self._task_store = task_store
        self._session_recovery = session_recovery
        self._environment_lifecycle = environment_lifecycle
        self._resolve_registered_environment = resolve_registered_environment
        # The failed sessions that wait for an environment which isn't registered here, each with
        # the stamp of that look. The stamp goes with any change of the session, so until then it
        # isn't read again.
        self._waits_elsewhere: dict[str, tuple[int, frozenset[str]]] = {}

    async def abandon(
        self,
        session_id: str,
        *,
        reason: str,
        metadata: dict[str, Any],
        inactive_for_seconds: int,
        prior: IncompleteSessionRecoveryResult | None = None,
    ) -> IncompleteSessionRecoveryResult:
        request = IncompleteSessionRecoveryRequest(
            session_id=session_id,
            inactive_for_seconds=inactive_for_seconds,
            reason=reason,
            metadata=metadata,
        )
        session = await self._session_store.load(session_id)
        if session is None:
            raise KeyError(f"Session not found: {session_id}")
        pending_round = _abandonable_tool_round(
            await self._session_store.load_checkpoint(session_id)
        )
        if not await self.tasks_are_terminal(
            session_id, task_id=None if pending_round is None else pending_round[2]
        ):
            raise SessionStatusConflict(
                "Only a session whose tasks are all terminal can be abandoned."
            )
        abandoned = (
            session.status is SessionStatus.FAILED
            and abandoned_session_from_checkpoint(
                await self._session_store.load_checkpoint(session_id)
            )
            is not None
        )
        passes = [] if prior is None else [prior]
        if not abandoned and _retains_failed_round(
            session, await self._session_store.load_checkpoint(session_id)
        ):
            # A session that failed with a round of unknown outcomes still retained: its
            # terminal evidence is durable, so recovery has nothing to interrupt or end,
            # and abandoning it only retires the round.
            # A child that hasn't ended may still continue this session's round.
            if await self._open_children(session.id):
                raise SessionStatusConflict(
                    "The failed session has child sessions that haven't ended; end them first."
                )
            await self._incomplete_recovery.abandon_failed_round(
                session,
                reason=reason,
                metadata=metadata,
                inactive_for_seconds=inactive_for_seconds,
            )
            return await self._finish_failed_round(
                session, reason=reason, metadata=metadata, passes=passes
            )
        if not abandoned:
            try:
                passes.append(
                    await self._session_recovery.recover_incomplete_session(
                        request, abandon_unknown_tool_effects=True
                    )
                )
            except KeyError:
                # Recovery reconnects the session's environment, so it can't run here
                # without a registration of it. Abandoning continues nothing and
                # needs no environment.
                if not await self._environment_unregistered(session_id):
                    raise
                passes.append(
                    await self._abandon_without_environment(
                        session,
                        reason=reason,
                        metadata=metadata,
                        inactive_for_seconds=inactive_for_seconds,
                    )
                )
            if (
                IncompleteSessionRecoveryAction.ABANDONED_TOOL_EFFECT not in passes[-1].actions
                and IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_EVIDENCE in passes[-1].actions
                and passes[-1].status is SessionStatus.INTERRUPTED
                and pending_round is not None
                and self._agent_registered(session.agent_name)
                and await self._environment_unregistered(session_id)
            ):
                # Recovery without the environment finished the interrupted run's own
                # terminal evidence and bumped last_activity_at while claiming it; verify
                # nothing else intervened across those two epoch steps before abandoning.
                repaired = await self._session_store.load(session_id)
                if (
                    repaired is None
                    or repaired.instance_id != session.instance_id
                    or repaired.status is not SessionStatus.INTERRUPTED
                    or repaired.run_epoch != session.run_epoch + 2
                ):
                    raise SessionStatusConflict("Session changed before it was abandoned.")
                passes.append(
                    await self._abandon_without_environment(
                        repaired,
                        reason=reason,
                        metadata=metadata,
                        inactive_for_seconds=0,
                    )
                )
            if IncompleteSessionRecoveryAction.ABANDONED_TOOL_EFFECT not in passes[-1].actions:
                return _merged_recovery_results(passes)
        # A second, ordinary pass publishes the terminal evidence and finalizes
        # the environment binding of the now-failed session. Admission refuses
        # an abandoned session, so nothing can have continued it in between.
        return await self._finish(
            session,
            reason=request.reason,
            metadata=request.metadata,
            passes=passes,
        )

    def _environment_registered(self, environment_name: str) -> bool:
        """Whether ``environment_name`` is registered in this application."""

        try:
            self._resolve_registered_environment(environment_name)
        except KeyError:
            return False
        return True

    async def _environment_unregistered(self, session_id: str) -> bool:
        """Whether the session exists and names an environment this application lacks."""

        session = await self._session_store.load(session_id)
        if session is None or session.environment_name is None:
            return False
        return not self._environment_registered(session.environment_name)

    async def _finish_retired_observations(
        self, session_id: str, passes: list[IncompleteSessionRecoveryResult]
    ) -> None:
        """Close the workspace observations an abandonment retired the round of.

        Ordinary recovery refuses them without their round, so this comes before its
        pass; it adds a pass to ``passes`` when it closed any.
        """

        events = await self._incomplete_recovery.finish_abandoned_workspace_observations(session_id)
        if events:
            passes.append(
                IncompleteSessionRecoveryResult(
                    session_id=session_id,
                    previous_status=SessionStatus.FAILED,
                    status=SessionStatus.FAILED,
                    actions=(IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_OBSERVATION,),
                    events=events,
                    message="Closed the workspace observations of the abandoned round.",
                )
            )

    async def _finish_failed_round(
        self,
        session: Session,
        *,
        reason: str,
        metadata: dict[str, Any],
        passes: list[IncompleteSessionRecoveryResult],
    ) -> IncompleteSessionRecoveryResult:
        """Finish abandoning a failed session's retained round.

        Its terminal evidence is its own failure, so the ordinary pass that follows
        only finalizes an environment binding the failure left owned, where the
        environment is registered; then the interaction the failed run left open
        settles, as for a session abandoned without its environment.
        """

        environment = session.environment_name
        passes.append(
            IncompleteSessionRecoveryResult(
                session_id=session.id,
                previous_status=SessionStatus.FAILED,
                status=SessionStatus.FAILED,
                actions=(IncompleteSessionRecoveryAction.ABANDONED_TOOL_EFFECT,),
                message=(
                    "Abandoned the failed session's retained round; its unknown tool "
                    "outcomes were not dispatched again."
                ),
            )
        )
        await self._finish_retired_observations(session.id, passes)
        try:
            passes.append(
                await self._session_recovery.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(
                        session_id=session.id,
                        inactive_for_seconds=0,
                        reason=reason,
                        metadata=metadata,
                    )
                )
            )
        except KeyError:
            # Releasing the binding needs the environment, which happens where it is
            # registered; the abandonment itself is durable.
            if not await self._environment_unregistered(session.id):
                raise
            passes.append(
                _unresumed_close(
                    session.id,
                    IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,
                    f"The session's environment {environment!r} isn't registered in this "
                    "application, so its binding is left to be released where it is.",
                )
            )
        await self._session_recovery.settle_released_open_interaction(session.id)
        return _merged_recovery_results(passes)

    async def _abandon_without_environment(
        self,
        session: Session,
        *,
        reason: str,
        metadata: dict[str, Any],
        inactive_for_seconds: int,
    ) -> IncompleteSessionRecoveryResult:
        """Abandon a session whose environment ordinary recovery couldn't resolve here.

        ``session`` is the session as read before ordinary recovery, which refused a
        live owner or active work in this process before it needed the environment.
        Child sessions other than forks that haven't ended are refused, since
        without its environment the parent's wait on them can't be checked; see
        ``IncompleteSessionRecovery.abandon_without_environment`` for the rest.
        """

        if not self._agent_registered(session.agent_name):
            raise SessionStatusConflict(
                f"The session's agent {session.agent_name!r} isn't registered in this "
                "application; abandon it from the application that runs that agent."
            )
        if await self._open_children(session.id):
            raise SessionStatusConflict(
                f"The session's environment {session.environment_name!r} isn't registered "
                "in this application, and the session has child sessions that haven't "
                "ended; end them first."
            )
        emitted: list[Event] = []
        abandoned = await self._incomplete_recovery.abandon_without_environment(
            session,
            reason=reason,
            emitted=emitted,
            metadata=metadata,
            inactive_for_seconds=inactive_for_seconds,
        )
        return IncompleteSessionRecoveryResult(
            session_id=session.id,
            previous_status=SessionStatus.INTERRUPTED,
            status=abandoned.status,
            actions=(
                IncompleteSessionRecoveryAction.ABANDONED_TOOL_EFFECT,
                *_repair_actions(emitted),
            ),
            events=tuple(emitted),
            message=(
                "Abandoned the session; its unknown tool outcomes were not dispatched "
                f"again. Its environment {session.environment_name!r} isn't registered in "
                "this application, so its binding is left to be released where it is."
            ),
        )

    async def owner_gone(self, session: Session) -> bool:
        """Whether the run holding a running session has provably ended.

        It has when the store attests its owner is gone (the execution lease lapsed
        or the owner's process died), or, for a store or run without such an owner,
        when the session has tasks and every one of them is terminal. A live owner,
        or the session running in this process, keeps it.
        """

        owner = await self._incomplete_recovery.execution_owner(session)
        if owner == "lost":
            return True
        if owner == "live":
            return False
        return await self.tasks_are_terminal(session.id, require_task=True)

    async def _abandon_orphan_without_environment(
        self,
        session: Session,
        *,
        reason: str,
        metadata: dict[str, Any],
        inactive_for_seconds: int,
        closed: dict[str, str] | None,
        open_below: Sequence[dict[str, Any]] | None = None,
    ) -> IncompleteSessionRecoveryResult:
        """Fail a running session whose owner is gone, where its environment or provider isn't.

        ``session`` is the session as read before ordinary recovery, which refused a
        live owner or active work in this process before it needed the environment.
        The caller has proved its owner gone (``owner_gone``) and checked its agent is
        registered. Child sessions other than forks that haven't ended, and a subagent
        whose parent waits on it, are refused; see
        ``IncompleteSessionRecovery.abandon_orphaned_without_environment`` for the rest.
        """

        if await self._open_children(session.id):
            raise SessionStatusConflict(
                f"The session's environment {session.environment_name!r} isn't registered "
                "in this application, and the session has child sessions that haven't "
                "ended; end them first."
            )
        if await self.foreground_parent_waits(session):
            raise SessionStatusConflict(
                "This subagent's parent session waits on it; end the parent session instead."
            )
        (
            abandoned,
            tool_results,
        ) = await self._incomplete_recovery.abandon_orphaned_without_environment(
            session,
            reason=reason,
            metadata=metadata,
            inactive_for_seconds=inactive_for_seconds,
            closed=closed,
            open_below=open_below,
        )
        retired = await self._incomplete_recovery.finish_abandoned_workspace_observations(
            session.id
        )
        published = () if tool_results is None else tool_results.published_tool_calls
        repaired = bool(retired) or (
            tool_results is not None and bool(tool_results.workspace_observation_events)
        )
        # No recovery owner reconstructed the run, so nothing closed its interaction.
        await self._session_recovery.settle_released_open_interaction(session.id)
        record = abandoned_session_from_checkpoint(
            await self._session_store.load_checkpoint(session.id)
        )
        unknown = [] if record is None else record["unknown_tool_calls"]
        unknown_model = [] if record is None else _unknown_model_calls(record)
        call = None if record is None else record.get("model_call")
        outcome = None if call is None else _model_call_outcome(call)
        ended = IncompleteSessionRecoveryResult(
            session_id=session.id,
            previous_status=session.status,
            status=abandoned.status,
            actions=(
                IncompleteSessionRecoveryAction.CLOSED
                if closed is not None
                else IncompleteSessionRecoveryAction.ABANDONED_TOOL_EFFECT
                if unknown
                else IncompleteSessionRecoveryAction.ABANDONED_ORPHANED_RUN,
                *(
                    (IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_OBSERVATION,)
                    if repaired
                    else ()
                ),
            ),
            events=(*(() if tool_results is None else tool_results.events), *retired),
            message=(
                ("Closed" if closed is not None else "Failed")
                + " the session its lost worker left running; it can no longer continue."
                + (
                    f" {len(unknown)} tool call(s) it was running have unknown outcomes and "
                    "were not dispatched again."
                    if unknown
                    else ""
                )
                + (
                    f" {len(published)} tool result(s) it had staged were published."
                    if published
                    else ""
                )
                + (
                    " The model call it was making has an unknown outcome and was not made again."
                    if unknown_model
                    else " The answer its model call had recorded was published."
                    if outcome == "published"
                    else " The background provider operation of its model call was cancelled."
                    if outcome == "cancelled"
                    else ""
                )
                + (
                    " The provider-operation disposition it had accepted was retired."
                    if record is not None and "provider_operation_disposition" in record
                    else ""
                )
                + (
                    f" Its environment {session.environment_name!r} isn't registered in this "
                    "application, so its binding is left to be released where it is."
                    if await self._environment_unregistered(session.id)
                    else f" {self._incomplete_recovery.unavailable_here(session)}."
                )
            ),
        )
        return await self._incomplete_recovery.with_files_out_of_reach(ended)

    async def close(
        self,
        session_id: str,
        *,
        reason: str,
        closed_by: ResolutionActor | None,
        waiting_on: str | None = None,
    ) -> IncompleteSessionRecoveryResult:
        """End a non-running session, including one waiting on a person, as abandoned.

        A session stopped on an unknown tool outcome is abandoned as by ``abandon``.
        Any other pending or interrupted session is failed by
        ``IncompleteSessionRecovery.close_waiting_session``. A second, ordinary
        recovery pass then publishes the terminal evidence and releases the
        environment binding.

        All that was open below it when the close began, forks excepted, is closed too. It is
        read once, before anything is checked, and the write that ends the session records it
        (``_found_below``). Each is then closed by itself (``_close_found``), and only what
        that list names. Repeating the call after a close goes on with the list and finishes
        the cleanup, and so does ``resume_stopped_closes``, which the abandonment sweep runs.
        """

        if type(reason) is not str or not reason.strip():
            raise ValueError("A reason is required to close a session.")
        if closed_by is not None and type(closed_by) is not ResolutionActor:
            raise TypeError("closed_by must be a ResolutionActor.")
        if waiting_on is not None and (type(waiting_on) is not str or not waiting_on):
            raise ValueError("waiting_on must be a non-empty approval or input ID.")
        metadata = {"reason": reason, "resolved_by": resolution_actor_payload(closed_by)}
        # Read before the session: a turn that begins from here on has a later start.
        last_start = await self._last_start(session_id)
        session = await self._session_store.load(session_id)
        if session is None:
            raise KeyError(f"Session not found: {session_id}")
        checkpoint = await self._session_store.load_checkpoint(session_id)
        record = abandoned_session_from_checkpoint(checkpoint)
        if session.status is SessionStatus.FAILED and record is not None:
            # A repeated close replays. The ID may be the private one the close
            # recorded, including a legacy private ID that looks like an alias, or the
            # public alias the pending-action API showed for it.
            closed_ids = set((record.get("closed") or {}).values())
            if (
                waiting_on is not None
                and waiting_on not in closed_ids
                and await self._private_waiting_on(session_id, waiting_on) not in closed_ids
            ):
                raise SessionStatusConflict("Session ended without that approval or question.")
            if _close_record(checkpoint) is not None:
                # A close ends the session before what is below it, so one that stopped in
                # between left some of that open; repeating it closes the rest.
                await self._go_on_below(session, record)
            return await self._finish(session, metadata=metadata, passes=[])
        if waiting_on is not None:
            waiting_on = await self._private_waiting_on(session_id, waiting_on)
        if session.status in {SessionStatus.COMPLETED, SessionStatus.FAILED}:
            raise SessionStatusConflict(
                f"Session already {session.status.value}; there is nothing to close."
            )
        # Every refusal, that of a session below included, comes before anything is closed.
        # What this and ``session`` say is what is closed: anything newer is refused.
        found_wait, below = await self._require_all_closable(
            session, checkpoint, waiting_on=waiting_on
        )
        passes: list[IncompleteSessionRecoveryResult] = []
        if session.status in {SessionStatus.RUNNING, SessionStatus.INTERRUPTING}:
            # Only a session whose owner is provably gone can be closed; recovery takes
            # it over (skipping a live owner) and leaves it interrupted. A session that
            # is already pending or interrupted is closed as it is: its continuation
            # may be refused (for example after its execution profile changed), and
            # closing never continues it.
            if not await self.owner_gone(session):
                if _INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY in (checkpoint or {}):
                    # An interruption would wait for that recovery, which may be lost itself.
                    raise SessionStatusConflict(
                        f"Session is {session.status.value}, and a recovery has taken it over. "
                        "If that recovery has stopped, finish it with "
                        "recover_incomplete_session, then close the session."
                    )
                raise SessionStatusConflict(
                    f"Session is {session.status.value}, and nothing shows its owner is gone "
                    "(a lapsed execution lease, a process that died, or a finished task); "
                    "interrupt it first, then close it."
                )
            try:
                passes.append(
                    await self._session_recovery.recover_incomplete_session(
                        IncompleteSessionRecoveryRequest(
                            session_id=session_id,
                            inactive_for_seconds=0,
                            reason=SESSION_CLOSED_REASON,
                            metadata=metadata,
                        ),
                        # With a wait, this only brings the session to rest: the wait is
                        # stopped next, and the close below ends the unknown call.
                        abandon_unknown_tool_effects=found_wait is None,
                        open_below=below,
                    )
                )
            except (KeyError, ExecutionProfileMismatchError) as missing:
                # Recovery reconnects the session's environment, which a per-run one
                # (registered only by the worker that ran it) never is here, and its
                # provider, which an app that changed providers no longer registers.
                # It also needs the profile the run started with. Closing continues
                # nothing and needs none of them.
                environment_unregistered = await self._environment_unregistered(session_id)
                if not environment_unregistered and not isinstance(
                    missing, (ProviderNotRegistered, ExecutionProfileMismatchError)
                ):
                    raise
                if waiting_on is not None:
                    # A running session waits on no approval or question.
                    raise SessionStatusConflict(
                        "Session no longer waits on that approval or question."
                    ) from None
                abandoned = await self._abandon_orphan_without_environment(
                    session,
                    reason=SESSION_CLOSED_REASON,
                    metadata=metadata,
                    inactive_for_seconds=0,
                    closed={},
                    open_below=below,
                )
                await self._close_below(
                    session_id,
                    below,
                    reason=reason,
                    closed_by=closed_by,
                )
                if environment_unregistered:
                    return abandoned
                # The environment is registered here, so its binding is released now.
                return await self._finish(session, metadata=metadata, passes=[abandoned])
        if not passes or (
            IncompleteSessionRecoveryAction.ABANDONED_TOOL_EFFECT not in passes[-1].actions
        ):
            while True:
                current = await self._session_store.load(session_id)
                if current is None or current.instance_id != session.instance_id:
                    raise SessionStatusConflict("Session changed before it was closed.")
                if current.status in {SessionStatus.RUNNING, SessionStatus.INTERRUPTING}:
                    raise SessionStatusConflict(
                        f"Session is {current.status.value}; interrupt it first, then close it."
                    )
                if passes and current.status in {SessionStatus.COMPLETED, SessionStatus.FAILED}:
                    # Recovery found the session had already ended.
                    return _merged_recovery_results(passes)
                try:
                    found_wait = await self._wait_as_found(current, session, found_wait, last_start)
                    if found_wait is not None:
                        await self._external_waits.retire(session_id, found_wait)
                    if await self._incomplete_recovery.finish_interruption(current):
                        continue
                    emitted: list[Event] = []
                    closed = await self._incomplete_recovery.close_waiting_session(
                        session_id,
                        reason=SESSION_CLOSED_REASON,
                        emitted=emitted,
                        metadata=metadata,
                        waiting_on=waiting_on,
                        as_found=current,
                        open_below=below,
                    )
                    break
                except StagedRetirementConflict:
                    # This close advanced the epoch itself. Repeating it would
                    # take another claim without any change to the blocking task.
                    raise
                except SessionStatusConflict:
                    latest = await self._session_store.load(session_id)
                    if latest is None or latest.instance_id != session.instance_id:
                        raise
                    if (
                        latest.status is not SessionStatus.FAILED
                        or _close_record(await self._session_store.load_checkpoint(session_id))
                        is None
                    ):
                        if latest.status is current.status and _moved(latest, current):
                            continue  # A paused turn was released, or one began: judge it again.
                        raise
                    # Another close got there first, such as the sweep finishing a stopped
                    # close while a person repeats it. Its close stands; replay it.
                    return await self.close(
                        session_id,
                        reason=reason,
                        closed_by=closed_by,
                        waiting_on=waiting_on,
                    )
            # The session closes first, so a refused one never closes anything below it;
            # each was checked above and is closable now that its parent ended.
            await self._close_below(session_id, below, reason=reason, closed_by=closed_by)
            passes.append(
                IncompleteSessionRecoveryResult(
                    session_id=session_id,
                    previous_status=current.status,
                    status=closed.status,
                    actions=(IncompleteSessionRecoveryAction.CLOSED, *_repair_actions(emitted)),
                    events=tuple(emitted),
                    message="Closed the session; it can no longer continue.",
                )
            )
        else:
            # The recovery ended the session itself, and its record names these.
            await self._close_below(
                session_id,
                below,
                reason=reason,
                closed_by=closed_by,
            )
        return await self._finish(session, metadata=metadata, passes=passes)

    async def _last_start(self, session_id: str) -> int:
        latest = await self._session_store.query_events(
            EventQuery(
                session_id=session_id,
                event_types=_START_EVENT_TYPES,
                order_by=EventOrder.SEQUENCE_DESC,
                limit=1,
            )
        )
        return latest[0].sequence if latest else 0

    async def _wait_as_found(
        self,
        current: Session,
        session: Session,
        found_wait: ExternalWaitRegistration | None,
        last_start: int,
    ) -> ExternalWaitRegistration | None:
        """The found wait if it is still open, refusing a session taken up since the check.

        ``current`` is the reading that the close then commits at. That the run epoch moved,
        or that the wait ended, doesn't say that somebody took the session up: releasing a
        paused turn and this close itself do that too. A turn has a start event after
        ``last_start``, and a wait that it began isn't the one that was found.
        """

        held = await self._external_waits.held(
            current.id, await self._session_store.load_checkpoint(current.id)
        )
        if held == found_wait and current.run_epoch == session.run_epoch:
            return held
        if (
            (held is not None and held != found_wait)
            or await self._last_start(current.id) != last_start
            or not await nothing_pruned_since(self._session_store, current.id, last_start)
        ):
            raise SessionStatusConflict("Session went on before it was closed.")
        return held

    async def close_unanswered(
        self,
        session: Session,
        *,
        reason: str,
        closed_by: ResolutionActor,
        waiting_on: str | None,
    ) -> None:
        """Close ``session`` as it was read, if nobody answered it and nothing continues it.

        ``waiting_on`` names the approval it still waits on; without one it must hold
        nothing. Unlike ``close`` this never takes a session over from a lost owner. Raises
        ``SessionStatusConflict`` otherwise.
        """

        metadata = {"reason": reason, "resolved_by": resolution_actor_payload(closed_by)}
        if waiting_on is not None:
            waiting_on = await self._private_waiting_on(session.id, waiting_on)
        below = await self._require_all_found_closable(
            session, *await self._found_below(session.id)
        )
        await self._incomplete_recovery.close_waiting_session(
            session.id,
            reason=SESSION_CLOSED_REASON,
            metadata=metadata,
            waiting_on=waiting_on,
            unanswered_at_run_epoch=session.run_epoch,
            open_below=below,
        )
        await self._close_below(session.id, below, reason=reason, closed_by=closed_by)
        await self._finish(session, metadata=metadata, passes=[])

    async def _go_on_below(self, session: Session, record: dict[str, Any]) -> None:
        """Close what a closed session still owes below it, with the reason and person it had.

        Everything is checked again before any of it is closed.
        """

        reason, closed_by = _recorded_close(record)
        found = _owed_below(record)
        for one in found:
            owed = await self._owed(session.id, one)
            if owed is not None and owed.status in _CLOSE_BLOCKING_STATUSES:
                raise self._runs_below(owed.id)
        try:
            await self._require_found_closable(session.id, found)
        except SessionStatusConflict as refused:
            kind = (
                _ClosedSessionChildRunning
                if _passes(refused) or _passes(refused.__cause__)
                else SessionStatusConflict
            )
            raise kind(
                f"The session is closed, but not all that was open below it. {refused}"
            ) from refused
        await self._close_below(session.id, found, reason=reason, closed_by=closed_by)

    def _runs_below(self, session_id: str) -> _ClosedSessionChildRunning:
        return _ClosedSessionChildRunning(
            f"The session is closed, but session {self._expose_session_id(session_id)!r} below "
            "it is still running; interrupt it, then repeat the close to close the rest."
        )

    def _closed_except(
        self, still_open: Sequence[str], refusals: Mapping[str, SessionStatusConflict]
    ) -> SessionStatusConflict:
        """What a close that has ended its session says when some of what is below stays open."""

        if len(still_open) == 1 and still_open[0] not in refusals:
            return self._runs_below(still_open[0])
        kept = " ".join(
            f"Session {self._expose_session_id(session_id)!r} "
            + (
                f"can't be closed: {refusals[session_id]}"
                if session_id in refusals
                else "is still running; interrupt it."
            )
            for session_id in still_open
        )
        kind = (
            _ClosedSessionChildRunning
            if all(_passes(refusals[one]) for one in still_open if one in refusals)
            else SessionStatusConflict
        )
        return kind(
            "The session is closed, and so is what was open below it, except for "
            f"{len(still_open)}. {kept} Then repeat the close to close the rest."
        )

    async def _private_waiting_on(self, session_id: str, waiting_on: str) -> str:
        """The private approval or input ID for ``waiting_on``, which may be a public alias.

        The pending-action API shows these as ``cayu_event_…`` aliases; the resolver
        reads the alias's own event, so it still works after the pause is gone.
        """

        if not waiting_on.startswith(PUBLIC_EVENT_ID_PREFIX):
            return waiting_on
        return await self._resolve_action_linkage(
            session_id=session_id,
            value=waiting_on,
            field_name="approval_id" if waiting_on.endswith(":approval_id") else "input_id",
        )

    async def _open_children(self, session_id: str) -> list[Session]:
        """List open children across every page."""

        return [
            child
            for child in await self._children(session_id)
            if child.status not in {SessionStatus.COMPLETED, SessionStatus.FAILED}
            and not await self.superseded(child)
        ]

    async def _open_below(self, session_id: str) -> list[Session]:
        """All that is open below a session, at any depth, each before what is below it.

        A session whose own close stopped part way is among them, and stands for what that
        close still owes: that has a reason and a person of its own.
        """

        found: list[Session] = []
        owed_by_others: set[str] = set()
        pending = [session_id]
        seen = {session_id}
        while pending:
            for child in await self._children(pending.pop()):
                if child.id in seen:
                    raise SessionStatusConflict("Session ancestry contains a repeated child.")
                seen.add(child.id)
                if child.status in {
                    SessionStatus.COMPLETED,
                    SessionStatus.FAILED,
                } or await self.superseded(child):
                    if await self._close_unfinished(child):
                        found.append(child)
                        record = _close_record(await self._session_store.load_checkpoint(child.id))
                        for one in _owed_below(record or {}):
                            if await self._owed(child.id, one) is not None:
                                owed_by_others.add(one["session_id"])
                else:
                    found.append(child)
                pending.append(child.id)
        return [session for session in found if session.id not in owed_by_others]

    async def _close_unfinished(self, session: Session) -> bool:
        """Whether a close ended this session and stopped before it had finished."""

        if session.status is not SessionStatus.FAILED:
            return False
        record = _close_record(await self._session_store.load_checkpoint(session.id))
        if record is None:
            return False
        if await self._retained(session):
            return True
        for one in _owed_below(record):
            if await self._owed(session.id, one) is not None:
                return True
        return False

    async def _found_below(self, session_id: str) -> tuple[list[dict[str, Any]], Session | None]:
        """All that is open below a session, each as it was at one moment, and one that runs.

        A close reads this once, before it checks anything, and judges all that happens later
        against it. Each was at rest then, so a turn that began since has a start event after
        ``last_start``.
        """

        found: list[dict[str, Any]] = []
        running = None
        for session in await self._open_below(session_id):
            if session.status in _CLOSE_BLOCKING_STATUSES:
                running = running or session
                continue
            latest = await self._session_store.query_events(
                EventQuery(
                    session_id=session.id,
                    event_types=_START_EVENT_TYPES,
                    order_by=EventOrder.SEQUENCE_DESC,
                    limit=1,
                )
            )
            current = await self._session_store.load(session.id)
            if current is not None and _moved(current, session):
                raise SessionStatusConflict(
                    f"Session {self._expose_session_id(session.id)!r}, below the session, "
                    "changed before it was closed; repeat the close."
                )
            found.append(
                {
                    "session_id": session.id,
                    "instance_id": session.instance_id,
                    "run_epoch": session.run_epoch,
                    "last_start": latest[0].sequence if latest else 0,
                }
            )
        return found, running

    async def _close_below(
        self,
        session_id: str,
        found: Sequence[dict[str, Any]],
        *,
        reason: str,
        closed_by: ResolutionActor | None,
    ) -> None:
        """Close what was open below a session when its close began, and still is.

        That session has ended by now, so one that can't be closed doesn't keep the others open.
        """

        refusals: dict[str, SessionStatusConflict] = {}
        for one in found:
            refused = await self._close_found(session_id, one, reason=reason, closed_by=closed_by)
            if refused is not None:
                refusals[one["session_id"]] = refused
        for one in found:
            # Each was finished before what is below it was closed, so a subagent that it waited
            # on has only ended by now.
            await self._settle_calls_of_a_closed(one)
        await self._settle_below(session_id, found, refusals)

    async def _settle_calls_of_a_closed(self, one: dict[str, Any]) -> None:
        session = await self._session_store.load(one["session_id"])
        if (
            session is None
            or session.instance_id != one["instance_id"]
            or session.status is not SessionStatus.FAILED
        ):
            return
        record = abandoned_session_from_checkpoint(
            await self._session_store.load_checkpoint(session.id)
        )
        if record is not None:
            await self._incomplete_recovery.settle_closed_subagent_calls(
                session, record, superseded=self.superseded
            )

    async def _close_found(
        self,
        session_id: str,
        one: dict[str, Any],
        *,
        reason: str,
        closed_by: ResolutionActor | None,
    ) -> SessionStatusConflict | None:
        """Close one session that the close of ``session_id`` owes, unless it owes it no more.

        Only that session: what is below it is on the same list. Returns why it can't be closed.
        """

        while (session := await self._owed(session_id, one)) is not None:
            if session.status in _CLOSE_BLOCKING_STATUSES:
                return None  # Owed. ``_settle_below`` says so once the others are closed.
            metadata = {"reason": reason, "resolved_by": resolution_actor_payload(closed_by)}
            checkpoint = await self._session_store.load_checkpoint(session.id)
            try:
                if session.status is SessionStatus.FAILED:
                    # A close of its own goes on. One by this close owes nothing below it.
                    record = _close_record(checkpoint)
                    if record is None:
                        return None
                    await self._go_on_below(session, record)
                    metadata = record["metadata"]
                else:
                    await self._require_closable(session, checkpoint, from_parent=True)
                    if await self._incomplete_recovery.finish_interruption(session):
                        continue
                    await self._incomplete_recovery.close_waiting_session(
                        session.id,
                        reason=SESSION_CLOSED_REASON,
                        metadata=metadata,
                        open_below=[],
                        as_found=session,
                    )
                await self._finish(session, metadata=metadata, passes=[])
                return None
            except (SessionStatusConflict, KeyError) as refused:
                current = await self._session_store.load(session.id)
                if current is not None and not _moved(current, session):
                    if isinstance(refused, SessionStatusConflict):
                        return refused
                    raise
                # It moved in between: a release, or somebody took it up. Judge it again.
        return None

    async def _owed(self, session_id: str, one: dict[str, Any]) -> Session | None:
        """The session ``one`` names, if the close of ``session_id`` still has to end or finish it.

        One that runs is owed until its turn has written its start, which shows that
        somebody took it up. Until then it can't be closed, and the close isn't finished.
        """

        session = await self._session_store.load(one["session_id"])
        if session is None:
            return None
        if not await self._settled_below(session_id, one, session) or (
            session.instance_id == one["instance_id"] and await self._close_unfinished(session)
        ):
            return session
        return None

    async def _settled_below(
        self, session_id: str, one: dict[str, Any], session: Session | None
    ) -> bool:
        """Whether the close of ``session_id`` owes ``one`` nothing any more.

        It is gone, or its ID is another session's by now; it has ended; or it was taken up
        again: a turn began after the close had found it. That the run epoch moved doesn't
        say so, since releasing a paused turn and a recovery's claim move it as well.
        """

        if (
            session is None
            or session.instance_id != one["instance_id"]
            or session.status in {SessionStatus.COMPLETED, SessionStatus.FAILED}
            or await self.superseded(session)
            or not await self._is_below(session, session_id)
        ):
            return True
        if session.run_epoch == one["run_epoch"]:
            return False
        started = await self._session_store.query_events(
            EventQuery(
                session_id=session.id,
                event_types=_START_EVENT_TYPES,
                after_sequence=one["last_start"],
                limit=1,
            )
        )
        if started:
            return True
        # Read last: a prune takes an event and moves this in one write.
        if not await nothing_pruned_since(self._session_store, session.id, one["last_start"]):
            raise SessionStatusConflict(
                f"Session {self._expose_session_id(session.id)!r} was open below the session "
                "when its close began. Its events have been pruned since, so "
                "whether somebody took it up again can't be told; close it by itself to end it."
            )
        return False

    async def _settle_below(
        self,
        session_id: str,
        found: Sequence[dict[str, Any]],
        refusals: Mapping[str, SessionStatusConflict],
    ) -> None:
        """Empty the list of what a close owed below, once nothing of it is left.

        Raises while something is, so no close reports that it's done before that. Until then
        the record leads each abandonment sweep back here, whether or not the closed session's
        own end is complete.
        """

        if not found:
            return
        still_open: list[str] = []
        for one in found:
            session = await self._session_store.load(one["session_id"])
            if not await self._settled_below(session_id, one, session) or (
                one["session_id"] in refusals and await self._owed(session_id, one) is not None
            ):
                still_open.append(one["session_id"])
        if still_open:
            raise self._closed_except(still_open, refusals)

        def settled(_session: Session, checkpoint: dict[str, Any] | None) -> dict[str, Any] | None:
            record = (checkpoint or {}).get(ABANDONED_SESSION_CHECKPOINT_KEY)
            if type(record) is not dict or record.get(OPEN_BELOW_FIELD) != list(found):
                return None
            changed = {**record, OPEN_BELOW_FIELD: []}
            return {**(checkpoint or {}), ABANDONED_SESSION_CHECKPOINT_KEY: changed}

        with abandonment_checkpoint_publication():
            await self._session_store.transform_checkpoint(session_id, settled)

    async def _is_below(self, session: Session, session_id: str) -> bool:
        seen = {session.id}
        parent_id = session.parent_session_id
        while parent_id is not None and parent_id not in seen:
            if parent_id == session_id:
                return True
            seen.add(parent_id)
            parent = await self._session_store.load(parent_id)
            parent_id = None if parent is None else parent.parent_session_id
        return False

    async def _children(self, session_id: str) -> list[Session]:
        """All children. A fork isn't one: it is work of its own, and nothing waits on it."""

        children: list[Session] = []
        cursor: str | None = None
        while True:
            page = await self._session_store.list_sessions(
                SessionQuery(
                    parent_session_id=session_id,
                    order_by=SessionOrder.CREATED_AT_ASC,
                    limit=1000,
                    cursor=cursor,
                )
            )
            children += [
                child
                for child in page.sessions
                if child.invocation.source is not SessionExecutionSource.FORK
            ]
            if page.next_cursor is None:
                return children
            if page.next_cursor == cursor:
                raise RuntimeError("Child session listing returned a repeated cursor.")
            cursor = page.next_cursor

    async def superseded(self, child: Session) -> bool:
        """Whether it was closed for good with its status kept: its work went on in another."""

        return child.status is SessionStatus.INTERRUPTED and ABANDONED_SESSION_CHECKPOINT_KEY in (
            await self._session_store.load_checkpoint(child.id) or {}
        )

    async def require_closable_apart(self, session_ids: Sequence[str]) -> None:
        """Refuse if one of these runs or its own close couldn't finish, changing nothing.

        A run whose owner is gone refuses too, as a child's does: closing it recovers it
        first, and what that finds can't be told without changing it.
        """

        for session_id in session_ids:
            session = await self._session_store.load(session_id)
            if session is None or session.status in {
                SessionStatus.COMPLETED,
                SessionStatus.FAILED,
            }:
                continue
            if session.status in _CLOSE_BLOCKING_STATUSES:
                raise SessionStatusConflict(
                    f"it is {session.status.value}; interrupt it or close it by itself first."
                )
            await self._require_all_closable(
                session, await self._session_store.load_checkpoint(session_id)
            )

    async def _wait_for_interruption_cascade(
        self,
        session: Session,
        checkpoint: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if (
            session.status is not SessionStatus.INTERRUPTED
            or checkpoint is None
            or _PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY not in checkpoint
        ):
            return checkpoint
        coordinator = self._session_recovery._background_interruption_coordinator
        cascade_state = await coordinator.wait_for_pending_interruption_cascade(
            session.id,
            deadline=current_execution_deadline(),
        )
        if cascade_state == "pending":
            raise SessionStatusConflict(
                "Session has an incomplete background interruption cascade still in progress."
            )
        if cascade_state == "failed":
            raise SessionStatusConflict(
                "Session has an incomplete background interruption cascade. "
                "Retry the interruption before closing it."
            )
        return await self._session_store.load_checkpoint(session.id)

    async def _require_all_closable(
        self,
        session: Session,
        checkpoint: dict[str, Any] | None,
        *,
        waiting_on: str | None = None,
    ) -> tuple[ExternalWaitRegistration | None, list[dict[str, Any]]]:
        """Refuse a close that couldn't finish.

        Returns the external wait that the session holds, and what is open below it. None of
        those can hold such a wait: a session with a parent is refused one.

        That is read first, so a session that ran then refuses the close, even if it has
        stopped by the time of the checks.
        """

        checkpoint = await self._wait_for_interruption_cascade(session, checkpoint)
        found, running = await self._found_below(session.id)
        external_wait = await self._require_closable(
            session, checkpoint, from_parent=False, waiting_on=waiting_on
        )
        return external_wait, await self._require_all_found_closable(session, found, running)

    async def _require_all_found_closable(
        self, session: Session, found: list[dict[str, Any]], running: Session | None
    ) -> list[dict[str, Any]]:
        if running is not None:
            raise _NamedRefusal(
                f"Session {self._expose_session_id(running.id)!r}, "
                f"{_where_below(running, session.id)}, is still running; interrupt it first, "
                "then repeat the close."
            )
        await self._require_found_closable(session.id, found)
        return found

    async def _require_found_closable(
        self, session_id: str, found: Iterable[dict[str, Any]], where: str | None = None
    ) -> None:
        for one in found:
            session = await self._owed(session_id, one)
            if session is None:
                continue
            if session.status is not SessionStatus.FAILED:
                await self._require_closable_below(
                    session, where or _where_below(session, session_id)
                )
                continue
            record = _close_record(await self._session_store.load_checkpoint(session.id))
            if record is not None:
                await self._require_found_closable(
                    session.id,
                    _owed_below(record),
                    "left open by an earlier close",
                )

    async def _require_closable(
        self,
        session: Session,
        checkpoint: dict[str, Any] | None,
        *,
        from_parent: bool,
        waiting_on: str | None = None,
    ) -> ExternalWaitRegistration | None:
        """Refuse to close this session if that couldn't finish, whatever is below it.

        Returns the external wait that the session holds in ``checkpoint``.
        """

        checkpoint = await self._wait_for_interruption_cascade(session, checkpoint)
        if PENDING_WAKE_CHECKPOINT_KEY in (checkpoint or {}):
            raise SessionStatusConflict(
                "Session is asleep until its wake; interrupt it first, which cancels the "
                "wake, then close it."
            )
        external_wait = await self._external_waits.held(session.id, checkpoint)
        pending_round = _abandonable_tool_round(checkpoint)
        if not await self.tasks_are_terminal(
            session.id, task_id=None if pending_round is None else pending_round[2]
        ):
            raise SessionStatusConflict(
                "Session has a task that is not finished; cancel it first "
                "(`cayu task cancel`), then close the session."
            )
        if not from_parent and await self.foreground_parent_waits(session):
            raise SessionStatusConflict(
                "This subagent's parent session waits on it; close the parent session "
                "instead, which closes this one too."
            )
        if not self._agent_registered(session.agent_name):
            # Its terminal evidence and environment are settled through its agent.
            raise SessionStatusConflict(
                f"The session's agent {session.agent_name!r} isn't registered in this "
                "application; close it from the application that runs that agent."
            )
        if session.status in {SessionStatus.PENDING, SessionStatus.INTERRUPTED}:
            # The pause itself (and, for a child, that it still waits) is checked
            # without changing anything.
            await self._incomplete_recovery.close_waiting_session(
                session.id,
                reason=SESSION_CLOSED_REASON,
                metadata={},
                waiting_on=waiting_on,
                check_only=True,
                # Stopping the wait first recovers its turn, unless that still runs.
                publishes_owed_outcome=external_wait is not None
                and await self._incomplete_recovery.execution_owner(session) != "live",
            )
            if external_wait is None:
                await self._incomplete_recovery.require_finishable_interruption(session, checkpoint)
        return external_wait

    async def _require_closable_below(self, session: Session, where: str) -> None:
        """Refuse a session below the closed one by its own name, not by one above it."""

        name = f"Session {self._expose_session_id(session.id)!r}, {where},"
        if session.status in _CLOSE_BLOCKING_STATUSES:
            raise _NamedRefusal(f"{name} is still running; interrupt it first.")
        try:
            await self._require_closable(
                session, await self._session_store.load_checkpoint(session.id), from_parent=True
            )
        except SessionStatusConflict as refused:
            raise _NamedRefusal(f"{name} can't be closed: {refused}") from refused

    async def foreground_parent_waits(self, session: Session) -> bool:
        """Whether a parent that hasn't ended waits on this session as a foreground child."""

        if session.parent_session_id is None:
            return False
        parent = await self._session_store.load(session.parent_session_id)
        if parent is None or parent.status in {SessionStatus.COMPLETED, SessionStatus.FAILED}:
            return False
        wait = (await self._session_store.load_checkpoint(parent.id) or {}).get(
            FOREGROUND_CHILD_WAIT_KEY
        )
        return isinstance(wait, dict) and wait.get("child_session_id") == session.id

    async def _finish(
        self,
        session: Session,
        *,
        reason: str = SESSION_CLOSED_REASON,
        metadata: dict[str, Any],
        passes: list[IncompleteSessionRecoveryResult],
    ) -> IncompleteSessionRecoveryResult:
        """Publish an abandoned session's terminal evidence and release its environment.

        The abandonment is committed by now. When another finisher, such as the sweep
        beside a person's close, takes the session over here, that one finishes it, so
        this one reports the ended session and leaves the rest alone.
        """

        try:
            return await self._finish_owned(
                session, reason=reason, metadata=metadata, passes=passes
            )
        except SessionRunFenced:
            logger.info("Failed session %s not finished: another owner", session.id)
            passes.append(
                _unresumed_close(
                    session.id,
                    IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,
                    "The session has ended; another owner is finishing its cleanup.",
                )
            )
            return _merged_recovery_results(passes)

    async def _finish_owned(
        self,
        session: Session,
        *,
        reason: str = SESSION_CLOSED_REASON,
        metadata: dict[str, Any],
        passes: list[IncompleteSessionRecoveryResult],
    ) -> IncompleteSessionRecoveryResult:
        current = await self._session_store.load(session.id)
        checkpoint = await self._session_store.load_checkpoint(session.id)
        record = abandoned_session_from_checkpoint(checkpoint)
        if (
            current is None
            or current.instance_id != session.instance_id
            or current.status is not SessionStatus.FAILED
            or record is None
        ):
            raise SessionStatusConflict("Closed session changed before its cleanup.")
        if taken_calls(checkpoint):
            await self._held_calls.withdraw_taken(session.id)
        if "model_call" in record:
            # The model call the run was abandoned inside settles with its interaction,
            # which ordinary recovery would otherwise leave to manual model recovery.
            # An abandonment that died before it released its invocation is released
            # first.
            await self._incomplete_recovery.release_abandoned_model_call_invocation(session.id)
            await self._session_recovery.settle_released_open_interaction(session.id)
        await self._incomplete_recovery.settle_closed_subagent_calls(
            current, record, superseded=self.superseded
        )
        await self._finish_retired_observations(session.id, passes)
        try:
            passes.append(
                await self._session_recovery.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(
                        session_id=session.id,
                        inactive_for_seconds=0,
                        reason=reason,
                        metadata=metadata,
                    )
                )
            )
        except KeyError:
            # Recovery repairs missing terminal evidence without the environment, so
            # what remains needs it: releasing the binding or an allocation the run
            # started, which happens where the environment is registered.
            if not await self._environment_unregistered(session.id):
                raise
            passes.append(
                _unresumed_close(
                    session.id,
                    IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,
                    "The session is closed. Its environment "
                    f"{session.environment_name!r} isn't registered in this application, "
                    "so its binding is left to be released where it is.",
                )
            )
        if await self._environment_unregistered(session.id):
            # No recovery owner reconstructed the run, so nothing closed its
            # interaction; one an abandonment that stopped part way left open is too.
            await self._session_recovery.settle_released_open_interaction(session.id)
        return _merged_recovery_results(passes)

    async def recover_abandoned(
        self, *, inactive_for_seconds: int, abandon_sessions_of_terminal_tasks: bool
    ) -> list[IncompleteSessionRecoveryResult]:
        """Run ``CayuApp.recover_abandoned_sessions``' sweep, unprojected."""

        if type(inactive_for_seconds) is not int or inactive_for_seconds < 0:
            raise ValueError("inactive_for_seconds must be a non-negative integer.")
        if type(abandon_sessions_of_terminal_tasks) is not bool:
            raise TypeError("abandon_sessions_of_terminal_tasks must be a bool.")
        if abandon_sessions_of_terminal_tasks and self._task_store is None:
            raise ValueError("abandon_sessions_of_terminal_tasks requires a task_store.")
        results: list[IncompleteSessionRecoveryResult] = []
        cursor: str | None = None
        while True:
            page = await self._session_recovery.recover_incomplete_sessions(
                IncompleteSessionsRecoveryRequest(
                    statuses={SessionStatus.RUNNING, SessionStatus.INTERRUPTING},
                    inactive_for_seconds=inactive_for_seconds,
                    cursor=cursor,
                    reason="abandoned_session_recovered",
                ),
                recover_abandoned_models=True,
            )
            for result in page.results:
                if abandon_sessions_of_terminal_tasks:
                    result = await self.abandon_swept(result)
                results.append(result)
            if page.next_cursor is None:
                if abandon_sessions_of_terminal_tasks:
                    results.extend(
                        await self.abandon_retained(inactive_for_seconds=inactive_for_seconds)
                    )
                results.extend(
                    await self._incomplete_recovery.recover_committed_outcomes(
                        inactive_for_seconds=inactive_for_seconds
                    )
                )
                results.extend(
                    await self.resume_stopped_closes(inactive_for_seconds=inactive_for_seconds)
                )
                return results
            if page.next_cursor == cursor:
                raise RuntimeError("Abandoned-session recovery returned a repeated cursor.")
            cursor = page.next_cursor

    @contextmanager
    def _streaming_decided_approvals(
        self,
        callback: Callable[[DecidedApproval], None],
        *,
        priority_session_ids: Sequence[str] = (),
        on_priority_done: Callable[[str], None] | None = None,
        prepare_startup: Callable[[], Awaitable[tuple[str, ...]]] | None = None,
    ) -> Iterator[None]:
        token = _ON_DECIDED_APPROVAL.set(callback)
        priority_token = _PRIORITY_RECOVERY_SESSION_IDS.set(tuple(priority_session_ids))
        done_token = _ON_PRIORITY_RECOVERY_DONE.set(on_priority_done)
        startup_token = _PREPARE_STARTUP_PRIORITY_IDS.set(prepare_startup)
        try:
            yield
        finally:
            _PREPARE_STARTUP_PRIORITY_IDS.reset(startup_token)
            _ON_PRIORITY_RECOVERY_DONE.reset(done_token)
            _PRIORITY_RECOVERY_SESSION_IDS.reset(priority_token)
            _ON_DECIDED_APPROVAL.reset(token)

    def _record_decided_approval(
        self,
        decided: DecidedApproval,
        on_decided_approval: Callable[[DecidedApproval], None] | None,
    ) -> None:
        key = (decided.session_id, decided.run_epoch, decided.approval_id)
        if any(
            (existing.session_id, existing.run_epoch, existing.approval_id) == key
            for existing in self.decided_approvals
        ):
            return
        self.decided_approvals.append(decided)
        if on_decided_approval is not None:
            try:
                on_decided_approval(decided)
            except Exception as exc:
                logger.warning(
                    "Could not hand off decided approval for session %s: error_type=%s",
                    decided.session_id,
                    type(exc).__name__,
                )

    async def _offer_interrupted_decided_approval(
        self,
        session: Session,
        on_decided_approval: Callable[[DecidedApproval], None] | None,
    ) -> None:
        try:
            fields = await page_reads.load_checkpoint_fields_or_full(
                self._session_store, session.id, _DECIDED_APPROVAL_CHECKPOINT_KEYS
            )
            if (
                fields is None
                or _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY in fields
                or not isinstance(fields.get(APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY), dict)
                or fields.get(PENDING_TOOL_APPROVAL_CHECKPOINT_KEY) is None
            ):
                return
            current = await self._session_store.load(session.id)
            if (
                current is None
                or current.instance_id != session.instance_id
                or current.status is not SessionStatus.INTERRUPTED
            ):
                return
            decided = decided_approval(current, fields)
        except Exception as exc:
            logger.warning(
                "Could not inspect decided approval after recovering session %s: error_type=%s",
                session.id,
                type(exc).__name__,
            )
            return
        if decided is not None:
            self._record_decided_approval(decided, on_decided_approval)

    async def _offer_recovered_decided_approval(
        self,
        session: Session,
        result: IncompleteSessionRecoveryResult,
        on_decided_approval: Callable[[DecidedApproval], None] | None,
    ) -> None:
        if result.status is not SessionStatus.INTERRUPTED or _UNRECOVERED_ACTIONS.intersection(
            result.actions
        ):
            return
        await self._offer_interrupted_decided_approval(session, on_decided_approval)

    async def _reconcile_priority_sessions(
        self,
        priority_ids: Sequence[str],
        *,
        inactive_for_seconds: int,
        terminal_cutoff: datetime,
        attempted: set[tuple[str, str]],
        results: list[IncompleteSessionRecoveryResult],
        notify_decided: Callable[[DecidedApproval], None] | None,
        on_priority_done: Callable[[str], None] | None,
    ) -> None:
        for priority_id in priority_ids:
            try:
                try:
                    session = await self._session_store.load(priority_id)
                except Exception as exc:
                    logger.warning(
                        "Could not load priority session %s during reconciliation: error_type=%s",
                        priority_id,
                        type(exc).__name__,
                    )
                    continue
                if session is None:
                    continue
                identity = (session.id, session.instance_id)
                if identity in attempted:
                    continue
                result: IncompleteSessionRecoveryResult | None = None
                if session.status is SessionStatus.INTERRUPTED:
                    if session.updated_at >= terminal_cutoff:
                        result = await self._reconcile_orphaned_isolated(
                            session,
                            inactive_for_seconds=0,
                            fast_only=True,
                            unsaved_for_seconds=inactive_for_seconds,
                            on_decided_approval=notify_decided,
                        )
                    else:
                        await self._offer_interrupted_decided_approval(session, notify_decided)
                elif session.status in (SessionStatus.RUNNING, SessionStatus.INTERRUPTING):
                    result = await self._reconcile_orphaned_isolated(
                        session,
                        inactive_for_seconds=0,
                        fast_only=True,
                        unsaved_for_seconds=inactive_for_seconds,
                        on_decided_approval=notify_decided,
                    )
                    if result is None and (
                        inactive_for_seconds == 0
                        or self._incomplete_recovery.session_is_inactive(
                            session, inactive_for_seconds=inactive_for_seconds
                        )
                    ):
                        result = await self._reconcile_orphaned_isolated(
                            session,
                            inactive_for_seconds=inactive_for_seconds,
                            fast_only=False,
                            unsaved_for_seconds=inactive_for_seconds,
                            on_decided_approval=notify_decided,
                        )
                if result is not None:
                    attempted.add(identity)
                    results.append(result)
                    await self._offer_recovered_decided_approval(session, result, notify_decided)
            finally:
                if on_priority_done is not None:
                    try:
                        on_priority_done(priority_id)
                    except Exception as exc:
                        logger.warning(
                            "Could not settle priority recovery for session %s: error_type=%s",
                            priority_id,
                            type(exc).__name__,
                        )

    async def reconcile_orphaned(
        self,
        *,
        inactive_for_seconds: int,
        on_decided_approval: Callable[[DecidedApproval], None] | None = None,
    ) -> list[IncompleteSessionRecoveryResult]:
        """Run ``CayuApp.reconcile_orphaned_sessions``' sweep, unprojected.

        Each running or interrupting session inactive for ``inactive_for_seconds``
        whose owner is provably gone (``owner_gone``) and whose tasks are all terminal
        is recovered as ``recover_abandoned_sessions`` would: interrupted, with
        ``pending_tool_effect`` when a tool call it was running has an unknown outcome.
        A native invocation's exact elected linked-task failure instead finishes
        through its task failure owner, including its still-uncommitted task write.
        Where its environment isn't registered, so recovery can't take it over, it
        fails as abandoned instead (``abandon_orphaned_without_environment``),
        except retained gates or exact foreground-child obligations, which are
        interrupted without consuming their work. Any other session is left alone and not reported. A positively attested lost owner
        qualifies without the inactivity window, regardless of environment
        registration or task attribution. Native
        invocation admission still guards recovery; permanent abandonment also
        freezes its attached task set. It then finishes abandonments
        that failed a session but stopped before its terminal evidence or environment cleanup
        (``_finish_unfinished_failures``, of any age on stores that keep failure-look marks,
        or within ``_UNFINISHED_TERMINAL_LOOKBACK`` on stores that do not), and terminal turns
        whose run stopped before it published what their decision owes
        (``recover_committed_outcomes``, unbounded across statuses).
        Interrupted sessions from the last seven days with a validated pending
        interruption marker also finish through the existing recovery owner, and so do
        interrupted ones from the last seven days (or failed ones of any age on marked stores)
        whose sandbox a person had begun to discard, or whose files a recovery had still to
        copy back when it was lost itself.
        One session's failure is reported, not raised, so it can't hold up the rest.
        A lost run whose execution profile changed with at least one changed
        component stored as opaque (``PROCESS_LOCAL``) is abandoned and finished
        the same way; declared-only changes stay running.
        """

        if type(inactive_for_seconds) is not int or inactive_for_seconds < 0:
            raise ValueError("inactive_for_seconds must be a non-negative integer.")
        notify_decided = (
            on_decided_approval if on_decided_approval is not None else _ON_DECIDED_APPROVAL.get()
        )
        priority_ids = _PRIORITY_RECOVERY_SESSION_IDS.get()
        on_priority_done = _ON_PRIORITY_RECOVERY_DONE.get()
        prepare_startup = _PREPARE_STARTUP_PRIORITY_IDS.get()
        self.decided_approvals = []
        results: list[IncompleteSessionRecoveryResult] = []
        attempted: set[tuple[str, str]] = set()
        terminal_cutoff = datetime.now(UTC) - _UNFINISHED_TERMINAL_LOOKBACK
        if not priority_ids and prepare_startup is not None:
            try:
                priority_ids = await prepare_startup()
            except Exception as exc:
                logger.warning(
                    "Could not prepare startup decided-approval order: error_type=%s",
                    type(exc).__name__,
                )
                priority_ids = ()
        if priority_ids:
            await self._reconcile_priority_sessions(
                priority_ids,
                inactive_for_seconds=inactive_for_seconds,
                terminal_cutoff=terminal_cutoff,
                attempted=attempted,
                results=results,
                notify_decided=notify_decided,
                on_priority_done=on_priority_done,
            )
        # Keep ordinary selection on the store's clock. The second
        # keyset-paged scan requires positive native owner loss; it does not
        # replace the inactivity window for unattested runs with a local clock.
        for fast_only in (False, True):
            statuses = (SessionStatus.RUNNING, SessionStatus.INTERRUPTING)
            if fast_only:
                # Interruptions without an owed decision retain their own
                # publication marker, separate from the terminal-decision sweep.
                statuses += (SessionStatus.INTERRUPTED,)
            for status in statuses:
                cursor: str | None = None
                while True:
                    query = SessionQuery(
                        status=status,
                        inactive_for_seconds=None if fast_only else inactive_for_seconds,
                        order_by=(
                            SessionOrder.UPDATED_AT_DESC
                            if status is SessionStatus.INTERRUPTED
                            else SessionOrder.CREATED_AT_ASC
                        ),
                        limit=1000,
                        cursor=cursor,
                    )
                    page = (
                        await self._session_store._list_interrupted_sessions_with_pending_work(
                            query
                        )
                        if status is SessionStatus.INTERRUPTED
                        else None
                    )
                    if page is None:
                        page = await self._session_store.list_sessions(query)
                    for session in page.sessions:
                        if (
                            status is SessionStatus.INTERRUPTED
                            and session.updated_at < terminal_cutoff
                        ):
                            break
                        # Recovery can advance the epoch before failing. Do not
                        # retry that same incarnation in the fast pass; its next
                        # scheduled sweep owns the retry.
                        identity = (session.id, session.instance_id)
                        if identity in attempted:
                            continue
                        result = await self._reconcile_orphaned_isolated(
                            session,
                            inactive_for_seconds=0 if fast_only else inactive_for_seconds,
                            fast_only=fast_only,
                            unsaved_for_seconds=inactive_for_seconds,
                            on_decided_approval=notify_decided,
                        )
                        if result is not None:
                            attempted.add(identity)
                            results.append(result)
                            await self._offer_recovered_decided_approval(
                                session, result, notify_decided
                            )
                    if (
                        page.next_cursor is None
                        or page.next_cursor == cursor
                        or (
                            status is SessionStatus.INTERRUPTED
                            and page.sessions
                            and page.sessions[-1].updated_at < terminal_cutoff
                        )
                    ):
                        break
                    cursor = page.next_cursor
        # A committed abandonment is already terminal; publishing its missing
        # evidence cannot take over a conversation and must not wait for grace.
        results.extend(
            await self._finish_unfinished_failures(unsaved_for_seconds=inactive_for_seconds)
        )
        results.extend(
            await self._incomplete_recovery.recover_committed_outcomes(
                inactive_for_seconds=inactive_for_seconds,
                repair_without_inactivity=True,
            )
        )
        return results

    async def reconcile_orphan(self, session: Session) -> None:
        """Run ``reconcile_orphaned``'s steps on one session, only on proof its owner is lost.

        The steps are the sweep's own, in its order; what differs is that nothing is
        listed and there is no inactivity window. So a store that can't attest an owner
        proves nothing here. A session no step applies to is left as it is, and so is
        one whose recovery fails.
        """

        if not self._session_store.supports_session_execution:
            return
        result = None
        if session.status in _ORPHAN_STATUSES:
            result = await self._reconcile_orphaned_isolated(
                session, inactive_for_seconds=0, fast_only=True
            )
        elif session.status is SessionStatus.FAILED:
            result = await self._finish_unfinished_failure(session)
        if result is None and session.status in OWED_OUTCOME_STATUSES:
            await self._incomplete_recovery.recover_committed_outcome(
                session, inactive_for_seconds=0, repair_without_inactivity=True
            )

    @staticmethod
    def _has_exact_linked_failure(session: Session, checkpoint: dict[str, Any] | None) -> bool:
        decision = invocation_terminal_decision_from_checkpoint(checkpoint) or (
            settled_invocation_terminal_decision_from_checkpoint(checkpoint)
        )
        profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
        return bool(
            decision is not None
            and decision.schema_version == 1
            and decision.outcome is InvocationTerminalOutcome.FAILED
            and decision.runtime_task_failure_id is not None
            and decision.task_id is not None
            and profile is not None
            and profile.run_epoch == session.run_epoch
            and invocation_terminal_decision_matches_active_profile(
                decision,
                session_id=session.id,
                session_instance_id=session.instance_id,
                run_epoch=session.run_epoch,
                interaction_id=profile.interaction_id,
                execution_profile_fingerprint=profile.profile.fingerprint,
            )
        )

    @staticmethod
    def _failed_without_a_decision(session: Session, checkpoint: dict[str, Any] | None) -> bool:
        """Whether a run stored only ``failed`` and never released its session.

        A continuation whose approval had closed fails like that: its close names the
        failure. A decision and an abandonment each have a step of their own.
        """

        profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
        return (
            profile is not None
            and invocation_terminal_decision_from_checkpoint(checkpoint) is None
            and settled_invocation_terminal_decision_from_checkpoint(checkpoint) is None
            and abandoned_session_from_checkpoint(checkpoint) is None
            and not active_invocation_execution_profile_is_released(
                profile, session_id=session.id, run_epoch=session.run_epoch
            )
        )

    async def _look(self, session: Session, checkpoint: dict[str, Any] | None) -> _Look:
        """Whether a sweep has anything to finish for a failed session until it changes.

        Every kind of debt is decided here, whichever sweep finishes it. ``OWES_NOTHING`` needs
        an answer to every question. One that needs an environment which isn't registered here
        has none, and a subagent that is still open counts as owed: nothing in the session
        would say that it ended.

        It only reads, except that it also says when files may be lost, which else stays owed.
        """

        waits = _waits_for_environments(session, checkpoint)
        owes = owes_by_checkpoint(
            session,
            checkpoint and {key: value for key, value in checkpoint.items() if key not in waits},
        )
        if owes:
            return OWES
        # What only an application with the environment can settle or rule out.
        elsewhere = set(waits.values())
        if owes is None:
            record = abandoned_session_from_checkpoint(checkpoint)
            unregistered = (
                None
                if session.environment_name is None
                or self._environment_registered(session.environment_name)
                else session.environment_name
            )
            if unregistered is not None and (
                (checkpoint or {}).get("environment_factory_reconnect")
                or settled_invocation_terminal_decision_from_checkpoint(checkpoint) is not None
            ):
                elsewhere.add(unregistered)
            if record is not None:
                if (
                    _owed_below(record)
                    or await a_subagent_call_is_open(self._session_store, session, record)
                    or await self._retained(session)
                    or await self._unfinished_abandonment(session) is not None
                ):
                    return OWES
                try:
                    to_clean_up = await self._environments_to_clean_up(session, checkpoint)
                except Exception:
                    if unregistered is None:
                        raise
                    # Whatever the answer is, it is for an application with the environment.
                    to_clean_up = {unregistered}
                # Without the session's own, no other is cleaned up either.
                elsewhere |= {unregistered} if to_clean_up and unregistered else to_clean_up
            if await self._incomplete_recovery.has_unfinished_linked_failure_binding(session):
                return OWES
            if files_out_of_reach(session.status, checkpoint) is not None:
                if await self._incomplete_recovery.execution_owner(session) == "live":
                    return OWES
                # Not every sweep says so by itself, and none looks again after this.
                if (await self._say_files_are_out_of_reach(session)).events:
                    return OWES
        if not elsewhere:
            return OWES_NOTHING
        if any(map(self._environment_registered, elsewhere)):
            return OWES
        return _Look(owes=True, missing=frozenset(elsewhere))

    async def _sweep_failed(
        self,
        query: SessionQuery,
        finish: Callable[[Session], Awaitable[IncompleteSessionRecoveryResult | None]],
        *,
        ended_since: datetime | None = None,
    ) -> list[IncompleteSessionRecoveryResult]:
        """Run ``finish`` on each failed session of ``query`` that may owe something.

        On a store that keeps failure-look marks, every failed session still marked as owed is
        finished however old. One that owes nothing is not read again until it changes. That is
        stored for each page before the next one is read, so a sweep that is stopped goes on
        where it was.

        One that only waits for an environment which isn't registered here can't be settled: an
        application that has it finishes the session. This application remembers it, and until
        the session changes or the environment is registered, a pass only lists its row.

        A store that can't keep failure-look marks lists failed sessions each time, stopping at
        ``ended_since`` when given.
        """

        waits = self._waits_elsewhere
        still_waiting: set[str] = set()
        results: list[IncompleteSessionRecoveryResult] = []
        cursor: str | None = None
        while True:
            query = query.model_copy(update={"status": SessionStatus.FAILED, "cursor": cursor})
            page = await self._session_store._look_at_failed_sessions(
                query, rules=FAILED_SESSION_RULES
            )
            keeps_looks = page is not None
            stamps = {} if page is None else page.stamps
            if page is None:
                page = await self._session_store.list_sessions(query)
            waiting = {
                session_id
                for session_id, stamp in stamps.items()
                if (known := waits.get(session_id)) is not None
                and known[0] == stamp
                and not any(map(self._environment_registered, known[1]))
            }
            still_waiting |= waiting
            checkpoints = await self._checkpoints_of(stamps.keys() - waiting)
            settled: dict[str, int] = {}
            for session in page.sessions:
                if not keeps_looks and ended_since is not None and session.updated_at < ended_since:
                    return results
                if keeps_looks and session.id not in stamps:
                    # Somebody is changing it, and finishing it would wait for them. It isn't
                    # settled, so the next sweep looks at it.
                    continue
                if session.id in waiting:
                    continue
                read = session.id in checkpoints
                checkpoint = checkpoints.get(session.id)
                if not (read and _surely_owes_nothing(session, checkpoint)):
                    result = await finish(session)
                    if result is not None:
                        results.append(result)
                        continue
                    try:
                        look = await self._look(session, checkpoint) if read else OWES
                        if look.missing:
                            waits[session.id] = (stamps[session.id], look.missing)
                            still_waiting.add(session.id)
                        if look.owes:
                            continue
                    except Exception as exc:
                        logger.info(
                            "Failed session %s will be looked at again: error_type=%s",
                            session.id,
                            type(exc).__name__,
                        )
                        continue
                settled[session.id] = stamps[session.id]
            if settled:
                await self._session_store._settle_failed_session_looks(
                    settled, rules=FAILED_SESSION_RULES
                )
            if page.next_cursor is None or page.next_cursor == cursor:
                if keeps_looks and not query.inactive_for_seconds:
                    for session_id in waits.keys() - still_waiting:
                        waits.pop(session_id, None)
                return results
            cursor = page.next_cursor

    async def _checkpoints_of(self, session_ids: Iterable[str]) -> dict[str, dict[str, Any] | None]:
        """The checkpoints of a page, without those that can't be read."""

        ids = list(session_ids)
        if not ids:
            return {}
        try:
            found = await self._session_store.load_checkpoints(ids)
            return {session_id: found.get(session_id) for session_id in ids}
        except Exception:
            # One that can't be decoded must not hide the others.
            read: dict[str, dict[str, Any] | None] = {}
            for session_id in ids:
                try:
                    read[session_id] = await self._session_store.load_checkpoint(session_id)
                except Exception:
                    continue
            return read

    async def _finish_unfinished_failures(
        self, *, unsaved_for_seconds: int
    ) -> list[IncompleteSessionRecoveryResult]:
        """Finish exact failed outcomes whose process stopped before final release.

        An abandonment commits ``failed`` before it publishes ``session.failed`` and
        settles the run's interaction, so a process that died in between, or a
        publication that failed, leaves a failed session no running-session sweep
        selects again. On stores that keep failure-look marks, this finishes every
        owed failed session regardless of age, newest first. On stores without
        failure-look marks, it revisits only failed sessions that ended within
        ``_UNFINISHED_TERMINAL_LOOKBACK``. Native linked-task failure
        decisions retain their own exact task/terminal owner through this scan. So does the
        failure of a closed approval, which stores no decision.
        """

        return await self._sweep_failed(
            SessionQuery(inactive_for_seconds=0, order_by=SessionOrder.UPDATED_AT_DESC),
            partial(self._finish_unfinished_failure, unsaved_for_seconds=unsaved_for_seconds),
            ended_since=datetime.now(UTC) - _UNFINISHED_TERMINAL_LOOKBACK,
        )

    async def _finish_unfinished_failure(
        self, session: Session, *, unsaved_for_seconds: int = 0
    ) -> IncompleteSessionRecoveryResult | None:
        """``_finish_unfinished_failures`` for one failed session; ``None`` when it owes nothing."""

        try:
            checkpoint = await self._session_store.load_checkpoint(session.id)
            if _sandbox_discard.discard_is_unfinished(checkpoint):
                return await self._finish_discard(session)
            if (
                self._session_store.supports_session_execution
                and (
                    self._has_exact_linked_failure(session, checkpoint)
                    or self._failed_without_a_decision(session, checkpoint)
                )
                and await self._incomplete_recovery.execution_owner(session) == "lost"
            ) or await self._incomplete_recovery.has_unfinished_linked_failure_binding(session):
                return await self._session_recovery.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(
                        session_id=session.id,
                        inactive_for_seconds=0,
                        reason="committed_runtime_task_failure_recovered",
                    )
                )
            record = await self._unfinished_abandonment(session)
            if record is None:
                if files_out_of_reach(session.status, checkpoint) is not None:
                    # The recovery that ended it may have been lost before it said so.
                    said = await self._say_files_are_out_of_reach(session)
                    return said if said.events else None
                return await self._save_files_left_by_a_recovery(
                    session, checkpoint, inactive_for_seconds=unsaved_for_seconds
                )
            return await self._finish(session, metadata=record["metadata"], passes=[])
        except Exception as exc:
            logger.warning(
                "Finishing the failed session %s failed: error_type=%s",
                session.id,
                type(exc).__name__,
            )
            return _unresumed_close(
                session.id,
                IncompleteSessionRecoveryAction.FAILED,
                f"Finishing the session's failed outcome failed: {type(exc).__name__}.",
            )

    async def _say_files_are_out_of_reach(
        self, session: Session
    ) -> IncompleteSessionRecoveryResult:
        """Its events are empty when the history says so already, or there is nothing to say."""

        return await self._incomplete_recovery.with_files_out_of_reach(
            _unresumed_close(
                session.id,
                IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_EVIDENCE,
                "The session's failed run has ended.",
            )
        )

    async def _save_files_left_by_a_recovery(
        self, session: Session, checkpoint: dict[str, Any] | None, *, inactive_for_seconds: int
    ) -> IncompleteSessionRecoveryResult | None:
        """Copy back what a recovery had still to save when it was lost itself.

        This recovery puts the marker in the key's place before it copies, so no later pass
        tries again. Whatever goes on from the session does, and says what failed.
        """

        unsaved = unsaved_bind_from_checkpoint(checkpoint)
        if (
            unsaved is None
            or out_of_reach(unsaved)
            or not lost_run_owes_files(session.status, checkpoint)
            or PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY in (checkpoint or {})
            or not self._incomplete_recovery.session_is_inactive(
                session, inactive_for_seconds=inactive_for_seconds
            )
            or await self._incomplete_recovery.execution_owner(session) == "live"
            or await self._environment_unregistered(session.id)
        ):
            return None
        # A turn that goes on in the meantime saves them itself.
        with _sandbox_discard.only_this_run(session):
            return await self._session_recovery.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session.id,
                    inactive_for_seconds=0,
                    reason=ORPHANED_SESSION_RECONCILED_REASON,
                )
            )

    async def _finish_discard(self, session: Session) -> IncompleteSessionRecoveryResult | None:
        """Finish what a person decided about the session's sandbox, if its process is lost."""

        if await self._environment_unregistered(session.id):
            return None  # Left to a process that can reach the sandbox.
        with _sandbox_discard.only_this_run(session):
            return await self._session_recovery.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session.id,
                    inactive_for_seconds=0,
                    reason="sandbox_discard_recovered",
                )
            )

    async def _has_pending_registered_environment_cleanup(
        self, session: Session, checkpoint: dict[str, Any] | None
    ) -> bool:
        """Whether a failed abandoned session still owes cleanup for a registered environment."""

        if session.environment_name is None or not self._environment_registered(
            session.environment_name
        ):
            return False
        return any(
            map(
                self._environment_registered,
                await self._environments_to_clean_up(session, checkpoint),
            )
        )

    async def _environments_to_clean_up(
        self, session: Session, checkpoint: dict[str, Any] | None
    ) -> set[str]:
        """The environments that a failed abandoned session still owes a cleanup.

        They needn't be registered here.
        """

        if not checkpoint or session.environment_name is None:
            return set()
        if PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY in checkpoint:
            return {session.environment_name}
        pending = {
            name
            for name in await self._environment_lifecycle.pending_allocation_names(
                session, checkpoint=checkpoint
            )
            if not _sandbox_discard.removes_allocation(
                self._environment_lifecycle, checkpoint, name
            )
        }
        active_profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
        if session.environment_name in pending or active_profile is None:
            return pending
        registered = self._environment_registered(session.environment_name)
        if (
            await self._environment_lifecycle.has_unsettled_progress(
                session_id=session.id,
                interaction_id=active_profile.interaction_id,
            )
            or await self._environment_lifecycle.prepare_terminal_binding_finalization(
                session=session,
                execution_profile=active_profile.profile,
                registered_environment=(
                    self._resolve_registered_environment(session.environment_name)
                    if registered
                    else None
                ),
            )
            is not None
        ):
            pending.add(session.environment_name)
        return pending

    async def _has_unreleased_invocation(
        self, session: Session, checkpoint: dict[str, Any] | None
    ) -> bool:
        """Whether the session still holds an invocation profile not yet released.

        Re-reads the session when ``session``'s snapshot looks unreleased so a stale
        listing entry (such as a child just finished by its parent's close on the same
        sweep page) is not compared against a newer checkpoint's released profile.
        """

        if not _has_unreleased_invocation(session, checkpoint):
            return False
        current = await self._session_store.load(session.id)
        if (
            current is None
            or current.instance_id != session.instance_id
            or current.status is not SessionStatus.FAILED
        ):
            return False
        if current.run_epoch == session.run_epoch:
            return True
        latest_checkpoint = await self._session_store.load_checkpoint(session.id)
        return _has_unreleased_invocation(current, latest_checkpoint)

    async def _has_open_interaction(self, session_id: str) -> bool:
        """Whether the latest interaction lifecycle event is still non-terminal."""

        [latest] = await self._session_store.query_events(
            EventQuery(
                session_id=session_id,
                event_types=INTERACTION_LIFECYCLE_EVENT_TYPES,
                order_by=EventOrder.SEQUENCE_DESC,
                limit=1,
            )
        ) or [None]
        return latest is not None and latest.event.type not in INTERACTION_TERMINAL_EVENT_TYPES

    async def _unfinished_abandonment(self, session: Session) -> dict[str, Any] | None:
        """The abandonment record of a failed session still missing its evidence, if any."""

        checkpoint = await self._session_store.load_checkpoint(session.id)
        record = abandoned_session_from_checkpoint(checkpoint)
        if record is None:
            if taken_calls(checkpoint):
                # It failed by itself, and its round was archived later.
                await self._held_calls.withdraw_taken(session.id)
            return None
        if taken_calls(checkpoint):
            return record
        if await self._has_pending_registered_environment_cleanup(session, checkpoint):
            return record
        # One abandoned after it failed keeps that failure as its terminal evidence.
        if not abandoned_after_failure(record):
            [failure] = await self._session_store.query_events(
                EventQuery(
                    session_id=session.id,
                    event_type=EventType.SESSION_FAILED,
                    order_by=EventOrder.SEQUENCE_DESC,
                    limit=1,
                )
            ) or [None]
            if failure is None:
                # Pruning keeps an open interaction, so that one is still looked for below.
                if not await ended_before_pruning(self._session_store, session, checkpoint):
                    return record
            elif failure.event.payload.get("error_type") != "SessionAbandoned":
                return record
        if await self._has_unreleased_invocation(session, checkpoint):
            return record
        if await self._has_open_interaction(session.id):
            return record
        return None

    async def _can_reconcile_without_inactivity(self, session: Session) -> bool:
        """Positive native owner loss removes the inactivity delay for this run.

        Task attribution and environment registration do not establish ownership.
        Attached tasks keep their separate guard below; the exact invocation and
        native recovery reservation protect a successor after this observation.
        """

        return await self._incomplete_recovery.execution_owner(session) == "lost"

    async def _reconcile_orphaned_isolated(
        self,
        session: Session,
        *,
        inactive_for_seconds: int,
        fast_only: bool = False,
        unsaved_for_seconds: int = 0,
        on_decided_approval: Callable[[DecidedApproval], None] | None = None,
    ) -> IncompleteSessionRecoveryResult | None:
        try:
            if session.runtime_name == "external_agent" or not self._agent_registered(
                session.agent_name
            ):
                return None
            if session.status is SessionStatus.INTERRUPTED:
                checkpoint = await self._session_store.load_checkpoint(session.id)
                if _sandbox_discard.discard_is_unfinished(checkpoint):
                    return await self._finish_discard(session)
                if taken_calls(checkpoint):
                    # Whoever stopped it was lost, or the worker that was to withdraw them.
                    await self._held_calls.withdraw_taken(session.id)
                if _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY not in (checkpoint or {}):
                    if (decided := decided_approval(session, checkpoint)) is not None:
                        self._record_decided_approval(decided, on_decided_approval)
                        return None
                    return await self._save_files_left_by_a_recovery(
                        session, checkpoint, inactive_for_seconds=unsaved_for_seconds
                    )
                if owed_decision_of_status(checkpoint, session.status) is not None:
                    # An owed decision takes the terminal-decision recovery, which
                    # also finalizes a saved environment binding before releasing.
                    return await self._incomplete_recovery.recover_committed_outcome(
                        session, inactive_for_seconds=0, repair_without_inactivity=True
                    )
                # Validate the exact retained record before claiming. This is
                # already-committed publication, not new takeover eligibility;
                # the original owner may have released its execution presence.
                if not await self._incomplete_recovery.terminal_finalization.repair_required(
                    session=session, checkpoint=checkpoint
                ):
                    return None
                with _abandoned_execution(session):
                    return await self._incomplete_recovery.terminal_finalization.repair_owned(
                        session=session,
                        inactive_for_seconds=0,
                        previous_status=session.status,
                        required_run_epoch=session.run_epoch,
                    )
            if fast_only:
                if not await self._can_reconcile_without_inactivity(session):
                    return None
            elif not await self.owner_gone(session):
                return None
            if not await self.tasks_are_terminal(session.id):
                checkpoint = await self._session_store.load_checkpoint(session.id)
                if _sandbox_discard.discard_is_unfinished(checkpoint):
                    # The task waits for it: its output is lost, so finishing it fails the task.
                    return await self._finish_discard(session)
                if not (
                    self._session_store.supports_session_execution
                    and self._has_exact_linked_failure(session, checkpoint)
                    and await self._incomplete_recovery.execution_owner(session) == "lost"
                ):
                    return None
            try:
                # Selection is not ownership: the public ID may be replaced or
                # resumed while task/environment evidence is being read.
                with _abandoned_execution(session, reconciles_orphan=True):
                    return await self._session_recovery.recover_incomplete_session(
                        IncompleteSessionRecoveryRequest(
                            session_id=session.id,
                            inactive_for_seconds=inactive_for_seconds,
                            reason=ORPHANED_SESSION_RECONCILED_REASON,
                        ),
                        recover_abandoned_models=True,
                    )
            except KeyError:
                if not await self._environment_unregistered(session.id):
                    raise
                return await self._abandon_orphan_without_environment(
                    session,
                    reason=ORPHANED_SESSION_RECONCILED_REASON,
                    metadata={},
                    inactive_for_seconds=inactive_for_seconds,
                    closed=None,
                )
            except ExecutionProfileMismatchError as mismatch:
                if not has_stored_opaque_difference(mismatch):
                    raise
                abandoned = await self._abandon_orphan_without_environment(
                    session,
                    reason=ORPHANED_SESSION_RECONCILED_REASON,
                    metadata={},
                    inactive_for_seconds=inactive_for_seconds,
                    closed=None,
                )
                return await self._finish(session, metadata={}, passes=[abandoned])
        except Exception as exc:
            # A refusal (the session moved on, or holds work this path leaves to its
            # own recovery) is expected; anything else is worth a warning.
            refused = isinstance(exc, SessionStatusConflict)
            # The settlement has already warned, once, about a call its ledger cannot settle.
            known = refused or (
                isinstance(exc, ModelCompletionBudgetSettlementPending) and exc.reported
            )
            logger.log(
                logging.INFO if known else logging.WARNING,
                "Orphaned-session reconciliation %s session %s: error_type=%s",
                "left" if refused else "failed for",
                session.id,
                type(exc).__name__,
            )
            try:
                current = await self._session_store.load(session.id)
            except Exception:
                current = None
            return IncompleteSessionRecoveryResult(
                session_id=session.id,
                previous_status=session.status,
                status=session.status if current is None else current.status,
                actions=(IncompleteSessionRecoveryAction.FAILED,),
                message=(
                    f"Orphaned-session reconciliation refused: {exc}"
                    if refused
                    else f"Orphaned-session reconciliation failed: {type(exc).__name__}."
                ),
            )

    async def resume_stopped_closes(
        self, *, inactive_for_seconds: int
    ) -> list[IncompleteSessionRecoveryResult]:
        """Finish closes that failed a session but stopped before closing what is below it.

        The write that ended the session names what the close owes, so the session itself says
        that it isn't finished, whatever became of the sessions below. Completed closes are
        skipped, and the root must satisfy the sweep's inactivity window.
        """

        resumed: set[str] = set()

        async def finish(session: Session) -> IncompleteSessionRecoveryResult | None:
            if session.id in resumed:
                return None
            return await self._resume_stopped_close(
                session, resumed, inactive_for_seconds=inactive_for_seconds
            )

        return await self._sweep_failed(SessionQuery(order_by=SessionOrder.CREATED_AT_ASC), finish)

    async def _resume_stopped_close(
        self, closed: Session, resumed: set[str], *, inactive_for_seconds: int
    ) -> IncompleteSessionRecoveryResult | None:
        """Finish the close of ``closed``, or the one above it that owes it; report a failure.

        ``resumed`` collects the closes that this pass went on with.
        """

        session_id = closed.id
        try:
            own = _close_record(await self._session_store.load_checkpoint(session_id))
            if own is None or not (_owed_below(own) or await self._retained(closed)):
                return None
            root = await self._closed_ancestor(session_id)
            current = await self._session_store.load(session_id)
            if (
                root is None
                or current is None
                or current.instance_id != closed.instance_id
                or current.status is not SessionStatus.FAILED
            ):
                return None
            if root[0] in resumed:
                return None
            session_id, record = root
            resumed.add(session_id)
            owner = await self._session_store.load(session_id)
            if (
                owner is None
                or owner.status is not SessionStatus.FAILED
                or not self._incomplete_recovery.session_is_inactive(
                    owner, inactive_for_seconds=inactive_for_seconds
                )
            ):
                return None
            reason, closed_by = _recorded_close(record)
            result = await self.close(session_id, reason=reason, closed_by=closed_by)
        except _ClosedSessionChildRunning as exc:
            logger.info("Session close not resumed for session %s: a child is running", session_id)
            return _unresumed_close(
                session_id, IncompleteSessionRecoveryAction.SKIPPED_ACTIVE, str(exc)
            )
        except SessionRunFenced:
            # Another process, such as a person repeating the close, holds the
            # session's recovery claim and finishes the close itself.
            logger.info("Session close not resumed for session %s: another owner", session_id)
            return _unresumed_close(
                session_id,
                IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,
                "Another process is finishing the session's close.",
            )
        except Exception as exc:
            logger.warning(
                "Resuming the close of session %s failed: error_type=%s",
                session_id,
                type(exc).__name__,
            )
            return _unresumed_close(
                session_id,
                IncompleteSessionRecoveryAction.FAILED,
                f"Resuming the session's close failed: {type(exc).__name__}.",
            )
        if not _SKIPPED_FOR_AN_OWNER.isdisjoint(result.actions):
            return result
        return result.model_copy(
            update={
                "actions": (IncompleteSessionRecoveryAction.CLOSED, *result.actions),
                "message": "Finished the session's close: closed the child sessions it left open.",
            }
        )

    async def _closed_ancestor(self, session_id: str) -> tuple[str, dict[str, Any]] | None:
        """The topmost session in the closed chain from ``session_id`` up whose close owes more.

        Resuming there also finishes what is closed below it. ``session_id`` itself has
        something left to finish, whatever its record names.
        """

        found: tuple[str, dict[str, Any]] | None = None
        seen: set[str] = set()
        current: str | None = session_id
        while current is not None and current not in seen:
            seen.add(current)
            session = await self._session_store.load(current)
            if session is None or session.status is not SessionStatus.FAILED:
                return found
            record = _close_record(await self._session_store.load_checkpoint(current))
            if record is None:
                return found
            if _owed_below(record) or current == session_id:
                found = (current, record)
            if session.invocation.source is SessionExecutionSource.FORK:
                return found
            current = session.parent_session_id
        return found

    async def abandon_swept(
        self, result: IncompleteSessionRecoveryResult
    ) -> IncompleteSessionRecoveryResult:
        """Abandon one sweep result left on an unknown outcome of finished tasks."""

        if IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT not in result.actions:
            return result
        # The preceding recovery already claimed inactivity and refreshed it.
        return await self._abandon_isolated(
            result.session_id, result.status, inactive_for_seconds=0, prior=result
        )

    async def _abandon_isolated(
        self,
        session_id: str,
        status: SessionStatus,
        *,
        inactive_for_seconds: int,
        prior: IncompleteSessionRecoveryResult | None = None,
    ) -> IncompleteSessionRecoveryResult:
        """Abandon one swept session; a failure is reported, not raised.

        A later sweep revisits the session, so one failure cannot strand the
        allocations of the sessions after it.
        """

        try:
            if prior is not None:
                pending_round = _abandonable_tool_round(
                    await self._session_store.load_checkpoint(session_id)
                )
                if not await self.tasks_are_terminal(
                    session_id,
                    require_task=True,
                    task_id=None if pending_round is None else pending_round[2],
                ):
                    return prior
            return await self.abandon(
                session_id,
                reason="abandoned_session_recovered",
                metadata={},
                inactive_for_seconds=inactive_for_seconds,
                prior=prior,
            )
        except Exception as exc:
            logger.warning(
                "Session abandonment failed for session %s: error_type=%s",
                session_id,
                type(exc).__name__,
            )
            failed = IncompleteSessionRecoveryResult(
                session_id=session_id,
                previous_status=status,
                status=status,
                actions=(IncompleteSessionRecoveryAction.FAILED,),
                message=f"Session abandonment failed: {type(exc).__name__}.",
            )
            return failed if prior is None else _merged_recovery_results([prior, failed])

    async def abandon_retained(
        self, *, inactive_for_seconds: int
    ) -> list[IncompleteSessionRecoveryResult]:
        """Revisit sessions an earlier sweep or abandonment left unfinished.

        Selects interrupted sessions held by an unknown tool outcome whose
        tasks have since become terminal, and failed abandoned sessions whose
        terminal evidence or environment cleanup did not finish.
        """

        async def finish(session: Session) -> IncompleteSessionRecoveryResult | None:
            try:
                if not await self._retained(session):
                    return None
            except Exception as exc:
                logger.warning(
                    "Abandonment inspection failed for session %s: error_type=%s",
                    session.id,
                    type(exc).__name__,
                )
                return None
            return await self._abandon_isolated(
                session.id, session.status, inactive_for_seconds=inactive_for_seconds
            )

        query = SessionQuery(
            status=SessionStatus.INTERRUPTED,
            inactive_for_seconds=inactive_for_seconds,
            order_by=SessionOrder.CREATED_AT_ASC,
            limit=1000,
        )
        results: list[IncompleteSessionRecoveryResult] = []
        cursor: str | None = None
        while True:
            page_query = query.model_copy(update={"cursor": cursor})
            page = (
                await self._session_store._list_interrupted_sessions_with_unresolved_tool_effects(
                    page_query
                )
            )
            if page is None:
                page = await self._session_store.list_sessions(page_query)
            for session in page.sessions:
                result = await finish(session)
                if result is not None:
                    results.append(result)
            if page.next_cursor is None or page.next_cursor == cursor:
                break
            cursor = page.next_cursor
        return results + await self._sweep_failed(query, finish)

    async def _retained(self, session: Session) -> bool:
        checkpoint = await self._session_store.load_checkpoint(session.id)
        if session.status is SessionStatus.FAILED:
            record = abandoned_session_from_checkpoint(checkpoint)
            if record is None:
                return False
            assert checkpoint is not None
            if PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY in checkpoint:
                return True
            if taken_calls(checkpoint):
                return True
            if await _closed_subagent_calls.subagent_calls_to_settle(
                store=self._session_store,
                session=session,
                record=record,
                superseded=self.superseded,
            ):
                return True
            lost_files = lost_run_owes_files(session.status, checkpoint)
            if (lost_files or checkpoint.get("environment_factory_reconnect")) and not (
                await self._environment_unregistered(session.id)
            ):
                if lost_files:
                    return True
                # Where the environment isn't registered, nothing here can release the
                # binding; recovery where it is does.
                active_profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
                if active_profile is not None and (
                    await self._environment_lifecycle.prepare_terminal_binding_finalization(
                        session=session,
                        execution_profile=active_profile.profile,
                        registered_environment=self._resolve_registered_environment(
                            session.environment_name
                        ),
                    )
                    is not None
                ):
                    return True
            if await self._has_unreleased_invocation(session, checkpoint):
                return True
            if await self._has_open_interaction(session.id):
                return True
            if abandoned_after_failure(record):
                # Its terminal evidence is the failure it had before it was abandoned.
                return False
            failures = await self._session_store.query_events(
                EventQuery(
                    session_id=session.id,
                    event_type=EventType.SESSION_FAILED,
                    order_by=EventOrder.SEQUENCE_DESC,
                    limit=1,
                )
            )
            if not failures:
                return not await ended_before_pruning(self._session_store, session, checkpoint)
            return failures[0].event.payload.get("error_type") != "SessionAbandoned"
        pending_round = _abandonable_tool_round(checkpoint)
        if pending_round is None:
            return False
        tool_round_id, tool_calls, task_id = pending_round
        if not await self.tasks_are_terminal(session.id, require_task=True, task_id=task_id):
            return False
        effects = ToolEffectStateOwner(self._session_store)
        for tool_call_id in tool_calls:
            record = await effects.resolve_call(
                session,
                tool_round_id=tool_round_id,
                tool_call_id=tool_call_id,
            )
            if record is not None and record.state in {"executing", "outcome_unknown"}:
                return True
        return False

    async def tasks_are_terminal(
        self, session_id: str, *, require_task: bool = False, task_id: str | None = None
    ) -> bool:
        """Whether every task of the session is terminal, optionally requiring one.

        ``task_id`` names a task the session's durable state is attached to;
        without a task store its status cannot be verified.
        """

        if self._task_store is None:
            if task_id is not None:
                raise SessionStatusConflict(
                    "Abandoning a session attached to a task requires its task store."
                )
            return not require_task
        found = False
        if task_id is not None:
            task = await self._task_store.load_task(task_id)
            if task is not None:
                if task.status not in _TERMINAL_TASK_STATUSES:
                    return False
                # A restart detaches its task from this session, so the query
                # below no longer finds it; the attached task still counts.
                found = True
        offset = 0
        while True:
            page = await self._task_store.list_tasks(
                TaskQuery(
                    session_id=session_id,
                    limit=1000,
                    offset=offset,
                    order_by=TaskOrder.CREATED_AT_ASC,
                )
            )
            for task in page:
                if task.status not in _TERMINAL_TASK_STATUSES:
                    return False
                found = True
            if len(page) < 1000:
                return found or not require_task
            offset += len(page)
