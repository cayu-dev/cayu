"""Whether a stopped session ended by itself, so that its work may be started again.

``run_once(attempts=N)`` asks this before it starts another attempt. The answer is yes
only for the endings listed here, and only for a session that received nothing but its
request; anything else, a kind of ending or event added later included, is no.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from cayu.events import Event, EventType
from cayu.runtime._abandoned_session_recovery import ORPHAN_RECONCILED_FIELD
from cayu.runtime._held_tool_call_stop import TAKEN_CHECKPOINT_KEY, TakenRounds
from cayu.runtime._session_abandonment import (
    abandoned_session_from_checkpoint,
    abandoned_session_record,
    held_work,
)
from cayu.runtime._shared_allocation_records import SHARED_ALLOCATIONS_CHECKPOINT_KEY
from cayu.runtime._tool_effect_state import _TERMINAL, ToolEffectStateOwner
from cayu.runtime.provider_operations import (
    ProviderOperationEvidenceError,
    ProviderOperationInspectionStatus,
    inspect_provider_operation,
)
from cayu.sessions._abandonment_checkpoint import (
    ABANDONED_SESSION_CHECKPOINT_KEY,
    SessionPosition,
    next_session_of,
)
from cayu.sessions._environment_evidence import SessionEnvironmentEvidence, evidence_from_events
from cayu.sessions._page_reads import MAX_PAGE_READ_SESSIONS
from cayu.sessions._pending_tool_round import PENDING_TOOL_ROUND_CHECKPOINT_KEY
from cayu.sessions._pending_tool_round_reader import pending_tool_round_from_checkpoint
from cayu.sessions._terminal_evidence import (
    _INTERRUPTION_TYPE_LIMIT_REACHED,
    _INTERRUPTION_TYPE_RUNTIME_INTERRUPTED,
    TERMINAL_EVENT_TYPES,
)
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.store import SessionStore

if TYPE_CHECKING:
    from cayu.applications import CayuApp

# Held work that is read below: the abandonment, and a round whose effects are all known.
_READ_BELOW = frozenset({ABANDONED_SESSION_CHECKPOINT_KEY, PENDING_TOOL_ROUND_CHECKPOINT_KEY})
# Events that say that something other than the request reached the session, or that it was
# created by something else. A test holds the decision for every ``EventType``; one that
# isn't in the enum (an application's own, a newer worker's) counts as such an input too.
INPUT_EVENT_TYPES = frozenset(
    {
        EventType.EXECUTION_SNAPSHOT_UPDATED,
        EventType.INTERACTION_RESUMED,
        EventType.RECOVERY_PLAN_ITEM_EXECUTED,
        EventType.SERVER_MUTATION_ACCEPTED,
        EventType.SESSION_DELEGATED_ACTION_UPDATED,
        EventType.SESSION_EXPORT_PUBLISHED,
        EventType.SESSION_EXPORT_RELEASED,
        EventType.SESSION_EXPORT_RETIRED,
        EventType.SESSION_FORKED,
        EventType.SESSION_MESSAGE_DELIVERED,
        EventType.SESSION_MESSAGE_EXPIRED,
        EventType.SESSION_MESSAGE_QUARANTINED,
        EventType.SESSION_MESSAGE_QUEUED,
        EventType.SESSION_MESSAGE_STALE,
        EventType.SESSION_MESSAGE_WITHDRAWN,
        EventType.SESSION_MODEL_SWITCHED,
        EventType.SESSION_RESUMED,
        EventType.TASK_COMPLETION_RESULT_RESOLVED,
        EventType.TOOL_CALL_APPROVAL_DENIED,
        EventType.TOOL_CALL_APPROVAL_EXPIRED,
        EventType.TOOL_CALL_APPROVED,
        EventType.TOOL_EFFECT_RECEIPT_VALIDATED,
        EventType.TOOL_EFFECT_RECONCILIATION_CONFLICT,
        EventType.TOOL_EFFECT_RECONCILIATION_OBSERVED,
        EventType.TOOL_EFFECT_RECONCILIATION_STARTED,
    }
)
_OWN_EVENT_TYPES = frozenset(EventType) - INPUT_EVENT_TYPES
_ENDED_REQUESTS = frozenset(
    {
        # It ended with its connection.
        ProviderOperationInspectionStatus.SYNCHRONOUS,
        # Its answer is stored.
        ProviderOperationInspectionStatus.PROVIDER_OPERATION_RECONCILED,
    }
)


async def ended_by_itself(
    app: CayuApp, session: Session, events: Sequence[Event], next_session_id: str
) -> bool:
    """Whether ``session`` ended by itself, received only its request and left nothing open.

    ``events`` are all it has. The reads are separate, so ``close_for_next`` checks in its
    own write that the session didn't move meanwhile.
    """

    store = app.session_store
    checkpoint = await store.load_checkpoint(session.id) or {}
    record = abandoned_session_from_checkpoint(checkpoint)
    following = next_session_of(record)
    if following is not None:
        # Decided before: by a caller that may have stopped right after, or by a rollover,
        # whose successor does the work.
        return following == next_session_id
    ending = next(event for event in reversed(events) if event.type in TERMINAL_EVENT_TYPES)
    if record is not None:
        if not _lost_its_worker(record):
            return False
    elif not (_stopped_by_itself(ending) or _recorded_its_own_failure(session, ending)):
        return False
    return (
        _received_only_its_request(events)
        and held_work(checkpoint) <= _READ_BELOW
        and _its_environments_are_gone(checkpoint, events)
        and await _tool_effects_are_known(store, session, checkpoint)
        and await model_request_ended(store, session)
        # Queued work of the session's own: a dispatched resume, a wake, a subagent's task.
        and await app._session_abandonment.tasks_are_terminal(session.id)
        and await _descendants_completed(app, session)
    )


async def close_for_next(
    app: CayuApp, session: Session, last_event_sequence: int, next_session_id: str
) -> bool:
    """Close ``session`` for good in favour of the next one, unless it moved since it was read.

    Nobody is asked any more for a held call of a round it kept, before the next one starts.
    """

    store = app.session_store
    record = superseded_record(app, next_session_id)
    if unasked := await TakenRounds(store, session.id).look():
        record[TAKEN_CHECKPOINT_KEY] = unasked
    closed = await store.close_ended_session(
        session.id, position=SessionPosition.of(session, last_event_sequence), record=record
    )
    if closed:
        # Also when it was closed before, by a process that may have been lost right then.
        await app._tool_invocation.held_calls.withdraw_taken(session.id)
    return closed


def superseded_record(app: CayuApp, next_session_id: str | None = None) -> dict[str, Any]:
    """The record of a session whose work goes on in another.

    A rollover leaves the name out: the write that creates the successor adds it.
    """

    return abandoned_session_record(
        reason="superseded",
        metadata={},
        tool_round={},
        unknown_tool_calls=[],
        # Its own ending stays its last event; nothing is owed.
        after_failure={"abandoned_at": app._clock().isoformat()},
        next_session_id=next_session_id,
    )


def _received_only_its_request(events: Sequence[Event]) -> bool:
    return (
        sum(event.type == EventType.INTERACTION_STARTED for event in events) == 1
        and {event.type for event in events} <= _OWN_EVENT_TYPES
    )


def _its_environments_are_gone(checkpoint: dict[str, Any], events: Sequence[Event]) -> bool:
    return environments_are_gone(checkpoint, evidence_from_events("", events))


def environments_are_gone(checkpoint: dict[str, Any], evidence: SessionEnvironmentEvidence) -> bool:
    """Every sandbox a factory made for the session has its removal on record.

    A superseded session can't be resumed or closed, so nothing would free what it still
    holds. The record (``_environment_allocation_records``) covers what its own factory
    allocates recoverably. A sandbox shared by several sessions, a brokered one and one
    from a factory without that support have no ending there, so they count as kept. An
    environment that the application registered as it is belongs to the application.

    A start that no allocation answers for can't say whether it made something, however it
    ended, so it counts as kept too.
    """

    if SHARED_ALLOCATIONS_CHECKPOINT_KEY in checkpoint:
        # It owns a sandbox that maybe only a session below it was given. The key goes with
        # the last of them.
        return False
    return all(allocation.disposal != "unknown" for allocation in evidence.allocations)


def _lost_its_worker(record: dict[str, Any]) -> bool:
    """An orphan settled without its environment (``_abandon_claimed_orphan``).

    Only that writes ``stop_requested``, for a person's ``close_session`` with ``closed``. A
    record without the field, from an older release, can't say.
    """

    return (
        record.get("stop_requested") is False
        and "closed" not in record
        and not record["unknown_tool_calls"]
    )


def _stopped_by_itself(ending: Event) -> bool:
    payload = ending.payload
    if (
        ending.type != EventType.SESSION_INTERRUPTED
        or payload.get("manual_recovery_required") is True
        # Written later for an ending whose own event was lost: it can't say.
        or payload.get("terminal_evidence_repaired") is True
    ):
        return False
    kind = payload.get("interruption_type")
    if kind == _INTERRUPTION_TYPE_LIMIT_REACHED:
        return True  # A run limit or the execution deadline.
    # ``runtime_interrupted`` also covers a stop policy's own decision, a failed manual
    # recovery and repaired evidence, so its writer's mark decides. The ``reason`` doesn't:
    # whoever recovers a session, or writes a stop policy, may give any.
    return kind == _INTERRUPTION_TYPE_RUNTIME_INTERRUPTED and (
        # The run's caller or task was cancelled, or its process shut down
        # (``finalize_abandoned_session_run``).
        payload.get("abandoned") is True
        # Its worker was lost (``CayuApp.reconcile_orphaned_sessions``).
        or payload.get(ORPHAN_RECONCILED_FIELD) is True
    )


def _recorded_its_own_failure(session: Session, ending: Event) -> bool:
    """A failure the run raised: only its own publication binds evidence to the session."""

    payload = ending.payload
    evidence = payload.get("failure_evidence")
    return (
        ending.type == EventType.SESSION_FAILED
        and type(evidence) is dict
        and evidence.get("session_id") == session.id
        and payload.get("manual_recovery_required") is not True
        # A stream deadline cut a request whose outcome the runtime calls unknown.
        and payload.get("provider_effect_outcome") != "unknown"
    )


async def _tool_effects_are_known(
    store: SessionStore, session: Session, checkpoint: dict[str, Any]
) -> bool:
    """Every external call of a round the session still holds has a recorded outcome.

    An external call has an effect record before it is dispatched, so a call without one
    is safe to repeat or never started.
    """

    held = pending_tool_round_from_checkpoint(checkpoint)
    if held is None:
        return True
    effects = ToolEffectStateOwner(store)
    for call in held.tool_calls:
        effect = await effects.resolve_call(
            session, tool_round_id=held.tool_round_id, tool_call_id=call.tool_call_id
        )
        if effect is not None and effect.state not in _TERMINAL:
            return False
    return True


async def model_request_ended(store: SessionStore, session: Session) -> bool:
    """The latest model request can't still be running at its provider.

    One in the background goes on without its worker, and a resume can still collect it. A
    ``failed`` cancellation or recovery is no end: the provider may not have said so.
    """

    try:
        operation = await inspect_provider_operation(store, session.id)
    except ProviderOperationEvidenceError:
        return False
    return operation.status in _ENDED_REQUESTS


async def _descendants_completed(app: CayuApp, session: Session) -> bool:
    """No child session still runs, waits, or ended with something of its own open."""

    below = await app.session_descendant_ids(session.id)
    if below is None:
        return False
    for start in range(0, len(below), MAX_PAGE_READ_SESSIONS):
        page = below[start : start + MAX_PAGE_READ_SESSIONS]
        children = await app.session_store.load_sessions(page)
        if any(child.status is not SessionStatus.COMPLETED for child in children.values()):
            return False
    return True
