"""Record a copy-back that finished without its ordinary completion event.

A stop that waits behind a closed turn copies the turn's work back before it is published.
Recovery learns from ``environment.binding.finalize_completed`` that the copy is done. A
retry, an aborted setup and a resumed disposal finish it without emitting that event.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from cayu.events import (
    Event,
    EventType,
    event_with_runtime_generated_id,
    event_with_runtime_payload_authority,
)
from cayu.execution_profiles import ExecutionProfileIdentity, event_with_execution_profile_authority
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.sessions._completion_finalization import (
    TURN_COMPLETED_KEY,
    pending_completion_finalization_from_checkpoint,
)
from cayu.sessions._invocation_terminal_decision import (
    invocation_terminal_decision_from_checkpoint,
    settled_invocation_terminal_decision_from_checkpoint,
)
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.interactions import (
    INTERACTION_LIFECYCLE_EVENT_TYPES,
    INTERACTION_TERMINAL_EVENT_TYPES,
)
from cayu.sessions.records import EventRecord, Session, SessionStatus
from cayu.sessions.store import SessionStore

logger = logging.getLogger(__name__)


async def close_before_stop(
    store: SessionStore, session_id: str
) -> tuple[Session, EventRecord] | None:
    """The session and the event that closed its turn before its unfinished stop, if any."""

    session = await store.load(session_id)
    if session is None or session.status is not SessionStatus.INTERRUPTING:
        return None
    latest = await store.query_events(
        EventQuery(
            session_id=session_id,
            event_types=INTERACTION_LIFECYCLE_EVENT_TYPES,
            order_by=EventOrder.SEQUENCE_DESC,
            limit=1,
        )
    )
    if not latest or latest[0].event.type not in INTERACTION_TERMINAL_EVENT_TYPES:
        return None
    checkpoint = await store.load_checkpoint(session_id)
    decision = invocation_terminal_decision_from_checkpoint(
        checkpoint
    ) or settled_invocation_terminal_decision_from_checkpoint(checkpoint)
    if decision is not None and decision.interaction_event_id == latest[0].event.id:
        return None  # The stop itself closed that turn.
    return session, latest[0]


async def is_stopping(store: SessionStore, session_id: str) -> bool:
    """Whether the session waits behind a closed turn, so that its copy-back needs a record."""

    return await close_before_stop(store, session_id) is not None


def owed_generation(owner: Any, marker: dict[str, Any] | None) -> str | None:
    """The generation that names ``owner``'s copy-back: its marker's, or else its binding's."""

    if marker is not None:
        return marker["binding_generation_id"]
    return owner.registered_environment.binding_generation_id


async def record_stopped_turn_copy_back(
    store: SessionStore,
    writer: RuntimeEventWriter,
    *,
    session_id: str,
    binding_generation_id: str,
    execution_profile: ExecutionProfileIdentity | None,
    saved_completed_turn: bool = False,
) -> None:
    """Store the completion event once if the session is still stopping after a closed turn.

    Any other session keeps its history as it is. ``binding_generation_id`` is the one that
    the owed copy-back names, so that recovery finds this event for it.
    ``saved_completed_turn`` says that it saved a producer's completed turn.
    """

    stopping = await close_before_stop(store, session_id)
    if stopping is None:
        return
    session, closed = stopping
    recorded = await store.query_events(
        EventQuery(
            session_id=session_id,
            event_types=(EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED,),
            after_sequence=closed.sequence,
            limit=5000,
        )
    )
    if any(
        record.event.payload.get("binding_generation_id") == binding_generation_id
        for record in recorded
    ):
        return
    event = event_with_runtime_payload_authority(
        event_with_execution_profile_authority(
            event_with_runtime_generated_id(
                Event(
                    id=str(
                        uuid5(
                            NAMESPACE_URL,
                            f"cayu:stopped-turn-copy-back\0{session.instance_id}\0{closed.event.id}"
                            f"\0{binding_generation_id}",
                        )
                    ),
                    type=EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED,
                    session_id=session_id,
                    agent_name=session.agent_name,
                    environment_name=session.environment_name,
                    payload={
                        "binding_generation_id": binding_generation_id,
                        "outcome": "completed" if saved_completed_turn else "interrupted",
                        "terminal_outcome": "interrupted",
                    },
                )
            ),
            execution_profile,
        ),
        "binding_generation_id",
    )
    try:
        persisted = await writer.persist(event)
    except Exception:
        # The write may have committed without its acknowledgement.
        if not await writer.is_persisted(event):
            raise
        persisted = event
    await writer.fan_out_persisted([persisted])


async def record_retried_copy_back(
    store: SessionStore,
    writer: RuntimeEventWriter,
    session_id: str,
    owner: Any,
    required: bool,
) -> None:
    """Record what a retry of ``owner`` copied back, if anything, before it clears its marker.

    ``required`` says that the session was stopping after a closed turn when the retry
    began. A failure for any other session must not keep the marker of a finished copy-back.
    """

    if owner.unrecorded_copy_back is None:
        return
    turn = owner.completed_turn
    try:
        await record_stopped_turn_copy_back(
            store,
            writer,
            session_id=session_id,
            binding_generation_id=owner.unrecorded_copy_back,
            execution_profile=owner.execution_profile,
            saved_completed_turn=turn is not None and bool(turn.saved_payload()),
        )
    except Exception as error:
        if required:
            raise
        logger.warning(
            "Session %s: could not check whether its copy-back needs a record (%s).",
            session_id,
            type(error).__name__,
        )
    owner.unrecorded_copy_back = None


async def record_aborted_setup_copy_back(
    store: SessionStore, writer: RuntimeEventWriter, session_id: str, owner: Any
) -> None:
    """Record what the abort of ``owner``'s setup copied back. A failure must not stop its cleanup."""

    try:
        marker = pending_completion_finalization_from_checkpoint(
            await store.load_checkpoint(session_id)
        )
        if marker is not None and marker.get(TURN_COMPLETED_KEY) is True:
            return  # An abort does not save a producer's completed turn; recovery does.
        binding_generation_id = owed_generation(owner, marker)
        if binding_generation_id is not None:
            await record_stopped_turn_copy_back(
                store,
                writer,
                session_id=session_id,
                binding_generation_id=binding_generation_id,
                execution_profile=owner.execution_profile,
            )
    except Exception as error:
        logger.warning(
            "Session %s: the copy-back of its aborted setup could not be recorded (%s).",
            session_id,
            type(error).__name__,
        )
