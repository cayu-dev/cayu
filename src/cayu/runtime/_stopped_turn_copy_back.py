"""Record a copy-back that finished without its ordinary completion event.

A stop that waits behind a closed turn copies the turn's work back before it is published.
Recovery learns from ``environment.binding.finalize_completed`` that the copy is done. A
retry, an aborted setup and a resumed disposal finish it without emitting that event.

An ordinary finalization also stores a ``released`` transition, and the two answer different
questions. The completion event says that the files are back, so nobody copies them again.
The transition says that the environment is gone, so nobody reconnects it to finalize it.
``record_finished_copy_back`` stores both for the ways that emit neither.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from uuid import NAMESPACE_URL, uuid5

from cayu.environments.factory import EnvironmentFactoryReleaseAction
from cayu.environments.lifecycle import EnvironmentLifecycleTransitionOutcome
from cayu.events import (
    Event,
    EventType,
    event_with_runtime_generated_id,
    event_with_runtime_payload_authority,
)
from cayu.execution_profiles import ExecutionProfileIdentity, event_with_execution_profile_authority
from cayu.runtime._completed_producer_turn import CompletedProducerTurn
from cayu.runtime._copy_back_claim import own_marker
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.sessions._completion_finalization import (
    COPY_BACK_ENDED_KEY,
    TURN_COMPLETED_KEY,
    marker_bind_id,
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

if TYPE_CHECKING:
    from cayu.runtime._environment_lifecycle import EnvironmentLifecycle, _ActiveEnvironmentSetup
    from cayu.runtime._invocation_lifecycle import InvocationContext
    from cayu.runtime._runtime_records import RegisteredEnvironment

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


class TurnBeforeStop(CompletedProducerTurn):
    """The completed turn that an aborted setup copies back for, if a stop waits behind it.

    The finalization reads it, and only for a binding that has such a turn's work. If that
    read fails or is cancelled, nothing was finalized: the environment keeps the work, and
    its marker leaves the copy-back to recovery.
    """

    def __init__(self, store: SessionStore, session_id: str) -> None:
        super().__init__(store, Event(type=EventType.SESSION_INTERRUPTED, session_id=session_id))

    async def _read(self) -> bool:
        stopping = await close_before_stop(self._store, self._event.session_id)
        return stopping is not None and stopping[1].event.type is EventType.INTERACTION_COMPLETED


def owed_generation(owner: Any, marker: dict[str, Any] | None) -> str | None:
    """The generation that names ``owner``'s copy-back: its marker's, or else its binding's."""

    if marker is not None:
        return marker["binding_generation_id"]
    return owner.registered_environment.binding_generation_id


def owes_completed_copy_back(
    marker: dict[str, Any] | None,
    registered_environment: RegisteredEnvironment,
) -> bool:
    """Whether a completed turn still owes the copy-back of exactly this binding."""

    return (
        marker is not None
        and marker["outcome"] == "completed"
        and marker_bind_id(marker) == registered_environment.bind_id
    )


def owes_failed_finalization(
    marker: dict[str, Any] | None, registered_environment: RegisteredEnvironment
) -> bool:
    """Whether a failed run recorded that exactly this binding is still to finalize."""

    return (
        marker is not None
        and marker["outcome"] == "failed"
        and marker_bind_id(marker) == registered_environment.bind_id
    )


def copied_back_outcome(marker: dict[str, Any]) -> str:
    """The outcome that a completion event of the copy-back that ``marker`` owes names.

    Queued messages end a completed turn's session, and its marker, ``interrupted``.
    """

    return "completed" if marker.get(TURN_COMPLETED_KEY) is True else marker["outcome"]


async def copy_back_is_done(store: SessionStore, session_id: str, marker: dict[str, Any]) -> bool:
    """Whether this copy-back is recorded as finished, so that only its marker can be left.

    Its files may have changed in the source since, so it must not run again. Every
    turn, and every recovery of a copy-back, records its bind before it finalizes, so a
    completed finalization that no bind followed is this marker's. It names the marker's
    generation, or that of the newest bind: a recovery binds a static environment under
    its own. A marker that is kept only for its task says so itself.
    """

    if COPY_BACK_ENDED_KEY in marker:
        return True
    latest = await latest_binding_event(
        store,
        session_id,
        marker["environment_name"],
        EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED,
    )
    if latest is None or latest.type is not EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED:
        return False
    generation = latest.payload.get("binding_generation_id")
    if generation is None or generation == marker["binding_generation_id"]:
        return generation is not None
    bound = await store.query_events(
        EventQuery(
            session_id=session_id,
            environment_name=marker["environment_name"],
            event_types=(EventType.ENVIRONMENT_BINDING_COMPLETED,),
            order_by=EventOrder.SEQUENCE_DESC,
            limit=1,
        )
    )
    return bool(bound) and bound[0].event.payload.get("binding_generation_id") == generation


async def latest_binding_event(
    store: SessionStore, session_id: str, environment_name: str, *ended: EventType
) -> Event | None:
    """The newest record of a bind, or of a finalization that ``ended``."""

    latest = await store.query_events(
        EventQuery(
            session_id=session_id,
            environment_name=environment_name,
            event_types=(EventType.ENVIRONMENT_BINDING_STARTED, *ended),
            order_by=EventOrder.SEQUENCE_DESC,
            limit=1,
        )
    )
    return latest[0].event if latest else None


async def record_stopped_turn_copy_back(
    store: SessionStore,
    writer: RuntimeEventWriter,
    *,
    session_id: str,
    binding_generation_id: str,
    execution_profile: ExecutionProfileIdentity | None,
    outcome: str,
) -> None:
    """Store the completion event once if the session is still stopping after a closed turn.

    Any other session keeps its history as it is. ``binding_generation_id`` is the one that
    the owed copy-back names, so that recovery finds this event for it.
    ``outcome`` is the one it was copied back for.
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
                        "outcome": outcome,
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


async def record_finished_copy_back(
    lifecycle: EnvironmentLifecycle,
    session_id: str,
    *,
    binding_generation_id: str,
    outcome: str,
    registered_environment: RegisteredEnvironment,
    invocation_context: InvocationContext | None,
    execution_profile: ExecutionProfileIdentity | None,
    released: bool,
    required: bool = True,
) -> None:
    """Record a copy-back that emitted no event of its own, before its marker is cleared.

    ``released`` says that it also gave the environment up, as for a completed session, whose
    allocation only the next turn retires. The completion event comes first, because storing it
    again changes nothing. ``required`` says that the session was stopping after a closed turn
    when the copy-back began. A failure to store that event for any other session must not keep
    the marker of a finished copy-back.
    """

    try:
        await record_stopped_turn_copy_back(
            lifecycle._session_store,
            lifecycle._event_writer,
            session_id=session_id,
            binding_generation_id=binding_generation_id,
            execution_profile=execution_profile,
            outcome=outcome,
        )
    except Exception as error:
        if required:
            raise
        logger.warning(
            "Session %s: could not check whether its copy-back needs a record (%s).",
            session_id,
            type(error).__name__,
        )
    if released:
        await lifecycle._emit_release_transition(
            session_id=session_id,
            agent_name=(
                None
                if invocation_context is None
                else invocation_context.registered_agent.spec.name
            ),
            registered_environment=replace(
                registered_environment, binding_generation_id=binding_generation_id
            ),
            execution_profile=execution_profile,
            events=[],
            action=EnvironmentFactoryReleaseAction.DISCARD,
            outcome=EnvironmentLifecycleTransitionOutcome.RELEASED,
            retained=False,
            ownership="binding",
        )


async def record_retried_copy_back(
    lifecycle: EnvironmentLifecycle,
    session_id: str,
    owner: _ActiveEnvironmentSetup,
    invocation_context: InvocationContext | None,
    required: bool,
) -> None:
    """Record what a retry of ``owner`` copied back, if anything, before it clears its marker."""

    if owner.unrecorded_copy_back is None:
        return
    marker, turn = owner.pending_completion_marker_clear, owner.completed_turn
    completed = marker is not None and marker["outcome"] == "completed"
    saved = turn is not None and bool(turn.saved_payload())
    await record_finished_copy_back(
        lifecycle,
        session_id,
        binding_generation_id=owner.unrecorded_copy_back,
        outcome="completed" if completed or saved else "interrupted",
        registered_environment=owner.registered_environment,
        invocation_context=invocation_context,
        execution_profile=owner.execution_profile,
        released=(
            # Any other outcome parks the environment for its next authority.
            owner.cleanup_retry_outcome in ("completed", "interrupted")
            and not owner.registered_environment.preserve_factory_allocation
            and owes_completed_copy_back(marker, owner.registered_environment)
        ),
        required=required,
    )
    owner.unrecorded_copy_back = None
    owner.copy_back_claim.abort_recorded = True


async def record_aborted_setup_copy_back(
    lifecycle: EnvironmentLifecycle,
    session_id: str,
    owner: _ActiveEnvironmentSetup,
    invocation_context: InvocationContext | None,
) -> None:
    """Record what the abort of ``owner``'s setup copied back. A failure must not stop its cleanup."""

    if owner.copy_back_claim.settled:
        return  # Whoever settled it records it.
    environment = owner.registered_environment
    try:
        # A later run of the session may have stored one of its own.
        marker = own_marker(
            pending_completion_finalization_from_checkpoint(
                await lifecycle._session_store.load_checkpoint(session_id)
            ),
            owner,
        )
        # An abort finalizes as for a completed session only the binding that the marker names.
        completed = (
            owes_completed_copy_back(marker, environment)
            and not environment.preserve_factory_allocation
        )
        turn = owner.completed_turn
        saved = completed or (turn is not None and bool(turn.saved_payload()))
        if not saved and (
            (turn is not None and await turn.resolve())
            or (marker is not None and copied_back_outcome(marker) == "completed")
        ):
            return  # It did not save that turn; recovery does.
        failed = owes_failed_finalization(marker, environment)
        binding_generation_id = owed_generation(owner, marker)
        if binding_generation_id is not None:
            await record_finished_copy_back(
                lifecycle,
                session_id,
                binding_generation_id=binding_generation_id,
                outcome="completed" if saved else "interrupted",
                registered_environment=environment,
                invocation_context=invocation_context,
                execution_profile=owner.execution_profile,
                released=completed or (failed and not environment.preserve_factory_allocation),
            )
        if failed:
            assert marker is not None
            await lifecycle.clear_completion_finalization(
                session_id=session_id, expected_marker=marker
            )
        owner.copy_back_claim.abort_recorded = True
    except Exception as error:
        logger.warning(
            "Session %s: the copy-back of its aborted setup could not be recorded (%s).",
            session_id,
            type(error).__name__,
        )
