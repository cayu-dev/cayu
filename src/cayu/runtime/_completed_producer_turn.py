"""A turn that completed although its session ends ``interrupted``.

A producer's session can only end so while input is queued behind its answer, and an
operator can stop any session after its turn. The environment follows that outcome.
The turn itself completed, so its edits are copied
back as for a completed session. Once a binding has done that, the finalization event
names both: ``outcome`` is ``completed`` and ``terminal_outcome`` is ``interrupted``.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from typing import Any

from cayu.environments._completed_turn_copy_back import (
    CompletedTurnCopyBack,
    completed_turn_copy_back,
)
from cayu.environments.bindings import BoundWorkspace, WorkspaceBinding
from cayu.events import Event, EventType
from cayu.sessions._checkpoint_preservation import _invocation_lifecycle_authority_read_scope
from cayu.sessions._completion_finalization import (
    COPY_BACK_ENDED_KEY,
    TURN_COMPLETED_KEY,
    pending_completion_finalization_from_checkpoint,
)
from cayu.sessions._terminal_evidence import (
    _INTERRUPTION_TYPE_LIMIT_REACHED,
    _INTERRUPTION_TYPE_OPERATOR_REQUESTED,
    _INTERRUPTION_TYPE_RUNTIME_INTERRUPTED,
    INTERRUPTION_REASON_PRODUCER_COMPLETED,
)
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.interactions import INTERACTION_LIFECYCLE_EVENT_TYPES
from cayu.sessions.records import EventRecord
from cayu.sessions.store import SessionStore

#: What can first tell how the save of a completed turn's workspace ended. Recovery
#: that can't reconnect the workspace reports a failed factory or binding.
WORKSPACE_SAVE_EVENT_TYPES = (
    EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED,
    EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED,
    EventType.ENVIRONMENT_FACTORY_FAILED,
    EventType.ENVIRONMENT_BINDING_FAILED,
    EventType.SESSION_INTERRUPTED,
)


class CompletedProducerTurn:
    """Whether a terminal event ends only a completed producer turn, and its copy-back.

    ``resolve`` can fail with the store. Its owner calls it where a failure keeps the
    workspace for a retry, and the retry then asks again.
    """

    def __init__(self, store: SessionStore, event: Event) -> None:
        self._store = store
        self._event = event
        self._recovering = event.payload.get("completion_finalization_recovery") is True
        self._completed: bool | None = None
        self._copy_back = CompletedTurnCopyBack()

    async def resolve(self) -> bool:
        if self._completed is None:
            self._completed = await self._read()
        return self._completed

    async def _read(self) -> bool:
        if self._event.type != EventType.SESSION_INTERRUPTED:
            return False
        if not self._recovering and _stopped_by_an_operator(self._event.payload):
            # A stop does not take back a turn that had completed, a producer's or any other.
            return await _latest_turn_completed(self._store, self._event.session_id)
        if not (self._recovering or _only_queued_input_interrupts(self._event.payload)):
            return False
        with _invocation_lifecycle_authority_read_scope():
            checkpoint = await self._store.load_checkpoint(self._event.session_id)
        if self._recovering:
            marker = pending_completion_finalization_from_checkpoint(checkpoint)
            return marker is not None and marker.get(TURN_COMPLETED_KEY) is True
        return await _producer_turn_completed(self._store, self._event.session_id, checkpoint)

    async def copy_back(self) -> CompletedTurnCopyBack | None:
        return self._copy_back if await self.resolve() else None

    def saved_payload(self) -> dict[str, str]:
        """What a finalization event says if a binding settled this turn's workspace."""
        if not self._copy_back.saved:
            return {}
        return {"outcome": "completed", "terminal_outcome": "interrupted"}


@contextlib.asynccontextmanager
async def copying_back(
    turn: CompletedProducerTurn | None, binding: WorkspaceBinding, bound: BoundWorkspace
) -> AsyncIterator[None]:
    """Finalize ``binding`` inside, so that it copies back what ``turn`` completed.

    The turn is read only for a binding whose save a completed session waits for. No
    other one copies back, and its cleanup must not depend on the store.
    """
    waits = turn is not None and binding._completion_requires_successful_finalization(bound)
    token = completed_turn_copy_back.set(
        await turn.copy_back() if turn is not None and waits else None
    )
    try:
        yield
    finally:
        completed_turn_copy_back.reset(token)


def _names_queued_input(payload: dict[str, Any]) -> bool:
    # An operator's free-form reason can be the same text, but never with this type.
    return (
        payload.get("interruption_type") == _INTERRUPTION_TYPE_RUNTIME_INTERRUPTED
        and payload.get("reason") == INTERRUPTION_REASON_PRODUCER_COMPLETED
    )


def _only_queued_input_interrupts(payload: dict[str, Any]) -> bool:
    # A completed turn that used the last model step reports that limit instead.
    return _names_queued_input(payload) or (
        payload.get("interruption_type") == _INTERRUPTION_TYPE_LIMIT_REACHED
        and payload.get("limit") == "model_steps"
    )


def _stopped_by_an_operator(payload: dict[str, Any]) -> bool:
    return payload.get("interruption_type") == _INTERRUPTION_TYPE_OPERATOR_REQUESTED


async def _latest_turn_completed(store: SessionStore, session_id: str) -> bool:
    latest = await store.query_events(
        EventQuery(
            session_id=session_id,
            event_types=INTERACTION_LIFECYCLE_EVENT_TYPES,
            order_by=EventOrder.SEQUENCE_DESC,
            limit=1,
        )
    )
    return bool(latest) and latest[0].event.type is EventType.INTERACTION_COMPLETED


async def _producer_turn_completed(
    store: SessionStore, session_id: str, checkpoint: dict[str, Any] | None
) -> bool:
    from cayu.runtime._producer_output_store import producer_owns_invocation
    from cayu.sessions._producer_checkpoint import ROOT_KEY

    if checkpoint is None or not producer_owns_invocation(checkpoint):
        return False
    return bool(
        await store.query_events(
            EventQuery(
                session_id=session_id,
                interaction_id=checkpoint[ROOT_KEY]["invocation"]["interaction_id"],
                event_types=(EventType.INTERACTION_COMPLETED,),
                limit=1,
            )
        )
    )


def recovery_saved_completed_turn(marker: dict[str, Any], finalized: Any | None) -> bool:
    """Whether recovery settled the workspace that ``marker`` names for a completed turn.

    ``finalized`` is ``None`` if only the environment's disposal was left, which starts
    after the copy-back.
    """
    if marker.get(TURN_COMPLETED_KEY) is not True or marker.get(COPY_BACK_ENDED_KEY) == "lost":
        return False
    return finalized is None or any(
        _names_saved_turn(event) or _saved_without_event(event.payload)
        for event in (*finalized.events, finalized.event)
    )


def saved_completed_turn(event: Event) -> bool:
    """Whether the first of ``WORKSPACE_SAVE_EVENT_TYPES`` after a turn proves its save."""
    payload = event.payload
    if event.type != EventType.SESSION_INTERRUPTED:
        return _names_saved_turn(event)
    if "binding_finalize_error" in payload:
        return False
    if "binding_finalize_publication_error" in payload:
        return (
            _only_queued_input_interrupts(payload) or _stopped_by_an_operator(payload)
        ) and _saved_without_event(payload)
    # Recovery gives this reason only once it has settled the completed turn's workspace.
    return _names_queued_input(payload) and payload.get("terminal_evidence_repaired") is True


async def stopped_after_save(store: SessionStore, record: EventRecord) -> bool | None:
    """Whether ``record`` is a completed turn's save that only an operator's stop followed.

    ``None`` means that it is such a save and the session's end is not published yet.

    The save ran for a completion, so its event names no stop. One that another process
    stored meanwhile can still have won, and it does not take the answer back. Without that
    stop's event the save proves nothing here: the session can run on, or have failed.
    """

    payload = record.event.payload
    if (
        record.event.type != EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED
        or payload.get("outcome") != "completed"
        or payload.get("terminal_outcome", "completed") != "completed"
    ):
        return False
    ended = await store.query_events(
        EventQuery(
            session_id=record.event.session_id,
            event_types=(
                EventType.SESSION_COMPLETED,
                EventType.SESSION_FAILED,
                EventType.SESSION_INTERRUPTED,
            ),
            after_sequence=record.sequence,
            limit=1,
        )
    )
    if not ended:
        return None
    return ended[0].event.type == EventType.SESSION_INTERRUPTED and _stopped_by_an_operator(
        ended[0].event.payload
    )


def _names_saved_turn(event: Event) -> bool:
    return (
        event.type == EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED
        and event.payload.get("outcome") == "completed"
        and event.payload.get("terminal_outcome") == "interrupted"
    )


def _saved_without_event(payload: dict[str, Any]) -> bool:
    # The save succeeded, but its own event could not be written.
    unpublished = payload.get("binding_finalize_publication_error")
    return type(unpublished) is dict and unpublished.get("outcome") == "completed"
