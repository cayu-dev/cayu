"""What became of each environment allocation, as events that outlive its checkpoint state.

A checkpoint holds one allocation per environment and forgets it when the next one starts.
These records stay: ``prepared`` before the provider is asked, ``acknowledged`` with the
resource's identity, and one ending. Each is written in the transaction of the checkpoint
state it describes.

An ending is written only after its proof, so an allocation without one is unknown. It may
live, or be gone without anyone having recorded it.

====================  =======================================================================
``disposed``          ``finalized``: the binding handed over its disposal state, and its
                      finalization, or the recovery of it, then returned.
                      ``reaped``: the factory finished its cleanup behind the durable fence.
                      ``attested``: the factory's ``is_allocation_disposed`` said so.
``never_created``     Cleanup fenced the allocation before the provider was asked.
====================  =======================================================================

The type's value is a ``custom.cayu.`` one because an earlier release can't load a session that
holds an event type it doesn't know outside ``custom.``. It is still an ``EventType`` here, as
every other event of a run is.
"""

from __future__ import annotations

from hashlib import sha256
from typing import Literal

from cayu._validation import canonical_durable_json_bytes
from cayu.environments.factory import EnvironmentAllocationIntent
from cayu.events import Event, EventType
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.records import CheckpointTransform
from cayu.sessions.store import SessionStore

AllocationStep = Literal["prepared", "acknowledged", "disposed", "never_created"]
DisposalProof = Literal["finalized", "reaped", "attested"]
ALLOCATION_ENDINGS = frozenset({"disposed", "never_created"})


def allocation_event_id(intent: EnvironmentAllocationIntent, step: AllocationStep) -> str:
    """One id per allocation and step, and one for its ending, so none is stored twice."""

    identity = {
        "session_id": intent.session_id,
        "allocation_id": intent.allocation_id,
        "step": "ended" if step in ALLOCATION_ENDINGS else step,
    }
    digest = sha256(canonical_durable_json_bytes(identity, "environment_allocation_step"))
    return f"evt_ealloc_{digest.hexdigest()}"


def allocation_event(
    intent: EnvironmentAllocationIntent, step: AllocationStep, **facts: str | None
) -> Event:
    return Event(
        id=allocation_event_id(intent, step),
        type=EventType.ENVIRONMENT_ALLOCATION,
        session_id=intent.session_id,
        environment_name=intent.environment_name,
        payload={
            "schema_version": 1,
            "phase": step,
            "allocation_id": intent.allocation_id,
            **{name: value for name, value in facts.items() if value is not None},
        },
    )


async def load_allocation_event(
    store: SessionStore, intent: EnvironmentAllocationIntent, step: AllocationStep
) -> Event | None:
    records = await store.query_events(
        EventQuery(
            session_id=intent.session_id, event_id=allocation_event_id(intent, step), limit=1
        )
    )
    return records[0].event if records else None


async def publish_allocation_step(
    store: SessionStore,
    session_id: str,
    transform: CheckpointTransform,
    event: Event | None,
) -> None:
    """Change the checkpoint and append ``event`` in one transaction.

    An allocation can reach its ending twice, for example when a finished session's next
    invocation asks the factory about a container its finalization already recorded. The
    first ending stands. Two writers of the same step can't both commit: the second fails
    on the event's id, as it would on a lost acknowledgement, and its caller reconciles.
    """

    if event is not None and event.payload["phase"] in ALLOCATION_ENDINGS:
        recorded = await store.query_events(
            EventQuery(session_id=session_id, event_id=event.id, limit=1)
        )
        if recorded:
            event = None
    if event is None:
        await store.transform_checkpoint(session_id, transform)
        return
    await store.publish_checkpoint_and_events(
        session_id, checkpoint_transform=transform, events=[event]
    )
