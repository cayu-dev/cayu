"""The parts behind a hook's actions that a repeated hook call can make again."""

from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING, Any

from cayu._validation import (
    canonical_durable_json_bytes,
    copy_json_value,
    require_durable_clean_nonblank,
)
from cayu.events import (
    Event,
    event_with_durable_sequence,
    event_with_runtime_generated_id,
    validate_public_custom_event_type,
)
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.requests import KEYED_EVENT_ID_PREFIX

if TYPE_CHECKING:
    from cayu.runtime._event_writer import RuntimeEventWriter
    from cayu.sessions.store import SessionStore


async def emit_hook_event(
    writer: RuntimeEventWriter,
    store: SessionStore,
    session_id: str,
    event_type: str,
    payload: dict[str, Any] | None,
    idempotency_key: str | None,
) -> Event:
    """Store a custom event, or return the one stored for this key, type and session."""

    event_type = validate_public_custom_event_type(event_type)
    event = Event(
        type=event_type,
        session_id=session_id,
        payload=copy_json_value(payload or {}, "payload"),
    )
    if idempotency_key is None:
        return await writer.emit(event)
    key = require_durable_clean_nonblank(idempotency_key, "idempotency_key")
    identity = canonical_durable_json_bytes([session_id, event_type, key], "event identity")
    event = event_with_runtime_generated_id(
        event.model_copy(update={"id": KEYED_EVENT_ID_PREFIX + sha256(identity).hexdigest()})
    )
    if (first := await _stored(store, event)) is not None:
        return first
    try:
        return await writer.emit(event)
    except ValueError:
        # Another caller may have stored it since. Anything else is this event's own error.
        if (first := await _stored(store, event)) is not None:
            return first
        raise


async def _stored(store: SessionStore, event: Event) -> Event | None:
    records = await store.query_events(
        EventQuery(session_id=event.session_id, event_id=event.id, limit=1)
    )
    if not records:
        return None
    return event_with_durable_sequence(records[0].event, records[0].sequence)
