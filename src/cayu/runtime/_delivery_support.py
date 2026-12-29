"""Shared validation and stream ownership for managed text deliveries."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING

from cayu._runtime_notes import without_runtime_note
from cayu._task_wait import ConsumedCancellationScope
from cayu.messages import Message
from cayu.runtime._delegated_event_stream import _close_delegated_event_stream
from cayu.runtime._session_request_boundary import redact_messages

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.events import Event


class _DeliveryInstanceMismatch(ValueError):
    """The locked session is a different incarnation of the pinned target."""


def _require_sha256(value: object, name: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest.")
    return value


def _matches_delivery_source(
    app: CayuApp, text: str, message: Message, source: tuple[Message, ...]
) -> bool:
    """Keep the owner's exact input identity separate from its durable projection."""
    original = Message.text("user", text)
    if message != original:
        return False
    expected = redact_messages([original], redactor=app._secret_redactor, field_name="messages")
    return [without_runtime_note(m).model_dump(mode="json") for m in source] == [
        m.model_dump(mode="json") for m in expected
    ]


async def _drain_delivery(app: CayuApp, stream: AsyncGenerator[Event, None]) -> None:
    # The drain never yields to the caller. Keep interruption cleanup inside this run.
    with ConsumedCancellationScope().step():
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for event in owned_stream:
                await app._project_emitted_event_for_public_api(event)
