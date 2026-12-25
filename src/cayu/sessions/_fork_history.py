"""Carry a view's separately stored history into the child it is forked into.

The child's request and record name that history by digest only. The messages are
read under the view's own authority, committed in the child's transcript with the
child, and read back from there when it first runs, so a child never needs its
source again.
"""

from __future__ import annotations

import json
from hashlib import sha256
from typing import TYPE_CHECKING

from cayu._validation import canonical_durable_json_bytes
from cayu.messages import Message, MessageRole
from cayu.sessions.context_views import (
    ContextViewReadback,
    ContextViewSelectionReceipt,
    ParticipantSessionCreationReceipt,
    forked_messages,
    recipient_input_attachments,
)

if TYPE_CHECKING:
    from cayu.artifacts.attachments import FileAttachment
    from cayu.sessions.context_views import RecipientSessionCreationRequest
    from cayu.sessions.records import Session
    from cayu.sessions.requests import RunRequest
    from cayu.sessions.store import SessionStore


def stored_history(readback: ContextViewReadback) -> tuple[Message, ...]:
    """Messages the child's request leaves out; empty when its record holds them."""
    if readback.view.content is None:
        return ()
    return tuple(forked_messages(readback.messages_json))


def child_attachments(
    creation: RecipientSessionCreationRequest, history: tuple[Message, ...]
) -> tuple[FileAttachment, ...]:
    """Every file of the child's complete input, each covered by a retained transfer."""
    attachments = recipient_input_attachments(
        [*history, *creation.participant_request.request.messages]
    )
    retained = {
        material_id
        for transfer in creation.resource_transfers
        for material_id in transfer.command.intent.receipt.material_ids
    }
    if not {item.artifact_id for item in attachments} <= retained:
        raise PermissionError(
            "Recipient input references artifacts without exact retained transfers."
        )
    return attachments


def _initial_input(
    transcript: list[Message], receipt: ParticipantSessionCreationReceipt
) -> list[Message] | None:
    """The transcript rows that the child's creation receipt commits."""
    digest = sha256(b"[")
    for index, message in enumerate(transcript):
        if index:
            digest.update(b",")
        digest.update(canonical_durable_json_bytes(message.model_dump(mode="json"), "message"))
        prefix = digest.copy()
        prefix.update(b"]")
        if "sha256:" + prefix.hexdigest() == receipt.initial_input_commitment:
            return transcript[: index + 1]
    # The first activation puts the child's own instructions before its input.
    if transcript and transcript[0].role is MessageRole.SYSTEM:
        return _initial_input(transcript[1:], receipt)
    return None


async def fork_execution_request(
    store: SessionStore,
    request: RunRequest,
    receipt: ParticipantSessionCreationReceipt,
    session: Session,
) -> RunRequest:
    """Give a child's first run the history its request names only by digest."""
    if receipt.recipient_metadata_json is None or session.status not in {"pending", "running"}:
        return request
    selected = json.loads(receipt.recipient_metadata_json).get("selected_view")
    if (
        selected is None
        or ContextViewSelectionReceipt.model_validate(selected).view.content is None
    ):
        return request
    initial = _initial_input(await store.load_transcript(session.id), receipt)
    if initial is None or len(initial) < len(request.messages):
        raise RuntimeError("The history retained for this forked session is unavailable.")
    history = initial[: len(initial) - len(request.messages)]
    return request.model_copy(update={"messages": [*history, *request.messages]})
