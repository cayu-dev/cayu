"""A note of the runtime at the start of a turn.

It is the first part of the user's message, as a recalled memory is, so whoever cuts a context
keeps or drops both. Whoever asks what the caller sent takes it off here.
"""

from __future__ import annotations

from collections.abc import Sequence

from cayu.messages import Message, MessageRole, TextPart

_BEGINNING = "This note is from the runtime, not from the user. "


def with_runtime_note(message: Message, text: str) -> Message:
    note = TextPart(text=_BEGINNING + text)
    return Message(role=message.role, content=(note, *message.content))


def runtime_note_of(message: Message) -> str | None:
    if message.role is not MessageRole.USER or not begins_with_runtime_note(message.content):
        return None
    note = message.content[0]
    return note.text if type(note) is TextPart else None


def without_runtime_note(message: Message) -> Message:
    """What the caller sent. A message of one part is theirs, whatever it says."""

    if runtime_note_of(message) is None:
        return message
    return Message(role=message.role, content=message.content[1:])


def begins_with_runtime_note(parts: Sequence[object]) -> bool:
    return (
        len(parts) > 1 and type(first := parts[0]) is TextPart and first.text.startswith(_BEGINNING)
    )
