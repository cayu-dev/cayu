"""Tell a conversation, in a later turn, how the calls it holds ended.

The model is told that a held call waits, and approving it starts no turn. So the conversation
keeps the calls whose outcome it wasn't told, and the next turn that brings a message begins with
a note about those that ended. The write that admits the turn stores the note and drops the calls
from the list, so each is told once: a turn that is refused stores neither.

A session that goes on from a conversation believes what that one did, so it gets a list of its
own, in the write that creates it. A fork that copies the checkpoint copies the list. The
successor of a rollover gets the source's, because its summary covers all of the source. Any
other fork has only messages, so its list is what those say.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Iterable, Mapping
from typing import Any

from cayu._runtime_notes import runtime_note_of
from cayu._validation import copy_durable_record
from cayu.messages import Message, ToolResultPart
from cayu.runtime._held_tool_call_stop import waiting_calls, without_waiting
from cayu.sessions.records import Session
from cayu.sessions.store import SessionStore
from cayu.tools.outcomes import (
    HELD_TOOL_CALL_KEY,
    HELD_TOOL_CALL_STATUS_KEY,
    held_in_result,
)
from cayu.tools.policy import ToolPolicyResult

# The tool's name of each held call that the model believes to be open, by its proposal's ID.
UNTOLD_CHECKPOINT_KEY = "held_tool_calls_untold"
_STILL_OPEN = frozenset({"pending_approval", "unsettled"})


async def remember_told(
    store: SessionStore, conversation_id: str, tool_name: str, told: ToolPolicyResult
) -> None:
    """Keep what the result ``told`` leaves open. Come before the result is stored.

    A process lost in between answers the call again, and this then follows the new answer.
    """

    proposal_id = told.metadata.get(HELD_TOOL_CALL_KEY)
    if type(proposal_id) is not str:
        return
    is_open = told.metadata.get(HELD_TOOL_CALL_STATUS_KEY) in _STILL_OPEN

    def remember(_: Session, checkpoint: dict[str, Any] | None) -> dict[str, Any] | None:
        # Its round has its answer now.
        recorded = proposal_id in waiting_calls(checkpoint)
        if recorded:
            checkpoint = without_waiting(checkpoint or {}, {proposal_id})
        untold = _untold(checkpoint)
        if (proposal_id in untold) is is_open:
            return checkpoint if recorded else None
        if is_open:
            untold[proposal_id] = tool_name
        else:
            del untold[proposal_id]
        return _with_untold(checkpoint, untold)

    await store.transform_checkpoint(conversation_id, remember)


async def tell_outcomes(
    checkpoint: dict[str, Any],
    outcomes: Callable[[Mapping[str, str]], Awaitable[Mapping[str, str | None]]],
) -> tuple[str | None, dict[str, Any]]:
    """The note for the turn that ``checkpoint`` admits, and the checkpoint without what it tells.

    ``outcomes`` says how a call ended, None for one whose fate can't be seen from here, and leaves
    out one that is still open.
    It says how a call ended and nothing of what the tool
    returned, whose taint labels the conversation doesn't have.
    """

    untold = _untold(checkpoint)
    ended = await outcomes(untold) if untold else {}
    if not ended:
        return None, checkpoint
    told = [f"- {untold[name]}: {how}" for name, how in ended.items() if how is not None]
    unseen = [f"- {untold[name]}: {name}" for name, how in ended.items() if how is None]
    lines = []
    if told:
        lines += [
            "Tool calls of this conversation that waited for a person's approval have ended. It "
            "says how, and not what a tool returned.",
            *told,
        ]
    if unseen:
        lines += [
            "What became of these tool calls, which waited for a person's approval, can't be seen "
            "from this conversation. Each may still wait, may have run or may never run.",
            *unseen,
        ]
    note = "\n".join(lines)
    left = {name: tool for name, tool in untold.items() if name not in ended}
    return note, _with_untold(checkpoint, left)


def carry_untold(source_checkpoint: dict[str, Any] | None, seed: dict[str, Any]) -> dict[str, Any]:
    """The first checkpoint of a rollover's successor: its ``seed`` and the source's list."""

    untold = _untold(source_checkpoint)
    return {**seed, UNTOLD_CHECKPOINT_KEY: untold} if untold else seed


def untold_in_transcript(messages: Iterable[Message]) -> dict[str, str]:
    """The held calls that ``messages`` leave open: a result says so, and nothing later how it ended."""

    untold: dict[str, str] = {}
    for message in messages:
        if (note := runtime_note_of(message)) is not None:
            for name in [name for name in untold if _names(note, name)]:
                del untold[name]
        for part in message.content:
            if (
                type(part) is not ToolResultPart
                or (told := held_in_result(part.structured)) is None
            ):
                continue
            name, status = told
            if status in _STILL_OPEN:
                untold[name] = part.tool_name
            else:
                untold.pop(name, None)
    return untold


def _names(note: str, session_id: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(session_id)}(?![\w-])", note) is not None


def _untold(checkpoint: dict[str, Any] | None) -> dict[str, str]:
    return dict((checkpoint or {}).get(UNTOLD_CHECKPOINT_KEY) or {})


def _with_untold(checkpoint: dict[str, Any] | None, untold: dict[str, str]) -> dict[str, Any]:
    updated = copy_durable_record(checkpoint or {}, "checkpoint")
    updated.pop(UNTOLD_CHECKPOINT_KEY, None)
    if untold:
        updated[UNTOLD_CHECKPOINT_KEY] = untold
    return updated
