"""Tell a conversation, in a later turn, how the calls it holds ended.

The model is told that a held call waits, and approving it starts no turn. So the conversation
keeps the calls whose outcome it wasn't told, and the next turn that brings a message begins with
a note about those that ended. The write that admits the turn stores the note and drops the calls
from the list, so each is told once: a turn that is refused stores neither.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from cayu._validation import copy_durable_record
from cayu.sessions.records import Session
from cayu.sessions.store import SessionStore
from cayu.tools.outcomes import HELD_TOOL_CALL_KEY, HELD_TOOL_CALL_STATUS_KEY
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
        untold = _untold(checkpoint)
        if (proposal_id in untold) is is_open:
            return None
        if is_open:
            untold[proposal_id] = tool_name
        else:
            del untold[proposal_id]
        return _with_untold(checkpoint, untold)

    await store.transform_checkpoint(conversation_id, remember)


async def tell_outcomes(
    checkpoint: dict[str, Any],
    outcomes: Callable[[Mapping[str, str]], Awaitable[Mapping[str, str]]],
) -> tuple[str | None, dict[str, Any]]:
    """The note for the turn that ``checkpoint`` admits, and the checkpoint without what it tells.

    It says how a call ended and nothing of what the tool
    returned, whose taint labels the conversation doesn't have.
    """

    untold = _untold(checkpoint)
    ended = await outcomes(untold) if untold else {}
    if not ended:
        return None, checkpoint
    lines = "\n".join(f"- {untold[name]}: {how}" for name, how in ended.items())
    note = (
        "Tool calls of this conversation that waited for a person's approval have ended. It says "
        f"how, and not what a tool returned.\n{lines}"
    )
    left = {name: tool for name, tool in untold.items() if name not in ended}
    return note, _with_untold(checkpoint, left)


def _untold(checkpoint: dict[str, Any] | None) -> dict[str, str]:
    return dict((checkpoint or {}).get(UNTOLD_CHECKPOINT_KEY) or {})


def _with_untold(checkpoint: dict[str, Any] | None, untold: dict[str, str]) -> dict[str, Any]:
    updated = copy_durable_record(checkpoint or {}, "checkpoint")
    updated.pop(UNTOLD_CHECKPOINT_KEY, None)
    if untold:
        updated[UNTOLD_CHECKPOINT_KEY] = untold
    return updated
