"""What a stop decides about the held calls of the round it closes.

A held call and its conversation are two sessions, so no single write covers both. They agree
because each side writes first and reads the other one after that:

- The stop marks the round as closed in the conversation, and then looks at the proposal. One
  that doesn't exist will never be approvable. One that is still being created is withdrawn,
  unless it came to wait first, and then the stop says that the call waits.
- The proposal's session exists before it reads the conversation, and it asks nobody when the
  round is closed or gone.
- The write that makes a call approvable and the one that withdraws it set the same key of the
  proposal, and each only when the other hasn't. So the store decides which came first.

So a call that its conversation records as interrupted can't be approved, whatever process
closes the round and whenever the one that creates the proposal goes on.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from typing import Any, TypeVar, cast

from cayu.approvals.user_input import PENDING_USER_INPUT_CHECKPOINT_KEY
from cayu.approvals.wakes import PENDING_WAKE_CHECKPOINT_KEY
from cayu.sessions._pending_approval_reader import PENDING_TOOL_APPROVAL_CHECKPOINT_KEY
from cayu.sessions._pending_tool_round import PENDING_TOOL_ROUND_CHECKPOINT_KEY, PendingToolRound
from cayu.sessions._tool_call_proposal_record import session_held_tool_call
from cayu.sessions.records import Session
from cayu.sessions.store import SessionStore
from cayu.tools.outcomes import HELD_TOOL_CALL_KEY

# In the conversation: the ID of the last round that a stop closed.
HELD_CALLS_CLOSED_CHECKPOINT_KEY = "held_tool_calls_closed"
# In a proposal: True once a person can be asked, False when a stop came before that.
ASKED_CHECKPOINT_KEY = "held_tool_call_asked"
# In the metadata of a proposal: the conversation that holds the call.
HELD_IN_KEY = "held_in_session_id"
# In a plan: the proposal that has to be closed before the planned one is created.
REPLACES_KEY = "held_tool_call_replaces"

_Transform = TypeVar("_Transform", bound=Callable[..., Any])


def held_calls_closed(checkpoint: dict[str, Any] | None, tool_round_id: str) -> bool:
    return (checkpoint or {}).get(HELD_CALLS_CLOSED_CHECKPOINT_KEY) == tool_round_id


async def close_held_calls(
    store: SessionStore, conversation_id: str, pending_round: PendingToolRound
) -> None:
    """Ask nobody any more for a held call of the round. Come before reading its proposals."""

    if not any(HELD_TOOL_CALL_KEY in call.metadata for call in pending_round.tool_calls):
        return

    def close(_: Session, checkpoint: dict[str, Any] | None) -> dict[str, Any] | None:
        if held_calls_closed(checkpoint, pending_round.tool_round_id):
            return None
        return {
            **(checkpoint or {}),
            HELD_CALLS_CLOSED_CHECKPOINT_KEY: pending_round.tool_round_id,
        }

    await store.transform_checkpoint(conversation_id, close)


async def withdraw(store: SessionStore, proposal_id: str) -> None:
    """Keep a proposal that nobody was asked about yet from ever asking."""

    def mark(_: Session, checkpoint: dict[str, Any] | None) -> dict[str, Any] | None:
        if ASKED_CHECKPOINT_KEY in (checkpoint or {}):
            return None
        return {**(checkpoint or {}), ASKED_CHECKPOINT_KEY: False}

    with suppress(KeyError):  # It doesn't exist, or was deleted.
        await store.transform_checkpoint(proposal_id, mark)


class TakenRounds:
    """The held calls of each round that a write takes out of a conversation without results.

    That is how a stop ends a pause, and how a close ends any round. The conversation says
    nothing of the calls then, so one that waits already goes on waiting. What was read before
    the write can't say which they are: a pause may be stored in between.
    """

    def __init__(self) -> None:
        self._proposal_ids: list[str] = []

    def of(self, transform: _Transform) -> _Transform:
        """``transform`` of the conversation's checkpoint, noting what it takes."""

        def noting(session: Session, checkpoint: dict[str, Any] | None, *store_now: Any) -> Any:
            before = _held_calls(checkpoint)
            written = transform(session, checkpoint, *store_now)
            left = _held_calls(checkpoint if written is None else written)
            # A store may run it again, and then only the last one counts.
            self._proposal_ids = [held[1] for held in before if held not in left]
            return written

        return cast("_Transform", noting)

    async def withdraw(self, store: SessionStore) -> None:
        """Come after the write: a proposal that doesn't exist yet reads that its round is gone."""

        for proposal_id in self._proposal_ids:
            await withdraw(store, proposal_id)


def withdrawn(checkpoint: dict[str, Any] | None) -> bool:
    """Whether a stop came before this proposal, which then never waits for a person."""

    return (checkpoint or {}).get(ASKED_CHECKPOINT_KEY) is False


async def still_asked_for(store: SessionStore, proposal: Session) -> bool:
    """Whether the conversation still wants a person asked about the call of ``proposal``.

    Any session but the proposal of a conversation's held call is its own to ask for.
    """

    conversation_id = proposal.metadata.get(HELD_IN_KEY)
    if session_held_tool_call(proposal) is None or type(conversation_id) is not str:
        return True
    if withdrawn(await store.load_checkpoint(proposal.id)):
        return False
    checkpoint = await store.load_checkpoint(conversation_id)
    return any(
        proposal_id == proposal.id and not held_calls_closed(checkpoint, tool_round_id)
        for tool_round_id, proposal_id in _held_calls(checkpoint)
    )


def _held_calls(checkpoint: dict[str, Any] | None) -> list[tuple[str, str]]:
    """The round and the proposal of each held call in ``checkpoint``, whatever it waits for.

    A pause can keep the round in its own record: an approval, a question and a sleep each do.
    Read as it is stored, because a close also ends a round that nothing can parse.
    """

    stored = checkpoint or {}
    wake = stored.get(PENDING_WAKE_CHECKPOINT_KEY)
    found: list[tuple[str, str]] = []
    for held in (
        stored.get(PENDING_TOOL_APPROVAL_CHECKPOINT_KEY),
        stored.get(PENDING_TOOL_ROUND_CHECKPOINT_KEY),
        stored.get(PENDING_USER_INPUT_CHECKPOINT_KEY),
        wake.get("continuation") if type(wake) is dict else None,
    ):
        if type(held) is not dict or type(calls := held.get("tool_calls")) is not list:
            continue
        for call in calls:
            metadata = call.get("metadata") if type(call) is dict else None
            if type(metadata) is not dict:
                continue
            for name in (HELD_TOOL_CALL_KEY, REPLACES_KEY):
                if type(proposal_id := metadata.get(name)) is str:
                    found.append((str(held.get("tool_round_id")), proposal_id))
    return found
