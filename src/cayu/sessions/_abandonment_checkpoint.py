"""Keep permanent abandonment authority outside ordinary checkpoint mutation."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, NamedTuple

from cayu._validation import copy_durable_json_object
from cayu.sessions._model_completion_publication import (
    LAST_MODEL_STEP_PUBLICATION_CHECKPOINT_KEY,
    model_step_publication_from_checkpoint,
)

if TYPE_CHECKING:
    from cayu.sessions.records import Session, SessionStatus, SessionStatusConflict

ABANDONED_SESSION_CHECKPOINT_KEY = "abandoned_session"
# The record's field for the session where the work goes on.
NEXT_SESSION_FIELD = "next_session_id"

_PUBLICATION_ALLOWED: ContextVar[bool] = ContextVar(
    "abandonment_checkpoint_publication", default=False
)


@contextmanager
def abandonment_checkpoint_publication() -> Iterator[None]:
    token = _PUBLICATION_ALLOWED.set(True)
    try:
        yield
    finally:
        _PUBLICATION_ALLOWED.reset(token)


def preserve_abandonment_checkpoint(
    current: dict[str, Any] | None, replacement: dict[str, Any]
) -> None:
    key = ABANDONED_SESSION_CHECKPOINT_KEY
    if current is not None and key in current:
        # Once selected, even the abandonment owner cannot rewrite the reason
        # or the retained uncertain call identities.
        replacement[key] = copy_durable_json_object(current[key], key)
    elif not _PUBLICATION_ALLOWED.get():
        replacement.pop(key, None)


class SessionPosition(NamedTuple):
    """All that moves when somebody continues or messages a session that has ended."""

    instance_id: str | None
    status: SessionStatus
    run_epoch: int
    last_event_sequence: int | None

    @classmethod
    def of(cls, session: Session, last_event_sequence: int | None) -> SessionPosition:
        return cls(session.instance_id, session.status, session.run_epoch, last_event_sequence)


class ClosingAt:
    """The checkpoint change of ``SessionStore.close_ended_session``, the same in every store."""

    def __init__(self, position: SessionPosition, record: dict[str, Any]) -> None:
        self.position = position
        self.record = record
        self.closed = False

    def __call__(
        self, session: Session, checkpoint: dict[str, Any] | None, last_event_sequence: int | None
    ) -> dict[str, Any] | None:
        # Imported here: checkpoint rules load without the runtime, which this pulls in.
        from cayu.sessions._pending_tool_round import PENDING_TOOL_ROUND_CHECKPOINT_KEY

        self.closed = SessionPosition.of(session, last_event_sequence) == self.position
        if not self.closed or ABANDONED_SESSION_CHECKPOINT_KEY in (checkpoint or {}):
            return None
        closed = {**(checkpoint or {}), ABANDONED_SESSION_CHECKPOINT_KEY: self.record}
        tool_round = closed.pop(PENDING_TOOL_ROUND_CHECKPOINT_KEY, None)
        if tool_round is not None:
            # Kept as evidence, where no recovery finds it. An assistant step that waited
            # for the round to be published goes with it.
            closed[ABANDONED_SESSION_CHECKPOINT_KEY] = {**self.record, "tool_round": tool_round}
            step = model_step_publication_from_checkpoint(closed)
            if step is not None and step.assistant_message_deferred:
                del closed[LAST_MODEL_STEP_PUBLICATION_CHECKPOINT_KEY]
        return closed


def next_session_of(record: Any) -> str | None:
    """The session where the work of a closed one goes on, if its record names one."""

    following = record.get(NEXT_SESSION_FIELD) if type(record) is dict else None
    return following if type(following) is str and following.strip() else None


def require_not_closed(
    checkpoint: Any,
    refusal: str = "The session is closed for good: an abandoned session cannot be continued.",
) -> None:
    """Refuse to continue a session that was closed for good, or say where its work went on."""

    from cayu.sessions.records import SessionClosedConflict

    if not isinstance(checkpoint, dict) or ABANDONED_SESSION_CHECKPOINT_KEY not in checkpoint:
        return
    following = next_session_of(checkpoint[ABANDONED_SESSION_CHECKPOINT_KEY])
    if following is not None:
        refusal = (
            "The session is closed for good: its work goes on in session "
            f"{following!r}. Fork it to go on from it by hand."
        )
    raise SessionClosedConflict(refusal)


def refused_by_status(checkpoint: object, refusal: str) -> SessionStatusConflict:
    """The error for a session whose status rules out a change, read in the same transaction.

    Closing a session changes its status too, so that it is closed comes before ``refusal``:
    another status may pass, a closed session never takes the change.
    """

    from cayu.sessions.records import SessionStatusConflict

    try:
        require_not_closed(checkpoint, f"The session is closed for good. {refusal}")
    except SessionStatusConflict as closed:
        return closed
    return SessionStatusConflict(refusal)
