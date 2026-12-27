"""Keep permanent abandonment authority outside ordinary checkpoint mutation."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from cayu._validation import copy_durable_json_object

if TYPE_CHECKING:
    from cayu.sessions.records import SessionStatusConflict

ABANDONED_SESSION_CHECKPOINT_KEY = "abandoned_session"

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


def _is_closed(checkpoint: object) -> bool:
    return isinstance(checkpoint, dict) and ABANDONED_SESSION_CHECKPOINT_KEY in checkpoint


def require_not_closed(checkpoint: object) -> None:
    """Refuse to continue a session that was closed for good."""

    from cayu.sessions.records import SessionClosedConflict

    if _is_closed(checkpoint):
        raise SessionClosedConflict(
            "The session is closed for good: an abandoned session cannot be continued."
        )


def refused_by_status(checkpoint: object, refusal: str) -> SessionStatusConflict:
    """The error for a session whose status rules out a change, read in the same transaction.

    Closing a session changes its status too, so that it is closed comes before ``refusal``:
    another status may pass, a closed session never takes the change.
    """

    from cayu.sessions.records import SessionClosedConflict, SessionStatusConflict

    if _is_closed(checkpoint):
        return SessionClosedConflict(f"The session is closed for good. {refusal}")
    return SessionStatusConflict(refusal)
