"""Private handoff that copies a completed turn back although its session is interrupted.

A binding's ``outcome`` is always the session's own, because it also decides whether the
environment is kept for a resume. A producer whose turn completed with input queued
behind it ends ``interrupted``, so its environment is kept as for any interruption, but
its edits are as final as those of a completed session. Only copy-back reads this.
"""

from __future__ import annotations

from contextvars import ContextVar


class CompletedTurnCopyBack:
    """One completed turn's save. A binding that settles the workspace sets ``saved``."""

    def __init__(self) -> None:
        self.saved = False


completed_turn_copy_back: ContextVar[CompletedTurnCopyBack | None] = ContextVar(
    "completed_turn_copy_back", default=None
)


def copy_back_outcome(outcome: str | None) -> str | None:
    """The outcome that decides copy-back, which can differ from the session's."""
    return outcome if completed_turn_copy_back.get() is None else "completed"


def note_workspace_saved() -> None:
    """Record that the edits were copied back, or that the binding has none to copy."""
    turn = completed_turn_copy_back.get()
    if turn is not None:
        turn.saved = True
