"""Refuse to take a session from a run that has ended but has not let go of it.

A run that pauses or ends sets its session's status first and copies its workspace back
after that. A continuation that took the session meanwhile would bind the workspace
without the files that are still on their way. The stores ask here, inside the write that
would take the session, so no owner can appear between the check and that write.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from cayu.sessions.records import Session, SessionStatus

_ENDED = frozenset({SessionStatus.COMPLETED, SessionStatus.FAILED, SessionStatus.INTERRUPTED})


@dataclass(frozen=True, slots=True)
class LeavesEndingRuns:
    """``finished_owner_id`` is an owner that is known to run the session no more."""

    finished_owner_id: str | None = None


_LEAVES: ContextVar[LeavesEndingRuns | None] = ContextVar("cayu_leaves_ending_runs", default=None)


@contextmanager
def leaving_ending_runs(leaves: LeavesEndingRuns | None) -> Iterator[None]:
    """Within it, a store refuses to take a session that a live owner is still ending."""

    token = _LEAVES.set(leaves)
    try:
        yield
    finally:
        _LEAVES.reset(token)


def leaves_ending_run(session: Session) -> LeavesEndingRuns | None:
    """What the current write has to respect for ``session``, if anything."""

    leaves = _LEAVES.get()
    return leaves if session.status in _ENDED else None
