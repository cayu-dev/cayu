"""End a session that did not complete in the write that forks its successor.

The rollover names the successor in the source's abandonment record, so nothing continues the
source any more and no second successor starts. Only the source is written, and only if it is
still where the rollover read it. The sessions below it are left as they are.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from cayu.sessions._abandonment_checkpoint import (
    ABANDONED_SESSION_CHECKPOINT_KEY,
    SessionPosition,
    continued_elsewhere,
    next_session_of,
)
from cayu.sessions._successor_seed import source_moved
from cayu.sessions.records import Session, SessionStatus

# A completed source is never ended by its rollover, and no other one has a successor.
ENDED_FOR_ANOTHER_STATUSES = frozenset({SessionStatus.FAILED, SessionStatus.INTERRUPTED})


@dataclass(frozen=True, slots=True)
class SourceEnding:
    """What a fork writes on its source, if that one is still at ``position``.

    ``record`` is the abandonment record for a source without one. It takes the time of the
    plan, so it doesn't count when two plans are compared.
    """

    record: dict[str, Any] = field(compare=False)
    position: SessionPosition

    def checkpoint(
        self,
        source: Session,
        checkpoint: dict[str, Any] | None,
        last_event_sequence: int | None,
        next_session_id: str,
    ) -> dict[str, Any]:
        kept = (checkpoint or {}).get(ABANDONED_SESSION_CHECKPOINT_KEY)
        if (
            next_session_of(kept) is not None
            or SessionPosition.of(source, last_event_sequence) != self.position
        ):
            raise source_moved()
        return continued_elsewhere(checkpoint, self.record, next_session_id)
