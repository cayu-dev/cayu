"""Approvals whose decision is stored and whose call waits for a process to run it."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from cayu.sessions import _pending_approval_reader as pending_approval_reader

if TYPE_CHECKING:
    from cayu.sessions.records import Session

#: ``pending_action_flags`` of a checkpoint with a decided approval.
DECIDED_APPROVAL_FLAG = 32
_INTENT = pending_approval_reader.APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY
_APPROVAL = pending_approval_reader.PENDING_TOOL_APPROVAL_CHECKPOINT_KEY

# Both read only what a partial index holds: the checkpoints with a pending action. SQLite's
# has the flags too, so it opens no checkpoint without a decision.
SQLITE_DECIDED_APPROVALS_SQL = f"""
    SELECT cayu_sessions.id, cayu_sessions.run_epoch, cayu_sessions.agent_name,
        json_extract(state_json, '$.{_INTENT}.approval_id'),
        json_extract(state_json, '$.{_INTENT}.pause_resolved_at')
    FROM cayu_checkpoints INDEXED BY idx_cayu_checkpoints_pending_action_counts
    CROSS JOIN cayu_sessions ON cayu_sessions.id = cayu_checkpoints.session_id
    WHERE pending_action_flags <> 0 AND (pending_action_flags & {DECIDED_APPROVAL_FLAG}) <> 0
"""
POSTGRES_DECIDED_APPROVALS_SQL = f"""
    SELECT cayu_sessions.id, cayu_sessions.run_epoch, cayu_sessions.agent_name,
        cayu_checkpoints.state #>> '{{{_INTENT},approval_id}}',
        cayu_checkpoints.state #>> '{{{_INTENT},pause_resolved_at}}'
    FROM cayu_checkpoints
    JOIN cayu_sessions ON cayu_sessions.id = cayu_checkpoints.session_id
    WHERE pending_action_flags <> 0 AND (pending_action_flags & {DECIDED_APPROVAL_FLAG}) <> 0
"""
_ACTOR = f"{pending_approval_reader.APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY}.request.resolved_by"
_ACTOR_PATH = f"{_ACTOR}.subject".replace(".", ",")
#: The key under which a pending-action read finds what ``stored_decision`` returns.
STORED_DECISION_KEY = "stored_decision"
SQLITE_STORED_DECISION_SQL = f"""json(
    CASE WHEN json_type(cayu_checkpoints.state_json, '$.{_INTENT}') = 'object' THEN json_object(
        'decision', json_extract(cayu_checkpoints.state_json, '$.{_INTENT}.decision'),
        'decided_at', json_extract(cayu_checkpoints.state_json, '$.{_INTENT}.pause_resolved_at'),
        'decided_by', json_extract(cayu_checkpoints.state_json, '$.{_ACTOR}.subject')
    ) END
)"""
POSTGRES_STORED_DECISION_SQL = f"""
    CASE WHEN cayu_checkpoints.state ? '{_INTENT}' THEN jsonb_build_object(
        'decision', cayu_checkpoints.state #> '{{{_INTENT},decision}}',
        'decided_at', cayu_checkpoints.state #> '{{{_INTENT},pause_resolved_at}}',
        'decided_by', cayu_checkpoints.state #> '{{{_ACTOR_PATH}}}'
    ) END
"""


def stored_decision(checkpoint: dict[str, Any]) -> dict[str, Any] | None:
    """What a decided approval shows of its decision: which, when and by whom."""

    intent = checkpoint.get(_INTENT)
    if not isinstance(intent, dict):
        return checkpoint.get(STORED_DECISION_KEY)  # A database projected it already.
    record = checkpoint.get(pending_approval_reader.APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY)
    actor = ((record or {}).get("request") or {}).get("resolved_by")
    return {
        "decision": intent.get("decision"),
        "decided_at": intent.get("pause_resolved_at"),
        "decided_by": (actor or {}).get("subject"),
    }


@dataclass(frozen=True)
class DecidedApproval:
    session_id: str
    run_epoch: int
    agent_name: str
    approval_id: str
    decided_at: datetime | None

    def __lt__(self, other: DecidedApproval) -> bool:
        """The older decision goes first; one without a time is from an old release."""

        first = datetime.min.replace(tzinfo=UTC)
        mine, theirs = (self.decided_at or first), (other.decided_at or first)
        return (mine, self.session_id) < (theirs, other.session_id)


def decided_approval(session: Session, checkpoint: dict[str, Any] | None) -> DecidedApproval | None:
    """The decided approval in a checkpoint that was read anyway."""

    intent = (checkpoint or {}).get(_INTENT)
    if not isinstance(intent, dict) or (checkpoint or {}).get(_APPROVAL) is None:
        return None
    at = intent.get("pause_resolved_at")
    return DecidedApproval(
        session_id=session.id,
        run_epoch=session.run_epoch,
        agent_name=session.agent_name,
        approval_id=intent["approval_id"],
        decided_at=None if at is None else datetime.fromisoformat(at),
    )


def decided_approvals(rows: Iterable[Sequence[Any]]) -> list[DecidedApproval]:
    """The rows of either statement, the oldest decision first."""

    return sorted(
        DecidedApproval(session, epoch, agent, approval, at and datetime.fromisoformat(at))
        for session, epoch, agent, approval, at in rows
    )
