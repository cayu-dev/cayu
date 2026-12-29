"""Approvals whose decision is stored and whose call waits for a process to run it."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from cayu.sessions import _pending_approval_reader as pending_approval_reader
from cayu.sessions.records import SessionStatus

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
        json_extract(state_json, '$.{_INTENT}.pause_resolved_at'),
        cayu_sessions.status,
        json_type(state_json, '$.pending_session_interrupt') IS NOT NULL
    FROM cayu_checkpoints INDEXED BY idx_cayu_checkpoints_pending_action_counts
    CROSS JOIN cayu_sessions ON cayu_sessions.id = cayu_checkpoints.session_id
    WHERE pending_action_flags <> 0 AND (pending_action_flags & {DECIDED_APPROVAL_FLAG}) <> 0
"""
POSTGRES_DECIDED_APPROVALS_SQL = f"""
    SELECT cayu_sessions.id, cayu_sessions.run_epoch, cayu_sessions.agent_name,
        cayu_checkpoints.state #>> '{{{_INTENT},approval_id}}',
        cayu_checkpoints.state #>> '{{{_INTENT},pause_resolved_at}}',
        cayu_sessions.status,
        cayu_checkpoints.state ? 'pending_session_interrupt'
    FROM cayu_checkpoints
    JOIN cayu_sessions ON cayu_sessions.id = cayu_checkpoints.session_id
    WHERE pending_action_flags <> 0 AND (pending_action_flags & {DECIDED_APPROVAL_FLAG}) <> 0
"""
_IDENTITY_FIELDS = (
    "approval_id",
    "tool_call_id",
    "tool_round_id",
    "model_step_id",
    "model_attempt_id",
)
_ACTOR = f"{pending_approval_reader.APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY}.request.resolved_by"
_ACTOR_PATH = f"{_ACTOR}.subject".replace(".", ",")
#: The key under which a pending-action read finds what ``stored_decision`` returns.
STORED_DECISION_KEY = "stored_decision"
_SQLITE_IDENTITY_MATCH_SQL = " AND ".join(
    f"json_type(cayu_checkpoints.state_json, '$.{_INTENT}.{field}') = 'text'"
    f" AND json_type(cayu_checkpoints.state_json, '$.{_APPROVAL}.{field}') = 'text'"
    f" AND json_extract(cayu_checkpoints.state_json, '$.{_INTENT}.{field}')"
    f" = json_extract(cayu_checkpoints.state_json, '$.{_APPROVAL}.{field}')"
    for field in _IDENTITY_FIELDS
)
_SQLITE_OPTIONAL_TEXT_SQL = (
    "(json_type(cayu_checkpoints.state_json, '{path}') IS NULL"
    " OR json_type(cayu_checkpoints.state_json, '{path}') IN ('null', 'text'))"
)
SQLITE_STORED_DECISION_SQL = f"""json(
    CASE
        WHEN json_type(cayu_checkpoints.state_json, '$.{_INTENT}') IS NULL
          OR json_type(cayu_checkpoints.state_json, '$.{_INTENT}') = 'null'
        THEN NULL
        WHEN json_type(cayu_checkpoints.state_json, '$.{_INTENT}') = 'object'
          AND json_type(cayu_checkpoints.state_json, '$.{_APPROVAL}') = 'object'
          AND {_SQLITE_IDENTITY_MATCH_SQL}
          AND json_type(cayu_checkpoints.state_json, '$.{_INTENT}.decision') = 'text'
          AND {_SQLITE_OPTIONAL_TEXT_SQL.format(path=f"$.{_INTENT}.pause_resolved_at")}
          AND {_SQLITE_OPTIONAL_TEXT_SQL.format(path=f"$.{_ACTOR}.subject")}
        THEN json_object(
            'decision', json_extract(cayu_checkpoints.state_json, '$.{_INTENT}.decision'),
            'decided_at', json_extract(cayu_checkpoints.state_json, '$.{_INTENT}.pause_resolved_at'),
            'decided_by', json_extract(cayu_checkpoints.state_json, '$.{_ACTOR}.subject')
        )
        ELSE json_object('decision', NULL)
    END
)"""
_POSTGRES_IDENTITY_MATCH_SQL = " AND ".join(
    f"jsonb_typeof(cayu_checkpoints.state #> '{{{_INTENT},{field}}}') = 'string'"
    f" AND jsonb_typeof(cayu_checkpoints.state #> '{{{_APPROVAL},{field}}}') = 'string'"
    f" AND (cayu_checkpoints.state #>> '{{{_INTENT},{field}}}')"
    f" = (cayu_checkpoints.state #>> '{{{_APPROVAL},{field}}}')"
    for field in _IDENTITY_FIELDS
)
_POSTGRES_OPTIONAL_STRING_SQL = (
    "(jsonb_typeof(cayu_checkpoints.state #> '{{{path}}}') IS NULL"
    " OR jsonb_typeof(cayu_checkpoints.state #> '{{{path}}}') IN ('null', 'string'))"
)
POSTGRES_STORED_DECISION_SQL = f"""
    CASE
        WHEN jsonb_typeof(cayu_checkpoints.state -> '{_INTENT}') IS NULL
          OR jsonb_typeof(cayu_checkpoints.state -> '{_INTENT}') = 'null'
        THEN NULL
        WHEN jsonb_typeof(cayu_checkpoints.state -> '{_INTENT}') = 'object'
          AND jsonb_typeof(cayu_checkpoints.state -> '{_APPROVAL}') = 'object'
          AND {_POSTGRES_IDENTITY_MATCH_SQL}
          AND jsonb_typeof(cayu_checkpoints.state #> '{{{_INTENT},decision}}') = 'string'
          AND {_POSTGRES_OPTIONAL_STRING_SQL.format(path=f"{_INTENT},pause_resolved_at")}
          AND {_POSTGRES_OPTIONAL_STRING_SQL.format(path=_ACTOR_PATH)}
        THEN jsonb_build_object(
            'decision', cayu_checkpoints.state #> '{{{_INTENT},decision}}',
            'decided_at', cayu_checkpoints.state #> '{{{_INTENT},pause_resolved_at}}',
            'decided_by', cayu_checkpoints.state #> '{{{_ACTOR_PATH}}}'
        )
        ELSE jsonb_build_object('decision', NULL)
    END
"""


def _invalid_stored_decision() -> dict[str, Any]:
    return {"decision": None}


def _intent_matches_approval(intent: dict[str, Any], approval: Any) -> bool:
    if not isinstance(approval, dict):
        return False
    return all(
        type(intent.get(field)) is str
        and type(approval.get(field)) is str
        and intent.get(field) == approval.get(field)
        for field in _IDENTITY_FIELDS
    )


def _stored_decided_by(checkpoint: dict[str, Any]) -> tuple[str | None, bool]:
    record = checkpoint.get(pending_approval_reader.APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY)
    if not isinstance(record, dict):
        return None, True
    request = record.get("request")
    if not isinstance(request, dict):
        return None, True
    actor = request.get("resolved_by")
    if not isinstance(actor, dict):
        return None, True
    subject = actor.get("subject")
    if subject is None or type(subject) is str:
        return subject, True
    return None, False


def stored_decision(
    checkpoint: dict[str, Any], *, projected: bool = False
) -> dict[str, Any] | None:
    """What a decided approval shows of its decision: which, when and by whom.

    Raw checkpoints (``projected=False``) are read strictly from
    ``approval_resolution_intent``, matching the SQL projections and ignoring any
    unreserved ``stored_decision`` key. Set ``projected=True`` only for a
    checkpoint already projected by a store or ``project_pending_action_checkpoint``.
    """

    if _INTENT not in checkpoint:
        return checkpoint.get(STORED_DECISION_KEY) if projected else None
    intent = checkpoint[_INTENT]
    if intent is None:
        return None
    if not isinstance(intent, dict) or not _intent_matches_approval(
        intent, checkpoint.get(_APPROVAL)
    ):
        return _invalid_stored_decision()
    decision = intent.get("decision")
    decided_at = intent.get("pause_resolved_at")
    decided_by, decided_by_valid = _stored_decided_by(checkpoint)
    if (
        type(decision) is not str
        or (decided_at is not None and type(decided_at) is not str)
        or not decided_by_valid
    ):
        return _invalid_stored_decision()
    return {
        "decision": decision,
        "decided_at": decided_at,
        "decided_by": decided_by,
    }


def _normalize_decided_at(value: datetime | None) -> datetime:
    if value is None:
        return datetime.min.replace(tzinfo=UTC)
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    return value


def _parse_decided_at(raw: Any) -> datetime | None:
    if isinstance(raw, datetime):
        return _normalize_decided_at(raw)
    if not isinstance(raw, str):
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return _normalize_decided_at(parsed)


@dataclass(frozen=True)
class DecidedApproval:
    session_id: str
    run_epoch: int
    agent_name: str
    approval_id: str
    decided_at: datetime | None
    session_status: SessionStatus | None = None
    has_pending_interrupt: bool = False

    def __lt__(self, other: DecidedApproval) -> bool:
        """The older decision goes first; one without a time is from an old release."""

        return (_normalize_decided_at(self.decided_at), self.session_id) < (
            _normalize_decided_at(other.decided_at),
            other.session_id,
        )


def decided_approval(session: Session, checkpoint: dict[str, Any] | None) -> DecidedApproval | None:
    """The decided approval in a checkpoint that was read anyway."""

    intent = (checkpoint or {}).get(_INTENT)
    if not isinstance(intent, dict) or (checkpoint or {}).get(_APPROVAL) is None:
        return None
    approval_id = intent.get("approval_id")
    if type(approval_id) is not str:
        return None
    return DecidedApproval(
        session_id=session.id,
        run_epoch=session.run_epoch,
        agent_name=session.agent_name,
        approval_id=approval_id,
        decided_at=_parse_decided_at(intent.get("pause_resolved_at")),
        session_status=session.status,
        has_pending_interrupt="pending_session_interrupt" in (checkpoint or {}),
    )


def decided_approvals(rows: Iterable[Sequence[Any]]) -> list[DecidedApproval]:
    """The rows of either statement, the oldest decision first."""

    result: list[DecidedApproval] = []
    for row in rows:
        session, epoch, agent, approval, at, *rest = row
        if type(approval) is not str:
            continue
        status = SessionStatus(rest[0]) if rest and rest[0] is not None else None
        pending_interrupt = bool(rest[1]) if len(rest) >= 2 else False
        result.append(
            DecidedApproval(
                session,
                epoch,
                agent,
                approval,
                _parse_decided_at(at),
                session_status=status,
                has_pending_interrupt=pending_interrupt,
            )
        )
    return sorted(result)
