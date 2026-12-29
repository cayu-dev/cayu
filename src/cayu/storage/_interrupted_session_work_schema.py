"""Partial indexes that find interrupted sessions with actionable sweep work.

Ordinary paused conversations hold none of the unfinished interruption, discard,
decided-approval, withdrawn-call, unsaved-bind, or unresolved-tool-effect markers.
Indexing only those rare rows lets recovery sweeps skip ordinary paused sessions
without loading their checkpoints. On PostgreSQL both indexes are built
``CONCURRENTLY`` so writes stay available during migration.
"""

from __future__ import annotations

#: The storage revision that adds both partial indexes. Session stores require it.
INTERRUPTED_SESSION_WORK_REVISION = 192

INTERRUPTED_SESSION_PENDING_WORK_INDEX = "idx_cayu_checkpoints_interrupted_work"
UNRESOLVED_TOOL_EFFECT_INDEX = "idx_cayu_session_operations_unresolved_tool_effect"

TOOL_EFFECT_KEY_PREFIX = "tool-effect:v1:"
UNRESOLVED_TOOL_EFFECT_STATES = frozenset({"executing", "outcome_unknown"})

# Both databases match a partial index only when a query repeats its predicate
# text verbatim, so the predicates live once here and are shared by DDL and queries.
SQLITE_INTERRUPTED_PENDING_WORK_PREDICATE = """
    json_type(state_json, '$.pending_session_interrupt') IS NOT NULL
    OR json_type(state_json, '$.pending_completion_finalization.discarded') IS NOT NULL
    OR json_type(state_json, '$.approval_resolution_intent') IS NOT NULL
    OR json_type(state_json, '$.held_tool_calls_taken') IS NOT NULL
    OR (
        json_type(state_json, '$.unsaved_bind.owed_after_stop') = 'true'
        AND json_type(state_json, '$.unsaved_bind.reattaches') IS NOT 'false'
    )
""".strip()

SQLITE_UNRESOLVED_TOOL_EFFECT_PREDICATE = (
    f"substr(idempotency_key, 1, {len(TOOL_EFFECT_KEY_PREFIX)}) = '{TOOL_EFFECT_KEY_PREFIX}' "
    "AND json_extract(record_json, '$.state') IN ('executing', 'outcome_unknown')"
)

SQLITE_INTERRUPTED_SESSION_WORK_DDL = f"""
CREATE INDEX IF NOT EXISTS {INTERRUPTED_SESSION_PENDING_WORK_INDEX}
    ON cayu_checkpoints(session_id)
    WHERE {SQLITE_INTERRUPTED_PENDING_WORK_PREDICATE};
CREATE INDEX IF NOT EXISTS {UNRESOLVED_TOOL_EFFECT_INDEX}
    ON cayu_session_operations(session_id)
    WHERE {SQLITE_UNRESOLVED_TOOL_EFFECT_PREDICATE};
"""

POSTGRES_INTERRUPTED_PENDING_WORK_PREDICATE = """
    state ? 'pending_session_interrupt'
    OR state #> '{pending_completion_finalization,discarded}' IS NOT NULL
    OR state ? 'approval_resolution_intent'
    OR state ? 'held_tool_calls_taken'
    OR (
        state #> '{unsaved_bind,owed_after_stop}' = 'true'::jsonb
        AND state #> '{unsaved_bind,reattaches}' IS DISTINCT FROM 'false'::jsonb
    )
""".strip()

POSTGRES_UNRESOLVED_TOOL_EFFECT_PREDICATE = (
    f"left(idempotency_key, {len(TOOL_EFFECT_KEY_PREFIX)}) = '{TOOL_EFFECT_KEY_PREFIX}' "
    "AND (record ->> 'state') = ANY (ARRAY['executing', 'outcome_unknown'])"
)

POSTGRES_INTERRUPTED_PENDING_WORK_INDEX_DDL = (
    f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {INTERRUPTED_SESSION_PENDING_WORK_INDEX} "
    "ON cayu_checkpoints(session_id) "
    f"WHERE {POSTGRES_INTERRUPTED_PENDING_WORK_PREDICATE}"
)

POSTGRES_UNRESOLVED_TOOL_EFFECT_INDEX_DDL = (
    f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {UNRESOLVED_TOOL_EFFECT_INDEX} "
    "ON cayu_session_operations(session_id) "
    f"WHERE {POSTGRES_UNRESOLVED_TOOL_EFFECT_PREDICATE}"
)

__all__ = [
    "INTERRUPTED_SESSION_PENDING_WORK_INDEX",
    "INTERRUPTED_SESSION_WORK_REVISION",
    "POSTGRES_INTERRUPTED_PENDING_WORK_INDEX_DDL",
    "POSTGRES_INTERRUPTED_PENDING_WORK_PREDICATE",
    "POSTGRES_UNRESOLVED_TOOL_EFFECT_INDEX_DDL",
    "POSTGRES_UNRESOLVED_TOOL_EFFECT_PREDICATE",
    "SQLITE_INTERRUPTED_PENDING_WORK_PREDICATE",
    "SQLITE_INTERRUPTED_SESSION_WORK_DDL",
    "SQLITE_UNRESOLVED_TOOL_EFFECT_PREDICATE",
    "TOOL_EFFECT_KEY_PREFIX",
    "UNRESOLVED_TOOL_EFFECT_INDEX",
    "UNRESOLVED_TOOL_EFFECT_STATES",
]
