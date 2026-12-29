"""Indexed discovery of interrupted sessions with actionable sweep work across stores."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from cayu.sessions import _page_reads as page_reads
from cayu.sessions.queries import SessionQuery, copy_session_query
from cayu.sessions.records import Session, SessionStatus
from cayu.storage._interrupted_session_work_schema import (
    INTERRUPTED_SESSION_PENDING_WORK_INDEX,
    POSTGRES_INTERRUPTED_PENDING_WORK_PREDICATE,
    POSTGRES_UNRESOLVED_TOOL_EFFECT_PREDICATE,
    SQLITE_INTERRUPTED_PENDING_WORK_PREDICATE,
    SQLITE_UNRESOLVED_TOOL_EFFECT_PREDICATE,
    TOOL_EFFECT_KEY_PREFIX,
    UNRESOLVED_TOOL_EFFECT_INDEX,
    UNRESOLVED_TOOL_EFFECT_STATES,
)

if TYPE_CHECKING:
    from cayu.sessions.queries import SessionListResult


def _of_interrupted(query: SessionQuery | None) -> SessionQuery:
    return copy_session_query(query).model_copy(update={"status": SessionStatus.INTERRUPTED})


def checkpoint_has_interrupted_work(state: Mapping[str, Any] | None) -> bool:
    """Whether an interrupted session's checkpoint carries unfinished sweep work."""

    if not state:
        return False
    if (
        "pending_session_interrupt" in state
        or "approval_resolution_intent" in state
        or "held_tool_calls_taken" in state
    ):
        return True
    finalization = state.get("pending_completion_finalization")
    if isinstance(finalization, Mapping) and "discarded" in finalization:
        return True
    unsaved = state.get("unsaved_bind")
    return (
        isinstance(unsaved, Mapping)
        and unsaved.get("owed_after_stop") is True
        and unsaved.get("reattaches") is not False
    )


def operations_have_unresolved_tool_effect(records: Mapping[str, Any] | None) -> bool:
    """Whether a session has any executing or outcome-unknown tool-effect record."""

    if not records:
        return False
    return any(
        key.startswith(TOOL_EFFECT_KEY_PREFIX)
        and isinstance(record, Mapping)
        and record.get("state") in UNRESOLVED_TOOL_EFFECT_STATES
        for key, record in records.items()
    )


_SQLITE_PENDING_WORK_SOURCE = f"""
    (
        SELECT session_id
        FROM cayu_checkpoints
            INDEXED BY {INTERRUPTED_SESSION_PENDING_WORK_INDEX}
        WHERE {SQLITE_INTERRUPTED_PENDING_WORK_PREDICATE}
    ) AS interrupted_pending_work
    CROSS JOIN cayu_sessions
        ON cayu_sessions.id = interrupted_pending_work.session_id
"""

_SQLITE_UNRESOLVED_EFFECTS_SOURCE = f"""
    (
        SELECT DISTINCT session_id
        FROM cayu_session_operations
            INDEXED BY {UNRESOLVED_TOOL_EFFECT_INDEX}
        WHERE {SQLITE_UNRESOLVED_TOOL_EFFECT_PREDICATE}
    ) AS unresolved_tool_effects
    CROSS JOIN cayu_sessions
        ON cayu_sessions.id = unresolved_tool_effects.session_id
"""

_POSTGRES_PENDING_WORK_SOURCE = f"""
    (
        SELECT session_id
        FROM cayu_checkpoints
        WHERE {POSTGRES_INTERRUPTED_PENDING_WORK_PREDICATE}
    ) AS interrupted_pending_work
    INNER JOIN cayu_sessions
        ON cayu_sessions.id = interrupted_pending_work.session_id
"""

_POSTGRES_UNRESOLVED_EFFECTS_SOURCE = f"""
    (
        SELECT DISTINCT session_id
        FROM cayu_session_operations
        WHERE {POSTGRES_UNRESOLVED_TOOL_EFFECT_PREDICATE}
    ) AS unresolved_tool_effects
    INNER JOIN cayu_sessions
        ON cayu_sessions.id = unresolved_tool_effects.session_id
"""


class MemoryInterruptedSessionWorkMixin:
    """Inspect in-memory checkpoints and operation records directly without copying them."""

    _checkpoints: Any
    _session_operation_records: Any
    _read_session_query_state: Any

    async def _list_interrupted_sessions_with_pending_work(
        self, query: SessionQuery | None = None
    ) -> SessionListResult | None:
        from cayu.sessions import _memory_session_queries as memory_session_queries

        if await page_reads.page_reads_are_bounded():
            return None

        def matches(session: Session) -> bool:
            return checkpoint_has_interrupted_work(self._checkpoints.get(session.id))

        return await memory_session_queries.list_sessions(
            self._read_session_query_state,
            _of_interrupted(query),
            checkpoint_marker=None,
            only=matches,
        )

    async def _list_interrupted_sessions_with_unresolved_tool_effects(
        self, query: SessionQuery | None = None
    ) -> SessionListResult | None:
        from cayu.sessions import _memory_session_queries as memory_session_queries

        if await page_reads.page_reads_are_bounded():
            return None

        def matches(session: Session) -> bool:
            return operations_have_unresolved_tool_effect(
                self._session_operation_records.get(session.id)
            )

        return await memory_session_queries.list_sessions(
            self._read_session_query_state,
            _of_interrupted(query),
            checkpoint_marker=None,
            only=matches,
        )


class SQLiteInterruptedSessionWorkMixin:
    _ownership_clock: Any
    _run_read: Any

    async def _list_interrupted_sessions_with_pending_work(
        self, query: SessionQuery | None = None
    ) -> SessionListResult | None:
        from cayu.storage import _sqlite_session_queries as session_queries

        if await page_reads.page_reads_are_bounded():
            return None
        return await session_queries.list_sessions(
            self._run_read,
            _of_interrupted(query),
            checkpoint_marker=None,
            source_sql=_SQLITE_PENDING_WORK_SOURCE,
            ownership_clock=self._ownership_clock,
        )

    async def _list_interrupted_sessions_with_unresolved_tool_effects(
        self, query: SessionQuery | None = None
    ) -> SessionListResult | None:
        from cayu.storage import _sqlite_session_queries as session_queries

        if await page_reads.page_reads_are_bounded():
            return None
        return await session_queries.list_sessions(
            self._run_read,
            _of_interrupted(query),
            checkpoint_marker=None,
            source_sql=_SQLITE_UNRESOLVED_EFFECTS_SOURCE,
            ownership_clock=self._ownership_clock,
        )


class PostgresInterruptedSessionWorkMixin:
    _ready_connection: Any

    async def _list_interrupted_sessions_with_pending_work(
        self, query: SessionQuery | None = None
    ) -> SessionListResult | None:
        from cayu.storage import _postgres_session_queries as session_queries

        if await page_reads.page_reads_are_bounded():
            return None
        return await session_queries.list_sessions(
            self._ready_connection,
            _of_interrupted(query),
            checkpoint_marker=None,
            source_sql=_POSTGRES_PENDING_WORK_SOURCE,
        )

    async def _list_interrupted_sessions_with_unresolved_tool_effects(
        self, query: SessionQuery | None = None
    ) -> SessionListResult | None:
        from cayu.storage import _postgres_session_queries as session_queries

        if await page_reads.page_reads_are_bounded():
            return None
        return await session_queries.list_sessions(
            self._ready_connection,
            _of_interrupted(query),
            checkpoint_marker=None,
            source_sql=_POSTGRES_UNRESOLVED_EFFECTS_SOURCE,
        )
