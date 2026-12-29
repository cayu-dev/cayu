"""Complete SQLite session query operations with explicit native execution capabilities."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Callable, Collection, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any

from cayu._clock import utc_duration_cutoff
from cayu._validation import (
    require_durable_clean_nonblank as require_clean_nonblank,
)
from cayu.budgets.aggregates import UsageRollupStoreResult
from cayu.budgets.pricing import PriceBook
from cayu.events import (
    EVENT_ID_MAX_CHARS,
    Event,
    EventType,
)
from cayu.execution_units import ToolRoundIdentity, copy_tool_round_identity
from cayu.runtime._child_session_notifications import (
    ChildSessionLifecyclePage,
    ChildSessionLifecycleQuery,
    child_session_notification_storage_key,
)
from cayu.runtime._cost_accounting import CostAccountingSnapshot
from cayu.runtime._usage_accounting import UsageAccountingSnapshot
from cayu.sessions._access_rules import runtime_session_query
from cayu.sessions._child_lifecycle_rules import (
    _child_session_lifecycle_entry,
    _child_session_lifecycle_entry_sort_key,
    _child_session_lifecycle_occurrence,
)
from cayu.sessions._event_snapshot import EventSnapshotConsumer, EventSnapshotFold, fold_snapshot
from cayu.sessions._runtime_publication import _tool_round_lifecycle_event_limit
from cayu.sessions._tool_round_publication_rules import (
    _TOOL_ROUND_LIFECYCLE_EVENT_TYPES,
    _validate_tool_round_call_ids,
)
from cayu.sessions.display import (
    SessionTitleQuery,
    SessionTitleSnapshot,
    copy_title_query,
    title_snapshot,
)
from cayu.sessions.environment_activity import (
    EnvironmentActivityQuery,
    EnvironmentActivitySnapshot,
    copy_environment_activity_query,
    environment_activity_snapshot,
)
from cayu.sessions.event_queries import EventQuery, EventQueryResultTooLarge, copy_event_query
from cayu.sessions.inspection import SESSION_INSPECTION_LABEL_LIMIT, SessionInspectionIdentity
from cayu.sessions.interactions import _validate_interaction_page
from cayu.sessions.lineage import (
    SESSION_LINEAGE_MAX_EVENT_ID_BYTES,
    SESSION_LINEAGE_MAX_IDENTIFIER_BYTES,
    SESSION_LINEAGE_MAX_ORIGIN_EVENTS,
    SESSION_LINEAGE_MAX_TIMESTAMP_BYTES,
    SessionLineageNode,
    SessionLineageOrigin,
    SessionLineageQuery,
    SessionLineageResult,
    copy_session_lineage_query,
    decode_session_lineage_cursor,
    encode_session_lineage_cursor,
)
from cayu.sessions.queries import (
    SessionListResult,
    SessionQuery,
    copy_session_query,
    session_next_cursor,
    session_query_from_aggregate_filter,
)
from cayu.sessions.records import (
    RUNTIME_BUILD_PROVENANCE_METADATA_KEY,
    EventHead,
    EventRecord,
    Session,
    SessionStatus,
    runtime_build_provenance_from_session_metadata,
    stored_event_head,
)
from cayu.sessions.summaries import (
    EventSummary,
)
from cayu.sessions.topology import (
    SessionTopologyCycle,
    SessionTopologyDepthExceeded,
    SessionTopologyNode,
    SessionTopologyQuery,
    SessionTopologyStoreResult,
    build_session_topology_result,
    decode_session_topology_cursor,
)
from cayu.sessions.trace_events import TraceEvent, stored_trace_event, trace_events_of
from cayu.sessions.usage import UsageRollupQuery, copy_usage_rollup_query
from cayu.storage import _session_store_sql as session_store_sql
from cayu.storage import _sqlite_aggregates as sqlite_aggregates
from cayu.storage import _sqlite_records as sqlite_records
from cayu.storage import _tool_usage_sql as tool_usage_sql
from cayu.storage._knowledge_session_index_schema import (
    SQLITE_MAINTENANCE_SOURCES,
    SQLITE_RECHECK_ENTRY,
)
from cayu.storage._sqlite_connection import SQLiteOperationRunner

if TYPE_CHECKING:
    from cayu.budgets.usage import SessionUsageSummary
    from cayu.knowledge.records import KnowledgeRevisionRef
    from cayu.knowledge.usage import KnowledgeLookupTotal
    from cayu.runtime._cost_accounting_refresh import CostAccountingAuthority
    from cayu.runtime._usage_accounting import SessionUsageCache
    from cayu.sessions._access_rules import SessionReadBounds
    from cayu.sessions.tool_usage import ToolCallHeads, ToolUsageTally


_EVENT_QUERY_SESSION_IDS_BATCH_SIZE = 500


SQL_DIALECT = session_store_sql.SessionStoreSqlDialect(
    placeholder="?",
    contains_style="sqlite_nocase_like",
    datetime_param=sqlite_records.format_datetime,
)


# Keep this predicate text aligned with the revision-17 partial index. SQLite
# can prove a parameterized lifecycle subset is covered by that index only when
# the query also carries the index's literal predicate.
PENDING_ACTION_LOOKUP_INDEX_PREDICATE_SQL = """
    event_type IN (
        'tool.call.approval_requested',
        'session.awaiting_user_input',
        'session.interrupted',
        'session.delegated_action.updated',
        'tool.call.started',
        'tool.call.completed',
        'tool.call.failed',
        'tool.call.blocked',
        'tool.call.approval_denied'
    )
    AND pending_action_lookup_key IS NOT NULL
"""


def _event_query_source(query: EventQuery) -> str:
    """Pin cross-session typed window scans to the type/timestamp index.

    With ``ANALYZE`` statistics SQLite can prefer an ordered rowid range for
    ``ORDER BY sequence LIMIT``, which walks the whole event history to find
    rare event types; the index keeps the scan proportional to matching rows.
    """

    if (
        query.event_types
        and (query.since is not None or query.until is not None)
        and query.session_id is None
        and not query.session_ids
        and query.event_id is None
        and query.interaction_id is None
    ):
        return "cayu_events INDEXED BY idx_cayu_events_type_timestamp"
    return "cayu_events"


def _event_query_session_id_batches(
    session_ids: tuple[str, ...],
) -> list[tuple[str, ...]]:
    return [
        session_ids[index : index + _EVENT_QUERY_SESSION_IDS_BATCH_SIZE]
        for index in range(0, len(session_ids), _EVENT_QUERY_SESSION_IDS_BATCH_SIZE)
    ]


_SESSION_TOPOLOGY_COLUMNS = """
    id, agent_name, provider_name, model, parent_session_id,
    causal_budget_id, runtime_name, runtime_version, environment_name,
    status, created_at, updated_at, last_activity_at,
    json_extract(metadata_json, '$."cayu:runtime_build_provenance"')
        AS runtime_build_provenance_json
"""


_SESSION_TOPOLOGY_PROJECTED_COLUMNS = """
    id, agent_name, provider_name, model, parent_session_id,
    causal_budget_id, runtime_name, runtime_version, environment_name,
    status, created_at, updated_at, last_activity_at,
    runtime_build_provenance_json
"""


def _session_topology_node_from_sqlite_row(row: sqlite3.Row) -> SessionTopologyNode:
    return SessionTopologyNode(
        id=row["id"],
        agent_name=row["agent_name"],
        provider_name=row["provider_name"],
        model=row["model"],
        parent_session_id=row["parent_session_id"],
        causal_budget_id=row["causal_budget_id"],
        runtime_name=row["runtime_name"],
        runtime_version=row["runtime_version"],
        runtime_build_provenance=runtime_build_provenance_from_session_metadata(
            {}
            if row["runtime_build_provenance_json"] is None
            else {
                RUNTIME_BUILD_PROVENANCE_METADATA_KEY: json.loads(
                    row["runtime_build_provenance_json"]
                )
            }
        ),
        environment_name=row["environment_name"],
        status=SessionStatus(row["status"]),
        created_at=sqlite_records.parse_datetime(row["created_at"]),
        updated_at=sqlite_records.parse_datetime(row["updated_at"]),
        last_activity_at=sqlite_records.parse_datetime(row["last_activity_at"]),
    )


async def inspect_identity(
    run_read: SQLiteOperationRunner, session_id: str
) -> SessionInspectionIdentity:
    session_id = require_clean_nonblank(session_id, "session_id")

    def query(connection: sqlite3.Connection) -> SessionInspectionIdentity:
        row = connection.execute(
            """
            SELECT id, agent_name, provider_name, model, parent_session_id,
                   causal_budget_id, runtime_name, runtime_version, environment_name,
                   status, created_at, updated_at, last_activity_at, run_epoch,
                   json_extract(
                       metadata_json,
                       '$."cayu:runtime_build_provenance"'
                   ) AS runtime_build_provenance_json
            FROM cayu_sessions
            WHERE id = ?
            """,
            (session_id,),
        ).fetchone()
        if row is None:
            raise KeyError(session_id)
        label_rows = connection.execute(
            """
            SELECT key, value,
                   (SELECT COUNT(*)
                    FROM cayu_session_labels
                    WHERE session_id = ?) AS label_count
            FROM cayu_session_labels
            WHERE session_id = ?
            ORDER BY key ASC
            LIMIT ?
            """,
            (session_id, session_id, SESSION_INSPECTION_LABEL_LIMIT),
        ).fetchall()
        label_count = 0 if not label_rows else label_rows[0]["label_count"]
        return SessionInspectionIdentity(
            id=row["id"],
            agent_name=row["agent_name"],
            provider_name=row["provider_name"],
            model=row["model"],
            parent_session_id=row["parent_session_id"],
            causal_budget_id=row["causal_budget_id"],
            runtime_name=row["runtime_name"],
            runtime_version=row["runtime_version"],
            runtime_build_provenance=runtime_build_provenance_from_session_metadata(
                {}
                if row["runtime_build_provenance_json"] is None
                else {
                    RUNTIME_BUILD_PROVENANCE_METADATA_KEY: json.loads(
                        row["runtime_build_provenance_json"]
                    )
                }
            ),
            environment_name=row["environment_name"],
            status=SessionStatus(row["status"]),
            created_at=sqlite_records.parse_datetime(row["created_at"]),
            updated_at=sqlite_records.parse_datetime(row["updated_at"]),
            last_activity_at=sqlite_records.parse_datetime(row["last_activity_at"]),
            run_epoch=row["run_epoch"],
            labels={label_row["key"]: label_row["value"] for label_row in label_rows},
            label_count=label_count,
            labels_truncated=label_count > len(label_rows),
        )

    return await run_read(query)


async def load_events(run_read: SQLiteOperationRunner, session_id: str) -> list[Event]:
    from cayu.resource_access import current_data_bounds

    access_bounds = await current_data_bounds()
    session_id = require_clean_nonblank(session_id, "session_id")

    def query(connection: sqlite3.Connection) -> list[sqlite3.Row]:
        if not sqlite_records.session_exists(connection, session_id):
            raise KeyError(f"Session not found: {session_id}")
        rows = connection.execute(
            f"""
            SELECT {", ".join(sqlite_records.EVENT_COLUMN_NAMES)}
            FROM cayu_events
            WHERE session_id = ?
            ORDER BY sequence ASC
            """,
            (session_id,),
        ).fetchall()
        return rows

    from cayu.storage._session_access_records import sqlite_owner_read

    rows = await run_read(
        lambda connection: sqlite_owner_read(connection, access_bounds, session_id, query)
    )
    return await asyncio.to_thread(lambda: [sqlite_records.event_from_row(row) for row in rows])


async def load_user_input_supersession_events(
    run_read: SQLiteOperationRunner, session_id: str, input_id: str
) -> list[Event]:
    from cayu.sessions.pending_actions import pending_action_lookup_key

    session_id = require_clean_nonblank(session_id, "session_id")
    input_id = require_clean_nonblank(input_id, "input_id")
    lookup_key = pending_action_lookup_key(input_id)

    def query(connection: sqlite3.Connection) -> list[Event]:
        if not sqlite_records.session_exists(connection, session_id):
            raise KeyError(f"Session not found: {session_id}")
        rows = connection.execute(
            f"SELECT {', '.join(sqlite_records.EVENT_COLUMN_NAMES)} FROM cayu_events "
            "INDEXED BY idx_cayu_events_pending_action_lookup "
            "WHERE session_id = ? AND pending_action_lookup_key = ? "
            "AND event_type = ? AND "
            f"({PENDING_ACTION_LOOKUP_INDEX_PREDICATE_SQL}) "
            "AND json_extract(payload_json, "
            "'$.user_input_supersession_intent.input_id') = ? "
            "ORDER BY sequence ASC LIMIT 2",
            (
                session_id,
                lookup_key,
                str(EventType.SESSION_INTERRUPTED),
                input_id,
            ),
        ).fetchall()
        return [sqlite_records.event_from_row(row) for row in rows]

    return await run_read(query)


async def load_tool_round_lifecycle_events(
    run_read: SQLiteOperationRunner, session_id: str, tool_call_ids: list[str] | tuple[str, ...]
) -> list[Event]:
    from cayu.sessions.pending_actions import pending_action_lookup_key

    session_id = require_clean_nonblank(session_id, "session_id")
    copied_ids = _validate_tool_round_call_ids(tool_call_ids, "tool_call_ids")
    lookup_keys = tuple(pending_action_lookup_key(call_id) for call_id in copied_ids)
    lifecycle_event_types = tuple(
        sorted(str(event_type) for event_type in _TOOL_ROUND_LIFECYCLE_EVENT_TYPES)
    )

    def query(connection: sqlite3.Connection) -> list[Event]:
        if not sqlite_records.session_exists(connection, session_id):
            raise KeyError(f"Session not found: {session_id}")
        event_type_placeholders = ", ".join("?" for _ in lifecycle_event_types)
        rows = connection.execute(
            f"SELECT {', '.join(sqlite_records.EVENT_COLUMN_NAMES)} FROM cayu_events "
            "INDEXED BY idx_cayu_events_pending_action_lookup "
            f"WHERE session_id = ? AND pending_action_lookup_key IN "
            "(SELECT value FROM json_each(?)) AND event_type IN "
            f"({event_type_placeholders}) AND "
            f"({PENDING_ACTION_LOOKUP_INDEX_PREDICATE_SQL}) "
            "ORDER BY sequence ASC LIMIT ?",
            (
                session_id,
                json.dumps(lookup_keys),
                *lifecycle_event_types,
                _tool_round_lifecycle_event_limit(copied_ids) + 1,
            ),
        ).fetchall()
        if len(rows) > _tool_round_lifecycle_event_limit(copied_ids):
            raise ValueError("Tool-round lifecycle evidence exceeds the publication limit.")
        return [sqlite_records.event_from_row(row) for row in rows]

    return await run_read(query)


async def load_tool_round_lifecycle_events_for_round(
    run_read: SQLiteOperationRunner,
    session_id: str,
    tool_call_ids: list[str] | tuple[str, ...],
    *,
    tool_round_identity: ToolRoundIdentity,
) -> list[Event]:
    from cayu.sessions.pending_actions import pending_action_lookup_key

    session_id = require_clean_nonblank(session_id, "session_id")
    copied_ids = _validate_tool_round_call_ids(tool_call_ids, "tool_call_ids")
    tool_round_identity = copy_tool_round_identity(tool_round_identity)
    lookup_keys = tuple(pending_action_lookup_key(call_id) for call_id in copied_ids)
    lifecycle_event_types = tuple(
        sorted(str(event_type) for event_type in _TOOL_ROUND_LIFECYCLE_EVENT_TYPES)
    )

    def query(connection: sqlite3.Connection) -> list[Event]:
        if not sqlite_records.session_exists(connection, session_id):
            raise KeyError(f"Session not found: {session_id}")
        event_type_placeholders = ", ".join("?" for _ in lifecycle_event_types)
        rows = connection.execute(
            f"SELECT {', '.join(sqlite_records.EVENT_COLUMN_NAMES)} FROM cayu_events "
            "INDEXED BY idx_cayu_events_pending_action_lookup "
            f"WHERE session_id = ? AND pending_action_lookup_key IN "
            "(SELECT value FROM json_each(?)) AND event_type IN "
            f"({event_type_placeholders}) AND "
            f"({PENDING_ACTION_LOOKUP_INDEX_PREDICATE_SQL}) "
            "AND (json_extract(payload_json, '$.tool_round_id') = ? "
            "OR (json_extract(payload_json, '$.model_step_id') = ? "
            "AND json_extract(payload_json, '$.model_attempt_id') = ?) "
            "OR cayu_is_execution_unit_id("
            "json_extract(payload_json, '$.tool_round_id'), 'tool_round_id') = 0 "
            "OR cayu_is_execution_unit_id("
            "json_extract(payload_json, '$.model_step_id'), 'model_step_id') = 0 "
            "OR cayu_is_execution_unit_id("
            "json_extract(payload_json, '$.model_attempt_id'), 'model_attempt_id') = 0) "
            "ORDER BY sequence ASC LIMIT ?",
            (
                session_id,
                json.dumps(lookup_keys),
                *lifecycle_event_types,
                tool_round_identity.tool_round_id,
                tool_round_identity.model_step_id,
                tool_round_identity.model_attempt_id,
                _tool_round_lifecycle_event_limit(copied_ids) + 1,
            ),
        ).fetchall()
        if len(rows) > _tool_round_lifecycle_event_limit(copied_ids):
            raise ValueError("Tool-round lifecycle evidence exceeds the publication limit.")
        return [sqlite_records.event_from_row(row) for row in rows]

    return await run_read(query)


@runtime_session_query
async def query_event_heads(run_read: SQLiteOperationRunner, query: EventQuery) -> list[EventHead]:
    query = copy_event_query(query)
    if len(query.session_ids) > _EVENT_QUERY_SESSION_IDS_BATCH_SIZE:
        return [EventHead.of(record) for record in await query_events(run_read, query)]
    plan = session_store_sql.build_event_query_sql(query, dialect=SQL_DIALECT)
    params = [*plan.params, query.limit]
    source = _event_query_source(query)

    def run_query(connection: sqlite3.Connection) -> list[EventHead]:
        rows = connection.execute(
            f"""
            SELECT cayu_events.sequence, cayu_events.session_id, cayu_events.event_id,
                   cayu_events.event_type, cayu_events.timestamp
            FROM {source}
            JOIN cayu_sessions ON cayu_sessions.id = cayu_events.session_id
            {plan.where_sql}
            ORDER BY cayu_events.sequence {plan.order_direction}
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [stored_event_head(*row) for row in rows]

    return await run_read(run_query)


@runtime_session_query
async def query_trace_events(
    run_read: SQLiteOperationRunner, query: EventQuery
) -> list[TraceEvent]:
    query = copy_event_query(query)
    if len(query.session_ids) > _EVENT_QUERY_SESSION_IDS_BATCH_SIZE:
        return trace_events_of(await query_events(run_read, query))
    plan = session_store_sql.build_event_query_sql(query, dialect=SQL_DIALECT)
    params = [*plan.params, query.limit]
    source = _event_query_source(query)

    def run_query(connection: sqlite3.Connection) -> list[TraceEvent]:
        # Every cayu_events column read here sits before payload_json, so no
        # row's payload overflow pages are read.
        rows = connection.execute(
            f"""
            SELECT cayu_events.sequence, cayu_events.session_id, cayu_events.event_id,
                   cayu_events.event_type, cayu_events.timestamp,
                   cayu_events.interaction_id, cayu_events.agent_name,
                   cayu_events.environment_name, cayu_events.workflow_name,
                   cayu_events.tool_name, trace.payload_bytes, trace.payload_json
            FROM {source}
            JOIN cayu_sessions ON cayu_sessions.id = cayu_events.session_id
            JOIN cayu_trace_events AS trace ON trace.sequence = cayu_events.sequence
            {plan.where_sql}
            ORDER BY cayu_events.sequence {plan.order_direction}
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [
            stored_trace_event(
                stored_event_head(*row[:5]),
                interaction_id=row[5],
                agent_name=row[6],
                environment_name=row[7],
                workflow_name=row[8],
                tool_name=row[9],
                payload_bytes=row[10],
                payload=row[11],
            )
            for row in rows
        ]

    return await run_read(run_query)


@runtime_session_query
async def query_events(
    run_read: SQLiteOperationRunner, query: EventQuery | None = None
) -> list[EventRecord]:
    query = copy_event_query(query)
    if len(query.session_ids) > _EVENT_QUERY_SESSION_IDS_BATCH_SIZE:
        return await _query_events_by_session_id_batches(run_read, query)

    plan = session_store_sql.build_event_query_sql(query, dialect=SQL_DIALECT)
    params = [*plan.params, query.limit]
    source = _event_query_source(query)

    def run_query(connection: sqlite3.Connection) -> list[EventRecord]:
        event_columns = ", ".join(
            f"cayu_events.{name}" for name in sqlite_records.EVENT_COLUMN_NAMES
        )
        rows = connection.execute(
            f"""
            SELECT cayu_events.sequence, {event_columns}
            FROM {source}
            JOIN cayu_sessions ON cayu_sessions.id = cayu_events.session_id
            {plan.where_sql}
            ORDER BY cayu_events.sequence {plan.order_direction}
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [sqlite_records.stored_event_record_from_row(row) for row in rows]

    return await run_read(run_query)


@runtime_session_query
async def event_exists(run_read: SQLiteOperationRunner, query: EventQuery) -> bool:
    plan = session_store_sql.build_accounting_event_query_sql(query, dialect=SQL_DIALECT)

    def read(connection: sqlite3.Connection) -> bool:
        return (
            connection.execute(
                "SELECT EXISTS(SELECT 1 FROM cayu_events "
                "JOIN cayu_sessions ON cayu_sessions.id = cayu_events.session_id "
                f"{plan.where_sql})",
                plan.params,
            ).fetchone()[0]
            == 1
        )

    return await run_read(read)


@runtime_session_query
async def read_usage_accounting(
    run_read: SQLiteOperationRunner,
    query: EventQuery,
    *,
    by_session: bool = False,
    by_identity: bool = False,
    usage_cache: SessionUsageCache,
) -> UsageAccountingSnapshot:
    from cayu.runtime._usage_accounting import (
        USAGE_ACCOUNTING_FULL_PAYLOAD_TYPES,
        USAGE_ACCOUNTING_PAGE_SIZE,
        SessionUsageCache,
        UsageAccountingReducer,
        UsageAccountingRow,
        usage_accounting_query,
    )

    query = usage_accounting_query(query)
    plan = session_store_sql.build_accounting_event_query_sql(query, dialect=SQL_DIALECT)
    full_payload_types = ", ".join(
        f"'{event_type}'" for event_type in USAGE_ACCOUNTING_FULL_PAYLOAD_TYPES
    )
    cached_session_id = SessionUsageCache.session_scope(
        query, by_session=by_session, by_identity=by_identity
    )

    def read(connection: sqlite3.Connection) -> UsageAccountingSnapshot:
        with connection:
            connection.execute("BEGIN")
            generation_row = connection.execute(
                "SELECT generation FROM cayu_accounting_state WHERE singleton = 1"
            ).fetchone()
            if generation_row is None:
                raise RuntimeError("Accounting deletion revision is missing.")
            generation = generation_row[0]
            read_query = query
            read_plan = plan
            prior = None
            boundary = 0
            if cached_session_id is not None:
                prior = usage_cache.resume_after(cached_session_id, generation)
                if prior is not None:
                    # A cached scope carries no access bounds, so this plan
                    # adds only the sequence cursor to the one built above.
                    read_query = copy_event_query(
                        query, update={"after_sequence": prior.scanned_through}
                    )
                    read_plan = session_store_sql.build_accounting_event_query_sql(
                        read_query, dialect=SQL_DIALECT
                    )
                # SQLite serializes writers, so later commits land above this.
                boundary = (
                    connection.execute(
                        "SELECT MAX(sequence) FROM cayu_events WHERE session_id = ?",
                        (cached_session_id,),
                    ).fetchone()[0]
                    or 0
                )
            reducer = UsageAccountingReducer(
                read_query, by_session=by_session, by_identity=by_identity
            )
            # One statement holds one read snapshot. fetchmany bounds hydration;
            # query.limit is a page size, never a cap on authoritative history.
            # The trigger-maintained narrow copy holds every payload member the
            # reducer reads, except for an event without ``usage_metrics``,
            # whose raw-usage normalization reads its whole payload.
            cursor = connection.execute(
                "SELECT cayu_events.sequence, cayu_events.session_id, cayu_events.event_type, "
                "CASE WHEN narrow.sequence IS NULL OR ("
                f"cayu_events.event_type IN ({full_payload_types}) "
                "AND json_type(narrow.payload_json, '$.usage_metrics') IS NULL"
                ") THEN cayu_events.payload_json ELSE narrow.payload_json END AS payload_json "
                "FROM cayu_events "
                "JOIN cayu_sessions ON cayu_sessions.id = cayu_events.session_id "
                "LEFT JOIN cayu_usage_events AS narrow ON narrow.sequence = cayu_events.sequence "
                f"{read_plan.where_sql} ORDER BY cayu_events.sequence ASC",
                read_plan.params,
            )
            try:
                while rows := cursor.fetchmany(USAGE_ACCOUNTING_PAGE_SIZE):
                    reducer.add_rows(
                        [
                            UsageAccountingRow(
                                sequence=row[0],
                                session_id=row[1],
                                type=row[2],
                                payload=json.loads(row[3]),
                            )
                            for row in rows
                        ]
                    )
            finally:
                cursor.close()
            if cached_session_id is not None:
                return usage_cache.settle(
                    cached_session_id,
                    generation,
                    prior,
                    reducer.snapshot(),
                    boundary=boundary,
                )
            return reducer.snapshot().model_copy(update={"generation": generation})

    return await run_read(read)


_SQLITE_READONLY_CODES = frozenset(
    code
    for name in (
        "SQLITE_READONLY",
        "SQLITE_READONLY_RECOVERY",
        "SQLITE_READONLY_CANTLOCK",
        "SQLITE_READONLY_ROLLBACK",
        "SQLITE_READONLY_DBMOVED",
        "SQLITE_READONLY_CANTINIT",
        "SQLITE_READONLY_DIRECTORY",
    )
    if (code := getattr(sqlite3, name, None)) is not None
)


def _is_sqlite_readonly_error(exc: sqlite3.OperationalError) -> bool:
    code = getattr(exc, "sqlite_errorcode", None)
    if code in _SQLITE_READONLY_CODES:
        return True
    return "readonly" in str(exc).lower()


async def _persist_cost_checkpoint(
    run_write: SQLiteOperationRunner,
    pending: Any,
) -> None:
    from cayu.storage._cost_checkpoint_schema import upsert_cost_checkpoint_sql

    statement, params = upsert_cost_checkpoint_sql(pending, postgres=False)

    def write(connection: sqlite3.Connection) -> None:
        with connection:
            connection.execute(statement, params)

    try:
        await run_write(write)
    except sqlite3.OperationalError as exc:
        if not _is_sqlite_readonly_error(exc):
            raise


@runtime_session_query
async def read_cost_accounting(
    run_read: SQLiteOperationRunner,
    query: EventQuery,
    pricing: PriceBook,
    *,
    currency: str = "USD",
    details: bool = False,
    by_session: bool = False,
    additional_events: tuple[Event, ...] = (),
    max_detail_bytes: int | None = None,
    previous: CostAccountingSnapshot | None = None,
    cost_authority: CostAccountingAuthority,
    fork_lineage_owner: str | None = None,
    without_reservation_for: str | None = None,
    reserved_for: str | None = None,
    reported_charges: bool = False,
    run_write: SQLiteOperationRunner | None = None,
) -> CostAccountingSnapshot:
    from cayu.runtime._cost_accounting import (
        COST_ACCOUNTING_PAGE_SIZE,
        cost_accounting_query,
        cost_pending_events,
        require_no_pending_for_reservation_filter,
    )
    from cayu.runtime._cost_accounting_refresh import (
        CostAccountingRead,
        build_pending_checkpoint_write,
        cost_accounting_cursor,
        cost_checkpoint_persist_window_key,
        cost_checkpoint_scope_eligible,
        parse_stored_cost_checkpoint_rows,
        select_cost_checkpoint_baseline,
    )
    from cayu.sessions._access_rules import _query_bounds
    from cayu.storage._cost_accounting_sql import (
        changed_cost_groups_statement,
        cost_boundary_statement,
        cost_group_lookup_statement,
        cost_group_statement,
    )
    from cayu.storage._cost_checkpoint_schema import (
        PendingCostCheckpointWrite,
        load_cost_checkpoints_sql,
    )

    if type(details) is not bool or type(by_session) is not bool:
        raise TypeError("Cost accounting output flags must be bools.")
    if previous is not None and type(previous) is not CostAccountingSnapshot:
        raise TypeError("previous must be a CostAccountingSnapshot.")
    query = cost_accounting_query(query)
    pending = cost_pending_events(query, additional_events)
    filters, lineage = session_store_sql.cost_read_filter_clauses(
        fork_lineage_owner=fork_lineage_owner,
        without_reservation_for=without_reservation_for,
        dialect=SQL_DIALECT,
        reserved_for=reserved_for,
    )
    require_no_pending_for_reservation_filter(
        without_reservation_for, additional_events, reserved_for
    )
    bounded = _query_bounds.get() is not None
    no_cursor = bool(filters) or bounded or bool(query.labels)
    if no_cursor:
        # Filtered, access-bounded, or label-matched reads depend on predicates
        # outside the cursor's scope or mutable session labels.
        previous = None
    pricing_snapshot, normalized_currency, base_cursor = cost_accounting_cursor(
        query, pricing, currency, reported_charges
    )
    eligible = cost_checkpoint_scope_eligible(
        query, details=details, by_session=by_session, filtered=bool(filters)
    )
    persist_window_key = cost_checkpoint_persist_window_key(query) if eligible else None
    plan = session_store_sql.build_accounting_event_query_sql(
        query, dialect=SQL_DIALECT, extra_after_sequence_clauses=filters
    )

    def read(
        connection: sqlite3.Connection,
    ) -> tuple[CostAccountingSnapshot, PendingCostCheckpointWrite | None]:
        with connection:
            connection.execute("BEGIN")
            generation_row = connection.execute(
                "SELECT generation FROM cayu_accounting_state WHERE singleton = 1"
            ).fetchone()
            if generation_row is None:
                raise RuntimeError("Accounting deletion revision is missing.")
            generation = generation_row[0]
            scoped_pending = pending
            if query.causal_budget_id is not None and pending:
                allowed_sessions = {
                    row[0]
                    for row in connection.execute(
                        "SELECT id FROM cayu_sessions WHERE causal_budget_id = ? "
                        "AND id IN (SELECT value FROM json_each(?))",
                        (
                            query.causal_budget_id,
                            json.dumps([event.session_id for event in pending]),
                        ),
                    )
                }
                scoped_pending = tuple(
                    event for event in pending if event.session_id in allowed_sessions
                )
            if lineage is not None and scoped_pending:
                owned_sessions = {
                    row[0]
                    for row in connection.execute(
                        "SELECT id FROM cayu_sessions WHERE id IN (SELECT value FROM json_each(?)) "
                        f"AND {lineage.sql}",
                        (
                            json.dumps([event.session_id for event in scoped_pending]),
                            *lineage.params,
                        ),
                    )
                }
                scoped_pending = tuple(
                    event for event in scoped_pending if event.session_id in owned_sessions
                )
            scoped_pending = tuple(
                event
                for event in scoped_pending
                if connection.execute(
                    "SELECT 1 FROM cayu_events "
                    "JOIN cayu_sessions ON cayu_sessions.id = cayu_events.session_id "
                    f"{plan.where_sql} AND cayu_events.session_id = ? AND cayu_events.event_id = ? LIMIT 1",
                    (*plan.params, event.session_id, event.id),
                ).fetchone()
                is None
            )
            boundary_sql, boundary_params = cost_boundary_statement(query, dialect=SQL_DIALECT)
            boundary = connection.execute(boundary_sql, boundary_params).fetchone()[0] or 0
            selected_previous = previous
            existing_target = None
            repair = None
            if eligible:
                checkpoint_rows = connection.execute(
                    load_cost_checkpoints_sql(postgres=False),
                    (base_cursor.scope_digest, base_cursor.pricing_digest),
                ).fetchall()
                loaded = parse_stored_cost_checkpoint_rows(
                    checkpoint_rows,
                    scope_digest=base_cursor.scope_digest,
                    pricing_digest=base_cursor.pricing_digest,
                    generation=generation,
                    currency=normalized_currency,
                    expected_session_id=query.causal_budget_id or "cost-query",
                    persist_window_key=persist_window_key,
                )
                selected_previous = select_cost_checkpoint_baseline(
                    query,
                    cursor=base_cursor.model_copy(update={"generation": generation}),
                    authority=cost_authority,
                    caller_previous=previous,
                    checkpoints=loaded.valid,
                )
                existing_target = loaded.existing_target
                repair = loaded.repair
            reducer = CostAccountingRead(
                query,
                pricing_snapshot,
                currency=normalized_currency,
                reported_charges=reported_charges,
                details=details,
                max_detail_bytes=max_detail_bytes,
                previous=selected_previous,
                generation=generation,
                through_sequence=boundary,
                authority=cost_authority,
                by_session=by_session,
                additional_events=scoped_pending,
                _pricing_is_snapshot=True,
            )
            source_plan = session_store_sql.build_accounting_event_query_sql(
                reducer.source_query, dialect=SQL_DIALECT, extra_after_sequence_clauses=filters
            )
            event_columns = ", ".join(
                f"cayu_events.{name}" for name in sqlite_records.EVENT_COLUMN_NAMES
            )
            columns = f"cayu_events.sequence, {event_columns}"

            def add_group(key: tuple[str, bool, str]) -> None:
                statement, params = cost_group_lookup_statement(
                    columns=columns, plan=source_plan, key=key, postgres=False
                )
                cursor = connection.execute(statement, params)
                try:
                    while rows := cursor.fetchmany(COST_ACCOUNTING_PAGE_SIZE):
                        for row in rows:
                            reducer.add(row["sequence"], sqlite_records.event_from_row(row))
                finally:
                    cursor.close()

            if reducer.incremental:
                assert reducer.previous is not None
                unchanged_window = (
                    query.since == reducer.old_query.since
                    and query.until == reducer.old_query.until
                    and reducer.previous.through_sequence >= boundary
                )
                if not unchanged_window:
                    statement, params = changed_cost_groups_statement(reducer, dialect=SQL_DIALECT)
                    cursor = connection.execute(statement, params)
                    try:
                        while groups := cursor.fetchmany(COST_ACCOUNTING_PAGE_SIZE):
                            for group in groups:
                                add_group(
                                    (
                                        group[0],
                                        group[1] is not None,
                                        group[1] if group[1] is not None else group[2],
                                    )
                                )
                    finally:
                        cursor.close()
                for key in reducer.remaining_pending_keys:
                    add_group(key)
            else:
                statement, group_params = cost_group_statement(
                    columns=columns, where_sql=source_plan.where_sql, postgres=False
                )
                cursor = connection.execute(statement, (*group_params, *source_plan.params))
                try:
                    while rows := cursor.fetchmany(COST_ACCOUNTING_PAGE_SIZE):
                        for row in rows:
                            reducer.add(row["sequence"], sqlite_records.event_from_row(row))
                finally:
                    cursor.close()
            snapshot = reducer.snapshot()
            pending_write = (
                build_pending_checkpoint_write(
                    snapshot,
                    persist_window_key=persist_window_key,
                    existing_target=existing_target,
                    repair=repair,
                )
                if eligible
                else None
            )
            return (
                snapshot if not no_cursor else snapshot.model_copy(update={"cursor": None}),
                pending_write,
            )

    snapshot, pending_write = await run_read(read)
    if pending_write is not None and run_write is not None:
        await _persist_cost_checkpoint(run_write, pending_write)
    return snapshot


@runtime_session_query
async def query_events_bounded(
    run_read: SQLiteOperationRunner, query: EventQuery, *, max_bytes: int
) -> list[EventRecord]:
    fold = EventSnapshotFold(query, max_bytes=max_bytes, max_pages=1)

    def read(connection: sqlite3.Connection) -> list[EventRecord]:
        connection.execute("BEGIN")
        try:
            return _query_events_bounded_snapshot(connection, fold.query, max_bytes=max_bytes)
        finally:
            connection.rollback()

    return await run_read(read)


@runtime_session_query
async def query_events_bounded_many(
    run_read: SQLiteOperationRunner, queries: Sequence[EventQuery], *, max_bytes: int
) -> list[list[EventRecord] | EventQueryResultTooLarge]:
    bounded = [
        EventSnapshotFold(query, max_bytes=max_bytes, max_pages=1).query for query in queries
    ]

    def read(connection: sqlite3.Connection) -> list[list[EventRecord] | EventQueryResultTooLarge]:
        connection.execute("BEGIN")
        try:
            results: list[list[EventRecord] | EventQueryResultTooLarge] = []
            for query in bounded:
                try:
                    results.append(
                        _query_events_bounded_snapshot(connection, query, max_bytes=max_bytes)
                    )
                except EventQueryResultTooLarge as error:
                    results.append(error)
            return results
        finally:
            connection.rollback()

    return await run_read(read)


@runtime_session_query
async def fold_event_snapshot(
    run_read: SQLiteOperationRunner,
    query: EventQuery,
    consume: EventSnapshotConsumer,
    *,
    max_bytes: int,
    max_pages: int | None = None,
) -> int:
    fold = EventSnapshotFold(query, max_bytes=max_bytes, max_pages=max_pages)

    def read(connection: sqlite3.Connection) -> int:
        connection.execute("BEGIN")
        try:
            return fold_snapshot(
                fold,
                lambda page: _query_events_bounded_snapshot(connection, page, max_bytes=max_bytes),
                consume,
            )
        finally:
            connection.rollback()

    return await run_read(read)


@runtime_session_query
async def knowledge_lookup_totals(
    run_read: SQLiteOperationRunner, identities: Collection[tuple[str, str]]
) -> tuple[dict[tuple[str, str], tuple[int, datetime | None]], int]:
    """Read lookup counts for the requested pairs from ``cayu_knowledge_lookup_totals``.

    Matches ``fold_knowledge_lookup_totals``; the totals are trigger-maintained.
    The sequence is the snapshot's newest event of any type.
    """

    wanted = list(dict.fromkeys(identities))
    newest_plan = session_store_sql.build_event_query_sql(EventQuery(limit=1), dialect=SQL_DIALECT)

    def read(
        connection: sqlite3.Connection,
    ) -> tuple[dict[tuple[str, str], tuple[int, datetime | None]], int]:
        totals: dict[tuple[str, str], tuple[int, datetime | None]] = dict.fromkeys(
            wanted, (0, None)
        )
        connection.execute("BEGIN")
        try:
            newest = connection.execute(
                f"""
                SELECT cayu_events.sequence
                FROM cayu_events
                JOIN cayu_sessions ON cayu_sessions.id = cayu_events.session_id
                {newest_plan.where_sql}
                ORDER BY cayu_events.sequence DESC
                LIMIT 1
                """,
                newest_plan.params,
            ).fetchone()
            rows = (
                connection.execute(
                    """
                    SELECT totals.namespace, totals.entry_id, totals.lookups,
                           totals.last_lookup_at
                    FROM json_each(?) AS wanted
                    JOIN cayu_knowledge_lookup_totals AS totals
                      ON totals.namespace = json_extract(wanted.value, '$[0]')
                     AND totals.entry_id = json_extract(wanted.value, '$[1]')
                    """,
                    (json.dumps(wanted),),
                ).fetchall()
                if wanted
                else []
            )
        finally:
            connection.rollback()
        for row in rows:
            totals[(str(row["namespace"]), str(row["entry_id"]))] = (
                int(row["lookups"]),
                sqlite_records.parse_datetime(row["last_lookup_at"]),
            )
        return totals, 0 if newest is None else int(newest[0])

    return await run_read(read)


async def stored_knowledge_lookup_totals(
    run_read: SQLiteOperationRunner,
) -> dict[tuple[str, str], KnowledgeLookupTotal]:
    """Every row of ``cayu_knowledge_lookup_totals``, for the recompute check."""

    from cayu.knowledge.usage import KnowledgeLookupTotal

    def read(connection: sqlite3.Connection) -> dict[tuple[str, str], KnowledgeLookupTotal]:
        rows = connection.execute(
            "SELECT namespace, entry_id, lookups, sessions, last_lookup_at "
            "FROM cayu_knowledge_lookup_totals"
        ).fetchall()
        return {
            (str(row["namespace"]), str(row["entry_id"])): KnowledgeLookupTotal(
                int(row["lookups"]),
                int(row["sessions"]),
                sqlite_records.parse_datetime(row["last_lookup_at"]),
            )
            for row in rows
        }

    return await run_read(read)


# Which merge sessions were asked about all of one group of ``merge_source_groups``.
_MERGE_SESSION_HAS_A_GROUP = f"""EXISTS (
    SELECT 1 FROM json_each(:groups) AS one WHERE NOT EXISTS (
        SELECT 1 FROM json_each(one.value) AS wanted WHERE NOT EXISTS (
            SELECT 1 FROM json_each({SQLITE_MAINTENANCE_SOURCES}) AS source
            WHERE json_extract(source.value, '$.entry_id')
                = json_extract(wanted.value, '$.entry_id')
            AND json_extract(source.value, '$.revision') = coalesce(
                json_extract(wanted.value, '$.revision'),
                json_extract(source.value, '$.revision')
            )
        )
    )
)"""
# ``holds`` is 0 for the sessions that wrote the entry, which the preview names itself. CROSS
# JOIN keeps the lineage outside, so that the children come from the index on their parent.
KNOWLEDGE_READER_SESSIONS_SQL = f"""
WITH RECURSIVE shown(id) AS (
    SELECT session_id FROM cayu_events
    WHERE event_type = '{EventType.KNOWLEDGE_LOOKUP}'
    AND coalesce(json_extract(payload_json, '$.store_id') = :store_id, 1)
    AND EXISTS (
        SELECT 1 FROM json_each(payload_json, CASE
            WHEN json_type(payload_json, '$.shown_ids') IS NULL THEN '$.entry_ids'
            ELSE '$.shown_ids' END) AS one
        WHERE one.value = :entry_id AND typeof(one.key) = 'integer'
    )
    UNION
    SELECT id FROM cayu_sessions WHERE {SQLITE_RECHECK_ENTRY} = :entry_id
    UNION
    SELECT id FROM cayu_sessions
    WHERE {SQLITE_MAINTENANCE_SOURCES} IS NOT NULL AND {_MERGE_SESSION_HAS_A_GROUP}
),
lineage(id, holds) AS (
    SELECT id, 1 FROM shown
    UNION SELECT value, 0 FROM json_each(:written_by)
    UNION SELECT child.id, 1 FROM lineage
    CROSS JOIN cayu_sessions AS child ON child.parent_session_id = lineage.id
)
SELECT DISTINCT id FROM lineage WHERE holds AND id > :after ORDER BY id LIMIT :limit
"""


async def knowledge_reader_sessions(
    run_read: SQLiteOperationRunner,
    entry_id: str,
    *,
    store_id: str | None,
    merged_from: Collection[Collection[KnowledgeRevisionRef]],
    written_by: Collection[str],
    limit: int,
    after: str | None,
) -> list[str]:
    """One page of the sessions that were shown the entry, by id."""

    from cayu.sessions.knowledge_usage import merge_source_groups

    wanted = {
        "entry_id": entry_id,
        "store_id": store_id,
        "groups": json.dumps(merge_source_groups(entry_id, merged_from)),
        "written_by": json.dumps(list(written_by)),
        "after": "" if after is None else after,
        "limit": limit,
    }

    def read(connection: sqlite3.Connection) -> list[str]:
        rows = connection.execute(KNOWLEDGE_READER_SESSIONS_SQL, wanted).fetchall()
        return [str(row["id"]) for row in rows]

    return await run_read(read)


async def tool_usage_totals(
    run_read: SQLiteOperationRunner,
    *,
    from_events: bool = False,
) -> tuple[dict[str, ToolUsageTally], int]:
    """Tally retained tool usage in one grouped statement inside one read snapshot.

    Sums the trigger-kept ``cayu_tool_usage`` rows. ``from_events`` counts the
    narrow ``cayu_usage_events`` copy instead, the reference the stored totals
    match; both match ``fold_tool_usage_totals`` without loading event payloads.
    """

    from cayu.sessions.tool_usage import ToolUsageTally

    statements = tool_usage_sql.tool_usage_totals_sql(
        dialect=SQL_DIALECT,
        payload_text=lambda key: f"json_extract(cayu_events.payload_json, '$.{key}')",
        payload_is_string=lambda key: f"json_type(cayu_events.payload_json, '$.{key}') = 'text'",
    )

    def read(connection: sqlite3.Connection) -> tuple[dict[str, ToolUsageTally], int]:
        connection.execute("BEGIN")
        try:
            newest = connection.execute(
                f"""
                SELECT cayu_events.sequence
                FROM cayu_events
                JOIN cayu_sessions ON cayu_sessions.id = cayu_events.session_id
                {statements.newest.where_sql}
                ORDER BY cayu_events.sequence DESC
                LIMIT 1
                """,
                statements.newest.params,
            ).fetchone()
            rows = (
                connection.execute(statements.totals_sql, statements.totals_params).fetchall()
                if from_events
                else connection.execute(tool_usage_sql.STORED_TOOL_USAGE_TOTALS_SQL).fetchall()
            )
        finally:
            connection.rollback()
        return (
            {
                str(row["tool"]): ToolUsageTally(
                    calls=int(row["calls"]),
                    failures=int(row["failures"]),
                    approved=int(row["approved"]),
                    rejected=int(row["rejected"]),
                    last_used_at=sqlite_records.parse_optional_datetime(row["last_used_at"]),
                )
                for row in rows
            },
            0 if newest is None else int(newest[0]),
        )

    return await run_read(read)


async def read_session_usage_totals(
    run_read: SQLiteOperationRunner,
    session_ids: tuple[str, ...],
    *,
    since: datetime | None,
    until: datetime | None,
) -> tuple[dict[str, SessionUsageSummary], set[str]]:
    """Stored per-session usage, and the sessions to read from events instead."""

    from cayu.storage import _usage_projection_reads as projection_reads

    statements = [
        projection_reads.session_totals_statement(
            "sqlite", session_ids=session_ids[offset : offset + 1000], since=since, until=until
        )
        for offset in range(0, len(session_ids), 1000)
    ]

    def read(connection: sqlite3.Connection) -> list[sqlite3.Row]:
        connection.execute("BEGIN")
        try:
            return [
                row
                for sql, params in statements
                if sql
                for row in connection.execute(sql, params).fetchall()
            ]
        finally:
            connection.rollback()

    return projection_reads.session_summaries_from_rows(await run_read(read))


async def tool_call_heads(
    run_read: SQLiteOperationRunner,
    raw_names: tuple[str, ...] | None,
    *,
    before_sequence: int | None,
    limit: int,
) -> ToolCallHeads:
    """Newest terminal call heads by raw tool name, from indexed ``cayu_usage_events``."""

    from cayu.sessions.tool_usage import ToolCallHead, ToolCallHeads

    sql, params = tool_usage_sql.tool_call_heads_sql(
        dialect=SQL_DIALECT,
        raw_names=raw_names,
        before_sequence=before_sequence,
        limit=limit,
        payload_text=lambda key: f"json_extract(payload_json, '$.{key}')",
        payload_is_string=lambda key: f"json_type(payload_json, '$.{key}') = 'text'",
    )

    def read(connection: sqlite3.Connection) -> ToolCallHeads:
        connection.execute("BEGIN")
        try:
            newest = connection.execute("SELECT MAX(sequence) FROM cayu_events").fetchone()[0]
            rows = connection.execute(sql, params).fetchall() if params else []
        finally:
            connection.rollback()
        return ToolCallHeads(
            heads=tuple(
                ToolCallHead(
                    sequence=int(row["sequence"]),
                    session_id=row["session_id"],
                    event_id=row["event_id"],
                    tool_name=row["tool_name"],
                )
                for row in rows
            ),
            newest_sequence=int(newest or 0),
        )

    return await run_read(read)


def _query_events_bounded_snapshot(
    connection: sqlite3.Connection, query: EventQuery, *, max_bytes: int
) -> list[EventRecord]:
    if len(query.session_ids) > _EVENT_QUERY_SESSION_IDS_BATCH_SIZE:
        raise ValueError("Byte-bounded event queries require one bounded SQL batch.")
    plan = session_store_sql.build_event_query_sql(query, dialect=SQL_DIALECT)
    params = [*plan.params, query.limit]
    source = _event_query_source(query)
    event_columns = ", ".join(f"cayu_events.{name}" for name in sqlite_records.EVENT_COLUMN_NAMES)
    serialized_bytes = " + ".join(
        [
            "256",
            *(
                f"COALESCE(length(CAST(cayu_events.{name} AS BLOB)), 0)"
                for name in sqlite_records.EVENT_COLUMN_NAMES
            ),
        ]
    )
    size_row = connection.execute(
        f"""
        WITH bounded_candidates AS (
            SELECT {serialized_bytes} AS serialized_bytes
            FROM {source}
            JOIN cayu_sessions ON cayu_sessions.id = cayu_events.session_id
            {plan.where_sql}
            ORDER BY cayu_events.sequence {plan.order_direction}
            LIMIT ?
        )
        SELECT COALESCE(SUM(serialized_bytes), 0)
        FROM bounded_candidates
        """,
        params,
    ).fetchone()
    if size_row is None or int(size_row[0]) > max_bytes:
        raise EventQueryResultTooLarge(max_bytes)
    rows = connection.execute(
        f"""
        SELECT cayu_events.sequence, {event_columns}
        FROM {source}
        JOIN cayu_sessions ON cayu_sessions.id = cayu_events.session_id
        {plan.where_sql}
        ORDER BY cayu_events.sequence {plan.order_direction}
        LIMIT ?
        """,
        params,
    ).fetchall()
    return [sqlite_records.stored_event_record_from_row(row) for row in rows]


async def query_latest_interaction_events(
    run_read: SQLiteOperationRunner,
    session_id: str,
    *,
    before_sequence: int | None = None,
    limit: int = 100,
) -> list[EventRecord]:
    session_id = require_clean_nonblank(session_id, "session_id")
    before_sequence, limit = _validate_interaction_page(before_sequence, limit)
    cursor_clause = "" if before_sequence is None else "AND latest.latest_event_sequence < ?"
    params: list[object] = [session_id]
    if before_sequence is not None:
        params.append(before_sequence)
    params.append(limit)

    def run_query(connection: sqlite3.Connection) -> list[EventRecord]:
        if not sqlite_records.session_exists(connection, session_id):
            raise KeyError(f"Session not found: {session_id}")
        event_columns = ", ".join(f"event.{name}" for name in sqlite_records.EVENT_COLUMN_NAMES)
        rows = connection.execute(
            f"""
            SELECT event.sequence, {event_columns}
            FROM cayu_interaction_latest_events AS latest
            JOIN cayu_events AS event
              ON event.sequence = latest.latest_event_sequence
            WHERE latest.session_id = ? {cursor_clause}
            ORDER BY latest.latest_event_sequence DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [sqlite_records.stored_event_record_from_row(row) for row in rows]

    return await run_read(run_query)


async def summarize_events(run_read: SQLiteOperationRunner, session_id: str) -> EventSummary:
    from cayu.resource_access import current_data_bounds

    access_bounds = await current_data_bounds()
    session_id = require_clean_nonblank(session_id, "session_id")

    def query(connection: sqlite3.Connection) -> EventSummary:
        if not sqlite_records.session_exists(connection, session_id):
            raise KeyError(f"Session not found: {session_id}")

        total_row = connection.execute(
            """
            SELECT COUNT(*) AS total_events
            FROM cayu_events
            WHERE session_id = ?
            """,
            (session_id,),
        ).fetchone()
        count_rows = connection.execute(
            """
            SELECT event_type, COUNT(*) AS count
            FROM cayu_events
            WHERE session_id = ?
            GROUP BY event_type
            ORDER BY event_type ASC
            """,
            (session_id,),
        ).fetchall()
        latest_row = connection.execute(
            f"""
            SELECT sequence, {", ".join(sqlite_records.EVENT_COLUMN_NAMES)}
            FROM cayu_events
            WHERE session_id = ?
            ORDER BY sequence DESC
            LIMIT 1
            """,
            (session_id,),
        ).fetchone()

        return EventSummary(
            session_id=session_id,
            total_events=int(total_row["total_events"]),
            counts_by_type={row["event_type"]: int(row["count"]) for row in count_rows},
            latest_event=sqlite_records.event_record_from_row(latest_row),
        )

    from cayu.storage._session_access_records import sqlite_owner_read

    return await run_read(
        lambda connection: sqlite_owner_read(connection, access_bounds, session_id, query)
    )


async def query_session_topology(
    run_read: SQLiteOperationRunner, query: SessionTopologyQuery
) -> SessionTopologyStoreResult:
    if type(query) is not SessionTopologyQuery:
        raise TypeError("Session topology queries must be SessionTopologyQuery instances.")
    query = query.model_copy(deep=True)

    def read_topology_snapshot(
        connection: sqlite3.Connection,
    ) -> SessionTopologyStoreResult:
        focus_row = connection.execute(
            f"""
            SELECT {_SESSION_TOPOLOGY_COLUMNS}
            FROM cayu_sessions
            WHERE id = ?
            """,
            (query.focus_session_id,),
        ).fetchone()
        if focus_row is None:
            raise KeyError(f"Session not found: {query.focus_session_id}")
        focus = _session_topology_node_from_sqlite_row(focus_row)

        ancestors: list[SessionTopologyNode] = []
        seen_ids = {focus.id}
        parent_session_id = focus.parent_session_id
        while parent_session_id is not None:
            if parent_session_id in seen_ids:
                raise SessionTopologyCycle(
                    f"Session topology contains a parent cycle at {parent_session_id}."
                )
            if len(ancestors) >= query.ancestor_depth_limit:
                raise SessionTopologyDepthExceeded(
                    f"Session topology exceeds the {query.ancestor_depth_limit}-ancestor limit."
                )
            parent_row = connection.execute(
                f"""
                SELECT {_SESSION_TOPOLOGY_COLUMNS}
                FROM cayu_sessions
                WHERE id = ?
                """,
                (parent_session_id,),
            ).fetchone()
            if parent_row is None:
                raise ValueError(f"Session topology references missing parent {parent_session_id}.")
            parent = _session_topology_node_from_sqlite_row(parent_row)
            ancestors.append(parent)
            seen_ids.add(parent.id)
            parent_session_id = parent.parent_session_id
        ancestors.reverse()

        expanded_parents: list[SessionTopologyNode] = []
        if query.expanded_parent_ids:
            placeholders = ", ".join("?" for _ in query.expanded_parent_ids)
            parent_rows = connection.execute(
                f"""
                SELECT {_SESSION_TOPOLOGY_COLUMNS}
                FROM cayu_sessions
                WHERE id IN ({placeholders})
                """,
                query.expanded_parent_ids,
            ).fetchall()
            parents_by_id = {
                row["id"]: _session_topology_node_from_sqlite_row(row) for row in parent_rows
            }
            for parent_id in query.expanded_parent_ids:
                parent = parents_by_id.get(parent_id)
                if parent is None:
                    raise KeyError(f"Session not found: {parent_id}")
                expanded_parents.append(parent)

        candidates_by_parent: dict[str, list[SessionTopologyNode]] = {
            parent.id: [] for parent in expanded_parents
        }
        if expanded_parents:
            branch_queries: list[str] = []
            branch_params: list[object] = []
            for branch_order, parent in enumerate(expanded_parents):
                cursor = query.child_cursors.get(parent.id)
                if cursor is None:
                    cursor_clause = ""
                    cursor_params: list[object] = []
                else:
                    cursor_created_at, cursor_id = decode_session_topology_cursor(
                        cursor,
                        parent_session_id=parent.id,
                    )
                    cursor_clause = "AND (created_at > ? OR (created_at = ? AND id > ?))"
                    formatted_cursor = sqlite_records.format_datetime(cursor_created_at)
                    cursor_params = [formatted_cursor, formatted_cursor, cursor_id]
                branch_queries.append(
                    f"""
                    SELECT branch_order, {_SESSION_TOPOLOGY_PROJECTED_COLUMNS}
                    FROM (
                        SELECT ? AS branch_order, {_SESSION_TOPOLOGY_COLUMNS}
                        FROM cayu_sessions
                        WHERE parent_session_id = ?
                          {cursor_clause}
                        ORDER BY created_at ASC, id ASC
                        LIMIT ?
                    )
                    """
                )
                branch_params.extend(
                    [
                        branch_order,
                        parent.id,
                        *cursor_params,
                        query.child_limit + 1,
                    ]
                )
            candidate_rows = connection.execute(
                f"""
                {" UNION ALL ".join(branch_queries)}
                ORDER BY branch_order ASC, created_at ASC, id ASC
                """,
                branch_params,
            ).fetchall()
            for row in candidate_rows:
                candidates_by_parent[row["parent_session_id"]].append(
                    _session_topology_node_from_sqlite_row(row)
                )

        result = build_session_topology_result(
            focus=focus,
            ancestors=ancestors,
            expanded_parents=expanded_parents,
            branch_candidates=(candidates_by_parent[parent.id] for parent in expanded_parents),
            child_limit=query.child_limit,
        )
        return result

    def read_topology(connection: sqlite3.Connection) -> SessionTopologyStoreResult:
        # Multiple point reads plus the batched child query must describe one
        # SQLite snapshot. A plain sequence of SELECT statements in Python's
        # legacy transaction mode would otherwise observe commits made
        # between statements.
        connection.execute("BEGIN")
        try:
            return read_topology_snapshot(connection)
        finally:
            connection.rollback()

    return await run_read(read_topology)


async def query_session_lineage(
    run_read: SQLiteOperationRunner, query: SessionLineageQuery
) -> SessionLineageResult:
    query = copy_session_lineage_query(query)

    def read_lineage_snapshot(connection: sqlite3.Connection) -> SessionLineageResult:
        parent_exists = connection.execute(
            "SELECT 1 FROM cayu_sessions WHERE id = ?",
            (query.parent_session_id,),
        ).fetchone()
        if parent_exists is None:
            raise KeyError(f"Session not found: {query.parent_session_id}")

        cursor_clause = ""
        params: list[object] = [
            SESSION_LINEAGE_MAX_IDENTIFIER_BYTES,
            SESSION_LINEAGE_MAX_TIMESTAMP_BYTES,
            query.parent_session_id,
        ]
        if query.cursor is not None:
            cursor_created_at, cursor_id = decode_session_lineage_cursor(
                query.cursor,
                parent_session_id=query.parent_session_id,
            )
            formatted_cursor = sqlite_records.format_datetime(cursor_created_at)
            cursor_clause = "AND (created_at > ? OR (created_at = ? AND id > ?))"
            params.extend((formatted_cursor, formatted_cursor, cursor_id))
        params.append(query.limit + 1)
        rows = connection.execute(
            f"""
            SELECT CASE
                       WHEN length(CAST(id AS BLOB)) <= ? THEN id
                   END AS id,
                   CASE
                       WHEN length(CAST(created_at AS BLOB)) <= ? THEN created_at
                   END AS created_at
            FROM cayu_sessions
            WHERE parent_session_id = ?
              {cursor_clause}
            ORDER BY created_at ASC, id ASC
            LIMIT ?
            """,
            params,
        ).fetchall()
        retained_rows = rows[: query.limit]
        children: list[SessionLineageNode] = []
        for row in retained_rows:
            base = SessionLineageNode(
                id=row["id"],
                parent_session_id=query.parent_session_id,
                created_at=sqlite_records.parse_datetime(row["created_at"]),
            )
            origin_rows = connection.execute(
                """
                SELECT sequence,
                       CASE
                           WHEN length(event_id) <= ?
                            AND length(CAST(event_id AS BLOB)) <= ?
                           THEN event_id
                       END AS event_id,
                       event_type
                FROM cayu_events
                WHERE session_id = ?
                  AND event_type IN (?, ?)
                ORDER BY sequence ASC
                LIMIT ?
                """,
                (
                    EVENT_ID_MAX_CHARS,
                    SESSION_LINEAGE_MAX_EVENT_ID_BYTES,
                    base.id,
                    str(EventType.SESSION_STARTED),
                    str(EventType.SESSION_FORKED),
                    SESSION_LINEAGE_MAX_ORIGIN_EVENTS,
                ),
            ).fetchall()
            children.append(
                SessionLineageNode(
                    id=base.id,
                    parent_session_id=base.parent_session_id,
                    created_at=base.created_at,
                    origin_events=tuple(
                        SessionLineageOrigin(
                            sequence=origin_row["sequence"],
                            event_id=origin_row["event_id"],
                            event_type=EventType(origin_row["event_type"]),
                        )
                        for origin_row in origin_rows
                    ),
                )
            )
        has_more = len(rows) > len(retained_rows)
        return SessionLineageResult(
            parent_session_id=query.parent_session_id,
            children=tuple(children),
            next_cursor=(
                encode_session_lineage_cursor(query.parent_session_id, children[-1])
                if has_more and children
                else None
            ),
            has_more=has_more,
        )

    def read_lineage(connection: sqlite3.Connection) -> SessionLineageResult:
        connection.execute("BEGIN")
        try:
            return read_lineage_snapshot(connection)
        finally:
            connection.rollback()

    return await run_read(read_lineage)


async def query_child_session_lifecycle(
    run_read: SQLiteOperationRunner, query: ChildSessionLifecycleQuery
) -> ChildSessionLifecyclePage:
    query = ChildSessionLifecycleQuery.model_validate(query)

    def read_snapshot(connection: sqlite3.Connection) -> ChildSessionLifecyclePage:
        parent = sqlite_records.load_session(connection, query.parent_session_id)
        if parent is None:
            raise KeyError(f"Session not found: {query.parent_session_id}")
        rows = connection.execute(
            "SELECT child_session_id FROM cayu_child_session_lifecycle_candidates "
            "WHERE parent_session_id = ? "
            "ORDER BY priority, sort_at, child_session_id "
            "LIMIT ?",
            (parent.id, query.max_children_inspected + 1),
        ).fetchall()
        retained_rows = rows[: query.max_children_inspected]
        retained_ids = [str(row["child_session_id"]) for row in retained_rows]
        entries = []
        unavailable_count = 0
        lifecycle_types = (
            str(EventType.SESSION_STARTED),
            str(EventType.SESSION_RESUMED),
            str(EventType.SESSION_FORKED),
            str(EventType.SESSION_COMPLETED),
            str(EventType.SESSION_FAILED),
            str(EventType.SESSION_INTERRUPTED),
        )
        children_by_id: dict[str, Session] = {}
        records_by_child: dict[str, dict[EventType, EventRecord]] = {
            child_id: {} for child_id in retained_ids
        }
        if retained_ids:
            placeholders = ", ".join("?" for _child_id in retained_ids)
            child_rows = connection.execute(
                "SELECT id, instance_id, agent_name, provider_name, model, "
                "parent_session_id, causal_budget_id, runtime_name, runtime_version, "
                "environment_name, status, created_at, updated_at, last_activity_at, "
                "run_epoch, invocation_json, metadata_json FROM cayu_sessions "
                f"WHERE id IN ({placeholders})",
                retained_ids,
            ).fetchall()
            children_by_id = {
                str(child_row["id"]): sqlite_records.session_from_row(
                    child_row,
                    labels={},
                )
                for child_row in child_rows
            }
            event_rows = connection.execute(
                """
                SELECT event.*
                FROM cayu_events AS event
                JOIN (
                    SELECT session_id, event_type, MAX(sequence) AS sequence
                    FROM cayu_events
                    WHERE session_id IN ("""
                + placeholders
                + """)
                      AND event_type IN (?, ?, ?, ?, ?, ?)
                    GROUP BY session_id, event_type
                ) AS latest ON latest.sequence = event.sequence
                ORDER BY event.session_id, event.sequence ASC
                """,
                (*retained_ids, *lifecycle_types),
            ).fetchall()
            for event_row in event_rows:
                event_record = sqlite_records.event_record_from_row(event_row)
                if event_record is None:  # pragma: no cover - row is present
                    raise RuntimeError("SQLite lifecycle event row disappeared.")
                records_by_child[str(event_row["session_id"])][
                    EventType(event_row["event_type"])
                ] = event_record

        consumption_key_by_child: dict[str, str] = {}
        for child_id in retained_ids:
            child = children_by_id.get(child_id)
            if child is None or child.parent_session_id != parent.id:
                raise RuntimeError("SQLite child-session lifecycle index is inconsistent.")
            occurrence_source = _child_session_lifecycle_occurrence(
                child,
                records_by_child[child_id],
            )
            if occurrence_source is not None:
                _relationship, occurrence = occurrence_source
                consumption_key_by_child[child_id] = child_session_notification_storage_key(
                    child.instance_id,
                    occurrence.source_id,
                )
        consumption_by_key: dict[str, dict[str, Any]] = {}
        if consumption_key_by_child:
            consumption_keys = tuple(consumption_key_by_child.values())
            placeholders = ", ".join("?" for _key in consumption_keys)
            operation_rows = connection.execute(
                "SELECT idempotency_key, record_json FROM cayu_session_operations "
                f"WHERE session_id = ? AND idempotency_key IN ({placeholders})",
                (parent.id, *consumption_keys),
            ).fetchall()
            consumption_by_key = {
                str(operation_row["idempotency_key"]): json.loads(operation_row["record_json"])
                for operation_row in operation_rows
            }

        for child_id in retained_ids:
            child = children_by_id[child_id]
            consumption_key = consumption_key_by_child.get(child_id)
            entry = _child_session_lifecycle_entry(
                parent=parent,
                child=child,
                records_by_type=records_by_child[child_id],
                consumption_record=(
                    None if consumption_key is None else consumption_by_key.get(consumption_key)
                ),
            )
            if entry is None:
                unavailable_count += 1
            else:
                entries.append(entry)
        entries.sort(key=_child_session_lifecycle_entry_sort_key)
        return ChildSessionLifecyclePage(
            parent_session_id=parent.id,
            parent_session_instance_id=parent.instance_id,
            entries=tuple(entries),
            inspected_child_count=len(retained_rows),
            unavailable_child_count=unavailable_count,
            has_more=len(rows) > len(retained_rows),
        )

    def read(connection: sqlite3.Connection) -> ChildSessionLifecyclePage:
        connection.execute("BEGIN")
        try:
            return read_snapshot(connection)
        finally:
            connection.rollback()

    return await run_read(read)


async def read_session_titles(
    run_read: SQLiteOperationRunner, query: SessionTitleQuery
) -> SessionTitleSnapshot:
    query = copy_title_query(query)
    placeholders = ", ".join("?" for _ in query.session_ids)

    def read(connection: sqlite3.Connection) -> SessionTitleSnapshot:
        rows = connection.execute(
            f"""SELECT id, CASE
                WHEN json_type(metadata_json, '$."cayu:title"') = 'text'
                AND length(json_extract(metadata_json, '$."cayu:title"')) <= 256
                THEN json_extract(metadata_json, '$."cayu:title"') END AS title
                FROM cayu_sessions WHERE id IN ({placeholders})""",
            query.session_ids,
        ).fetchall()
        return title_snapshot(query, {row["id"]: row["title"] for row in rows})

    return await run_read(read)


async def aggregate_environment_activity(
    run_read: SQLiteOperationRunner, query: EnvironmentActivityQuery
) -> EnvironmentActivitySnapshot:
    query = copy_environment_activity_query(query)
    placeholders = ", ".join("?" for _ in query.environment_names)

    def read(connection: sqlite3.Connection) -> EnvironmentActivitySnapshot:
        rows = connection.execute(
            f"""
            WITH snapshot(as_of) AS (SELECT strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
            activity AS (
                SELECT environment_name, COUNT(*) AS session_count, MAX(last_activity_at) AS last_activity_at
                FROM cayu_sessions WHERE environment_name IN ({placeholders})
                GROUP BY environment_name
            )
            SELECT snapshot.as_of, activity.* FROM snapshot LEFT JOIN activity ON TRUE
        """,
            query.environment_names,
        ).fetchall()
        values = {
            row["environment_name"]: (
                row["session_count"],
                sqlite_records.parse_datetime(row["last_activity_at"]),
            )
            for row in rows
            if row["environment_name"] is not None
        }
        return environment_activity_snapshot(
            query, sqlite_records.parse_datetime(rows[0]["as_of"]), values
        )

    return await run_read(read)


async def aggregate_usage(
    run_read: SQLiteOperationRunner, query: UsageRollupQuery, *, from_events: bool = False
) -> UsageRollupStoreResult:
    query = copy_usage_rollup_query(query)
    plan = session_store_sql.build_session_query_sql(
        session_query_from_aggregate_filter(query.sessions),
        dialect=SQL_DIALECT,
    )

    def query_aggregate(connection: sqlite3.Connection) -> UsageRollupStoreResult:
        return sqlite_aggregates.aggregate_session_usage(
            connection,
            session_plan=plan,
            query=query,
            from_events=from_events,
        )

    return await run_read(query_aggregate)


async def _query_events_by_session_id_batches(
    run_read: SQLiteOperationRunner, query: EventQuery
) -> list[EventRecord]:
    records: list[EventRecord] = []
    for batch in _event_query_session_id_batches(query.session_ids):
        records.extend(
            await query_events(
                run_read,
                session_store_sql.event_query_with_session_ids(
                    query,
                    session_ids=batch,
                ),
            )
        )
    records.sort(
        key=lambda record: record.sequence,
        reverse=query.order_by.value == "sequence_desc",
    )
    return records[: query.limit]


_CHECKPOINT_MARKER_SESSION_SOURCES = {
    marker: f"""
        (
            SELECT session_id
            FROM cayu_checkpoints
                INDEXED BY idx_cayu_checkpoints_{marker}
            WHERE json_type(
                state_json,
                '$.{marker}'
            ) IS NOT NULL
        ) AS checkpoint_markers
        CROSS JOIN cayu_sessions
            ON cayu_sessions.id = checkpoint_markers.session_id
        """
    for marker in ("pending_interruption_cascade", "invocation_terminal_decision")
}


async def list_sessions(
    run_read: SQLiteOperationRunner,
    query: SessionQuery | None,
    *,
    checkpoint_marker: str | None,
    access_bounds: SessionReadBounds | None = None,
    extra_clause: session_store_sql.SqlClause | None = None,
    index: str | None = None,
    source_sql: str | None = None,
    ownership_clock: Callable[[], datetime],
) -> SessionListResult:
    if source_sql is not None:
        session_source_sql = source_sql
    elif checkpoint_marker is None:
        # Without statistics SQLite prefers the index that saves the sort, and reads every row.
        session_source_sql = "cayu_sessions" + ("" if index is None else f" INDEXED BY {index}")
    elif checkpoint_marker in _CHECKPOINT_MARKER_SESSION_SOURCES:
        session_source_sql = _CHECKPOINT_MARKER_SESSION_SOURCES[checkpoint_marker]
    else:
        raise ValueError(f"Unsupported session checkpoint marker: {checkpoint_marker!r}.")
    query = copy_session_query(query)

    def run_query(connection: sqlite3.Connection) -> SessionListResult:
        inactive_before = (
            query.last_activity_before
            if query.inactive_for_seconds is None
            else utc_duration_cutoff(
                ownership_clock(),
                query.inactive_for_seconds,
            )
        )
        if query.inactive_for_seconds is not None and inactive_before is None:
            return SessionListResult(
                sessions=[],
                next_cursor=None,
                total_count=0 if query.include_total_count else None,
            )
        resolved_query = query.model_copy(
            update={
                "last_activity_before": inactive_before,
                "inactive_for_seconds": None,
            }
        )
        plan = session_store_sql.build_session_query_sql(
            resolved_query,
            dialect=SQL_DIALECT,
            access_clause=session_store_sql.combine_clauses(
                None
                if access_bounds is None
                else session_store_sql.session_access_clause(access_bounds, dialect=SQL_DIALECT),
                extra_clause,
            ),
        )
        total_count: int | None = None
        if query.include_total_count:
            total_count = connection.execute(
                f"SELECT COUNT(*) FROM {session_source_sql} {plan.filter_where_sql}",
                plan.filter_params,
            ).fetchone()[0]
        # Order and cut the page by ID first, then read only its rows. Sorting
        # whole rows would copy every session's invocation and metadata into
        # the sort, which costs seconds on a store with thousands of sessions.
        rows = connection.execute(
            f"""
            SELECT id, instance_id, agent_name, provider_name, model, parent_session_id,
                   causal_budget_id, runtime_name, runtime_version, environment_name,
                   status, created_at, updated_at, last_activity_at, run_epoch,
                   invocation_json, metadata_json
            FROM cayu_sessions
            WHERE id IN (
                SELECT cayu_sessions.id
                FROM {session_source_sql}
                {plan.page_where_sql}
                ORDER BY {plan.order_sql}
                {plan.pagination_sql}
            )
            ORDER BY {plan.order_sql}
            """,
            plan.page_params,
        ).fetchall()
        has_more = len(rows) > query.limit
        rows = rows[: query.limit]
        labels_by_session_id = sqlite_records.load_session_labels_batch(
            connection, [row["id"] for row in rows]
        )
        sessions = [
            sqlite_records.session_from_row(
                row,
                labels=labels_by_session_id.get(row["id"], {}),
            )
            for row in rows
        ]
        next_cursor = session_next_cursor(sessions, has_more, query.order_by)
        return SessionListResult(
            sessions=sessions,
            next_cursor=next_cursor,
            total_count=total_count,
        )

    def snapshot(connection):
        if access_bounds is None:
            return run_query(connection)
        connection.execute("BEGIN")
        try:
            return run_query(connection)
        finally:
            connection.rollback()

    return await run_read(snapshot)
