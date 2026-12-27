"""SQLite page reads: one query per read for a whole page of sessions.

Each function answers exactly what the matching single-session read answers,
for every session of the page. Session IDs travel as one JSON array parameter.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from typing import Any

from cayu._validation import DurableValueError
from cayu.events import EventType
from cayu.messages import MessageRole
from cayu.sessions._numbered_ids import NUMBER_GLOBS
from cayu.sessions._page_reads import count_child_runs_from
from cayu.sessions._run_attempt_ids import attempt_bounds
from cayu.sessions.checkpoints import INVOCATION_LIFECYCLE_RECEIPT_CHECKPOINT_KEY
from cayu.sessions.records import (
    EventRecord,
    Session,
    SessionLineage,
    SessionStatus,
    TranscriptRecord,
    stored_session_lineage,
)
from cayu.sessions.summaries import (
    SessionEventPositions,
    SessionOutcome,
    SessionStepCounts,
    session_status_outcome,
)
from cayu.storage import _sqlite_records as sqlite_records
from cayu.storage import _sqlite_transcript_content as transcript_content
from cayu.storage._receipt_ledger_rows import join_receipt_ledger

_SESSION_COLUMNS = """
    id, instance_id, agent_name, provider_name, model, parent_session_id,
    causal_budget_id, runtime_name, runtime_version, environment_name,
    status, created_at, updated_at, last_activity_at, run_epoch,
    invocation_json, metadata_json
"""
_PAGE_IDS = "SELECT CAST(value AS TEXT) FROM json_each(?)"
_EVENT_COLUMNS = ", ".join(f"cayu_events.{name}" for name in sqlite_records.EVENT_COLUMN_NAMES)


def _ids(session_ids: Sequence[str]) -> str:
    return sqlite_records.json_dumps(list(session_ids))


def load_sessions(connection: sqlite3.Connection, session_ids: Sequence[str]) -> dict[str, Session]:
    if not session_ids:
        return {}
    rows = connection.execute(
        f"SELECT {_SESSION_COLUMNS} FROM cayu_sessions WHERE id IN ({_PAGE_IDS})",
        (_ids(session_ids),),
    ).fetchall()
    labels = sqlite_records.load_session_labels_batch(connection, [row["id"] for row in rows])
    by_id = {
        row["id"]: sqlite_records.session_from_row(row, labels=labels.get(row["id"], {}))
        for row in rows
    }
    return {session_id: by_id[session_id] for session_id in session_ids if session_id in by_id}


def load_checkpoint_json(
    connection: sqlite3.Connection, session_ids: Sequence[str]
) -> dict[str, tuple[str, str | None, str | None]]:
    """Each checkpoint row with the receipt ledger row it refers to, if any."""

    if not session_ids:
        return {}
    rows = connection.execute(
        "SELECT checkpoint.session_id, checkpoint.state_json, "
        "ledger.record_sha256, ledger.ledger_json "
        "FROM cayu_checkpoints AS checkpoint "
        "LEFT JOIN cayu_invocation_receipt_ledgers AS ledger "
        "ON ledger.session_id = checkpoint.session_id AND ledger.record_sha256 = "
        "json_extract(checkpoint.state_json, '$.invocation_lifecycle_receipt.record_sha256') "
        f"WHERE checkpoint.session_id IN ({_PAGE_IDS})",
        (_ids(session_ids),),
    ).fetchall()
    found = {row[0]: (row[1], row[2], row[3]) for row in rows}
    return {session_id: found[session_id] for session_id in session_ids if session_id in found}


def _latest_after_lifecycle(type_filter: str) -> str:
    # The single read scopes terminal and retry events to the latest invocation:
    # only events after the most recent start or resume count.
    return f"""
        SELECT page.value AS page_session_id, cayu_events.sequence, {_EVENT_COLUMNS}
        FROM json_each(?) AS page
        JOIN cayu_events ON cayu_events.sequence = (
            SELECT MAX(latest.sequence)
            FROM cayu_events AS latest
            WHERE latest.session_id = CAST(page.value AS TEXT)
              AND latest.event_type {type_filter}
              AND latest.sequence > COALESCE(
                  (
                      SELECT MAX(lifecycle.sequence)
                      FROM cayu_events AS lifecycle
                      WHERE lifecycle.session_id = CAST(page.value AS TEXT)
                        AND lifecycle.event_type IN ('session.started', 'session.resumed')
                  ),
                  0
              )
        )
    """


def load_session_instance_ids(
    connection: sqlite3.Connection, session_ids: Sequence[str]
) -> dict[str, str]:
    if not session_ids:
        return {}
    rows = connection.execute(
        f"SELECT id, instance_id FROM cayu_sessions WHERE id IN ({_PAGE_IDS})",
        (_ids(session_ids),),
    ).fetchall()
    found = {row["id"]: row["instance_id"] for row in rows}
    return {session_id: found[session_id] for session_id in session_ids if session_id in found}


def last_numbered_session_id(
    connection: sqlite3.Connection, prefix: str, after: str, before: str, *, retired: bool = False
) -> str | None:
    table, column = (
        ("cayu_session_closure_receipts", "session_id") if retired else ("cayu_sessions", "id")
    )
    numbered = " OR ".join(f"substr({column}, ?) GLOB ?" for _ in NUMBER_GLOBS)
    row = connection.execute(
        f"SELECT {column} FROM {table} WHERE {column} > ? AND {column} < ? AND ({numbered}) "
        f"ORDER BY {column} DESC LIMIT 1",
        (after, before, *(value for glob in NUMBER_GLOBS for value in (len(prefix) + 1, glob))),
    ).fetchone()
    return None if row is None else row[0]


def last_run_once_attempt(
    connection: sqlite3.Connection, session_id: str
) -> tuple[str, bool] | None:
    after, before = attempt_bounds(session_id)
    found = " UNION ALL ".join(
        f"SELECT {column} AS id, {retired} AS retired FROM {table} WHERE {column} = :first "
        f"UNION ALL SELECT {column}, {retired} FROM {table} "
        f"WHERE {column} > :after AND {column} < :before "
        f"AND substr({column}, :start) NOT GLOB '*[^0-9]*' "
        f"AND (substr({column}, :start) GLOB '[2-9]*' OR substr({column}, :start) GLOB '1[0-9]*')"
        for table, column, retired in (
            ("cayu_sessions", "id", 0),
            ("cayu_session_closure_receipts", "session_id", 1),
        )
    )
    row = connection.execute(
        f"SELECT id, retired FROM ({found}) ORDER BY length(id) DESC, id DESC, retired DESC LIMIT 1",
        {"first": session_id, "after": after, "before": before, "start": len(after) + 1},
    ).fetchone()
    return None if row is None else (row[0], bool(row[1]))


def session_id_retired(connection: sqlite3.Connection, session_id: str) -> bool:
    return (
        connection.execute(
            "SELECT 1 FROM cayu_session_closure_receipts WHERE session_id = ? LIMIT 1",
            (session_id,),
        ).fetchone()
        is not None
    )


def load_session_lineages(
    connection: sqlite3.Connection, session_ids: Sequence[str]
) -> dict[str, SessionLineage]:
    if not session_ids:
        return {}
    rows = connection.execute(
        "SELECT id, instance_id, parent_session_id, "
        "json_extract(invocation_json, '$.source'), "
        "json_type(metadata_json, '$.\"cayu:run_lineage\"') IS NOT NULL, "
        "json_quote(json_extract(metadata_json, '$.\"cayu:run_lineage\"')) "
        f"FROM cayu_sessions WHERE id IN ({_PAGE_IDS})",
        (_ids(session_ids),),
    ).fetchall()
    found = {
        row[0]: stored_session_lineage(
            row[0], row[1], row[2], row[3], row[4], None if row[5] is None else json.loads(row[5])
        )
        for row in rows
    }
    return {session_id: found[session_id] for session_id in session_ids if session_id in found}


def load_checkpoint_fields(
    connection: sqlite3.Connection, session_ids: Sequence[str], keys: Sequence[str]
) -> dict[str, dict[str, Any]]:
    if not session_ids:
        return {}
    rows = connection.execute(
        f"""
        SELECT
            cayu_checkpoints.session_id,
            json_type(cayu_checkpoints.state_json) AS root_type,
            field.key,
            field.type,
            field.value,
            ledger.record_sha256 AS ledger_sha256,
            ledger.ledger_json
        FROM cayu_checkpoints
        LEFT JOIN json_each(cayu_checkpoints.state_json) AS field
            ON field.key IN ({_PAGE_IDS})
        -- A receipt ledger field that refers to its own row is joined in the
        -- same statement, so both come from one snapshot.
        LEFT JOIN cayu_invocation_receipt_ledgers AS ledger
            ON field.key = 'invocation_lifecycle_receipt'
            AND field.type = 'object'
            AND ledger.session_id = cayu_checkpoints.session_id
            AND ledger.record_sha256 = json_extract(
                cayu_checkpoints.state_json, '$.invocation_lifecycle_receipt.record_sha256'
            )
        WHERE cayu_checkpoints.session_id IN ({_PAGE_IDS})
        """,
        (_ids(keys), _ids(session_ids)),
    ).fetchall()
    found: dict[str, dict[str, Any]] = {}
    for row in rows:
        # A checkpoint is an object, as the whole-checkpoint read requires.
        if row["root_type"] != "object":
            raise DurableValueError("invalid_json_object", "checkpoint")
        fields = found.setdefault(row["session_id"], {})
        if row["key"] is not None:
            fields[row["key"]] = _json_field(row["type"], row["value"])
            if row["key"] == INVOCATION_LIFECYCLE_RECEIPT_CHECKPOINT_KEY:
                join_receipt_ledger(
                    fields,
                    row["ledger_sha256"],
                    None if row["ledger_json"] is None else json.loads(row["ledger_json"]),
                )
    return {session_id: found[session_id] for session_id in session_ids if session_id in found}


def _json_field(json_type: str, value: Any) -> Any:
    # json_each yields containers as JSON text and JSON booleans as integers.
    if json_type in ("object", "array"):
        return json.loads(value)
    if json_type in ("true", "false"):
        return json_type == "true"
    return value


def count_session_steps(
    connection: sqlite3.Connection, session_ids: Sequence[str]
) -> dict[str, SessionStepCounts]:
    if not session_ids:
        return {}
    # The event types are literals so the partial step-count index applies.
    rows = connection.execute(
        f"""
        SELECT cayu_sessions.id AS id,
               COUNT(CASE WHEN cayu_events.event_type = 'model.completed' THEN 1 END)
                   AS model_steps,
               COUNT(CASE WHEN cayu_events.event_type = 'tool.call.started' THEN 1 END)
                   AS tool_calls
        FROM cayu_sessions
        LEFT JOIN cayu_events
            ON cayu_events.session_id = cayu_sessions.id
            AND cayu_events.event_type IN ('model.completed', 'tool.call.started')
        WHERE cayu_sessions.id IN ({_PAGE_IDS})
        GROUP BY cayu_sessions.id
        """,
        (_ids(session_ids),),
    ).fetchall()
    found = {
        row["id"]: SessionStepCounts(model_steps=row["model_steps"], tool_calls=row["tool_calls"])
        for row in rows
    }
    return {session_id: found[session_id] for session_id in session_ids if session_id in found}


def summarize_event_positions(
    connection: sqlite3.Connection, session_ids: Sequence[str], event_types: Sequence[EventType]
) -> dict[str, SessionEventPositions]:
    if not session_ids:
        return {}
    rows = connection.execute(
        f"""
        SELECT cayu_sessions.id, COUNT(cayu_events.sequence), COALESCE(MAX(cayu_events.sequence), 0)
        FROM cayu_sessions
        LEFT JOIN cayu_events
            ON cayu_events.session_id = cayu_sessions.id
            AND cayu_events.event_type IN (SELECT CAST(value AS TEXT) FROM json_each(?))
        WHERE cayu_sessions.id IN ({_PAGE_IDS})
        GROUP BY cayu_sessions.id
        """,
        (
            sqlite_records.json_dumps([str(event_type) for event_type in event_types]),
            _ids(session_ids),
        ),
    ).fetchall()
    found = {row[0]: SessionEventPositions(count=row[1], last_sequence=row[2]) for row in rows}
    return {session_id: found[session_id] for session_id in session_ids if session_id in found}


def summarize_outcomes(
    connection: sqlite3.Connection, session_ids: Sequence[str]
) -> dict[str, SessionOutcome]:
    if not session_ids:
        return {}
    # An outcome depends only on each session's status, so whole rows are not read.
    rows = connection.execute(
        f"SELECT id, status FROM cayu_sessions WHERE id IN ({_PAGE_IDS})",
        (_ids(session_ids),),
    ).fetchall()
    found = {row["id"]: SessionStatus(row["status"]) for row in rows}
    statuses = {session_id: found[session_id] for session_id in session_ids if session_id in found}
    if not statuses:
        return {}
    page = _ids(list(statuses))
    terminal = {
        row["page_session_id"]: sqlite_records.event_record_from_row(row)
        for row in connection.execute(
            _latest_after_lifecycle(
                "IN ('session.completed', 'session.failed', 'session.interrupted')"
            ),
            (page,),
        ).fetchall()
    }
    retry = {
        row["page_session_id"]: sqlite_records.event_record_from_row(row)
        for row in connection.execute(
            _latest_after_lifecycle("= 'model.retry'"), (page,)
        ).fetchall()
    }
    return {
        session_id: session_status_outcome(
            session_id,
            status,
            terminal_event=terminal.get(session_id),
            latest_retry_event=retry.get(session_id),
        )
        for session_id, status in statuses.items()
    }


def query_latest_events(
    connection: sqlite3.Connection,
    session_ids: Sequence[str],
    event_types: Sequence[EventType],
) -> dict[str, EventRecord]:
    if not session_ids:
        return {}
    types = sqlite_records.json_dumps([str(event_type) for event_type in event_types])
    rows = connection.execute(
        f"""
        SELECT cayu_events.sequence, {_EVENT_COLUMNS}
        FROM json_each(?) AS page
        JOIN cayu_events ON cayu_events.sequence = (
            SELECT MAX(latest.sequence)
            FROM cayu_events AS latest
            WHERE latest.session_id = CAST(page.value AS TEXT)
              AND latest.event_type IN (SELECT CAST(value AS TEXT) FROM json_each(?))
        )
        JOIN cayu_sessions ON cayu_sessions.id = cayu_events.session_id
        """,
        (_ids(session_ids), types),
    ).fetchall()
    found: dict[str, EventRecord] = {}
    for row in rows:
        record = sqlite_records.event_record_from_row(row)
        assert record is not None
        found[record.event.session_id] = record
    return {session_id: found[session_id] for session_id in session_ids if session_id in found}


def query_first_transcript_records(
    connection: sqlite3.Connection, session_ids: Sequence[str], role: MessageRole
) -> dict[str, TranscriptRecord]:
    if not session_ids:
        return {}

    def read(connection: sqlite3.Connection) -> dict[str, TranscriptRecord]:
        rows = connection.execute(
            """
            SELECT
                transcript.session_id,
                transcript.session_order - 1 AS transcript_index,
                transcript.interaction_id,
                transcript.message_json
            FROM json_each(?) AS page
            JOIN cayu_transcript_messages AS transcript ON transcript.sequence = (
                SELECT earliest.sequence
                FROM cayu_transcript_messages AS earliest
                WHERE earliest.session_id = CAST(page.value AS TEXT)
                  AND earliest.role = ?
                ORDER BY earliest.session_order ASC
                LIMIT 1
            )
            JOIN cayu_sessions ON cayu_sessions.id = transcript.session_id
            """,
            (_ids(session_ids), str(role)),
        ).fetchall()
        # Tool results a message references live in its session's tool events.
        messages = transcript_content.messages_by_session(
            connection, [(row["session_id"], row["message_json"]) for row in rows]
        )
        found = {
            row["session_id"]: TranscriptRecord(
                index=row["transcript_index"],
                interaction_id=row["interaction_id"],
                message=message,
            )
            for row, message in zip(rows, messages, strict=True)
        }
        return {session_id: found[session_id] for session_id in session_ids if session_id in found}

    # The rows and the tool events their results live in come from one snapshot.
    return transcript_content.read_snapshot(connection, read)


def load_session_operation_rows(
    connection: sqlite3.Connection,
    session_ids: Sequence[str],
    idempotency_key: str,
    checkpoint_root_key: str,
    scalar_max_chars: int,
) -> list[sqlite3.Row]:
    if not session_ids:
        return []
    path = f"$.{checkpoint_root_key}"
    return connection.execute(
        f"""
        SELECT
            cayu_sessions.id AS session_id,
            cayu_session_operations.record_json,
            json_type(cayu_checkpoints.state_json, '{path}') AS checkpoint_root_field_type,
            CASE
                WHEN json_type(cayu_checkpoints.state_json, '{path}') = 'integer'
                THEN substr(
                    CAST(json_extract(cayu_checkpoints.state_json, '{path}') AS TEXT),
                    1,
                    {scalar_max_chars + 1}
                )
            END AS checkpoint_root_field_scalar
        FROM cayu_sessions
        LEFT JOIN cayu_session_operations
            ON cayu_session_operations.session_id = cayu_sessions.id
            AND cayu_session_operations.idempotency_key = ?
        LEFT JOIN cayu_checkpoints
            ON cayu_checkpoints.session_id = cayu_sessions.id
        WHERE cayu_sessions.id IN ({_PAGE_IDS})
        """,
        (idempotency_key, _ids(session_ids)),
    ).fetchall()


def operation_record(row: sqlite3.Row) -> dict[str, Any] | None:
    value = row["record_json"]
    return None if value is None else json.loads(value)


def count_child_runs(connection: sqlite3.Connection, parents: Sequence[Session]) -> dict[str, int]:
    if not parents:
        return {}
    rows = connection.execute(
        f"""
        SELECT {_SESSION_COLUMNS}
        FROM cayu_sessions
        WHERE parent_session_id IN ({_PAGE_IDS})
        """,
        (_ids([parent.id for parent in parents]),),
    ).fetchall()
    # Labels play no part in a child's run lineage, so they are not read.
    return count_child_runs_from(
        parents, (sqlite_records.session_from_row(row, labels={}) for row in rows)
    )
