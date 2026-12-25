"""Content-free bounded SQL preflight for native closure record snapshots."""

# Task writers must exclude closure, not one another. Row/graph ownership
# serializes mutations. Exclusive writer locks here deadlock when propagation
# visits the same sessions in opposite orders across independent graphs.
POSTGRES_TASK_CLOSURE_GUARD_DDL = """
CREATE OR REPLACE FUNCTION cayu_task_closure_admission_guard()
RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    previous_session TEXT;
    candidate_session TEXT;
BEGIN
    IF TG_OP = 'UPDATE' THEN
        previous_session := OLD.session_id;
    END IF;
    FOR candidate_session IN
        SELECT DISTINCT value FROM unnest(ARRAY[previous_session, NEW.session_id]) value
        WHERE value IS NOT NULL ORDER BY value
    LOOP
        PERFORM pg_advisory_xact_lock_shared(
            hashtextextended('cayu-task-session-closure:' || candidate_session, 0)
        );
        IF EXISTS (
            SELECT 1 FROM cayu_task_session_closure_claims
            WHERE session_id = candidate_session
        ) THEN
            RAISE EXCEPTION 'Task session is owned by closure.' USING ERRCODE = '23514';
        END IF;
    END LOOP;
    RETURN NEW;
END
$$
"""

# Foreign-key discovery is not ownership evidence. Only these schema-owned
# task dependencies may be explicitly removed by task closure. Unknown
# restrictive references must retain their database-enforced protection.
TASK_CLOSURE_DEPENDENCIES = frozenset(
    {
        ("cayu_work_attempts", "task_id"),
        ("cayu_completion_proposals", "task_id"),
        ("cayu_completion_decisions", "task_id"),
        ("cayu_completion_decision_application_receipts", "task_id"),
        ("cayu_completion_verifier_profiles", "task_id"),
        ("cayu_completion_verifier_dispatches", "task_id"),
        ("cayu_completion_evaluation_runs", "task_id"),
        ("cayu_work_attempt_admissions", "task_id"),
        ("cayu_local_execution_attempts", "task_id"),
        ("cayu_work_attempt_preparation_holds", "task_id"),
        ("cayu_work_attempt_lifecycle_receipts", "task_id"),
        ("cayu_task_schedule_receipts", "task_id"),
        ("cayu_task_schedule_events", "task_id"),
    }
)


# Task-owned tables reference one another with RESTRICT, which SQLite and
# PostgreSQL check per statement, so closure deletes children before parents.
# Each step is (table, column, parent): with no parent, rows whose column is
# one of the closed task IDs; with a parent, rows whose column is a key of the
# parent's rows for those tasks. Verification and execution claims carry no
# task ID and are reached through their proposal and admission.
TASK_CLOSURE_DELETION_PLAN: tuple[tuple[str, str, str | None], ...] = (
    ("cayu_completion_decision_application_receipts", "task_id", None),
    ("cayu_completion_decisions", "task_id", None),
    ("cayu_completion_verification_claims", "proposal_id", "cayu_completion_proposals"),
    ("cayu_completion_verifier_profiles", "task_id", None),
    ("cayu_completion_verifier_dispatches", "task_id", None),
    ("cayu_completion_evaluation_runs", "task_id", None),
    ("cayu_completion_proposals", "task_id", None),
    ("cayu_work_attempts", "task_id", None),
    ("cayu_work_attempt_lifecycle_receipts", "task_id", None),
    ("cayu_work_attempt_execution_claims", "admission_id", "cayu_work_attempt_admissions"),
    ("cayu_work_attempt_admissions", "task_id", None),
    ("cayu_work_attempt_preparation_holds", "task_id", None),
    ("cayu_local_execution_attempts", "task_id", None),
    ("cayu_task_schedule_receipts", "task_id", None),
    ("cayu_task_schedule_events", "task_id", None),
)


def task_closure_deletion_steps(
    discovered: set[tuple[str, str]],
) -> tuple[tuple[str, str, str | None], ...]:
    """Order the owned dependencies found in this schema for deletion.

    ``discovered`` holds the owned ``(table, "task_id")`` references to
    ``cayu_tasks`` present in the schema. A parent-reached step runs when its
    parent is present. Owned dependencies outside the plan have no known
    dependents and are deleted first.
    """

    planned = {
        (table, column) for table, column, parent in TASK_CLOSURE_DELETION_PLAN if not parent
    }
    unplanned = tuple((table, column, None) for table, column in sorted(discovered - planned))
    ordered = tuple(
        step
        for step in TASK_CLOSURE_DELETION_PLAN
        if (step[0], step[1]) in discovered
        or (step[2] is not None and (step[2], "task_id") in discovered)
    )
    return unplanned + ordered


def closure_size_statement(
    *, postgres: bool, many: bool = False, target: str | None = None
) -> tuple[str, int]:
    """Count and stored bytes of one session's native closure rows, each source bounded.

    With ``many`` the identity parameter is a set of sessions (a list on PostgreSQL, a
    JSON array on SQLite), which is how a set deletion proves none of its rows remain.
    """

    parameter = "%s" if postgres else "?"
    if target is not None:
        match = f"= {target}"
    elif not many:
        match = f"= {parameter}"
    elif postgres:
        match = f"= ANY({parameter})"
    else:
        match = f"IN (SELECT value FROM json_each({parameter}))"
    sources = (
        ("cayu_recall_receipts", "session_id", ("receipt_json",)),
        ("cayu_context_exposures", "session_id", ("exposure_json",)),
        (
            "cayu_recall_item_exposures AS item JOIN cayu_context_exposures AS exposure "
            "ON exposure.exposure_id = item.exposure_id",
            "exposure.session_id",
            ("item.item_json",),
        ),
        (
            "cayu_deferred_interaction_inputs",
            "session_id",
            ("interaction_id", "source_messages" if postgres else "source_messages_json"),
        ),
        ("cayu_targeted_tool_grants", "session_id", ("record" if postgres else "record_json",)),
        ("cayu_targeted_tool_grant_uses", "session_id", ("record" if postgres else "record_json",)),
        (
            "cayu_sessions",
            "id",
            (
                "id",
                "instance_id",
                "agent_name",
                "provider_name",
                "model",
                "parent_session_id",
                "causal_budget_id",
                "runtime_name",
                "runtime_version",
                "environment_name",
                "status",
                "invocation" if postgres else "invocation_json",
                "metadata" if postgres else "metadata_json",
            ),
        ),
        ("cayu_session_labels", "session_id", ("key", "value")),
        (
            "cayu_events",
            "session_id",
            ("event",)
            if postgres
            else (
                "payload_json",
                "event_id",
                "session_id",
                "interaction_id",
                "agent_name",
                "environment_name",
                "workflow_name",
                "tool_name",
                "timestamp",
                "event_type",
            ),
        ),
        # message_bytes is the full message size, including a tool result
        # that is stored in its tool event and read back into the message.
        ("cayu_transcript_messages", "session_id", ("message_bytes", "interaction_id")),
        ("cayu_checkpoints", "session_id", ("state" if postgres else "state_json",)),
        (
            "cayu_invocation_receipt_ledgers",
            "session_id",
            ("record_sha256", "ledger" if postgres else "ledger_json"),
        ),
        (
            "cayu_session_message_queue",
            "session_id",
            (
                "queue_id",
                "idempotency_key",
                "content",
                "message_json",
                "conditions_json",
                "terminal_json",
                "requested_by" if postgres else "requested_by_json",
                "delivery_mode",
                "status",
                "accepted_event_id",
                "delivered_event_id",
            ),
        ),
        (
            "cayu_session_operations",
            "session_id",
            ("idempotency_key", "record" if postgres else "record_json"),
        ),
        (
            "cayu_persisted_event_side_effects",
            "session_id",
            ("event_id", "status", "claim_id", "last_error"),
        ),
        (
            "cayu_session_message_deliveries",
            "session_id",
            (
                "delivery_id",
                "interaction_id",
                "interaction_started_event" if postgres else "interaction_started_event_json",
                "queue_ids" if postgres else "queue_ids_json",
                "events" if postgres else "events_json",
            ),
        ),
        ("cayu_external_contents", "session_id", ("owner_kind", "owner_key", "body")),
    )
    selects = []
    for index, (table, identity, columns) in enumerate(sources):
        sizes = [stored_column_size(column, postgres=postgres) for column in columns]
        selects.append(
            f"SELECT size FROM (SELECT {' + '.join(sizes)} AS size FROM {table} "
            f"WHERE {identity} {match} LIMIT {parameter}) AS source_{index}"
        )
    return (
        "SELECT COUNT(*) AS closure_count, COALESCE(SUM(size), 0) AS closure_size FROM ("
        + " UNION ALL ".join(selects)
        + ") AS closure_sizes",
        len(sources),
    )


def closure_sizes_statement(*, postgres: bool) -> tuple[str, int]:
    """``closure_size_statement`` for each of a set of sessions, each source bounded per session.

    Its parameters are each source's bound, then the sessions (a list on PostgreSQL, a
    JSON array on SQLite); its rows are ``(session_id, count, stored bytes)``.
    """

    if postgres:
        inner, sources = closure_size_statement(postgres=True, target="closure_target.id")
        return (
            "SELECT closure_target.id, sizes.closure_count, sizes.closure_size FROM "
            "unnest(%s::text[]) AS closure_target(id) CROSS JOIN LATERAL (" + inner + ") AS sizes",
            sources,
        )
    inner, sources = closure_size_statement(postgres=False, target="closure_target.value")
    return (
        "SELECT closure_target.value, (SELECT json_array(closure_count, closure_size) FROM ("
        + inner
        + ")) FROM json_each(?) AS closure_target",
        sources,
    )


def stored_column_size(column: str, *, postgres: bool) -> str:
    """SQL for one column's stored bytes; ``message_bytes`` is a transcript row's full size."""

    if column == "message_bytes":
        return (
            "COALESCE(message_bytes, octet_length(message::text), 0)"
            if postgres
            else "COALESCE(message_bytes, length(CAST(message_json AS BLOB)), 0)"
        )
    if postgres:
        return f"COALESCE(octet_length({column}::text), 0)"
    return f"COALESCE(length(CAST({column} AS BLOB)), 0)"
