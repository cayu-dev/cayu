"""Indexes and deletion invalidation for authoritative incremental accounting."""

SQLITE_ACCOUNTING_DDL = """
CREATE INDEX IF NOT EXISTS idx_cayu_events_cost_attempt
ON cayu_events(session_id COLLATE BINARY,
    substr(json_extract(payload_json, '$.model_attempt_id'), 1, 128),
    CASE WHEN event_type = 'model.hosted_tool_call' THEN 0 ELSE 1 END, sequence)
WHERE event_type IN ('model.completed', 'model.auxiliary.attempt_settled', 'model.hosted_tool_call');
CREATE INDEX IF NOT EXISTS idx_cayu_events_cost_sequence ON cayu_events(sequence)
WHERE event_type IN ('model.completed', 'model.auxiliary.attempt_settled', 'model.hosted_tool_call');
CREATE TABLE IF NOT EXISTS cayu_accounting_state (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    generation INTEGER NOT NULL CHECK (generation BETWEEN 0 AND 9007199254740991)
);
INSERT OR IGNORE INTO cayu_accounting_state(singleton, generation) VALUES (1, 0);
CREATE TRIGGER IF NOT EXISTS cayu_accounting_delete_generation
AFTER DELETE ON cayu_events
WHEN OLD.event_type IN ('model.completed', 'model.auxiliary.attempt_settled', 'model.hosted_tool_call', 'tool.call.started')
BEGIN
    UPDATE cayu_accounting_state SET generation = generation + 1 WHERE singleton = 1;
END;
"""

POSTGRES_ACCOUNTING_DDL: tuple[str, ...] = (
    """CREATE INDEX IF NOT EXISTS idx_cayu_events_cost_attempt
    ON cayu_events(session_id COLLATE "C",
        (left(event -> 'payload' ->> 'model_attempt_id', 128)) COLLATE "C",
        (CASE WHEN event_type = 'model.hosted_tool_call' THEN 0 ELSE 1 END), sequence)
    WHERE event_type IN ('model.completed', 'model.auxiliary.attempt_settled', 'model.hosted_tool_call')""",
    """CREATE INDEX IF NOT EXISTS idx_cayu_events_cost_sequence ON cayu_events(sequence)
    WHERE event_type IN ('model.completed', 'model.auxiliary.attempt_settled', 'model.hosted_tool_call')""",
    """CREATE TABLE IF NOT EXISTS cayu_accounting_state (
        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
        generation BIGINT NOT NULL CHECK (generation BETWEEN 0 AND 9007199254740991)
    )""",
    "INSERT INTO cayu_accounting_state(singleton, generation) VALUES (1, 0) ON CONFLICT DO NOTHING",
    """CREATE OR REPLACE FUNCTION cayu_advance_accounting_generation()
    RETURNS TRIGGER LANGUAGE plpgsql AS $cayu_accounting$
    BEGIN
        IF EXISTS (SELECT 1 FROM cayu_removed_accounting_events
                   WHERE event_type IN ('model.completed', 'model.auxiliary.attempt_settled', 'model.hosted_tool_call', 'tool.call.started')) THEN
            UPDATE cayu_accounting_state SET generation = generation + 1 WHERE singleton = 1;
        END IF;
        RETURN NULL;
    END;
    $cayu_accounting$""",
    "DROP TRIGGER IF EXISTS cayu_accounting_delete_generation ON cayu_events",
    """CREATE TRIGGER cayu_accounting_delete_generation AFTER DELETE ON cayu_events
    REFERENCING OLD TABLE AS cayu_removed_accounting_events
    FOR EACH STATEMENT EXECUTE FUNCTION cayu_advance_accounting_generation()""",
)

# Rebuild filtered indexes and deletion invalidation before admitting new writers.
SQLITE_AUXILIARY_ACCOUNTING_DDL = (
    "DROP INDEX IF EXISTS idx_cayu_events_cost_attempt;\n"
    "DROP INDEX IF EXISTS idx_cayu_events_cost_sequence;\n"
    "DROP TRIGGER IF EXISTS cayu_accounting_delete_generation;\n"
    + SQLITE_ACCOUNTING_DDL
    + "UPDATE cayu_accounting_state SET generation = generation + 1 WHERE singleton = 1;"
)
POSTGRES_AUXILIARY_ACCOUNTING_DDL = (
    "DROP INDEX IF EXISTS idx_cayu_events_cost_attempt",
    "DROP INDEX IF EXISTS idx_cayu_events_cost_sequence",
    *POSTGRES_ACCOUNTING_DDL,
    "UPDATE cayu_accounting_state SET generation = generation + 1 WHERE singleton = 1",
)

# Keep the old predicate intact as a disjunct. SQLite can then still satisfy the
# previous reader's INDEXED BY clauses after a rollback.
INTERRUPTED_ACCOUNTING_REVISION = 186


def _include_model_errors(statement: str) -> str:
    return statement.replace(
        "'model.hosted_tool_call')",
        "'model.hosted_tool_call') OR event_type IN ('model.error', 'model.attempt_discarded')",
    ).replace(
        "'tool.call.started')", "'tool.call.started', 'model.error', 'model.attempt_discarded')"
    )


SQLITE_INTERRUPTED_ACCOUNTING_DDL = (
    "DROP INDEX IF EXISTS idx_cayu_events_cost_attempt;\n"
    "DROP INDEX IF EXISTS idx_cayu_events_cost_sequence;\n"
    "DROP TRIGGER IF EXISTS cayu_accounting_delete_generation;\n"
    + _include_model_errors(SQLITE_ACCOUNTING_DDL)
)
POSTGRES_INTERRUPTED_ACCOUNTING_DDL = (
    "DROP INDEX IF EXISTS idx_cayu_events_cost_attempt",
    "DROP INDEX IF EXISTS idx_cayu_events_cost_sequence",
    *map(_include_model_errors, POSTGRES_ACCOUNTING_DDL),
)
