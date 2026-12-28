"""Schema for what stays of a maintenance proposal that was erased with its replacement."""

from __future__ import annotations

#: The storage revision that adds the table. Knowledge stores require it.
KNOWLEDGE_MAINTENANCE_ERASURE_REVISION = 183


#: Every table that holds a proposal's text, each keyed by ``proposal_id``.
PROPOSAL_TABLES = (
    "cayu_knowledge_maintenance_governance_routes",
    "cayu_knowledge_maintenance_decisions",
    "cayu_knowledge_maintenance_proposals",
)


def _ddl(json_type: str, checks: str = "") -> tuple[str, str]:
    return (
        f"""CREATE TABLE IF NOT EXISTS cayu_knowledge_maintenance_erasures (
        proposal_id TEXT PRIMARY KEY,
        replacement_entry_id TEXT NOT NULL,
        erasure {json_type} NOT NULL,
        access_snapshot {json_type} NOT NULL{checks}
    )""",
        "CREATE INDEX IF NOT EXISTS idx_cayu_knowledge_maintenance_erasures_replacement "
        "ON cayu_knowledge_maintenance_erasures(replacement_entry_id)",
    )


# The stores refuse a retry of an erased proposal themselves. The triggers refuse it from a
# binary that is older than the table, which may still write to the same database.
_IS_ERASED = (
    "EXISTS (SELECT 1 FROM cayu_knowledge_maintenance_erasures WHERE proposal_id = NEW.proposal_id)"
)

POSTGRES_KNOWLEDGE_MAINTENANCE_ERASURE_DDL = (
    *_ddl("JSONB"),
    f"""
    CREATE OR REPLACE FUNCTION cayu_refuse_erased_maintenance_proposal()
    RETURNS TRIGGER
    SET search_path FROM CURRENT
    AS $$
    BEGIN
        IF {_IS_ERASED} THEN
            RAISE EXCEPTION 'proposal_erased' USING ERRCODE = 'integrity_constraint_violation';
        END IF;
        RETURN NEW;
    END;
    $$ LANGUAGE plpgsql
    """,
    *(
        statement
        for table in PROPOSAL_TABLES
        for statement in (
            f"DROP TRIGGER IF EXISTS {table}_not_erased ON {table}",
            f"""
    CREATE TRIGGER {table}_not_erased
    BEFORE INSERT ON {table}
    FOR EACH ROW EXECUTE FUNCTION cayu_refuse_erased_maintenance_proposal()
    """,
        )
    ),
)
SQLITE_KNOWLEDGE_MAINTENANCE_ERASURE_DDL = (
    ";\n".join(
        (
            *_ddl("TEXT", ",\n        CHECK (json_valid(erasure) AND json_valid(access_snapshot))"),
            *(
                f"""CREATE TRIGGER IF NOT EXISTS {table}_not_erased
BEFORE INSERT ON {table}
WHEN {_IS_ERASED}
BEGIN
    SELECT RAISE(ABORT, 'proposal_erased');
END"""
                for table in PROPOSAL_TABLES
            ),
        )
    )
    + ";\n"
)

__all__ = [
    "KNOWLEDGE_MAINTENANCE_ERASURE_REVISION",
    "POSTGRES_KNOWLEDGE_MAINTENANCE_ERASURE_DDL",
    "PROPOSAL_TABLES",
    "SQLITE_KNOWLEDGE_MAINTENANCE_ERASURE_DDL",
]
