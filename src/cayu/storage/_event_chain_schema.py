"""Schema for each session's event chain (:mod:`cayu.storage._event_chain`).

``cayu_events.chain_hash`` holds each chained event's hash, written by the store
with the event. ``cayu_event_chains`` keeps one row per session: the hash its
chain starts from, the sequence at or before which its events are not covered,
the parent and sequence a fork started from, and the latest chained event's
sequence and hash. A trigger moves the latest on every insert that carries a
chain hash, so the row stays in step with every writer; an older binary writes
no chain hash, and verification reports its events as outside the chain. The
first chained event of a session that has none creates its row, recording the
session's last earlier event, so events written before this revision are
reported as before the chain's start.
"""

from __future__ import annotations

from cayu.storage._event_chain import CHAIN_GENESIS

#: The storage revision that adds the event chain. Session stores require it.
EVENT_CHAIN_REVISION = 165

SQLITE_EVENT_CHAIN_ADDED_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("cayu_events", "chain_hash", "TEXT"),
)

SQLITE_EVENT_CHAIN_DDL = f"""
    CREATE TABLE IF NOT EXISTS cayu_event_chains (
        session_id TEXT PRIMARY KEY REFERENCES cayu_sessions(id) ON DELETE CASCADE,
        start_hash TEXT NOT NULL,
        start_after_sequence INTEGER,
        head_sequence INTEGER,
        head_hash TEXT,
        fork_parent_session_id TEXT,
        fork_parent_sequence INTEGER
    );
    CREATE INDEX IF NOT EXISTS idx_cayu_event_chains_head
        ON cayu_event_chains(head_sequence);
    CREATE TRIGGER IF NOT EXISTS cayu_event_chain_head
    AFTER INSERT ON cayu_events
    FOR EACH ROW WHEN NEW.chain_hash IS NOT NULL
    BEGIN
        INSERT INTO cayu_event_chains (session_id, start_hash, start_after_sequence)
        SELECT NEW.session_id, '{CHAIN_GENESIS}', (
            SELECT max(sequence) FROM cayu_events
            WHERE session_id = NEW.session_id AND sequence < NEW.sequence
        )
        WHERE NOT EXISTS (SELECT 1 FROM cayu_event_chains WHERE session_id = NEW.session_id);
        UPDATE cayu_event_chains SET head_sequence = NEW.sequence, head_hash = NEW.chain_hash
        WHERE session_id = NEW.session_id;
    END;
"""

POSTGRES_EVENT_CHAIN_DDL: tuple[str, ...] = (
    "ALTER TABLE cayu_events ADD COLUMN IF NOT EXISTS chain_hash TEXT",
    """
    CREATE TABLE IF NOT EXISTS cayu_event_chains (
        session_id TEXT PRIMARY KEY REFERENCES cayu_sessions(id) ON DELETE CASCADE,
        start_hash TEXT NOT NULL,
        start_after_sequence BIGINT,
        head_sequence BIGINT,
        head_hash TEXT,
        fork_parent_session_id TEXT,
        fork_parent_sequence BIGINT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_cayu_event_chains_head ON cayu_event_chains (head_sequence)",
    f"""
    CREATE OR REPLACE FUNCTION cayu_track_event_chain_head()
    RETURNS TRIGGER AS $$
    BEGIN
        UPDATE cayu_event_chains SET head_sequence = NEW.sequence, head_hash = NEW.chain_hash
        WHERE session_id = NEW.session_id;
        IF NOT FOUND THEN
            -- The session's first chained event: earlier events predate chaining.
            -- Its writer holds the session row, so no other insert races this one.
            INSERT INTO cayu_event_chains (
                session_id, start_hash, start_after_sequence, head_sequence, head_hash
            )
            VALUES (
                NEW.session_id, '{CHAIN_GENESIS}',
                (
                    SELECT max(sequence) FROM cayu_events
                    WHERE session_id = NEW.session_id AND sequence < NEW.sequence
                ),
                NEW.sequence, NEW.chain_hash
            );
        END IF;
        RETURN NULL;
    END;
    $$ LANGUAGE plpgsql
    """,
    "DROP TRIGGER IF EXISTS cayu_event_chain_head ON cayu_events",
    """
    CREATE TRIGGER cayu_event_chain_head
    AFTER INSERT ON cayu_events
    FOR EACH ROW WHEN (NEW.chain_hash IS NOT NULL)
    EXECUTE FUNCTION cayu_track_event_chain_head()
    """,
)


__all__ = [
    "EVENT_CHAIN_REVISION",
    "POSTGRES_EVENT_CHAIN_DDL",
    "SQLITE_EVENT_CHAIN_ADDED_COLUMNS",
    "SQLITE_EVENT_CHAIN_DDL",
]
