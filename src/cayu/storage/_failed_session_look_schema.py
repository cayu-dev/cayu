"""Which failed sessions a sweep still has to look at: a mark on the session's row.

``cayu_sessions.failure_look`` says what a sweep last found out about a failed session:

* 0: it changed since anybody looked, or nobody ever did;
* negative: the stamp of a look that began after its last change;
* positive: nothing was owed, by the rules with that number.

Triggers set it back to 0 with every write of the session's checkpoint and every change of
its status or run epoch, whichever version of Cayu writes. So a stamp that is still there
says that what was read after it is still so, and only then is it replaced by the number.
The checkpoint's trigger writes the session's row only when the mark isn't 0: a running
session's row is never written for it.
"""

from __future__ import annotations

#: The storage revision that adds the mark. Session stores require it.
FAILED_SESSION_LOOK_REVISION = 191

FAILED_SESSION_LOOK_INDEX = "idx_cayu_sessions_failure_look"
_KEYS = "failure_look, updated_at DESC, id"
FAILED_STATUS_SQL = "status = 'failed'"

SQLITE_FAILED_SESSION_LOOK_ADDED_COLUMNS = (
    ("cayu_sessions", "failure_look", "INTEGER NOT NULL DEFAULT 0"),
)
_SQLITE_CHECKPOINT_TRIGGERS = "".join(
    f"""
CREATE TRIGGER IF NOT EXISTS cayu_failure_look_checkpoint_{operation.lower()}
AFTER {operation} ON cayu_checkpoints
FOR EACH ROW
BEGIN
    UPDATE cayu_sessions SET failure_look = 0
    WHERE id = {row}.session_id AND failure_look <> 0;
END;
"""
    for operation, row in (("INSERT", "NEW"), ("UPDATE", "NEW"), ("DELETE", "OLD"))
)
SQLITE_FAILED_SESSION_LOOK_DDL = f"""
CREATE INDEX IF NOT EXISTS {FAILED_SESSION_LOOK_INDEX}
    ON cayu_sessions({_KEYS}) WHERE {FAILED_STATUS_SQL};
{_SQLITE_CHECKPOINT_TRIGGERS}
CREATE TRIGGER IF NOT EXISTS cayu_failure_look_session_update
AFTER UPDATE OF status, run_epoch ON cayu_sessions
FOR EACH ROW
WHEN NEW.failure_look <> 0
    AND (OLD.status <> NEW.status OR OLD.run_epoch <> NEW.run_epoch)
BEGIN
    UPDATE cayu_sessions SET failure_look = 0 WHERE id = NEW.id;
END;
"""

POSTGRES_FAILED_SESSION_LOOK_DDL = (
    "ALTER TABLE cayu_sessions ADD COLUMN IF NOT EXISTS failure_look BIGINT NOT NULL DEFAULT 0",
    # Every writer of a checkpoint holds its session's row lock, and so does a look that sets
    # its stamp, so the mark read here is the latest one.
    """
    CREATE OR REPLACE FUNCTION cayu_failure_look_checkpoint_changed() RETURNS TRIGGER AS $$
    BEGIN
        UPDATE cayu_sessions SET failure_look = 0
        WHERE id = CASE WHEN TG_OP = 'DELETE' THEN OLD.session_id ELSE NEW.session_id END
          AND failure_look <> 0;
        RETURN NULL;
    END;
    $$ LANGUAGE plpgsql
    SET search_path FROM CURRENT
    """,
    "DROP TRIGGER IF EXISTS cayu_failure_look_checkpoint ON cayu_checkpoints",
    """
    CREATE TRIGGER cayu_failure_look_checkpoint
    AFTER INSERT OR UPDATE OR DELETE ON cayu_checkpoints
    FOR EACH ROW EXECUTE FUNCTION cayu_failure_look_checkpoint_changed()
    """,
    """
    CREATE OR REPLACE FUNCTION cayu_failure_look_session_changed() RETURNS TRIGGER AS $$
    BEGIN
        NEW.failure_look := 0;
        RETURN NEW;
    END;
    $$ LANGUAGE plpgsql
    SET search_path FROM CURRENT
    """,
    "DROP TRIGGER IF EXISTS cayu_failure_look_session ON cayu_sessions",
    """
    CREATE TRIGGER cayu_failure_look_session
    BEFORE UPDATE ON cayu_sessions
    FOR EACH ROW
    WHEN (OLD.failure_look <> 0
          AND (OLD.status <> NEW.status OR OLD.run_epoch <> NEW.run_epoch))
    EXECUTE FUNCTION cayu_failure_look_session_changed()
    """,
)
POSTGRES_FAILED_SESSION_LOOK_INDEX_DDL = (
    f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {FAILED_SESSION_LOOK_INDEX} "
    f"ON cayu_sessions({_KEYS}) WHERE {FAILED_STATUS_SQL}"
)
