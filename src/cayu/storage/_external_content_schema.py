"""The table where session stores keep text too large for the record that names it.

One row per owner; see ``cayu.sessions._external_content``. ``session_id`` is the session
the text belongs to, so deleting that session erases it. Peer text that waits for
delivery belongs to the sender's session, even before its target exists.
"""

from __future__ import annotations

#: The storage revision that adds the table. Several revisions are in flight at
#: once; this is the one number to change when renumbering.
EXTERNAL_CONTENT_REVISION = 175

SQLITE_EXTERNAL_CONTENT_DDL = """CREATE TABLE IF NOT EXISTS cayu_external_contents (
    owner_kind TEXT COLLATE BINARY NOT NULL,
    owner_key TEXT COLLATE BINARY NOT NULL,
    session_id TEXT REFERENCES cayu_sessions(id) ON DELETE CASCADE,
    sha256 TEXT NOT NULL,
    byte_length INTEGER NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY (owner_kind, owner_key)
);
CREATE INDEX IF NOT EXISTS idx_cayu_external_contents_session
    ON cayu_external_contents(session_id);"""

POSTGRES_EXTERNAL_CONTENT_DDL = (
    """CREATE TABLE IF NOT EXISTS cayu_external_contents (
    owner_kind TEXT COLLATE "C" NOT NULL,
    owner_key TEXT COLLATE "C" NOT NULL,
    session_id TEXT REFERENCES cayu_sessions(id) ON DELETE CASCADE,
    sha256 TEXT NOT NULL,
    byte_length BIGINT NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY (owner_kind, owner_key)
)""",
    """CREATE INDEX IF NOT EXISTS idx_cayu_external_contents_session
    ON cayu_external_contents(session_id)""",
)
