"""Schema for application notices (``cayu.notices``)."""

from __future__ import annotations

NOTICES_TABLE = "cayu_notices"
NOTICE_REVISION = 163

# One row per key. ``status`` projects ``notice_json``, which is the authority, so the
# inbox lists and counts open notices by key from the index.
SQLITE_NOTICE_DDL = f"""
    CREATE TABLE IF NOT EXISTS {NOTICES_TABLE} (
        notice_key TEXT COLLATE BINARY PRIMARY KEY NOT NULL,
        status TEXT COLLATE BINARY NOT NULL,
        notice_json TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS cayu_notices_status ON {NOTICES_TABLE} (status, notice_key);
"""

POSTGRES_NOTICE_DDL: tuple[str, ...] = (
    f"""CREATE TABLE IF NOT EXISTS {NOTICES_TABLE} (
        notice_key TEXT COLLATE "C" PRIMARY KEY,
        status TEXT COLLATE "C" NOT NULL,
        notice_json TEXT NOT NULL
    )""",
    f"CREATE INDEX IF NOT EXISTS cayu_notices_status ON {NOTICES_TABLE} (status, notice_key)",
)


__all__ = ["NOTICES_TABLE", "NOTICE_REVISION", "POSTGRES_NOTICE_DDL", "SQLITE_NOTICE_DDL"]
