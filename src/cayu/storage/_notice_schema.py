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


#: The storage revision that adds ``cayu_notices.text_audience``: who a notice's text may be
#: shown to, bound to that text (``Notice.text_audience``), beside the record rather than
#: inside it, so a release that predates it reads every notice as before. NULL for every
#: earlier notice.
NOTICE_TEXT_AUDIENCE_REVISION = 169

SQLITE_NOTICE_TEXT_AUDIENCE_ADDED_COLUMNS: tuple[tuple[str, str, str], ...] = (
    (NOTICES_TABLE, "text_audience", "TEXT"),
)

POSTGRES_NOTICE_TEXT_AUDIENCE_DDL: tuple[str, ...] = (
    f"ALTER TABLE {NOTICES_TABLE} ADD COLUMN IF NOT EXISTS text_audience TEXT",
)


#: The storage revision that adds ``cayu_notices.details_json`` (a notice's role, agent, link
#: and fields, as ``stored_notice_details`` writes them) beside the record, and ``role``,
#: which projects it for the index that lists one role's notices. NULL for every earlier
#: notice. This is the one number to change when renumbering.
NOTICE_DETAILS_REVISION = 176

_ROLE_INDEX_DDL = (
    f"CREATE INDEX IF NOT EXISTS cayu_notices_role ON {NOTICES_TABLE} "
    "(role, status, notice_key) WHERE role IS NOT NULL"
)

SQLITE_NOTICE_DETAILS_ADDED_COLUMNS: tuple[tuple[str, str, str], ...] = (
    (NOTICES_TABLE, "role", "TEXT COLLATE BINARY"),
    (NOTICES_TABLE, "details_json", "TEXT"),
)
SQLITE_NOTICE_DETAILS_DDL = _ROLE_INDEX_DDL + ";"

POSTGRES_NOTICE_DETAILS_DDL: tuple[str, ...] = (
    f'ALTER TABLE {NOTICES_TABLE} ADD COLUMN IF NOT EXISTS role TEXT COLLATE "C"',
    f"ALTER TABLE {NOTICES_TABLE} ADD COLUMN IF NOT EXISTS details_json TEXT",
    _ROLE_INDEX_DDL,
)


__all__ = [
    "NOTICES_TABLE",
    "NOTICE_DETAILS_REVISION",
    "NOTICE_REVISION",
    "NOTICE_TEXT_AUDIENCE_REVISION",
    "POSTGRES_NOTICE_DDL",
    "POSTGRES_NOTICE_DETAILS_DDL",
    "POSTGRES_NOTICE_TEXT_AUDIENCE_DDL",
    "SQLITE_NOTICE_DDL",
    "SQLITE_NOTICE_DETAILS_ADDED_COLUMNS",
    "SQLITE_NOTICE_DETAILS_DDL",
    "SQLITE_NOTICE_TEXT_AUDIENCE_ADDED_COLUMNS",
]
