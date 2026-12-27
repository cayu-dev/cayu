"""Schema for application notices (``cayu.notices``)."""

from __future__ import annotations

from cayu.storage._knowledge_erasure_schema import KNOWLEDGE_ERASURE_REVISION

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


#: The storage revision that adds ``cayu_notice_occurrences``: each occurrence of a notice
#: that a later one replaced, as its row stood, and when. This is the one number to change
#: when renumbering.
EARLIER_NOTICES_REVISION = 179
EARLIER_NOTICES_TABLE = "cayu_notice_occurrences"

SQLITE_EARLIER_NOTICES_DDL = f"""
    CREATE TABLE IF NOT EXISTS {EARLIER_NOTICES_TABLE} (
        notice_key TEXT COLLATE BINARY NOT NULL,
        occurrence INTEGER NOT NULL,
        notice_json TEXT NOT NULL,
        text_audience TEXT,
        role TEXT COLLATE BINARY,
        details_json TEXT,
        replaced_at TEXT NOT NULL,
        PRIMARY KEY (notice_key, occurrence)
    ) WITHOUT ROWID;
"""

POSTGRES_EARLIER_NOTICES_DDL: tuple[str, ...] = (
    f"""CREATE TABLE IF NOT EXISTS {EARLIER_NOTICES_TABLE} (
        notice_key TEXT COLLATE "C" NOT NULL,
        occurrence BIGINT NOT NULL,
        notice_json TEXT NOT NULL,
        text_audience TEXT,
        role TEXT COLLATE "C",
        details_json TEXT,
        replaced_at TEXT NOT NULL,
        PRIMARY KEY (notice_key, occurrence)
    )""",
)


def keep_replaced_notice_sql(occurrence: str, mark: str) -> str:
    """Copies a notice's stored row before a later occurrence replaces it: parameters are
    when that happened and the key. ``occurrence`` reads the number out of the record, and
    the row is copied by the database, so what is kept is what is replaced."""

    return (
        f"INSERT INTO {EARLIER_NOTICES_TABLE} (notice_key, occurrence, notice_json, "
        "text_audience, role, details_json, replaced_at) "
        f"SELECT notice_key, {occurrence}, notice_json, text_audience, role, details_json, "
        f"CAST({mark} AS TEXT) FROM {NOTICES_TABLE} WHERE notice_key = {mark} "
        "ON CONFLICT (notice_key, occurrence) DO NOTHING"
    )


#: The storage revision that adds ``cayu_notice_erasures``, with the record of who erased a
#: knowledge entry. Its one row holds the highest occurrence of any notice the store erased,
#: and no key: a notice raised for the first time starts above it.
NOTICE_ERASURE_REVISION = KNOWLEDGE_ERASURE_REVISION

NOTICE_ERASURE_DDL = """CREATE TABLE IF NOT EXISTS cayu_notice_erasures (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        highest_occurrence INTEGER NOT NULL CHECK (highest_occurrence >= 1)
    )"""
SELECT_HIGHEST_ERASED = "SELECT highest_occurrence FROM cayu_notice_erasures"


__all__ = [
    "EARLIER_NOTICES_REVISION",
    "EARLIER_NOTICES_TABLE",
    "NOTICES_TABLE",
    "NOTICE_DETAILS_REVISION",
    "NOTICE_ERASURE_DDL",
    "NOTICE_ERASURE_REVISION",
    "NOTICE_REVISION",
    "NOTICE_TEXT_AUDIENCE_REVISION",
    "POSTGRES_EARLIER_NOTICES_DDL",
    "POSTGRES_NOTICE_DDL",
    "POSTGRES_NOTICE_DETAILS_DDL",
    "POSTGRES_NOTICE_TEXT_AUDIENCE_DDL",
    "SELECT_HIGHEST_ERASED",
    "SQLITE_EARLIER_NOTICES_DDL",
    "SQLITE_NOTICE_DDL",
    "SQLITE_NOTICE_DETAILS_ADDED_COLUMNS",
    "SQLITE_NOTICE_DETAILS_DDL",
    "SQLITE_NOTICE_TEXT_AUDIENCE_ADDED_COLUMNS",
    "keep_replaced_notice_sql",
]
