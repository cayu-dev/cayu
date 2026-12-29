"""Indexes that find the sessions an agent's recheck or a proposed merge ran for an entry.

Such a session is given the entry's text in its first message and looks nothing up, so
``cayu_knowledge_lookups`` doesn't have it. Its metadata names the entries it was asked
about. Both indexes are partial: a session of any other kind adds no row to them. On
PostgreSQL they are built ``CONCURRENTLY`` so session writes stay available meanwhile.
"""

from __future__ import annotations

#: The storage revision that adds these indexes.
KNOWLEDGE_SESSION_INDEX_REVISION = 188

RECHECK_SESSIONS_INDEX = "idx_cayu_sessions_knowledge_recheck"
MAINTENANCE_SESSIONS_INDEX = "idx_cayu_sessions_knowledge_maintenance"

# ``knowledge_recheck`` is KNOWLEDGE_RECHECK_METADATA_KEY and ``cayu:knowledge_maintenance_run``
# is KNOWLEDGE_MAINTENANCE_RUN_METADATA_KEY. A query uses an index only when it repeats the
# index's expression as written, and an index's expression never changes, so both are spelled
# out here.
SQLITE_RECHECK_ENTRY = "json_extract(metadata_json, '$.knowledge_recheck.entry_id')"
SQLITE_MAINTENANCE_SOURCES = (
    "json_extract(metadata_json, '$.\"cayu:knowledge_maintenance_run\".sources')"
)
# SQLite can't index the items of an array: it reads the maintenance sessions, and only those.
SQLITE_KNOWLEDGE_SESSION_INDEX_DDL = f"""
    CREATE INDEX IF NOT EXISTS {RECHECK_SESSIONS_INDEX}
        ON cayu_sessions({SQLITE_RECHECK_ENTRY}, id)
        WHERE {SQLITE_RECHECK_ENTRY} IS NOT NULL;
    CREATE INDEX IF NOT EXISTS {MAINTENANCE_SESSIONS_INDEX}
        ON cayu_sessions(id)
        WHERE {SQLITE_MAINTENANCE_SOURCES} IS NOT NULL;
"""

# An application may put any text under ``knowledge_recheck``, and a B-tree refuses a long
# one, so the key is its hash.
POSTGRES_RECHECK_ENTRY = "metadata #>> '{knowledge_recheck,entry_id}'"
POSTGRES_MAINTENANCE_SOURCES = "metadata #> '{cayu:knowledge_maintenance_run,sources}'"
POSTGRES_RECHECK_SESSIONS_DDL = (
    f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {RECHECK_SESSIONS_INDEX} ON cayu_sessions "
    f'(md5({POSTGRES_RECHECK_ENTRY}), id COLLATE "C") '
    f"WHERE ({POSTGRES_RECHECK_ENTRY}) IS NOT NULL"
)
POSTGRES_MAINTENANCE_SESSIONS_DDL = (
    f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {MAINTENANCE_SESSIONS_INDEX} ON cayu_sessions "
    f"USING gin (({POSTGRES_MAINTENANCE_SOURCES}) jsonb_path_ops) "
    f"WHERE ({POSTGRES_MAINTENANCE_SOURCES}) IS NOT NULL"
)

__all__ = [
    "KNOWLEDGE_SESSION_INDEX_REVISION",
    "MAINTENANCE_SESSIONS_INDEX",
    "POSTGRES_MAINTENANCE_SESSIONS_DDL",
    "POSTGRES_MAINTENANCE_SOURCES",
    "POSTGRES_RECHECK_ENTRY",
    "POSTGRES_RECHECK_SESSIONS_DDL",
    "RECHECK_SESSIONS_INDEX",
    "SQLITE_KNOWLEDGE_SESSION_INDEX_DDL",
    "SQLITE_MAINTENANCE_SOURCES",
    "SQLITE_RECHECK_ENTRY",
]
