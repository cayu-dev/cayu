"""What event watchers wait for (``cayu_event_watcher_state.queries_json``)."""

from __future__ import annotations

EVENT_WATCHER_QUERY_REVISION = 178

SQLITE_EVENT_WATCHER_QUERY_ADDED_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("cayu_event_watcher_state", "queries_json", "TEXT"),
)

POSTGRES_EVENT_WATCHER_QUERY_DDL: tuple[str, ...] = (
    "ALTER TABLE cayu_event_watcher_state ADD COLUMN IF NOT EXISTS queries_json TEXT",
)
