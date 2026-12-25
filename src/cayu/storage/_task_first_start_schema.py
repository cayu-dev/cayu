"""When a restarted task's work first started (``Task.first_started_at``)."""

from __future__ import annotations

TASK_FIRST_START_REVISION = 174

SQLITE_TASK_FIRST_START_ADDED_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("cayu_tasks", "first_started_at", "TEXT"),
)

POSTGRES_TASK_FIRST_START_DDL: tuple[str, ...] = (
    "ALTER TABLE cayu_tasks ADD COLUMN IF NOT EXISTS first_started_at TIMESTAMPTZ",
)
