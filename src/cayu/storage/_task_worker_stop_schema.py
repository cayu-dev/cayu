"""The table where task stores keep which held tasks' workers were asked to stop.

One row per task, as ``TaskWorkerStop`` JSON (``cayu.tasks.worker_stops``).
"""

from __future__ import annotations

#: The storage revision that adds the table. Several revisions are in flight at
#: once; this is the one number to change when renumbering.
TASK_WORKER_STOP_REVISION = 172

SQLITE_TASK_WORKER_STOP_DDL = """CREATE TABLE IF NOT EXISTS cayu_task_worker_stops (
    task_id TEXT COLLATE BINARY PRIMARY KEY,
    stop_json TEXT NOT NULL
);"""

POSTGRES_TASK_WORKER_STOP_DDL = (
    """CREATE TABLE IF NOT EXISTS cayu_task_worker_stops (
    task_id TEXT COLLATE "C" PRIMARY KEY,
    stop_json TEXT NOT NULL
)""",
)
