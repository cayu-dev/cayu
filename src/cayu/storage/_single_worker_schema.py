"""The table where task stores keep what a declared single worker says of itself.

One row per claim scope, as ``SingleWorkerDeclaration`` JSON (``cayu.tasks.single_worker``).
"""

from __future__ import annotations

#: The storage revision that adds the table. Several revisions are in flight at
#: once; this is the one number to change when renumbering.
SINGLE_WORKER_REVISION = 171

SQLITE_SINGLE_WORKER_DDL = """CREATE TABLE IF NOT EXISTS cayu_task_single_workers (
    scope_key TEXT COLLATE BINARY PRIMARY KEY,
    declaration_json TEXT NOT NULL
);"""

POSTGRES_SINGLE_WORKER_DDL = (
    """CREATE TABLE IF NOT EXISTS cayu_task_single_workers (
    scope_key TEXT COLLATE "C" PRIMARY KEY,
    declaration_json TEXT NOT NULL
)""",
)
