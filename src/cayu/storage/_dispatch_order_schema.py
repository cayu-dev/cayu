"""A session's queued dispatches are claimed in the order they were sent."""

from __future__ import annotations

from typing import Literal

from cayu.tasks._concurrency_keys import DISPATCH_KEY_PREFIX
from cayu.tasks.cancellation import _TASK_CANCELLATION_REQUESTED_REASON

#: The storage revision that adds the index.
DISPATCH_ORDER_REVISION = 182

DISPATCH_ORDER_INDEX = "idx_cayu_tasks_dispatch_order"
_KEYS = "concurrency_key, created_at, id"
_PREDICATE = "concurrency_key IS NOT NULL AND status IN ('pending', 'claimed')"

SQLITE_DISPATCH_ORDER_DDL = f"""
    CREATE INDEX IF NOT EXISTS {DISPATCH_ORDER_INDEX} ON cayu_tasks({_KEYS})
        WHERE {_PREDICATE};
"""
POSTGRES_DISPATCH_ORDER_DDL = (
    f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {DISPATCH_ORDER_INDEX} "
    f"ON cayu_tasks({_KEYS}) WHERE {_PREDICATE}"
)

# A claim takes a dispatch only when no earlier one of its session is unfinished, whatever
# its task type. One whose worker was lost after it started is not run again: it waits for a
# person and holds up nothing. Other tasks with a concurrency key keep no order.
EARLIEST_DISPATCH_SQL = (
    f"(concurrency_key IS NULL "
    f"OR substr(concurrency_key, 1, {len(DISPATCH_KEY_PREFIX)}) != '{DISPATCH_KEY_PREFIX}' "
    "OR NOT EXISTS (SELECT 1 FROM cayu_tasks AS earlier "
    "WHERE earlier.concurrency_key = cayu_tasks.concurrency_key "
    "AND earlier.status IN ('pending', 'claimed') "
    f"AND COALESCE(earlier.status_reason, '') != '{_TASK_CANCELLATION_REQUESTED_REASON}' "
    "AND (earlier.created_at, earlier.id) < (cayu_tasks.created_at, cayu_tasks.id)))"
)


def dispatch_ahead_sql(marker: Literal["?", "%s"]) -> str:
    """The dispatch that ``EARLIEST_DISPATCH_SQL`` lets through before a given one.

    Its parameters are that one's key, creation time and ID.
    """

    return (
        f"concurrency_key = {marker} AND status IN ('pending', 'claimed') "
        f"AND COALESCE(status_reason, '') != '{_TASK_CANCELLATION_REQUESTED_REASON}' "
        f"AND (created_at, id) < ({marker}, {marker}) ORDER BY created_at, id LIMIT 1"
    )
