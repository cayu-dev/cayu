"""Which task holds a key of ``create_task_unless_active``, as a task store keeps it.

A key points at the event of the last task queued for it (``TaskInvocation.event_retry_key``).
That event's state names its latest attempt and moves in the transaction that queues a retry,
so the key follows a retry without a write of its own. The pointer is a row beside the retry
keys. A deleted task's event still counts it as settled; a deletion that drops the event too
drops the pointer with it. A missing record alone never frees a key.
"""

from __future__ import annotations

import json

from cayu._validation import require_durable_clean_nonblank
from cayu.tasks.records import _TERMINAL_TASK_STATUSES, Task
from cayu.tasks.retry_budgets import TASK_RETRY_KEY_MAX_BYTES, TaskRetryKeyState

# Begins with a space on purpose. ``validate_task_retry_key`` refuses surrounding whitespace, on
# creation and on every read, and Cayu's own events begin with "event:", so no retry key is ever
# one of these rows and nothing that takes a retry key can read, close or delete one.
ACTIVE_KEY_ROW_PREFIX = " active:"
# Every such row: from the prefix up to the next string (";" follows ":").
# That is byte order, which PostgreSQL uses here only because the column is declared
# COLLATE "C" (SQLite's is BINARY). Under a language collation such as en_US the same range
# is empty, and a deletion with allow_repeat would leave the rows that point at its event.
ACTIVE_KEY_ROWS = (ACTIVE_KEY_ROW_PREFIX, " active;")


class TaskKeyActive(ValueError):
    """The key's task is queued or running; the store created no task."""

    def __init__(self, task: Task) -> None:
        self.task = task
        super().__init__(f"Task {task.id!r} is active for this key; no task was created.")


def validate_active_key(value: str) -> str:
    value = require_durable_clean_nonblank(value, "key")
    # The bound of the retry keys it is stored beside.
    if len(value.encode("utf-8")) > TASK_RETRY_KEY_MAX_BYTES:
        raise ValueError(f"key must be at most {TASK_RETRY_KEY_MAX_BYTES} UTF-8 bytes.")
    return value


async def unscoped_active_key(value: str) -> str:
    """Validate a key for reading; keys are store-wide, so scoped readers are refused."""

    from cayu._resource_access_errors import ResourceAccessDenied
    from cayu.resource_access import current_data_bounds

    value = validate_active_key(value)
    if await current_data_bounds("tasks") is not None:
        raise ResourceAccessDenied()
    return value


def active_key_row(key: str) -> str:
    return ACTIVE_KEY_ROW_PREFIX + key


def active_key_pointer(task: Task) -> str:
    """The stored pointer to ``task``, just queued for a key."""

    event_key = task.invocation.event_retry_key
    if event_key is None:
        raise AssertionError("A task queued for an active key has an event.")
    return json.dumps({"event_key": event_key})


def key_holder(key: str, event: TaskRetryKeyState | None, task: Task | None) -> Task | None:
    """The task that holds a key which was used, or ``None`` when its last task ended.

    ``event`` is what the key points at and ``task`` the task stored under the ID of that
    event's latest attempt. A task holds its key in every status but the terminal ones.
    """

    # Deleting a session's tasks leaves their IDs free, so the ID can name unrelated work.
    if (
        task is not None
        and event is not None
        and task.invocation.event_retry_key == event.retry_key
    ):
        return None if task.status in _TERMINAL_TASK_STATUSES else task
    if event is not None and event.settled_attempts >= event.attempts:
        return None  # The task was deleted, and its end was recorded before that.
    raise RuntimeError(
        f"The last task of the active key {key!r} is missing, and nothing records that it ended, "
        "so no task was created. An older Cayu release that deleted it with allow_repeat leaves "
        "this. Once you know its work has stopped, delete the row of cayu_task_retry_keys whose "
        f"retry_key is {active_key_row(key)!r} (with its leading space), or use another key."
    )
