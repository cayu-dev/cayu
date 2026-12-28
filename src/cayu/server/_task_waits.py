"""Which task a pending one waits for, in the task's detail."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.tasks.records import Task
    from cayu.tasks.store import TaskStore


async def with_waits_for(
    cayu_app: CayuApp, store: TaskStore, task: Task, detail: dict[str, Any]
) -> dict[str, Any]:
    """``detail`` with ``waits_for``. Reads nothing for a task that can't wait for one."""

    blocking = await store.load_blocking_task(task)
    if blocking is None:
        return detail
    redact = cayu_app.redact_json
    return {
        **detail,
        "waits_for": {
            "id": redact(blocking.id),
            "type": redact(blocking.type),
            "status": blocking.status.value,
            "worker_id": redact(blocking.worker_id),
        },
    }
