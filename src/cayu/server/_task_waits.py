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
    """``detail`` with ``waits_for`` and ``task_group_id``. Reads nothing when not needed."""

    from cayu._resource_access_errors import ResourceAccessDenied

    redact = cayu_app.redact_json
    extra: dict[str, Any] = {}
    try:
        blocking = await store.load_blocking_task(task)
    except NotImplementedError:
        blocking = None
    if blocking is not None:
        extra["waits_for"] = {
            "id": redact(blocking.id),
            "type": redact(blocking.type),
            "status": blocking.status.value,
            "worker_id": redact(blocking.worker_id),
        }
    if store.supports_task_groups and (task.graph_id is not None or task.retry_series is not None):
        try:
            group_id = await store.find_task_group_id(task.id)
        except (NotImplementedError, ResourceAccessDenied):
            group_id = None
        if group_id is not None:
            extra["task_group_id"] = redact(group_id)
    if not extra:
        return detail
    return {**detail, **extra}
