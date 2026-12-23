"""The task progress store an application store set built beside its task store.

``open_application_stores`` can build a progress store in the same database as the task
store and records it here. ``CayuApp`` uses it when the caller passes that task
store but no ``task_progress_store``. The record is kept by task store, not session
store: progress is keyed by task id, which is unique only within one task store.
"""

from __future__ import annotations

from cayu._session_store_companions import SessionStoreCompanions
from cayu.tasks.progress import TaskProgressStore

_TASK_PROGRESS_STORES: SessionStoreCompanions[TaskProgressStore] = SessionStoreCompanions()


def attach_task_store_progress_store(
    task_store: object, task_progress_store: TaskProgressStore
) -> None:
    """Record ``task_progress_store`` as the progress store beside ``task_store``."""

    if not isinstance(task_progress_store, TaskProgressStore):
        raise TypeError("task_progress_store must be a TaskProgressStore.")
    _TASK_PROGRESS_STORES.attach(task_store, task_progress_store)


def resolve_task_progress_store(
    supplied: TaskProgressStore | None, task_store: object | None
) -> TaskProgressStore | None:
    """Return ``CayuApp``'s progress store: the supplied one, else the recorded one."""

    if supplied is not None:
        if not isinstance(supplied, TaskProgressStore):
            raise TypeError("task_progress_store must be a TaskProgressStore.")
        return supplied
    return None if task_store is None else _TASK_PROGRESS_STORES.get(task_store)


__all__ = ["attach_task_store_progress_store", "resolve_task_progress_store"]
