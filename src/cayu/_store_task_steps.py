"""The task step store an application store set built beside its task store.

``open_application_stores`` builds a step store in the same database as the task
store and records it here. ``CayuApp`` uses it when the caller passes that task
store but no ``task_step_store``. The record is kept by task store, not session
store: steps are keyed by task id, which is unique only within one task store.
"""

from __future__ import annotations

from cayu._session_store_companions import SessionStoreCompanions
from cayu.tasks.steps import TaskStepStore

_TASK_STEP_STORES: SessionStoreCompanions[TaskStepStore] = SessionStoreCompanions()


def attach_task_store_step_store(task_store: object, task_step_store: TaskStepStore) -> None:
    """Record ``task_step_store`` as the step store beside ``task_store``."""

    if not isinstance(task_step_store, TaskStepStore):
        raise TypeError("task_step_store must be a TaskStepStore.")
    _TASK_STEP_STORES.attach(task_store, task_step_store)


def resolve_task_step_store(
    supplied: TaskStepStore | None, task_store: object | None
) -> TaskStepStore | None:
    """Return ``CayuApp``'s step store: the supplied one, else the recorded one."""

    if supplied is not None:
        if not isinstance(supplied, TaskStepStore):
            raise TypeError("task_step_store must be a TaskStepStore.")
        return supplied
    return None if task_store is None else _TASK_STEP_STORES.get(task_store)


__all__ = ["attach_task_store_step_store", "resolve_task_step_store"]
