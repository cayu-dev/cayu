"""Task types the library handles itself, and whether anything runs them.

A connector can turn an outside event into a task whose handler comes with the library.
``handle_task_type`` registers that handler on the application, and every ``run_task_worker`` of
the application runs such a task with it, so no application handler has to know the type. Only the
webhook receiver makes such tasks: one created any other way, such as through an API, is refused.

A task nobody runs is worse than none for an event whose sender would otherwise keep it, so
``own_tasks_run`` says whether something runs this application's tasks. The Runtime can't see
another process, so it goes by what proves it:

- a ``run_task_worker`` of this application running in this process;
- a *probe* that a worker of this same Release completed. A probe is a task of the type that does
  nothing: whoever runs it writes its own Release into the result, so one that a worker of
  another Release took during a deploy proves nothing for this one. The processes of a Release
  don't change, so a Release that ran one task has a worker.

Otherwise the answer is no, and the application can say so itself where it knows better.

A probe is queued when it can show something: by a worker as it starts, and by the process that
receives events as it starts and when it refuses one for want of a proof. The second also gives a
worker that starts only for due work something to start for. An ended probe that proved nothing is
followed by another at the next of these moments, never on a timer.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from cayu.sessions.invocation import TaskExecutionSource
from cayu.tasks.creation import TaskCreate, task_create_with_execution_source
from cayu.tasks.queries import TaskOrder, TaskQuery, task_query_types
from cayu.tasks.records import _TERMINAL_TASK_STATUSES, TaskStatus
from cayu.webhooks import webhook_task_id

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.tasks.records import Task
    from cayu.tasks.store import TaskStore
    from cayu.tasks.worker import TaskHandler

logger = logging.getLogger(__name__)

_PROBE_NAMESPACE = "own-task-probe"
_PROBE_INPUT = {"own_task_probe": True}
#: The values of a query's fields that still let its worker claim a pending task the library
#: makes, which has no work contract, session, parent or agent.
_CLAIMING = {
    "q": (None,),
    "status": (None, TaskStatus.PENDING),
    "session_id": (None,),
    "parent_task_id": (None,),
    "assigned_agent_name": (None,),
    "has_work_contract": (None, False),
}


def handle_task_type(app: CayuApp, task_type: str, handler: TaskHandler) -> None:
    """Run every task of ``task_type`` with ``handler``, whatever handler a worker is given."""

    app._own_task_handlers = {**app._own_task_handlers, task_type: handler}


def is_own_task(app: CayuApp, task: Task) -> bool:
    """Whether ``run_own_task`` runs the task: a type ``handle_task_type`` registered, or a probe
    of any type, since another Release's application may have types this one doesn't."""

    return task.type in app._own_task_handlers or _is_probe(task)


def _is_probe(task: Task) -> bool:
    return task.input == _PROBE_INPUT and task.id.startswith(f"{_PROBE_NAMESPACE}-")


async def run_own_task(app: CayuApp, task: Task, worker_id: str) -> object:
    """Run a task ``is_own_task`` names."""

    from cayu.tasks.worker import complete_managed_task

    if _is_probe(task) and app.task_store is not None:
        # Only an application that runs the type can say that its Release does.
        release = app.release_identity if task.type in app._own_task_handlers else None
        shown = {"release": None if release is None else release.id}
        await complete_managed_task(app.task_store, task, worker_id, shown)
        return None
    # The source is the Runtime's own record of who made the task, never the request's.
    invocation = task.invocation
    if invocation.source is not TaskExecutionSource.WEBHOOK or invocation.resource_access:
        raise PermissionError(f"Only a received event makes a task of the type {task.type}.")
    return await app._own_task_handlers[task.type](app, task, worker_id)


async def probe_as_worker(app: CayuApp, task_store: TaskStore, query: TaskQuery | None) -> None:
    """Queue a probe for each own type a starting worker with ``query`` claims, unless this
    Release is proven to run it. It never stops the worker."""

    if task_store is not app.task_store:
        return
    for task_type in app._own_task_handlers:
        if _claims(query, task_type):
            await _probe(app, task_type)


async def probe_as_receiver(app: CayuApp, task_types: tuple[str, ...] | None = None) -> None:
    """Queue a probe for each of the own ``task_types`` (default: all) that nothing is proven to
    run, unless a task of the type is due already: that is as good a reason to start a worker.
    So an application that has none keeps one waiting probe, however often it is asked."""

    for task_type in app._own_task_handlers if task_types is None else task_types:
        await _probe(app, task_type, unless_due=True)


def note_running_worker(
    app: CayuApp, task_store: TaskStore, query: TaskQuery | None
) -> Callable[[], None]:
    """Count a worker of ``app`` as running in this process until the answer is called."""

    if task_store is not app.task_store:
        return lambda: None
    app._running_task_queries.append(query)
    return lambda: app._running_task_queries.remove(query)


async def own_tasks_run(app: CayuApp, task_type: str) -> bool:
    """Whether something is known to run this application's own tasks of ``task_type``.

    A no also queues the next probe where one is needed, so that a worker which starts only for
    due work, or whose Release's last probe another Release ran, can prove itself before the
    next time it is asked."""

    if any(_claims(query, task_type) for query in app._running_task_queries):
        return True
    proven, _, _ = await _probes(app, task_type)
    if not proven and task_type in app._own_task_handlers:
        await probe_as_receiver(app, (task_type,))
    return proven


async def _probes(app: CayuApp, task_type: str) -> tuple[bool, bool, str | None]:
    """Whether this Release is proven to run the type, whether one of its probes is still open,
    and the id its next probe would have (None without a Release or a task store)."""

    release, store = app.release_identity, app.task_store
    if release is None or store is None:
        return False, False, None
    if task_type in app._own_tasks_proven:
        return True, False, None
    first = webhook_task_id(release.id, task_type, namespace=_PROBE_NAMESPACE)
    number, probe_id = 1, first
    # Each probe but the last ended without proving anything, so there are few.
    while (probe := await store.load_task(probe_id)) is not None:
        if probe.status is TaskStatus.COMPLETED and probe.result == {"release": release.id}:
            app._own_tasks_proven.add(task_type)
            return True, False, None
        if probe.status not in _TERMINAL_TASK_STATUSES:
            return False, True, None
        number += 1
        probe_id = f"{first}.{number}"
    return False, False, probe_id


async def _probe(app: CayuApp, task_type: str, *, unless_due: bool = False) -> None:
    try:
        _, _, probe_id = await _probes(app, task_type)
        if probe_id is None or (unless_due and await _due(app, task_type)):
            return
        request = TaskCreate(
            task_id=probe_id,
            type=task_type,
            title="Show that a worker runs this Release's tasks",
            input=_PROBE_INPUT,
            restartable=True,
        )
        await app.create_task(
            task_create_with_execution_source(request, source=TaskExecutionSource.WEBHOOK)
        )
    except Exception as error:
        # Another process queued the same probe first, or the store couldn't be reached. Without
        # a proof events are refused, and their sender keeps them.
        logger.debug("No task probe was queued: %s.", type(error).__name__)


async def _due(app: CayuApp, task_type: str) -> bool:
    assert app.task_store is not None
    waiting = await app.task_store.list_tasks(
        TaskQuery(
            type=task_type, status=TaskStatus.PENDING, order_by=TaskOrder.CREATED_AT_ASC, limit=1
        )
    )
    return any(
        task.available_at is None or task.available_at <= datetime.now(UTC) for task in waiting
    )


def _claims(query: TaskQuery | None, task_type: str) -> bool:
    if query is None:
        return True
    types = task_query_types(query)
    return (types is None or task_type in types) and all(
        getattr(query, name) in claiming for name, claiming in _CLAIMING.items()
    )


__all__ = ["handle_task_type", "own_tasks_run"]
