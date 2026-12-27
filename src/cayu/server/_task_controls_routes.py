"""Task control-plane actions preserve the task store's execution ownership."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast

from fastapi import HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from cayu._resource_access_errors import ResourceAccessDenied
from cayu.server._inbox_cursor import InboxCursorSeal
from cayu.server._task_index import read_task_index
from cayu.server.auth import AuthContext
from cayu.server.contracts import ApiTaskDetail, ApiTaskIndex
from cayu.tasks.bulk_cancellation import (
    _MANAGED_SCHEDULE_REFUSAL,
    MAX_BULK_CANCELLATION_TASKS,
    TaskBulkCancellation,
    cancel_tasks,
)
from cayu.tasks.deletion import TaskNotDeletable
from cayu.tasks.index import TaskCountsCheck
from cayu.tasks.progress import TaskProgress
from cayu.tasks.queries import TaskOrder, TaskQuery
from cayu.tasks.records import TaskStatus
from cayu.tasks.scheduling import TaskScheduleConflict
from cayu.tasks.step_reading import TASK_STEP_MISSING, TaskStepPage, read_task_steps
from cayu.tasks.steps import TASK_STEP_LIST_MAX, TaskStepRecord, TaskStepStore

if TYPE_CHECKING:
    from fastapi import APIRouter
    from fastapi.params import Depends

    from cayu.applications import CayuApp
    from cayu.tasks.records import Task


NonBlankString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
#: The longest cancellation reason the task records as its error message.
TASK_CANCEL_REASON_MAX_CHARS = 4096
#: The error code of a task cancelled through the API with a reason.
TASK_CANCELLED_ERROR_CODE = "task_cancelled"
#: The longest `POST /tasks/cancellations` waits for the tasks to settle.
TASK_BULK_CANCEL_MAX_WAIT_SECONDS = 60.0


TaskCancelReason = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=TASK_CANCEL_REASON_MAX_CHARS),
]


class TaskCancelBody(BaseModel):
    """Why the task is cancelled; recorded as its error (``task_cancelled``)."""

    model_config = ConfigDict(extra="forbid")

    reason: TaskCancelReason | None = None


class TaskDeleteBody(BaseModel):
    """Whether the same work may be queued again, which drops the task's retry key."""

    model_config = ConfigDict(extra="forbid")

    allow_repeat: bool = False


class ApiTaskDeleted(BaseModel):
    """The deleted task, and every attempt of its retry policy deleted with it."""

    model_config = ConfigDict(extra="forbid")

    id: str
    deleted_task_ids: list[str]


class TaskBulkCancelBody(BaseModel):
    """Which tasks to cancel (as `GET /tasks` filters them), why, and how long to wait."""

    model_config = ConfigDict(extra="forbid")

    type: NonBlankString | None = None
    types: list[NonBlankString] | None = None
    status: TaskStatus | None = None
    session_id: NonBlankString | None = None
    parent_task_id: NonBlankString | None = None
    assigned_agent_name: NonBlankString | None = None
    labels: dict[str, str] = Field(default_factory=dict)
    reason: TaskCancelReason | None = None
    #: How long the request waits for the tasks to settle; 0 returns once each is asked.
    wait_seconds: float = Field(default=0.0, ge=0, le=TASK_BULK_CANCEL_MAX_WAIT_SECONDS)
    max_tasks: int = Field(
        default=MAX_BULK_CANCELLATION_TASKS, ge=1, le=MAX_BULK_CANCELLATION_TASKS
    )


class ApiFencedTask(BaseModel):
    """A task still claimed after its worker stopped renewing its lease."""

    id: str
    type: str
    status: str
    worker_id: str | None
    lease_expires_at: str | None
    #: Whether Cayu Cloud's worker exit record shows the worker's run stopped; null when the
    #: worker id names no Cloud run or the record couldn't be read.
    worker_run_stopped: bool | None
    #: Whether it is sure to be settled without a person, by what ``settles_by`` names.
    settleable: bool = False
    #: ``cloud_exit_record`` (its worker's run is recorded stopped: a task worker settles it on
    #: its cadence, ``POST /fenced-tasks/settle`` now), ``single_worker`` (the worker declared
    #: the only one settles it at its first look after ``settles_at``), ``session_recovery`` (a
    #: task worker settles it with its session, unless that needs a person or waits on a
    #: subagent) or ``person`` (someone must: ``cayu inspect --fenced-tasks`` gives the step).
    settles_by: Literal["cloud_exit_record", "single_worker", "session_recovery", "person"] = (
        "person"
    )
    settles_at: str | None = None
    #: What settling does: ``restart`` requeues it, ``cancel`` cancels it; null for ``person``.
    settles_as: Literal["restart", "cancel"] | None = None


class ApiFencedTasks(BaseModel):
    tasks: list[ApiFencedTask]
    #: More fenced tasks exist than were listed.
    truncated: bool
    #: ``read``, or ``unknown`` when the task store doesn't keep what a declared single worker
    #: says of itself: such a worker may then settle a task listed as ``person``.
    single_workers: Literal["read", "unknown"] = "unknown"
    #: ``read``, ``unsupported`` (not on a Cayu Cloud that records worker exits) or
    #: ``unavailable`` (the read failed).
    worker_exits: str
    worker_exits_message: str | None = None


class ApiFencedTasksSettled(BaseModel):
    settled: list[ApiFencedTask]
    #: The tasks still fenced, as ``GET /fenced-tasks`` lists them.
    waiting: list[ApiFencedTask] = Field(default_factory=list)
    truncated: bool = False
    single_workers: Literal["read", "unknown"] = "unknown"
    worker_exits: str
    worker_exits_message: str | None = None


def register_task_controls_routes(
    router: APIRouter,
    *,
    cayu_app: CayuApp,
    protected: list[Depends],
    serialize_task: Callable[[Any, Task], dict[str, Any]],
    serialize_list: Callable[[Any, Task], dict[str, Any]],
    cursor_seal: InboxCursorSeal,
    optional_auth_context: Depends,
) -> None:
    auth_default = cast("AuthContext | None", optional_auth_context)

    def _cancellation_error(reason: str | None) -> dict[str, Any] | None:
        if reason is None:
            return None
        return {"code": TASK_CANCELLED_ERROR_CODE, "message": cayu_app.redact_json(reason)}

    @router.post("/tasks/{task_id}/cancel", response_model=ApiTaskDetail, dependencies=protected)
    async def cancel_task(task_id: NonBlankString, body: TaskCancelBody | None = None):
        store = cayu_app.task_store
        if store is None:
            raise HTTPException(404, "Task store is not configured.")
        error = _cancellation_error(None if body is None else body.reason)
        try:
            task = await store.cancel_task(task_id, error)
        except KeyError:
            raise HTTPException(404, "Task was not found.") from None
        except TaskScheduleConflict:
            raise HTTPException(409, _MANAGED_SCHEDULE_REFUSAL) from None
        except ValueError:
            raise HTTPException(
                409, "Task cancellation conflicts with its current lifecycle."
            ) from None
        return serialize_task(cayu_app, task)

    @router.post(
        "/tasks/{task_id}/delete",
        response_model=ApiTaskDeleted,
        dependencies=protected,
        description=(
            "Delete a finished task with its steps, progress and every attempt of its retry "
            "policy. 404 when there is none; 409 says why it can't be deleted now. "
            "`cayu task delete` calls it."
        ),
    )
    async def delete_task(task_id: NonBlankString, body: TaskDeleteBody | None = None):
        if cayu_app.task_store is None:
            raise HTTPException(404, "Task store is not configured.")
        try:
            deleted = await cayu_app.delete_task(
                task_id, allow_repeat=body is not None and body.allow_repeat
            )
        except TaskNotDeletable as exc:
            raise HTTPException(409, cayu_app.redact_json(str(exc))) from None
        except ResourceAccessDenied:
            raise HTTPException(403, "Deleting a task needs full task access.") from None
        except NotImplementedError:
            raise HTTPException(501, "This task store does not delete tasks.") from None
        if not deleted:
            raise HTTPException(404, "Task was not found.")
        return ApiTaskDeleted(id=task_id, deleted_task_ids=list(deleted))

    @router.post(
        "/tasks/cancellations",
        response_model=TaskBulkCancellation,
        dependencies=protected,
        description=(
            "Cancel every unfinished task the filters match (at least one filter), as "
            "`POST /tasks/{task_id}/cancel` cancels one, and wait up to `wait_seconds` for "
            "them to settle. `has_more` says more matched than `max_tasks`; send it again."
        ),
    )
    async def cancel_matching_tasks(body: TaskBulkCancelBody):
        store = cayu_app.task_store
        if store is None:
            raise HTTPException(404, "Task store is not configured.")
        filters = body.model_dump(
            include={
                "type",
                "types",
                "status",
                "session_id",
                "parent_task_id",
                "assigned_agent_name",
                "labels",
            },
            exclude_defaults=True,
        )
        if not filters:
            raise HTTPException(422, "Give at least one filter; cancelling every task is refused.")
        try:
            query = TaskQuery.model_validate(filters)
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_context=False)) from exc
        error = _cancellation_error(body.reason)
        return await cancel_tasks(
            store,
            query,
            error=error,
            wait_seconds=body.wait_seconds,
            max_tasks=body.max_tasks,
        )

    @router.get(
        "/fenced-tasks",
        response_model=ApiFencedTasks,
        dependencies=protected,
        description=(
            "Tasks fenced after their worker was lost, each with how it will be settled: from "
            "Cayu Cloud's record that its worker's run stopped, by the declared single worker "
            "and when, or by a person. `cayu task fenced` reads it."
        ),
    )
    async def fenced_tasks():
        from cayu.tasks.cloud_worker_exits import fenced_tasks_report

        store = cayu_app.task_store
        if store is None:
            raise HTTPException(501, "Task store is not configured.")
        return await fenced_tasks_report(store)

    @router.post(
        "/fenced-tasks/settle",
        response_model=ApiFencedTasksSettled,
        dependencies=protected,
        description=(
            "Settle the fenced tasks whose worker run Cayu Cloud recorded as stopped: "
            "restartable ones are requeued, the rest cancelled. `waiting` lists the others and "
            "how each will be settled. "
            "`cayu task fenced --settle` calls it."
        ),
    )
    async def settle_fenced_tasks():
        from cayu.tasks.cloud_worker_exits import settle_fenced_tasks_report

        store = cayu_app.task_store
        if store is None:
            raise HTTPException(501, "Task store is not configured.")
        return await settle_fenced_tasks_report(store)

    @router.get(
        "/tasks/{task_id}/progress",
        response_model=TaskProgress,
        dependencies=protected,
        description=(
            "How far the task got, as its handler reported it to the app's task progress "
            "store: `done` of `total` units, `counts` by outcome and what it is on, `note`. 404 when it reported "
            "nothing or the app keeps no progress store."
        ),
    )
    async def task_progress(task_id: NonBlankString):
        store = cayu_app.task_progress_store
        if store is None:
            raise HTTPException(404, "Task progress store is not configured.")
        if cayu_app.task_store is None or await cayu_app.task_store.load_task(task_id) is None:
            raise HTTPException(404, "Task was not found.")
        progress = await store.load_progress(task_id)
        if progress is None:
            raise HTTPException(404, "The task reported no progress.")
        return progress.model_copy(update={"note": cayu_app.redact_json(progress.note)})

    async def step_store(task_id: str) -> TaskStepStore:
        store = cayu_app.task_step_store
        if store is None:
            raise HTTPException(404, "Task step store is not configured.")
        if cayu_app.task_store is None or await cayu_app.task_store.load_task(task_id) is None:
            raise HTTPException(404, "Task was not found.")
        return store

    def require_shown(*names: str | None) -> None:
        # A masked name would find nothing when it is passed back, and one shown as it is
        # would give the secret away.
        if any(name is not None and cayu_app.redact_json(name) != name for name in names):
            raise HTTPException(
                409,
                "A step's name or the task's id holds one of the app's secrets, so the steps "
                "can't be shown here.",
            )

    # The task and the step are query values: either may hold a slash.
    @router.get(
        "/task-steps",
        response_model=TaskStepPage,
        dependencies=protected,
        description=(
            "The steps a task's handler saved, by step name: when, how large each result is, "
            "and each claim with whether a result followed. Read a result from "
            "`GET /task-steps/result`. Pass `next_after` as `after` for the next page. 404 "
            "when the app keeps no step store. `cayu task steps` reads it."
        ),
    )
    async def list_task_steps(
        task_id: NonBlankString,
        after: str | None = None,
        limit: int = Query(default=100, ge=1, le=TASK_STEP_LIST_MAX),
    ):
        store = await step_store(task_id)
        try:
            page = await read_task_steps(store, task_id, after=after, limit=limit)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        require_shown(task_id, page.next_after, *(item.step for item in page.steps))
        return page.model_copy(
            update={
                "steps": tuple(
                    item
                    if item.claim is None
                    else item.model_copy(
                        update={
                            # By value: the claim's own `token` is a reference, not a secret.
                            "claim": item.claim.model_copy(
                                update={
                                    "token": cayu_app.redact_json(item.claim.token),
                                    "data": cayu_app.redact_json(item.claim.data),
                                }
                            )
                        }
                    )
                    for item in page.steps
                )
            }
        )

    @router.get(
        "/task-steps/result",
        response_model=TaskStepRecord,
        dependencies=protected,
        description=(
            "One step a task's handler saved, with its result. 404 when it saved no such "
            "step or the app keeps no step store."
        ),
    )
    async def task_step(task_id: NonBlankString, step: str):
        store = await step_store(task_id)
        try:
            record = await store.load_step(task_id, step)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        if record is None:
            raise HTTPException(404, TASK_STEP_MISSING)
        require_shown(task_id, step)

        def answer() -> str:
            shown = record.model_copy(update={"result": cayu_app.redact_json(record.result)})
            return shown.model_dump_json()

        # Redacted and encoded in a thread, since a result can be as large as the store holds.
        return Response(await asyncio.to_thread(answer), media_type="application/json")

    @router.get(
        "/tasks/counts/check",
        response_model=TaskCountsCheck,
        dependencies=protected,
        description=(
            "Compare the stored task counts that `include=counts` serves with a recount "
            "of every task. `cayu task counts --recompute` reads it."
        ),
    )
    async def check_task_counts():
        store = cayu_app.task_store
        if store is None:
            raise HTTPException(501, "Task store is not configured.")
        try:
            return await store.check_task_counts()
        except NotImplementedError:
            raise HTTPException(501, "This task store keeps no task counts.") from None
        except ResourceAccessDenied:
            raise HTTPException(403, "Task counts cover every task.") from None

    @router.get("/tasks/{task_id}/dependents", response_model=ApiTaskIndex, dependencies=protected)
    async def dependents(
        task_id: NonBlankString,
        auth_context: AuthContext | None = auth_default,
        cursor: str | None = None,
        limit: int = Query(default=50, ge=1, le=1000),
    ):
        store = cayu_app.task_store
        if store is None or await store.load_task(task_id) is None:
            raise HTTPException(404, "Task was not found.")
        return await read_task_index(
            cayu_app,
            TaskQuery(limit=limit, order_by=TaskOrder.CREATED_AT_ASC),
            include_internal=True,
            cursor=cursor,
            prerequisite_task_id=task_id,
            serialize=serialize_list,
            seal=cursor_seal,
            actor=auth_context,
        )
