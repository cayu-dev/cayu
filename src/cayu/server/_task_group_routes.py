"""Read-only HTTP routes for inspecting task groups and their quiescence barriers."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import HTTPException, Query
from pydantic import BaseModel, ConfigDict

from cayu._resource_access_errors import ResourceAccessDenied
from cayu.tasks._group_inspection import (
    ATTENTION_QUIESCENCE_STATUSES,
    TASK_GROUP_NOT_FOUND,
    inspect_task_group,
    inspect_task_group_summary,
    load_group_inspection_tasks,
)
from cayu.tasks.groups import TaskGroupQuiescenceStatus

if TYPE_CHECKING:
    from fastapi import APIRouter
    from fastapi.params import Depends

    from cayu.applications import CayuApp
    from cayu.tasks.store import TaskStore


def _redact_values(value: Any, redact: Callable[[Any], Any]) -> Any:
    if type(value) is str:
        return redact(value)
    if type(value) is list:
        return [_redact_values(item, redact) for item in value]
    if type(value) is dict:
        return {key: _redact_values(item, redact) for key, item in value.items()}
    return value


class ApiTaskGroupPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str
    k: int | None
    required_successes: int


class ApiTaskGroupDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    decided_at: str
    successful_task_ids: list[str]
    unsuccessful_task_ids: list[str]
    reason: str | None


class ApiTaskGroupQuiescence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    timeout_seconds: float | int | None
    deadline: str | None
    deadline_passed: bool
    loser_task_ids: list[str]
    unsettled_task_ids: list[str]
    open_execution_count: int
    needs_attention: bool


class ApiTaskGroupFinalizer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str | None
    status: str
    task_status: str | None


class ApiTaskGroupSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    group_id: str
    graph_id: str
    status: str
    policy: ApiTaskGroupPolicy
    member_count: int
    decision: ApiTaskGroupDecision | None
    quiescence: ApiTaskGroupQuiescence
    finalizer: ApiTaskGroupFinalizer
    last_sequence: int
    request_sha256: str


class ApiTaskGroupPage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    groups: list[ApiTaskGroupSummary]
    next_after_group_id: str | None


class ApiTaskGroupMember(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    status: str
    recorded_status: str
    worker_id: str | None
    is_loser: bool
    is_unsettled: bool
    prerequisite_task_ids: list[str]


class ApiTaskGroupInvocation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    session_instance_id: str
    interaction_id: str
    run_epoch: int
    owner_settled: bool
    released: bool


class ApiTaskGroupResultResolution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision_id: str
    owner_id: str
    settled_at: str | None


class ApiTaskGroupOpenExecution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    root_task_id: str | None
    task_status: str | None
    claim_generation: int
    worker_id: str | None
    started_at: str
    settled_at: str | None
    lease_expires_at: str | None
    lease_expired: bool | None
    kind: str
    missing: list[str]
    invocation: ApiTaskGroupInvocation | None
    result_resolution: ApiTaskGroupResultResolution | None
    next_step: str


class ApiTaskGroupUnsettledMember(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    task_status: str | None
    descendant_task_id: str | None
    descendant_status: str | None
    kind: str
    missing: list[str]
    next_step: str


class ApiTaskGroupDetail(ApiTaskGroupSummary):
    members: list[ApiTaskGroupMember]
    open_executions: list[ApiTaskGroupOpenExecution]
    unsettled_members: list[ApiTaskGroupUnsettledMember]
    next_steps: list[str]


async def _store_clock(task_store: TaskStore) -> datetime:
    if task_store.supports_lease_clock:
        try:
            return await task_store.lease_clock()
        except NotImplementedError:
            pass
    return datetime.now(UTC)


def register_task_group_routes(
    router: APIRouter, *, cayu_app: CayuApp, protected: list[Depends]
) -> None:
    def require_group_store() -> TaskStore:
        task_store = cayu_app.task_store
        if task_store is None:
            raise HTTPException(501, "Task store is not configured.")
        if not task_store.supports_task_groups:
            raise HTTPException(501, "This task store does not support task groups.")
        return task_store

    @router.get(
        "/task-groups",
        response_model=ApiTaskGroupPage,
        dependencies=protected,
        description=(
            "List stored task groups in `group_id` order. Defaults to groups needing attention "
            "(`draining` and `attention_required`). `cayu task group list` reads it."
        ),
    )
    async def list_task_groups(
        attention: Annotated[
            bool,
            Query(
                description=(
                    "When true and `quiescence_status` is omitted, return only groups needing "
                    "attention (`draining` and `attention_required`)."
                ),
            ),
        ] = True,
        quiescence_status: Annotated[
            list[TaskGroupQuiescenceStatus] | None,
            Query(
                description="Filter by one or more quiescence statuses; overrides `attention`.",
            ),
        ] = None,
        after_group_id: Annotated[str | None, Query(min_length=1, max_length=256)] = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 100,
    ):
        from cayu.resource_access import current_data_bounds

        task_store = require_group_store()
        try:
            bounds = await current_data_bounds("tasks")
        except ResourceAccessDenied:
            raise HTTPException(403, "Listing task groups needs full task access.") from None
        if bounds is not None:
            raise HTTPException(403, "Listing task groups needs full task access.")
        statuses = (
            tuple(quiescence_status)
            if quiescence_status
            else (ATTENTION_QUIESCENCE_STATUSES if attention else None)
        )
        try:
            snapshots = await task_store.list_task_groups(
                quiescence_statuses=statuses,
                after_group_id=after_group_id,
                limit=limit,
            )
        except ResourceAccessDenied:
            raise HTTPException(403, "Listing task groups needs full task access.") from None
        except NotImplementedError:
            raise HTTPException(
                501, "This task store does not support listing task groups."
            ) from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        now = await _store_clock(task_store)
        groups = [
            ApiTaskGroupSummary.model_validate(
                _redact_values(inspect_task_group_summary(snapshot, now=now), cayu_app.redact_json)
            )
            for snapshot in snapshots
        ]
        next_cursor = (
            cayu_app.redact_json(snapshots[-1].receipt.group_id)
            if len(snapshots) == limit
            else None
        )
        return ApiTaskGroupPage(groups=groups, next_after_group_id=next_cursor)

    @router.get(
        "/task-groups/{task_group_id:path}",
        response_model=ApiTaskGroupDetail,
        dependencies=protected,
        description=(
            "Inspect one task group: its decision, quiescence barrier, finalizer state, open "
            "executions, unsettled members, and next steps. `cayu task group show` reads it."
        ),
    )
    async def show_task_group(task_group_id: str):
        from cayu.resource_access import current_data_bounds

        task_store = require_group_store()
        try:
            bounds = await current_data_bounds("tasks")
            snapshot = await task_store.load_task_group(task_group_id)
        except ResourceAccessDenied:
            raise HTTPException(403, "Task group is outside this caller's task access.") from None
        except NotImplementedError:
            raise HTTPException(501, "This task store does not support task groups.") from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        if snapshot is None:
            if bounds is not None:
                raise HTTPException(403, "Task group is outside this caller's task access.")
            raise HTTPException(404, TASK_GROUP_NOT_FOUND)
        if bounds is not None:
            access_invocation = snapshot.receipt.graph.access_invocation
            if access_invocation is None or not bounds.matches(access_invocation.access_labels):
                raise HTTPException(403, "Task group is outside this caller's task access.")
        tasks = await load_group_inspection_tasks(task_store, snapshot)
        now = await _store_clock(task_store)
        detail = inspect_task_group(snapshot, tasks=tasks, now=now)
        return ApiTaskGroupDetail.model_validate(_redact_values(detail, cayu_app.redact_json))
