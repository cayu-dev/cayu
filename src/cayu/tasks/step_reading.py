"""One task's saved steps as an operator reads them: `GET /task-steps` and
`cayu task steps`.

A page names each step with when it was saved and how large its result is, never the
result itself, since a page of full results can be a thousand times
:data:`~cayu.tasks.steps.TASK_STEP_RESULT_MAX_BYTES`. The claims
:meth:`~cayu.tasks.steps.TaskSteps.begin` saves are listed under the step they claim, with
whether a result followed.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from cayu.tasks.steps import (
    TASK_STEP_CLAIM_PREFIX,
    TaskStepRecord,
    TaskStepSize,
)

#: What the API answers with 404 for a step the task didn't save.
TASK_STEP_MISSING = "The task saved no such step."


class TaskStepClaimSummary(BaseModel):
    """A claim saved before a step's outside effect (``TaskSteps.act_once``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    token: str
    data: Any = None
    claimed_at: datetime
    #: Whether the claimed step has a result. Without one, its effect may or may not
    #: have happened.
    result_saved: bool


class TaskStepSummary(BaseModel):
    """One saved step, or with ``claim`` the claim on one (``result_bytes`` is then null)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step: str
    saved_at: datetime
    result_bytes: int | None = None
    claim: TaskStepClaimSummary | None = None


class TaskStepPage(BaseModel):
    """One page of a task's saved steps, by step name; claims sort by their stored name."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    steps: tuple[TaskStepSummary, ...]
    #: Pass as ``after`` for the next page, which can be empty; null when this one is last.
    next_after: str | None = None


class TaskStepSource(Protocol):
    """The two reads of a ``TaskStepStore`` that showing a task's steps needs."""

    async def load_step(self, task_id: str, step: str) -> TaskStepRecord | None: ...

    async def list_step_sizes(
        self, task_id: str, *, after: str | None = None, limit: int = 100
    ) -> list[TaskStepSize]: ...


async def read_task_steps(
    store: TaskStepSource, task_id: str, *, after: str | None = None, limit: int = 100
) -> TaskStepPage:
    """One page of ``task_id``'s saved steps and claims, without reading their results."""

    listed = await store.list_step_sizes(task_id, after=after, limit=limit)
    steps = []
    for item in listed:
        stored = item.claim
        if not isinstance(stored, dict) or not isinstance(stored.get("token"), str):
            steps.append(
                TaskStepSummary(
                    step=item.step, saved_at=item.saved_at, result_bytes=item.result_bytes
                )
            )
            continue
        steps.append(
            TaskStepSummary(
                step=item.step.removeprefix(TASK_STEP_CLAIM_PREFIX),
                saved_at=item.saved_at,
                claim=TaskStepClaimSummary(
                    token=stored["token"],
                    data=stored.get("data"),
                    claimed_at=item.saved_at,
                    result_saved=item.claimed_step_saved,
                ),
            )
        )
    return TaskStepPage(
        task_id=task_id,
        steps=tuple(steps),
        next_after=listed[-1].step if len(listed) == limit else None,
    )


__all__ = [
    "TASK_STEP_MISSING",
    "TaskStepClaimSummary",
    "TaskStepPage",
    "TaskStepSource",
    "TaskStepSummary",
    "read_task_steps",
]
