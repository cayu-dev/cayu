"""Pure projection helpers for inspecting task groups and their quiescence barriers."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Final

from cayu._resource_access_errors import ResourceAccessDenied
from cayu.tasks._graphs import GRAPH_TERMINAL_STATUSES
from cayu.tasks.groups import (
    TaskGroupExecutionObligation,
    TaskGroupFinalizerStatus,
    TaskGroupQuiescenceStatus,
    TaskGroupSnapshot,
)
from cayu.tasks.records import TASK_RETRY_MAX_ATTEMPTS, Task, TaskStatus

if TYPE_CHECKING:
    from cayu.tasks.store import TaskStore

TASK_GROUP_NOT_FOUND: Final[str] = "Task group was not found."

ATTENTION_QUIESCENCE_STATUSES: Final[tuple[TaskGroupQuiescenceStatus, ...]] = (
    TaskGroupQuiescenceStatus.DRAINING,
    TaskGroupQuiescenceStatus.ATTENTION_REQUIRED,
)

_ACTIVE_TASK_STATUSES: Final[frozenset[TaskStatus]] = frozenset(
    {TaskStatus.CLAIMED, TaskStatus.RUNNING}
)


def is_open_execution(execution: TaskGroupExecutionObligation) -> bool:
    """Whether ``execution`` still holds an unsettled obligation on the group."""
    return execution.settled_at is None or (
        execution.result_resolution is not None and execution.result_resolution.settled_at is None
    )


async def load_group_inspection_tasks(
    store: TaskStore, snapshot: TaskGroupSnapshot
) -> dict[str, Task]:
    """Load current task rows relevant to inspecting ``snapshot`` (read-only)."""
    wanted: list[str] = list(snapshot.receipt.member_task_ids)
    if snapshot.receipt.finalizer_task_id is not None:
        wanted.append(snapshot.receipt.finalizer_task_id)
    for execution in snapshot.quiescence.executions:
        if is_open_execution(execution) and execution.task_id not in wanted:
            wanted.append(execution.task_id)

    loaded: dict[str, Task] = {}
    queue = list(dict.fromkeys(wanted))
    seen = set(queue)
    hops = 0
    max_hops = len(snapshot.receipt.member_task_ids) * TASK_RETRY_MAX_ATTEMPTS
    while queue:
        task_id = queue.pop(0)
        try:
            task = await store.load_task(task_id)
        except ResourceAccessDenied:
            task = None
        if task is None:
            continue
        loaded[task_id] = task
        series = task.retry_series
        if series is not None and series.successor_task_id is not None:
            successor_id = series.successor_task_id
            if successor_id not in seen and hops < max_hops:
                seen.add(successor_id)
                queue.append(successor_id)
                hops += 1
    return loaded


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def inspect_task_group_summary(
    snapshot: TaskGroupSnapshot,
    *,
    now: datetime | None = None,
    finalizer_task: Task | None = None,
) -> dict[str, Any]:
    """Build a compact inspection summary for one task group."""
    receipt = snapshot.receipt
    barrier = snapshot.quiescence
    reference_now = datetime.now(UTC) if now is None else _utc(now)
    open_count = sum(1 for item in barrier.executions if is_open_execution(item))
    deadline_passed = (
        barrier.deadline is not None
        and barrier.status in ATTENTION_QUIESCENCE_STATUSES
        and reference_now >= _utc(barrier.deadline)
    )
    decision = (
        None
        if snapshot.decision is None
        else {
            "status": snapshot.decision.status.value,
            "decided_at": snapshot.decision.decided_at.isoformat(),
            "successful_task_ids": list(snapshot.decision.successful_task_ids),
            "unsuccessful_task_ids": list(snapshot.decision.unsuccessful_task_ids),
            "reason": snapshot.decision.reason,
        }
    )
    return {
        "group_id": receipt.group_id,
        "graph_id": receipt.graph.graph_id,
        "status": snapshot.status.value,
        "policy": {
            "kind": receipt.policy.kind,
            "k": receipt.policy.k,
            "required_successes": receipt.policy.required_successes(len(snapshot.members)),
        },
        "member_count": len(snapshot.members),
        "decision": decision,
        "quiescence": {
            "status": barrier.status.value,
            "timeout_seconds": (
                None if receipt.quiescence is None else receipt.quiescence.timeout_seconds
            ),
            "deadline": None if barrier.deadline is None else barrier.deadline.isoformat(),
            "deadline_passed": deadline_passed,
            "loser_task_ids": list(barrier.loser_task_ids),
            "unsettled_task_ids": list(barrier.unsettled_task_ids),
            "open_execution_count": open_count,
            "needs_attention": barrier.status in ATTENTION_QUIESCENCE_STATUSES,
        },
        "finalizer": {
            "task_id": receipt.finalizer_task_id,
            "status": barrier.finalizer_status.value,
            "task_status": None if finalizer_task is None else finalizer_task.status.value,
        },
        "last_sequence": snapshot.last_sequence,
        "request_sha256": receipt.request_sha256,
    }


def _descendant_maps(
    snapshot: TaskGroupSnapshot, tasks: Mapping[str, Task]
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Map each member root to its retry descendants and each descendant back to its root."""
    by_root: dict[str, list[str]] = {}
    root_of: dict[str, str] = {
        member_id: member_id for member_id in snapshot.receipt.member_task_ids
    }
    for member_id in snapshot.receipt.member_task_ids:
        descendants: list[str] = []
        seen = {member_id}
        current = tasks.get(member_id)
        while current is not None and current.retry_series is not None:
            successor_id = current.retry_series.successor_task_id
            if successor_id is None or successor_id in seen:
                break
            seen.add(successor_id)
            descendants.append(successor_id)
            root_of[successor_id] = member_id
            current = tasks.get(successor_id)
        if descendants:
            by_root[member_id] = descendants
    return by_root, root_of


def _classify_open_execution(
    execution: TaskGroupExecutionObligation,
    *,
    group_id: str,
    root_task_id: str | None,
    task: Task | None,
    recorded_status: TaskStatus | None,
    now: datetime,
) -> dict[str, Any]:
    task_status = task.status if task is not None else recorded_status
    lease_expires_at = None if task is None else task.lease_expires_at
    lease_expired = None if lease_expires_at is None else _utc(lease_expires_at) <= _utc(now)
    rr = execution.result_resolution
    rr_pending = rr is not None and rr.settled_at is None
    inv = execution.invocation

    missing: list[str] = []
    if rr_pending:
        kind = "result_resolution_pending"
        missing.append("result_resolution_settlement")
        if execution.settled_at is None:
            missing.append("execution_settlement")
        if task_status in _ACTIVE_TASK_STATUSES:
            missing.append("task_terminalization")
        assert rr is not None
        next_step = (
            f"Retained result-resolution callback (decision_id={rr.decision_id}, "
            f"owner_id={rr.owner_id}) has not acknowledged return; neither lease expiry nor "
            "another worker can settle it. Wait for that resolver owner to acknowledge return."
        )
    elif execution.worker_id is None:
        if inv is not None:
            kind = "ownerless_invocation"
            if not inv.owner_settled:
                missing.append("invocation_owner_settlement")
            if inv.release_record_sha256 is None:
                missing.append("invocation_release")
            if not missing and execution.settled_at is None:
                missing.append("execution_settlement")
            if not inv.owner_settled and inv.release_record_sha256 is None:
                next_step = (
                    f"Ownerless session invocation (session_id={inv.session_id}, "
                    f"interaction_id={inv.interaction_id}, run_epoch={inv.run_epoch}) is missing "
                    "caller return acknowledgement and session release. Retry "
                    "TaskGroupInvocationSettlementPending.settlement.retry() from the caller, "
                    f"then call reconcile_task_group('{group_id}') once released."
                )
            elif not inv.owner_settled:
                next_step = (
                    f"Ownerless session invocation (session_id={inv.session_id}) is missing "
                    "caller return acknowledgement; retry "
                    "TaskGroupInvocationSettlementPending.settlement.retry()."
                )
            elif inv.release_record_sha256 is None:
                next_step = (
                    f"Caller return is acknowledged, but session invocation release is not yet "
                    f"observed for session_id={inv.session_id} "
                    f"(interaction_id={inv.interaction_id}, run_epoch={inv.run_epoch}). Once "
                    f"released, call reconcile_task_group('{group_id}')."
                )
            else:
                next_step = (
                    f"Session invocation release is recorded; call "
                    f"reconcile_task_group('{group_id}') to settle the barrier."
                )
        else:
            kind = "ownerless_execution"
            missing.extend(("invocation_observation", "execution_settlement"))
            next_step = (
                f"Ownerless execution on task '{execution.task_id}' has no recorded invocation "
                "obligation yet. Wait for it to bind and release, or inspect with "
                f"`cayu task show {execution.task_id}`."
            )
    elif task_status in _ACTIVE_TASK_STATUSES:
        kind = "active_worker_execution"
        missing.extend(("task_terminalization", "execution_settlement"))
        if lease_expired:
            next_step = (
                f"Worker '{execution.worker_id}' holds an expired lease on task "
                f"'{execution.task_id}'. Check `cayu task fenced` or recover/reconcile the lost "
                "worker's claim before settling the group."
            )
        else:
            next_step = (
                f"Wait for worker '{execution.worker_id}' to finish execution of task "
                f"'{execution.task_id}' and acknowledge return. If that worker is lost, check "
                "`cayu task fenced` after its lease expires."
            )
    else:
        kind = "unsettled_worker_execution"
        missing.append("execution_settlement")
        status_text = "deleted" if task_status is None else task_status.value
        next_step = (
            f"Task '{execution.task_id}' is already {status_text} (absent from `cayu task "
            f"fenced`), but worker '{execution.worker_id}' (claim_generation="
            f"{execution.claim_generation}) has not acknowledged execution return. If the "
            "worker process still holds TaskExecutionSettlementPending, retry "
            "settlement.retry(); if the worker exited on Cayu Cloud, reconcile exited workers "
            "or verify no handler work remains before reconciling after the barrier deadline "
            "(resolve_task_group_quiescence still rejects unsettled obligations)."
        )

    return {
        "task_id": execution.task_id,
        "root_task_id": root_task_id,
        "task_status": None if task_status is None else task_status.value,
        "claim_generation": execution.claim_generation,
        "worker_id": execution.worker_id,
        "started_at": execution.started_at.isoformat(),
        "settled_at": None if execution.settled_at is None else execution.settled_at.isoformat(),
        "lease_expires_at": None if lease_expires_at is None else lease_expires_at.isoformat(),
        "lease_expired": lease_expired,
        "kind": kind,
        "missing": missing,
        "invocation": (
            None
            if inv is None
            else {
                "session_id": inv.session_id,
                "session_instance_id": inv.session_instance_id,
                "interaction_id": inv.interaction_id,
                "run_epoch": inv.run_epoch,
                "owner_settled": inv.owner_settled,
                "released": inv.release_record_sha256 is not None,
            }
        ),
        "result_resolution": (
            None
            if rr is None
            else {
                "decision_id": rr.decision_id,
                "owner_id": rr.owner_id,
                "settled_at": None if rr.settled_at is None else rr.settled_at.isoformat(),
            }
        ),
        "next_step": next_step,
    }


def _classify_unsettled_member(
    member_id: str,
    *,
    group_id: str,
    member_status: TaskStatus,
    tasks: Mapping[str, Task],
    descendants: list[str],
    open_execution_ids: frozenset[str],
) -> dict[str, Any]:
    current = tasks.get(member_id)
    effective_status = current.status if current is not None else member_status
    if effective_status not in GRAPH_TERMINAL_STATUSES:
        return {
            "task_id": member_id,
            "task_status": effective_status.value,
            "descendant_task_id": None,
            "descendant_status": None,
            "kind": "non_terminal_member",
            "missing": ["task_terminalization"],
            "next_step": (
                f"Member '{member_id}' is still {effective_status.value}. Inspect with "
                f"`cayu task show {member_id}` or call reconcile_task_group('{group_id}')."
            ),
        }
    for descendant_id in descendants:
        descendant = tasks.get(descendant_id)
        descendant_status = None if descendant is None else descendant.status.value
        if descendant_id in open_execution_ids:
            return {
                "task_id": member_id,
                "task_status": effective_status.value,
                "descendant_task_id": descendant_id,
                "descendant_status": descendant_status,
                "kind": "unsettled_retry_descendant",
                "missing": ["retry_descendant_settlement"],
                "next_step": (
                    f"Retry descendant '{descendant_id}' of member '{member_id}' still holds an "
                    "open execution; settle that execution and call "
                    f"reconcile_task_group('{group_id}')."
                ),
            }
        if descendant is not None and descendant.status not in GRAPH_TERMINAL_STATUSES:
            return {
                "task_id": member_id,
                "task_status": effective_status.value,
                "descendant_task_id": descendant_id,
                "descendant_status": descendant.status.value,
                "kind": "unsettled_retry_descendant",
                "missing": ["retry_descendant_terminalization"],
                "next_step": (
                    f"Retry descendant '{descendant_id}' of member '{member_id}' is still "
                    f"{descendant.status.value}. Inspect with `cayu task show {descendant_id}` "
                    f"and call reconcile_task_group('{group_id}')."
                ),
            }
    return {
        "task_id": member_id,
        "task_status": effective_status.value,
        "descendant_task_id": None,
        "descendant_status": None,
        "kind": "unsettled_effects",
        "missing": ["unsettled_effects"],
        "next_step": (
            f"Member '{member_id}' is {effective_status.value} with no open execution on the root "
            "task; the barrier is held by an unsettled local execution attempt "
            "(unsettled_effects) or an unsettled retry descendant. Inspect with "
            f"`cayu task show {member_id}`, settle any unresolved local execution attempts, then "
            f"call reconcile_task_group('{group_id}')."
        ),
    }


def _group_next_steps(
    snapshot: TaskGroupSnapshot,
    *,
    summary: dict[str, Any],
    open_executions: list[dict[str, Any]],
    unsettled_members: list[dict[str, Any]],
) -> list[str]:
    steps: list[str] = []
    group_id = snapshot.receipt.group_id
    barrier = snapshot.quiescence
    quiescence = summary["quiescence"]
    finalizer = summary["finalizer"]

    if barrier.status is TaskGroupQuiescenceStatus.DRAINING:
        if quiescence["deadline_passed"]:
            steps.append(
                f"Quiescence deadline ({quiescence['deadline']}) has passed; call "
                f"reconcile_task_group('{group_id}') to advance the barrier."
            )
        elif not barrier.unsettled_task_ids:
            steps.append(
                f"No unsettled losers remain; call reconcile_task_group('{group_id}') to mark "
                "the group quiescent and release any waiting finalizer."
            )
            if open_executions:
                steps.append(
                    f"{len(open_executions)} open execution(s) still await return "
                    "acknowledgement (group records stay retained until settled)."
                )
        else:
            steps.append(
                f"Barrier is draining until {quiescence['deadline']} with "
                f"{len(barrier.unsettled_task_ids)} unsettled member(s)."
            )
    elif barrier.status is TaskGroupQuiescenceStatus.ATTENTION_REQUIRED:
        if not barrier.unsettled_task_ids:
            steps.append(
                "All losing members are settled. Authorize resolution with "
                f"resolve_task_group_quiescence(TaskGroupQuiescenceResolution("
                f"group_id='{group_id}', request_sha256='{snapshot.receipt.request_sha256}', "
                f"expected_sequence={snapshot.last_sequence}, idempotency_key=...))."
            )
        else:
            ids = ", ".join(barrier.unsettled_task_ids)
            steps.append(
                f"Barrier timed out with unsettled members ({ids}). Settle every open execution "
                "and unsettled member first (resolve_task_group_quiescence rejects outstanding "
                "obligations), then authorize resolution with resolve_task_group_quiescence."
            )
    elif barrier.status is TaskGroupQuiescenceStatus.QUIESCENT:
        if open_executions:
            steps.append(
                f"Group is quiescent, but {len(open_executions)} open execution(s) still await "
                "return acknowledgement (group records stay retained until settled)."
            )
    elif barrier.status is TaskGroupQuiescenceStatus.WAITING_DECISION:
        completed = sum(1 for member in snapshot.members if member.status is TaskStatus.COMPLETED)
        required = summary["policy"]["required_successes"]
        steps.append(
            f"Waiting for group policy '{snapshot.receipt.policy.kind}' "
            f"({completed}/{required} required successes completed)."
        )

    if barrier.finalizer_status is TaskGroupFinalizerStatus.RELEASED and finalizer["task_id"]:
        status_note = f" ({finalizer['task_status']})" if finalizer["task_status"] else ""
        steps.append(
            f"Finalizer task '{finalizer['task_id']}' is released{status_note}; inspect with "
            f"`cayu task show {finalizer['task_id']}`."
        )

    for item in open_executions:
        if item["next_step"] not in steps:
            steps.append(item["next_step"])
    for item in unsettled_members:
        if item["next_step"] not in steps:
            steps.append(item["next_step"])
    return steps


def inspect_task_group(
    snapshot: TaskGroupSnapshot,
    *,
    tasks: Mapping[str, Task] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build the full inspection view for one task group."""
    reference_now = datetime.now(UTC) if now is None else _utc(now)
    task_map: Mapping[str, Task] = {} if tasks is None else tasks
    finalizer_id = snapshot.receipt.finalizer_task_id
    finalizer_task = None if finalizer_id is None else task_map.get(finalizer_id)
    summary = inspect_task_group_summary(
        snapshot,
        now=reference_now,
        finalizer_task=finalizer_task,
    )
    loser_set = frozenset(snapshot.quiescence.loser_task_ids)
    unsettled_set = frozenset(snapshot.quiescence.unsettled_task_ids)
    recorded_by_id = {member.task_id: member.status for member in snapshot.members}
    descendants_by_root, root_of = _descendant_maps(snapshot, task_map)

    members = [
        {
            "task_id": member.task_id,
            "status": (
                task_map[member.task_id].status.value
                if member.task_id in task_map
                else member.status.value
            ),
            "recorded_status": member.status.value,
            "worker_id": (
                task_map[member.task_id].worker_id if member.task_id in task_map else None
            ),
            "is_loser": member.task_id in loser_set,
            "is_unsettled": member.task_id in unsettled_set,
            "prerequisite_task_ids": list(member.prerequisite_task_ids),
        }
        for member in snapshot.members
    ]

    open_executions = [
        _classify_open_execution(
            execution,
            group_id=snapshot.receipt.group_id,
            root_task_id=root_of.get(execution.task_id),
            task=task_map.get(execution.task_id),
            recorded_status=recorded_by_id.get(execution.task_id),
            now=reference_now,
        )
        for execution in snapshot.quiescence.executions
        if is_open_execution(execution)
    ]
    open_execution_ids = frozenset(item["task_id"] for item in open_executions)

    unsettled_members = [
        _classify_unsettled_member(
            member_id,
            group_id=snapshot.receipt.group_id,
            member_status=recorded_by_id[member_id],
            tasks=task_map,
            descendants=descendants_by_root.get(member_id, []),
            open_execution_ids=open_execution_ids,
        )
        for member_id in snapshot.quiescence.unsettled_task_ids
        if member_id not in open_execution_ids
    ]

    next_steps = _group_next_steps(
        snapshot,
        summary=summary,
        open_executions=open_executions,
        unsettled_members=unsettled_members,
    )

    return {
        **summary,
        "members": members,
        "open_executions": open_executions,
        "unsettled_members": unsettled_members,
        "next_steps": next_steps,
    }
