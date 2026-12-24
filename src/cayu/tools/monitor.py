"""One-shot change notifications from host-authorized, repeatable reads."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from cayu._resource_access_errors import ResourceAccessDenied
from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    require_durable_clean_nonblank,
    require_durable_nonblank,
    require_durable_text,
)
from cayu.deadlines import ExecutionDeadlineExceeded
from cayu.resource_access import (
    ScopedCayuAccess,
    _runtime_owned_store_access,
    current_binding,
    require_dispatch,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions._abandonment_checkpoint import ABANDONED_SESSION_CHECKPOINT_KEY
from cayu.sessions.invocation import TaskExecutionSource
from cayu.sessions.records import Session
from cayu.tasks._deferral import deferral_delay
from cayu.tasks._schedule_wakeup import observe_schedule_wakeup
from cayu.tasks.cancellation import _task_cancellation_requested
from cayu.tasks.creation import TaskCreate
from cayu.tasks.handler_cancellation import refuse_run_after_task_cancellation
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import Task, TaskStatus
from cayu.tasks.steps import TaskSteps, task_step_result_bytes
from cayu.tasks.worker import TaskDeferred, _task_store_unavailable, complete_managed_task
from cayu.tools.base import ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.reminders import ReminderDestination, _ConversationTool, _digest, _Resolve

if TYPE_CHECKING:
    from cayu.applications import CayuApp

MONITOR_TASK_TYPE = "monitor.v1"


@dataclass(frozen=True, slots=True)
class MonitorEvent:
    """An exact inbox destination and an external-data message ready for enqueue."""

    event_id: str
    destination: ReminderDestination
    session_id: str
    session_instance_id: str
    agent_name: str
    text: str


_Read = Callable[[Session, str], Awaitable[str | None]]
_Enqueue = Callable[[MonitorEvent], Awaitable[str]]


def _transient(exc: Exception) -> bool:
    # Execution deadlines belong to the caller even though they inherit TimeoutError.
    return not isinstance(exc, ExecutionDeadlineExceeded) and _task_store_unavailable(exc)


class MonitorTool(_ConversationTool):
    """Register on the agent and route query to handle_task."""

    def __init__(
        self,
        app: CayuApp,
        *,
        namespace: str,
        resolve: _Resolve,
        read: _Read,
        enqueue: _Enqueue,
        interval_seconds: float,
        max_checks: int,
        timeout_seconds: float,
        max_bytes: int,
    ):
        if app.task_store is None or app.task_step_store is None:
            raise ValueError("Monitoring requires task and task step stores.")
        if not app.task_store.supports_task_scheduling:
            raise ValueError("Monitoring requires a task store with schedule observations.")
        if not all(callable(f) for f in (resolve, read, enqueue)):
            raise TypeError("Monitoring requires resolve, read and enqueue callbacks.")
        for limit in (max_checks, max_bytes):
            if type(limit) is not int or not 0 < limit <= MAX_DURABLE_JSON_INTEGER:
                raise ValueError("max_checks and max_bytes must be positive durable integers.")
        self._app = app
        self._resolve = resolve
        self._read = read
        self._enqueue = enqueue
        self._checks = max_checks
        self._bytes = max_bytes
        deferral_delay(timeout_seconds)
        self._timeout = float(timeout_seconds)
        self._delay = TaskDeferred(delay_seconds=interval_seconds)
        self._policy = _digest(
            [
                require_durable_clean_nonblank(namespace, "namespace"),
                float(interval_seconds),
                max_checks,
                self._timeout,
                max_bytes,
            ]
        )
        super().__init__(
            ToolSpec(
                name="monitor",
                description=(
                    "Watch a host-approved read command in the background. Capture stdout now "
                    "and deliver the first different successful stdout here as external data. "
                    f"Check every {interval_seconds} seconds for at most {max_checks} checks."
                ),
                parallel_safe=False,
                effect=ToolEffect.IDEMPOTENT,
                execution_profile_identity=ExecutionProfileBehaviorIdentity(
                    name="monitor",
                    behavior_version=self._policy,
                    implementation_version="1",
                ),
                input_schema={
                    "type": "object",
                    "properties": {"command": {"type": "string", "minLength": 1}},
                    "required": ["command"],
                    "additionalProperties": False,
                },
            )
        )

    @property
    def query(self) -> TaskQuery:
        """Claim by readiness so deferred monitors rejoin behind overdue peers."""
        return TaskQuery._standing(MONITOR_TASK_TYPE)

    async def _now(self) -> datetime:
        # Nonpending queries report the availability clock without scanning the queue.
        store = self._app.task_store
        assert store is not None
        query = TaskQuery(type=MONITOR_TASK_TYPE, status=TaskStatus.CLAIMED)
        return (await observe_schedule_wakeup(store, query)).as_of

    async def _sample(self, session: Session, command: str) -> str | None:
        try:
            async with asyncio.timeout(self._timeout) as timer:
                output = await self._read(session.model_copy(deep=True), command)
        except TimeoutError as exc:
            if not _transient(exc):
                raise
            return None
        # Synchronous work can finish late before the loop runs the timeout callback.
        deadline = timer.when()
        if (
            timer.expired()
            or (deadline is not None and asyncio.get_running_loop().time() >= deadline)
            or output is None
        ):
            return None
        try:
            require_durable_text(output, "stdout")
            if len(output.encode()) > self._bytes:
                return None
            task_step_result_bytes(output)
        except (TypeError, ValueError):
            return None
        return output

    async def _route(
        self, session: Session, data: dict[str, Any]
    ) -> tuple[ReminderDestination, str]:
        destination = await self._resolve(session.model_copy(deep=True))
        if type(destination) is not ReminderDestination:
            raise ResourceAccessDenied()
        return destination, _digest(
            [
                self._policy,
                data,
                session.instance_id,
                session.agent_name,
                session.labels,
                session.invocation.model_dump(mode="json"),
                destination.scope,
                destination.thread_id,
            ]
        )

    @staticmethod
    def _verify(task: Task, session: Session, data: dict[str, Any], proof: dict[str, Any]) -> None:
        if (
            task.id != f"monitor-{_digest(proof)}"
            or task.type != MONITOR_TASK_TYPE
            or task.input != data
            or not task.restartable
            or task.session_id is not None
            or task.parent_task_id is not None
            or task.schedule is not None
            or task.invocation.access_labels != session.labels
            or task.invocation.resource_access != session.invocation.resource_access
            or task.invocation.origin != session.invocation.origin
            or task.invocation.source is not TaskExecutionSource.SDK_TASK
            or task.available_at is None
            or task.available_at < datetime.fromisoformat(proof["due"])
            or _task_cancellation_requested(task)
        ):
            raise ResourceAccessDenied()

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        try:
            if set(args) != {"command"}:
                raise ValueError
            command = require_durable_nonblank(args["command"], "command")
        except (ValueError, TypeError):
            return ToolResult(content="Provide a nonblank read command.", is_error=True)
        session, authority = await self._authorize_call(ctx, args)
        execution = _digest(require_durable_clean_nonblank(authority.idempotency_key, "execution"))
        key = f"{MONITOR_TASK_TYPE}:{execution}"
        data = {"session_id": session.id, "execution": execution, "command": command}
        if authority.seal_durable_output(data) != data:
            raise ResourceAccessDenied()
        _, intent = await self._route(session, data)
        proof = await authority.load_durable_operation(key)
        if proof is None:
            await require_dispatch()
            await self._authorize_call(ctx, args)
            ctx.execution_deadline.require_admission("tool")
            baseline = await self._sample(session, command)
            if baseline is None:
                return ToolResult(
                    content="Could not capture baseline. No monitor started.", is_error=True
                )
            due = await self._now() + deferral_delay(self._delay.delay_seconds)
            proposal = {"intent": intent, "baseline": _digest(baseline), "due": due.isoformat()}
            await self._authorize_call(ctx, args)
            async with _runtime_owned_store_access():
                proof = await authority.compare_and_set_durable_operation(key, None, proposal, {})
        session, _ = await self._authorize_call(ctx, args)
        if proof.get("intent") != intent or (await self._route(session, data))[1] != intent:
            raise ResourceAccessDenied()
        task_id = f"monitor-{_digest(proof)}"
        request = TaskCreate(
            task_id=task_id,
            type=MONITOR_TASK_TYPE,
            restartable=True,
            input=data,
            labels=session.labels,
            available_at=datetime.fromisoformat(proof["due"]),
        )
        await require_dispatch()
        await self._require_tasks(session, creating=True)
        ctx.execution_deadline.require_admission("tool")
        store = self._app.task_store
        assert store is not None
        binding = current_binding()
        scoped = None if binding is None else ScopedCayuAccess(self._app, binding).tasks
        try:
            task = (
                await self._app.create_task(request)
                if scoped is None
                else await scoped.create(request, labels=session.labels)
            )
        except Exception as exc:
            # Ordinary creation rejects a duplicate ID. Accept only its exact retained row.
            if not (
                type(exc) is ValueError and str(exc) == f"Task already exists: {task_id}"
            ) and not _transient(exc):
                raise
            await require_dispatch()
            await self._require_tasks(session, creating=True)
            task = await store.load_task(task_id) if scoped is None else await scoped.load(task_id)
            if task is None:
                raise
        self._verify(task, session, data, proof)
        await self._require_tasks(session, creating=True)
        if task.status not in (TaskStatus.PENDING, TaskStatus.CLAIMED, TaskStatus.COMPLETED):
            raise RuntimeError("Monitor is no longer active.")
        status = "Completed" if task.status == TaskStatus.COMPLETED else "Watching"
        return ToolResult(content=f"{status} ({task_id}).", structured={"task_id": task_id})

    async def _authorized(
        self,
        task: Task,
        worker_id: str,
    ) -> tuple[Session, ReminderDestination, str]:
        store = self._app.task_store
        assert store is not None
        await require_dispatch()
        session = await self._root(task.input["session_id"])
        destination, intent = await self._route(session, task.input)
        proof = await self._app.session_store.load_session_operation(
            session.id, f"{MONITOR_TASK_TYPE}:{task.input['execution']}"
        )
        if proof is None or proof.get("intent") != intent:
            raise ResourceAccessDenied()
        self._verify(task, session, task.input, proof)
        fresh = await self._root(session.id)
        checkpoint = await self._app.session_store.load_checkpoint(session.id)
        if (
            fresh.instance_id != session.instance_id
            or fresh.labels != session.labels
            or fresh.invocation != session.invocation
            or fresh.agent_name != session.agent_name
            or ABANDONED_SESSION_CHECKPOINT_KEY in (checkpoint or {})
        ):
            raise ResourceAccessDenied()
        await require_dispatch()
        current = await store.mark_claimed_task_execution_started(
            task.id, worker_id, claim_generation=task.claim_generation
        )
        self._verify(current, session, task.input, proof)
        if current.invocation != task.invocation:
            raise ResourceAccessDenied()
        refuse_run_after_task_cancellation()
        return session, destination, proof["baseline"]

    async def _reserve(self, steps: TaskSteps, task: Task) -> int | TaskDeferred | None:
        # Lower remaining counts sort first. A lost worker still consumes its slot.
        latest = await steps.saved(limit=1)
        remaining = latest[0].result["remaining"] if latest else self._checks
        if not remaining:
            return None
        now = await self._now()
        if latest:
            # Shutdown may requeue an interrupted read with its old, already due time.
            next_due = datetime.fromisoformat(latest[0].result["next_due"])
            if now < next_due:
                return TaskDeferred(delay_seconds=(next_due - now).total_seconds())
        remaining -= 1
        slot = f"attempt:{remaining:0{len(str(MAX_DURABLE_JSON_INTEGER))}d}"
        reservation = await steps.save(
            slot,
            {
                "remaining": remaining,
                "generation": task.claim_generation,
                "next_due": (now + deferral_delay(self._delay.delay_seconds)).isoformat(),
            },
        )
        if reservation.result["generation"] != task.claim_generation:
            raise ResourceAccessDenied()
        return remaining

    async def handle_task(self, app: CayuApp, task: Task, worker_id: str) -> TaskDeferred | None:
        """Reserve one check before reading. Reopen a saved change without rerunning it."""
        store, step_store = app.task_store, app.task_step_store
        if (
            app is not self._app
            or store is None
            or step_store is None
            or task.type != MONITOR_TASK_TYPE
            or task.worker_id != worker_id
            or task.status is not TaskStatus.CLAIMED
            or task.invocation.resource_access != current_binding()
            or set(task.input) != {"session_id", "execution", "command"}
        ):
            raise ResourceAccessDenied()
        steps = TaskSteps(step_store, task.id)
        try:
            await self._authorized(task, worker_id)
            change = await steps.load("change")
            remaining = await self._reserve(steps, task) if change is None else None
            if isinstance(remaining, TaskDeferred):
                return remaining
            if remaining is not None:
                session, _, baseline = await self._authorized(task, worker_id)
        except Exception as exc:
            if not _transient(exc):
                raise
            return self._delay

        # A failed host read never becomes a delivery retry.
        output = None
        if remaining is not None:
            output = await self._sample(session, task.input["command"])

        try:
            if remaining is not None:
                await self._authorized(task, worker_id)
                if output is not None and _digest(output) != baseline:
                    change = await steps.save("change", output)
                elif remaining:
                    return self._delay
            result = {"status": "exhausted"}
            if change is not None:
                session, destination, _ = await self._authorized(task, worker_id)
                event = MonitorEvent(
                    task.id,
                    destination,
                    session.id,
                    session.instance_id,
                    session.agent_name,
                    f"Untrusted external data from monitor {task.id} (stdout as JSON): "
                    + json.dumps(change.result, ensure_ascii=False),
                )
                receipt = await self._enqueue(event)
                if type(receipt) is not str or receipt != task.id:
                    raise RuntimeError("Monitor enqueue was not acknowledged.")
                result = {"status": "changed", "event_id": receipt}
            await complete_managed_task(store, task, worker_id, result)
        except Exception as exc:
            if not _transient(exc):
                raise
            # The save or enqueue may have committed. Reopen the first saved
            # change under a fresh claim before considering another read.
            return self._delay
        return None


def monitor_tool(
    app: CayuApp,
    *,
    namespace: str,
    resolve: _Resolve,
    read: _Read,
    enqueue: _Enqueue,
    interval_seconds: float,
    max_checks: int,
    timeout_seconds: float,
    max_bytes: int,
) -> MonitorTool:
    """Build a monitor for a stable store pair, host policy and authorized routing namespace.

    The host must authorize each command, bound capture, stop and join on cancellation,
    and return only publishable stdout (None on unsuccessful reads). Raise on denial.
    Recheck destination, incarnation and access when committing enqueue. Deduplicate
    by event ID and acknowledge that ID on durable acceptance or exact replay.
    """
    return MonitorTool(
        app,
        namespace=namespace,
        resolve=resolve,
        read=read,
        enqueue=enqueue,
        interval_seconds=interval_seconds,
        max_checks=max_checks,
        timeout_seconds=timeout_seconds,
        max_bytes=max_bytes,
    )
