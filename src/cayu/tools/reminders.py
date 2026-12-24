"""Opt-in, nonblocking reminders for application-owned conversation threads."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from cayu._clock import normalize_utc_datetime
from cayu._operation_context import current_operation_owner
from cayu._resource_access_errors import ResourceAccessDenied
from cayu._validation import (
    canonical_durable_json_bytes,
    require_durable_clean_nonblank,
    require_durable_nonblank,
)
from cayu.resource_access import (
    ScopedCayuAccess,
    _runtime_owned_store_access,
    current_binding,
    current_execution_labels,
    effective_bounds,
    require_dispatch,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions._abandonment_checkpoint import ABANDONED_SESSION_CHECKPOINT_KEY
from cayu.sessions.invocation import (
    InvocationOriginTrust,
    SessionExecutionSource,
    TaskExecutionSource,
)
from cayu.sessions.records import Session, SessionStatus
from cayu.tasks._scheduling import REMINDER_ID_PREFIX, REMINDER_TASK_TYPE, schedule_creation_digest
from cayu.tasks._terminalization import _task_terminalization_error_is_acknowledgement_ambiguous
from cayu.tasks.cancellation import _task_cancellation_requested
from cayu.tasks.creation import TaskCreate
from cayu.tasks.handler_cancellation import refuse_run_after_task_cancellation
from cayu.tasks.records import Task, TaskStatus
from cayu.tasks.scheduling import TaskSchedulePolicy
from cayu.tasks.worker import complete_managed_task
from cayu.tools._invocation_lifetime import has_live_tool_invocation
from cayu.tools.base import (
    Tool,
    ToolContext,
    ToolEffect,
    ToolResult,
    ToolSpec,
    _runtime_tool_invocation_authority,
    _RuntimeToolInvocationAuthority,
)

if TYPE_CHECKING:
    from cayu.applications import CayuApp

_AT_FORMAT = (
    "Use YYYY-MM-DDTHH:MM:SS, optionally followed by a decimal point and 1 to 6 digits, "
    "then Z or a signed HH:MM offset (hours 00 to 23, minutes 00 to 59)."
)
# fromisoformat normalizes overflowing offset minutes and truncates extra digits.
_INSTANT = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)


@dataclass(frozen=True, slots=True)
class ReminderDestination:
    """One authorized application thread in a stable caller scope."""

    thread_id: str
    scope: str

    def __post_init__(self) -> None:
        require_durable_clean_nonblank(self.thread_id, "thread_id")
        require_durable_clean_nonblank(self.scope, "scope")


@dataclass(frozen=True, slots=True)
class ReminderEvent:
    """Durable inbox identity and the exact root that may receive the note."""

    event_id: str
    destination: ReminderDestination
    session_id: str
    session_instance_id: str
    agent_name: str
    at: datetime
    note: str


_Resolve = Callable[[Session], Awaitable[ReminderDestination]]
_Enqueue = Callable[[ReminderEvent], Awaitable[str]]


def _digest(value: object) -> str:
    return sha256(canonical_durable_json_bytes(value, "reminder")).hexdigest()


def _when(value: str) -> datetime:
    if not _INSTANT.fullmatch(require_durable_clean_nonblank(value, "at")):
        raise ValueError(_AT_FORMAT)
    return normalize_utc_datetime(datetime.fromisoformat(value), "at")


def _operation_key(execution: str) -> str:
    return f"{REMINDER_TASK_TYPE}:{execution}"


def _proof(request: TaskCreate) -> dict[str, Any]:
    return {"type": REMINDER_TASK_TYPE, "creation_sha256": schedule_creation_digest(request)}


def _verify(task: Task, request: TaskCreate, session: Session) -> None:
    if (
        task.id != request.task_id
        or task.type != REMINDER_TASK_TYPE
        or task.input != request.input
        or task.available_at != request.available_at
        or not task.restartable
        or task.session_id is not None
        or task.schedule is None
        # Creation starts at revision one. Only first admission may advance it.
        or task.schedule.revision != 1 + int(task.schedule.admitted_at is not None)
        or task.schedule.policy != request.schedule_policy
        or task.schedule.creation_sha256 != schedule_creation_digest(request)
        or task.invocation.access_labels != session.labels
        or task.invocation.resource_access != session.invocation.resource_access
        or task.invocation.origin != session.invocation.origin
        or task.invocation.source is not TaskExecutionSource.SDK_TASK
        or _task_cancellation_requested(task)
    ):
        raise ResourceAccessDenied()


class _ConversationTool(Tool):
    """Admission checks shared by tools that schedule work for a conversation."""

    _app: CayuApp

    async def _root(self, session_id: str, *, creating: bool = False) -> Session:
        session = await self._app.session_store.load(session_id)
        binding = current_binding()
        if (
            session is None
            or session.id != session_id
            or session.parent_session_id is not None
            or session.invocation.root_session_id != session_id
            or session.invocation.source is not SessionExecutionSource.SDK_RUN
            or session.invocation.origin.trust is not InvocationOriginTrust.UNATTRIBUTED
            or session.invocation.resource_access != binding
        ):
            raise ResourceAccessDenied()
        if binding is not None:
            if current_execution_labels() != session.labels:
                raise ResourceAccessDenied()
            bounds = await effective_bounds(binding, self._app.resource_access_policy)
            bounds.require_action(session, "execute")
            await self._require_tasks(session, creating=creating)
        return session

    async def _require_tasks(self, session: Session, *, creating: bool) -> None:
        binding = current_binding()
        if binding != session.invocation.resource_access:
            raise ResourceAccessDenied()
        if binding is not None:
            tasks = await effective_bounds(binding, self._app.resource_access_policy, "tasks")
            tasks.require_action(session, "execute")
            if creating:
                tasks.require_action(session, "create")

    async def _authorize_call(
        self, ctx: ToolContext, args: dict[str, Any]
    ) -> tuple[Session, _RuntimeToolInvocationAuthority]:
        authority = _runtime_tool_invocation_authority(ctx)
        if (
            not has_live_tool_invocation(ctx)
            or current_operation_owner() is not self._app._admission
            or authority is None
            or authority.tool_name != self.name
            or authority.parent_task_id is not None
            or authority.idempotency_key != ctx.idempotency_key
            or authority.effective_arguments_sha256 != _digest(args)
        ):
            raise ResourceAccessDenied()
        session = await self._root(ctx.session_id, creating=True)
        lineage = authority.current_session_lineage
        if (
            lineage.get("session_id") != session.id
            or lineage.get("session_instance_id") != session.instance_id
            or lineage.get("parent_session_id") is not None
            or lineage.get("invocation") != session.invocation.model_dump(mode="json")
            or session.agent_name != ctx.agent_name
            or session.labels != ctx.session_labels
            or session.run_epoch != authority.parent_run_epoch
            or session.status is not SessionStatus.RUNNING
        ):
            raise ResourceAccessDenied()
        return session, authority


class ReminderTool(_ConversationTool):
    """Register on the agent and route REMINDER_TASK_TYPE to handle_task."""

    def __init__(self, app: CayuApp, *, namespace: str, resolve: _Resolve, enqueue: _Enqueue):
        self._app = app
        self._namespace = require_durable_clean_nonblank(namespace, "namespace")
        self._resolve = resolve
        self._enqueue = enqueue
        if not callable(resolve) or not callable(enqueue):
            raise TypeError("Reminders require a resolver and durable enqueue callback.")
        if app.task_store is None or not app.task_store.supports_task_scheduling:
            raise ValueError("Reminders require a task store with managed scheduling.")
        super().__init__(
            ToolSpec(
                name="set_reminder",
                description=f"Schedule a note here without pausing. {_AT_FORMAT}",
                parallel_safe=False,
                effect=ToolEffect.IDEMPOTENT,
                execution_profile_identity=ExecutionProfileBehaviorIdentity(
                    name="set_reminder",
                    behavior_version=_digest(namespace),
                    implementation_version="1",
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "at": {"type": "string", "minLength": 1},
                        "note": {"type": "string", "minLength": 1},
                    },
                    "required": ["at", "note"],
                    "additionalProperties": False,
                },
            )
        )

    async def _request(
        self, session: Session, execution: str, at: datetime, note: str
    ) -> tuple[TaskCreate, ReminderEvent]:
        destination = await self._resolve(session.model_copy(deep=True))
        if type(destination) is not ReminderDestination:
            raise ResourceAccessDenied()
        # Stable execution identity excludes mutable arguments. The proof binds both.
        identity = {
            "version": 1,
            "session_id": session.id,
            "instance": session.instance_id,
            "agent": session.agent_name,
            "thread": destination.thread_id,
            "scope": destination.scope,
            "execution": execution,
        }
        caller = session.invocation.model_dump(mode="json")
        digest = _digest([REMINDER_TASK_TYPE, self._namespace, identity, session.labels, caller])
        event_id = f"{REMINDER_ID_PREFIX}{digest}"
        request = TaskCreate(
            task_id=event_id,
            type=REMINDER_TASK_TYPE,
            restartable=True,
            schedule_policy=TaskSchedulePolicy(),
            available_at=at,
            labels=session.labels,
            input={**identity, "at": at.isoformat(), "note": note},
        )
        return request, ReminderEvent(
            event_id, destination, session.id, session.instance_id, session.agent_name, at, note
        )

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        try:
            if set(args) != {"at", "note"}:
                raise ValueError
            at = _when(args["at"])
            note = require_durable_nonblank(args["note"], "note")
        except (ValueError, TypeError, OverflowError):
            return ToolResult(
                content=f"Provide a nonblank note and a timestamp. {_AT_FORMAT}", is_error=True
            )
        session, authority = await self._authorize_call(ctx, args)
        execution = _digest(require_durable_clean_nonblank(authority.idempotency_key, "execution"))
        request, event = await self._request(session, execution, at, note)
        if authority.seal_durable_output(request.input) != request.input:
            raise ResourceAccessDenied()
        # The session operation survives worker restarts. Its key omits mutable
        # routing and intent so a changed destination cannot split one call.
        key = _operation_key(execution)
        proof = _proof(request)
        existing = await authority.load_durable_operation(key)
        if existing is None:
            # The host resolver and proof lookup may have outlived a grant.
            await self._require_tasks(session, creating=True)
            # Only the fenced digest publication is Runtime bookkeeping.
            # Task creation and application callbacks stay under caller access.
            async with _runtime_owned_store_access():
                existing = await authority.compare_and_set_durable_operation(key, None, proof, {})
        await require_dispatch()
        if existing != proof or not has_live_tool_invocation(ctx):
            raise ResourceAccessDenied()
        await self._require_tasks(session, creating=True)
        ctx.execution_deadline.require_admission("tool")
        binding = current_binding()
        # Use the same admitted scope for creation and any acknowledgement read.
        scoped = None if binding is None else ScopedCayuAccess(self._app, binding).tasks
        try:
            if scoped is None:
                task = await self._app.create_task(request)
            else:
                task = await scoped.create(request, labels=session.labels)
        except Exception as exc:
            if not _task_terminalization_error_is_acknowledgement_ambiguous(exc):
                raise
            await require_dispatch()
            await self._require_tasks(session, creating=True)
            store = self._app.task_store
            if store is None:
                raise
            stored = (
                await store.load_task(event.event_id)
                if scoped is None
                else await scoped.load(event.event_id)
            )
            if stored is None:
                raise
            task = stored
        _verify(task, request, session)
        if task.status not in (TaskStatus.PENDING, TaskStatus.CLAIMED, TaskStatus.COMPLETED):
            raise RuntimeError("Reminder is no longer active.")
        await self._require_tasks(session, creating=True)
        receipt = {"event_id": event.event_id, "at": at.isoformat(), "status": task.status.value}
        text = f"Reminder accepted for {at.isoformat()} ({task.status.value})."
        return ToolResult(content=text, structured=receipt)

    async def handle_task(self, app: CayuApp, task: Task, worker_id: str) -> None:
        """Accept only a live worker claim for a retained, authorized tool request.

        On a connection error or timeout, reauthorize and replay enqueue once
        immediately. A second error escapes. The ordinary worker fails the task
        and will not redeliver it when the inbox recovers.

        A custom worker can instead catch a transient inbox outage after this
        handler has stopped and all its work has joined. While the original
        claim is live, await cayu.tasks.requeue_restartable_task(store, task,
        worker_id) and resume processing when healthy. This preserves the event
        ID and rechecks authorization on dispatch. It cannot revive a failed task.
        """
        event = await self._authorized_event(app, task, worker_id)
        try:
            receipt = await self._enqueue(event)
        except (ConnectionError, TimeoutError):
            # Resolve a lost acknowledgement by one exact inbox replay. Further
            # uncertainty belongs to the application, never a new occurrence.
            if await self._authorized_event(app, task, worker_id) != event:
                raise ResourceAccessDenied() from None
            receipt = await self._enqueue(event)
        if type(receipt) is not str or receipt != event.event_id:
            raise RuntimeError("Reminder enqueue was not acknowledged.")
        assert app.task_store is not None
        await complete_managed_task(app.task_store, task, worker_id, {"event_id": receipt})

    async def _authorized_event(self, app: CayuApp, task: Task, worker_id: str) -> ReminderEvent:
        store = app.task_store
        if (
            app is not self._app
            or store is None
            or task.type != REMINDER_TASK_TYPE
            or task.invocation.resource_access != current_binding()
            or task.worker_id != worker_id
            or task.status is not TaskStatus.CLAIMED
        ):
            raise ResourceAccessDenied()
        await require_dispatch()
        data = task.input
        try:
            session_id = require_durable_clean_nonblank(data["session_id"], "session_id")
            execution = require_durable_clean_nonblank(data["execution"], "execution")
            at = _when(data["at"])
            note = require_durable_nonblank(data["note"], "note")
        except (KeyError, TypeError, ValueError, OverflowError):
            raise ResourceAccessDenied() from None
        session = await self._root(session_id)
        request, event = await self._request(session, execution, at, note)
        _verify(task, request, session)
        key = _operation_key(execution)
        proof = await app.session_store.load_session_operation(session.id, key)
        if proof != _proof(request):
            raise ResourceAccessDenied()
        fresh = await self._root(session.id)
        if fresh.instance_id != session.instance_id or fresh.labels != session.labels:
            raise ResourceAccessDenied()
        # Match session admission. Ordinary failed turns can still continue.
        checkpoint = await app.session_store.load_checkpoint(fresh.id)
        if ABANDONED_SESSION_CHECKPOINT_KEY in (checkpoint or {}):
            raise ResourceAccessDenied()
        await require_dispatch()
        # The worker already started this claim. Exact replay checks current
        # ownership, cancellation and expiry atomically against the store clock.
        current = await store.mark_claimed_task_execution_started(
            task.id, worker_id, claim_generation=task.claim_generation
        )
        _verify(current, request, session)
        admitted = current.schedule.admitted_at if current.schedule else None
        if current.invocation != task.invocation or admitted is None or admitted < event.at:
            raise ResourceAccessDenied()
        refuse_run_after_task_cancellation()
        return event


def reminder_tool(
    app: CayuApp, *, namespace: str, resolve: _Resolve, enqueue: _Enqueue
) -> ReminderTool:
    """Build a tool and worker handler for one application.

    Namespace identifies the durable store pair and routing contract across restarts.
    Resolve exactly one authorized thread or raise. Enqueue must verify that mapping
    and incarnation at commit and check that the session can still continue.
    Serialize behind busy turns, deduplicate by event ID and return that ID
    on durable acceptance or exact replay. Retain the session operations,
    tasks and inbox receipts throughout the replay window.

    Delivery time is fixed. Cancel the schedule to replace a reminder.
    After one immediate replay, another connection error or timeout normally
    fails the task. For eventual delivery, retain the authorized event durably
    before contacting an unreliable destination. Reconcile its scoped event ID
    (the task ID) against inbox receipts. If missing, recheck current access,
    destination and incarnation before replaying that same event. Do not
    schedule another reminder. See ReminderTool.handle_task for live requeue.
    """
    return ReminderTool(app, namespace=namespace, resolve=resolve, enqueue=enqueue)
