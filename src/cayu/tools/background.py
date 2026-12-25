"""Queue finite, supervised jobs and deliver settled outcomes to their conversations."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from cayu._resource_access_errors import ResourceAccessDenied
from cayu._validation import MAX_DURABLE_JSON_INTEGER, require_durable_clean_nonblank
from cayu.deadlines import ExecutionDeadlineExceeded, admit_handler_run, current_execution_deadline
from cayu.knowledge.access import running_session_labels, session_knowledge_labels
from cayu.resource_access import (
    ScopedCayuAccess,
    _runtime_owned_store_access,
    current_binding,
    current_execution_labels,
    execution_access,
    require_dispatch,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions._abandonment_checkpoint import ABANDONED_SESSION_CHECKPOINT_KEY
from cayu.sessions.invocation import TaskExecutionSource
from cayu.sessions.records import Session
from cayu.tasks.creation import TaskCreate
from cayu.tasks.handler_cancellation import refuse_run_after_task_cancellation
from cayu.tasks.queries import TaskOrder, TaskQuery
from cayu.tasks.records import Task, TaskStatus
from cayu.tasks.steps import TaskSteps
from cayu.tasks.worker import _task_store_unavailable, complete_managed_task
from cayu.tools._background_capture import BackgroundCapture as BackgroundCapture
from cayu.tools._background_stream import BackgroundStream
from cayu.tools._background_stream import BackgroundUpdate as BackgroundUpdate
from cayu.tools.base import (
    MIN_ENFORCED_TERMINAL_PAYLOAD_BYTES,
    ToolContext,
    ToolEffect,
    ToolResult,
    ToolSpec,
)
from cayu.tools.reminders import ReminderDestination, _ConversationTool, _digest, _Resolve

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.standing import StandingAgent


@dataclass(frozen=True, slots=True)
class BackgroundResult:
    """A supervisor-confirmed outcome after cleanup. Contains no process output."""

    status: str
    exit_code: int | None = None

    def __post_init__(self) -> None:
        if type(self.status) is not str or self.status not in (
            "exited",
            "cancelled",
            "timed_out",
            "failed",
        ):
            raise ValueError("Invalid background outcome.")
        if self.status == "exited":
            if type(self.exit_code) is not int or abs(self.exit_code) > MAX_DURABLE_JSON_INTEGER:
                raise ValueError("An exit requires an integer exit code.")
        elif self.exit_code is not None:
            raise ValueError("Only an exit can have an exit code.")


@dataclass(frozen=True, slots=True)
class BackgroundEvent:
    """Exact message and destination for one durable inbox acceptance."""

    event_id: str
    destination: ReminderDestination
    session_id: str
    session_instance_id: str
    agent_name: str
    text: str
    result: BackgroundResult


@dataclass(frozen=True, slots=True)
class BackgroundPage:
    """Per-job delivery states and the next creation-order offset, if any."""

    results: dict[str, str]
    next_offset: int | None


_Authorize = Callable[[Session, str], Awaitable[bool]]
_Execute = Callable[[Task, str], Awaitable[BackgroundResult]]
_Reconcile = Callable[[Task], Awaitable[BackgroundResult | None]]
_Enqueue = Callable[[BackgroundEvent], Awaitable[str]]


class BackgroundTool(_ConversationTool):
    """Register on the agent, route query to handle_task and drive deliver_page separately."""

    def __init__(
        self,
        app: CayuApp,
        *,
        namespace: str,
        resolve: _Resolve,
        authorize: _Authorize,
        execute: _Execute,
        reconcile: _Reconcile,
        enqueue: _Enqueue,
        stream: BackgroundStream | None = None,
    ):
        if app.task_store is None or app.task_step_store is None:
            raise ValueError("Background jobs require task and task step stores.")
        if not all(callable(f) for f in (resolve, authorize, execute, reconcile, enqueue)):
            raise TypeError("Background jobs require all host callbacks.")
        self._app = app
        self._store = app.task_store
        self._steps = app.task_step_store
        self._resolve = resolve
        self._authorize = authorize
        self._execute = execute
        self._reconcile = reconcile
        self._enqueue = enqueue
        policy = _digest(require_durable_clean_nonblank(namespace, "namespace"))
        self._stream = stream
        properties: dict[str, Any] = {"command": {"type": "string", "minLength": 1}}
        if stream is not None:
            if type(stream) is not BackgroundStream:
                raise TypeError("Expected a background stream policy.")
            policy = _digest([policy, "stdout.v1", stream.max_bytes, stream.max_updates])
            properties["stream"] = {
                "type": "boolean",
                "description": "Request bounded stdout updates here before final status.",
            }
        self._type = f"background.v1.{policy}"
        super().__init__(
            ToolSpec(
                name="background",
                description=(
                    "Queue a finite host-approved command. Return a job ID immediately "
                    "and receive its final status here when settled."
                ),
                parallel_safe=False,
                effect=ToolEffect.IDEMPOTENT,
                max_terminal_payload_bytes=MIN_ENFORCED_TERMINAL_PAYLOAD_BYTES,
                execution_profile_identity=ExecutionProfileBehaviorIdentity(
                    name="background", behavior_version=policy, implementation_version="1"
                ),
                input_schema={
                    "type": "object",
                    "properties": properties,
                    "required": ["command"],
                    "additionalProperties": False,
                },
            )
        )

    @property
    def query(self) -> TaskQuery:
        """Only claim jobs for this registration and command policy."""
        return TaskQuery(type=self._type)

    def _scoped(self):
        binding = current_binding()
        return None if binding is None else ScopedCayuAccess(self._app, binding).tasks

    async def _route(
        self, session: Session, data: dict[str, Any]
    ) -> tuple[ReminderDestination, str, StandingAgent | None]:
        destination = await self._resolve(session.model_copy(deep=True))
        if type(destination) is not ReminderDestination:
            raise ResourceAccessDenied()
        agent = None
        extra = []
        if data.get("stream") is True:
            if self._stream is None:
                raise ResourceAccessDenied()
            agent = await self._stream.route(session, data["command"], destination)
            extra = [asdict(agent.scope), agent.task_type.name]
        intent = _digest(
            [
                self._type,
                data,
                session.instance_id,
                session.agent_name,
                session.labels,
                session.invocation.model_dump(mode="json"),
                destination.scope,
                destination.thread_id,
                *extra,
            ]
        )
        return destination, f"background-{intent}", agent

    @staticmethod
    async def _registration(steps: TaskSteps, proof: dict[str, Any] | None) -> None:
        # Never seed a replacement step store when reopening an existing session proof.
        claim = await steps.claim("background.registration")
        if claim is None or proof != {"job_id": steps.task_id, "token": claim.token}:
            raise ResourceAccessDenied()

    async def _verify(
        self, task: Task, session: Session, data: dict[str, Any], steps: TaskSteps
    ) -> None:
        if (
            task.id != steps.task_id
            or task.type != self._type
            or task.input != data
            or task.restartable
            or task.session_id is not None
            or task.parent_task_id is not None
            or task.schedule is not None
            or task.graph_id is not None
            or task.retry_series is not None
            or task.work_contract is not None
            or task.invocation.root_session_id is not None
            or task.invocation.access_labels != session.labels
            or task.invocation.resource_access != session.invocation.resource_access
            or task.invocation.origin != session.invocation.origin
            or task.invocation.source is not TaskExecutionSource.SDK_TASK
        ):
            raise ResourceAccessDenied()
        # A worker may see the row before the creating call receives its reply.
        root = task.invocation.root_invocation_id
        if (await steps.save("background.task", root)).result != root:
            raise ResourceAccessDenied()

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        try:
            streaming = args.get("stream", False)
            allowed = {"command"} if self._stream is None else {"command", "stream"}
            if type(streaming) is not bool or not set(args) <= allowed or "command" not in args:
                raise ValueError
            command = require_durable_clean_nonblank(args["command"], "command")
        except (ValueError, TypeError):
            return ToolResult(content="Provide one approved command name.", is_error=True)
        session, authority = await self._authorize_call(ctx, args)
        execution = _digest(require_durable_clean_nonblank(authority.idempotency_key, "execution"))
        key = f"{self._type}:{execution}"
        data: dict[str, Any] = {
            "session_id": session.id,
            "execution": execution,
            "command": command,
        }
        if streaming:
            data["stream"] = True
        if authority.seal_durable_output(data) != data:
            raise ResourceAccessDenied()
        _, job_id, _ = await self._route(session, data)
        if await self._authorize(session.model_copy(deep=True), command) is not True:
            return ToolResult(content="Background command denied.", is_error=True)
        steps = TaskSteps(self._steps, job_id)
        proof = await authority.load_durable_operation(key)
        if proof is None:
            await require_dispatch()
            await self._authorize_call(ctx, args)
            ctx.execution_deadline.require_admission("tool")
            claim = await steps.begin("background.registration")
            async with _runtime_owned_store_access():
                proof = await authority.compare_and_set_durable_operation(
                    key, None, {"job_id": job_id, "token": claim.token}, {}
                )
        await self._registration(steps, proof)
        session, _ = await self._authorize_call(ctx, args)
        if (await self._route(session, data))[1] != job_id:
            raise ResourceAccessDenied()
        request = TaskCreate(task_id=job_id, type=self._type, input=data, labels=session.labels)
        await require_dispatch()
        await self._authorize_call(ctx, args)
        ctx.execution_deadline.require_admission("tool")
        scoped = self._scoped()
        try:
            task = (
                await self._app.create_task(request)
                if scoped is None
                else await scoped.create(request, labels=session.labels)
            )
        except ExecutionDeadlineExceeded:
            raise
        except Exception as exc:
            if not (
                type(exc) is ValueError and str(exc) == f"Task already exists: {job_id}"
            ) and not _task_store_unavailable(exc):
                raise
            await require_dispatch()
            await self._require_tasks(session, creating=True)
            task = (
                await self._store.load_task(job_id) if scoped is None else await scoped.load(job_id)
            )
            if task is None:
                raise
        await self._verify(task, session, data, steps)
        await self._require_tasks(session, creating=True)
        return ToolResult(
            content=f"Queued ({job_id}).", structured={"job_id": job_id, "state": "queued"}
        )

    async def _authorized(
        self, task: Task, steps: TaskSteps, *, launching: bool = False
    ) -> tuple[Session, ReminderDestination, StandingAgent | None]:
        expected = {"session_id", "execution", "command"}
        if task.input.get("stream") is True:
            expected.add("stream")
        if (
            task.type != self._type
            or task.invocation.resource_access != current_binding()
            or set(task.input) != expected
        ):
            raise ResourceAccessDenied()
        await require_dispatch()
        session = await self._root(task.input["session_id"])
        destination, job_id, agent = await self._route(session, task.input)
        if job_id != task.id:
            raise ResourceAccessDenied()
        proof = await self._app.session_store.load_session_operation(
            session.id, f"{self._type}:{task.input['execution']}"
        )
        await self._registration(steps, proof)
        await self._verify(task, session, task.input, steps)
        if (
            launching
            and await self._authorize(session.model_copy(deep=True), task.input["command"])
            is not True
        ):
            raise ResourceAccessDenied()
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
        return session, destination, agent

    @staticmethod
    async def _save(steps: TaskSteps, result: BackgroundResult) -> dict[str, Any]:
        if type(result) is not BackgroundResult:
            raise TypeError("Expected a settled background result.")
        payload = asdict(result)
        text = f"Background job {steps.task_id}: " + json.dumps(payload, sort_keys=True)
        saved = await steps.save("background.outcome", {"result": payload, "text": text})
        return saved.result

    async def handle_task(self, app: CayuApp, task: Task, worker_id: str) -> None:
        """Reserve a single launch. A lost result may only be recovered by observation."""
        if (
            app is not self._app
            or task.type != self._type
            or task.worker_id != worker_id
            or task.status is not TaskStatus.CLAIMED
            or task.invocation.resource_access != current_binding()
        ):
            raise ResourceAccessDenied()

        async def owned() -> Task:
            current = await self._store.mark_claimed_task_execution_started(
                task.id, worker_id, claim_generation=task.claim_generation
            )
            if current.invocation != task.invocation or current.input != task.input:
                raise ResourceAccessDenied()
            refuse_run_after_task_cancellation()
            return current

        steps = TaskSteps(self._steps, task.id)
        current = await owned()
        await self._authorized(current, steps, launching=True)
        launch = await steps.begin("background.launch", task.claim_generation)
        if not launch.acquired:
            raise RuntimeError("Background launch already reserved. Reconcile this job.")
        try:
            current = await owned()
        except (Exception, asyncio.CancelledError) as refusal:
            # Only the winner knows it never entered execute. Keep the claim forever.
            try:
                await steps.save("background.not_dispatched", launch.token)
            except Exception:
                refusal.add_note("Could not confirm the pre-dispatch proof write.")
            raise
        try:
            if self._stream is not None and current.input.get("stream"):
                result = await self._stream.run(self._app, current, worker_id, steps, launch.token)
            else:
                result = await self._execute(current, worker_id)
        except Exception:
            raise RuntimeError("Background execution requires reconciliation.") from None
        saved = await self._save(steps, result)
        await complete_managed_task(self._store, task, worker_id, saved["result"])

    async def _outcome(self, task: Task, steps: TaskSteps) -> dict[str, Any] | None:
        saved = await steps.load("background.outcome")
        if saved is not None:
            return saved.result
        launch = await steps.claim("background.launch")
        proof = await steps.load("background.not_dispatched") if launch is not None else None
        if launch is not None and (proof is None or proof.result != launch.token):
            result = await self._reconcile(task.model_copy(deep=True))
            if result is None:
                return None
        elif task.status is TaskStatus.CANCELLED:
            result = BackgroundResult("cancelled")
        elif task.status is TaskStatus.FAILED:
            result = BackgroundResult("failed")
        else:
            return None
        return await self._save(steps, result)

    async def deliver(self, job_id: str) -> str:
        """Return pending, unknown or accepted. Denial and delivery failures raise."""
        scoped = self._scoped()
        task = await self._store.load_task(job_id) if scoped is None else await scoped.load(job_id)
        if task is None or task.id != job_id or task.type != self._type:
            raise ResourceAccessDenied()
        labels = task.invocation.access_labels
        if any(
            ambient and ambient != labels
            for ambient in (running_session_labels(), current_execution_labels())
        ):
            raise ResourceAccessDenied()
        # As in the worker, unbound task creation inherits the running session labels.
        # Pin them before either publisher can commit conversation data.
        with session_knowledge_labels(labels):
            return await self._deliver_as_task(task)

    async def _deliver_as_task(self, task: Task) -> str:
        job_id = task.id
        async with execution_access(
            task.invocation.resource_access,
            self._app.resource_access_policy,
            task.invocation.access_labels,
            kind="tasks",
        ):
            steps = TaskSteps(self._steps, job_id)
            session, destination, agent = await self._authorized(task, steps)
            terminal = task.status in (
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
            )
            if terminal and await steps.load("background.accepted") is not None:
                return "accepted"
            outcome = await self._outcome(task, steps) if terminal else None
            gap = ""
            if self._stream is not None and agent is not None:
                state = await self._stream.advance(
                    self, task, steps, session, destination, agent, settled=outcome is not None
                )
                if isinstance(state, int):
                    gap = (
                        f"Output gap from update {state}. The standing turn failed. "
                        "Further output withheld. Reconcile the failed turn before continuing. "
                    )
                elif state is not None:
                    return state
            if not terminal:
                return "pending"
            if outcome is None:
                return "unknown"
            session, destination, _ = await self._authorized(task, steps)
            event = BackgroundEvent(
                job_id,
                destination,
                session.id,
                session.instance_id,
                session.agent_name,
                gap + outcome["text"],
                BackgroundResult(**outcome["result"]),
            )
            receipt = await self._enqueue(event)
            if type(receipt) is not str or receipt != job_id:
                raise RuntimeError("Background enqueue was not acknowledged.")
            await steps.save("background.accepted", job_id)
            return "accepted"

    async def deliver_page(self, *, limit: int, offset: int = 0) -> BackgroundPage:
        """Try each job once. Continue at next_offset and start later passes at zero."""
        query = TaskQuery(
            type=self._type, order_by=TaskOrder.CREATED_AT_ASC, limit=limit, offset=offset
        )
        scoped = self._scoped()
        tasks = await self._store.list_tasks(query) if scoped is None else await scoped.list(query)
        results = {}
        for task in tasks:
            current_execution_deadline().require_admission("background_delivery")
            admit_handler_run()
            try:
                results[task.id] = await self.deliver(task.id)
            except ExecutionDeadlineExceeded:
                # The callback's own limit has unwound. Check all enclosing limits.
                if current_execution_deadline().expired:
                    raise
                admit_handler_run()
                results[task.id] = "error"
            except PermissionError:
                results[task.id] = "denied"
            except Exception:
                results[task.id] = "error"
        return BackgroundPage(results, offset + limit if len(tasks) == limit else None)


def background_tool(
    app: CayuApp,
    *,
    namespace: str,
    resolve: _Resolve,
    authorize: _Authorize,
    execute: _Execute,
    reconcile: _Reconcile,
    enqueue: _Enqueue,
    stream: BackgroundStream | None = None,
) -> BackgroundTool:
    """Build a background tool for one store, access and command policy namespace.

    Hosts must supervise and fence launches by job ID, stop and join on cancellation,
    confirm cleanup before returning results and reconcile without relaunching. Guard
    the original destination and session through durable, event-ID-deduplicated enqueue.
    """
    return BackgroundTool(
        app,
        namespace=namespace,
        resolve=resolve,
        authorize=authorize,
        execute=execute,
        reconcile=reconcile,
        enqueue=enqueue,
        stream=stream,
    )
