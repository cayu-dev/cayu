from __future__ import annotations

from collections.abc import AsyncIterator
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from cayu._validation import (
    copy_durable_json_object,
    copy_json_value,
    require_clean_nonblank,
    require_durable_clean_nonblank,
)
from cayu.events import (
    Event,
    EventType,
    copy_event,
    event_id_is_runtime_generated,
    event_with_runtime_payload_authority,
    validate_public_custom_event_type,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions.records import Session
from cayu.sessions.requests import ForkSessionRequest, copy_fork_session_request
from cayu.tasks.creation import TaskCreate
from cayu.tasks.dispatch import DispatchHandle, DispatchRequest, copy_dispatch_handle
from cayu.tasks.once import TaskOnce, create_task_once
from cayu.tasks.records import Task, copy_task
from cayu.tasks.store import TaskStore
from cayu.tools.base import ToolResult

if TYPE_CHECKING:
    from cayu.execution_profiles import (
        ExecutionProfileIdentity,
    )


class RuntimeHookPhase(StrEnum):
    AFTER_SESSION_COMPLETED = "after_session_completed"
    AFTER_SESSION_FAILED = "after_session_failed"
    AFTER_SESSION_INTERRUPTED = "after_session_interrupted"
    BEFORE_TOOL_CALL = "before_tool_call"
    AFTER_TOOL_CALL = "after_tool_call"


class RuntimeHookRuntime(Protocol):
    @property
    def task_store(self) -> TaskStore | None:
        """The store ``create_task`` writes to."""

    def fork_session(self, request: ForkSessionRequest) -> AsyncIterator[Event]:
        """Create a session fork and stream fork events."""

    def _fork_session_from_runtime_context(
        self,
        request: ForkSessionRequest,
        *,
        source_session_id: str,
    ) -> AsyncIterator[Event]:
        """Fork the runtime-owned hook session with positive source provenance."""

    async def dispatch(self, request: DispatchRequest) -> DispatchHandle:
        """Submit work for an existing session."""

    def dispatch_inline(self, request: DispatchRequest) -> AsyncIterator[Event]:
        """Run dispatched work inline and stream events."""

    async def create_task(self, request: TaskCreate) -> Task:
        """Create a durable task."""

    async def emit_hook_event(
        self,
        *,
        session_id: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> Event:
        """Emit a caller-owned custom event outside ``custom.cayu.*``."""


class _HookTasks:
    """What ``create_task_once`` needs, with creation through the runtime's own checks."""

    def __init__(self, runtime: RuntimeHookRuntime, store: TaskStore) -> None:
        self.create_task = runtime.create_task
        self.load_task = store.load_task
        self.load_task_retry_key = store.load_task_retry_key


class _HookActionContext:
    def __init__(
        self,
        *,
        runtime: RuntimeHookRuntime,
        hook_name: str,
        phase: RuntimeHookPhase,
        session: Session,
        publication_actions_allowed: bool = True,
        execution_profile: ExecutionProfileIdentity | None = None,
    ) -> None:
        self._runtime = runtime
        self._hook_name = require_durable_clean_nonblank(hook_name, "hook_name")
        self._phase = phase
        self._session = session.model_copy(deep=True)
        self._actions: list[dict[str, Any]] = []
        self._publication_actions_allowed = publication_actions_allowed
        self._execution_profile = execution_profile

    @property
    def hook_name(self) -> str:
        return self._hook_name

    @property
    def phase(self) -> RuntimeHookPhase:
        return self._phase

    @property
    def session(self) -> Session:
        return self._session.model_copy(deep=True)

    @property
    def execution_profile(self) -> ExecutionProfileIdentity | None:
        """Return the exact immutable profile resolved for this invocation."""

        return self._execution_profile

    @property
    def actions(self) -> list[dict[str, Any]]:
        return copy_json_value(self._actions, "actions")

    def _require_publication_actions_allowed(self) -> None:
        if not self._publication_actions_allowed:
            raise RuntimeError(
                "Hook publication actions are unavailable for this private tool-argument boundary."
            )

    async def fork_session(self, request: ForkSessionRequest) -> list[Event]:
        self._require_publication_actions_allowed()
        request = copy_fork_session_request(request)
        stream = (
            self._runtime._fork_session_from_runtime_context(
                request,
                source_session_id=self._session.id,
            )
            if request.source_session_id == self._session.id
            else self._runtime.fork_session(request)
        )
        events = [event async for event in stream]
        child_session_id = events[-1].session_id if events else request.session_id
        self._record_action(
            "fork_session",
            {
                "source_session_id": request.source_session_id,
                "session_id": child_session_id,
                "events": len(events),
            },
        )
        return [copy_event(event) for event in events]

    async def dispatch(self, request: DispatchRequest) -> DispatchHandle:
        self._require_publication_actions_allowed()
        handle = await self._runtime.dispatch(request)
        self._record_action(
            "dispatch",
            {
                "dispatch_id": handle.dispatch_id,
                "session_id": handle.session_id,
                "task_id": handle.task_id,
                "backend": handle.backend,
                "status": handle.status.value,
            },
        )
        return copy_dispatch_handle(handle)

    async def dispatch_inline(self, request: DispatchRequest) -> list[Event]:
        self._require_publication_actions_allowed()
        events = [event async for event in self._runtime.dispatch_inline(request)]
        self._record_action(
            "dispatch_inline",
            {
                "dispatch_id": request.dispatch_id,
                "session_id": request.session_id,
                "task_id": request.task_id,
                "events": len(events),
            },
        )
        return [copy_event(event) for event in events]

    async def create_task(self, request: TaskCreate) -> Task:
        self._require_publication_actions_allowed()
        task = await self._runtime.create_task(request)
        self._record_action(
            "create_task",
            {
                "task_id": task.id,
                "type": task.type,
                "session_id": task.session_id,
                "assigned_agent_name": task.assigned_agent_name,
            },
        )
        return copy_task(task)

    async def create_task_once(self, request: TaskCreate, *, attempts: int = 1) -> TaskOnce:
        """Queue ``request`` unless its ``retry_key`` already has a task; return the task.

        ``cayu.tasks.create_task_once`` for a hook: a second call of the hook with the same
        key gets the first task back instead of an error.
        """

        self._require_publication_actions_allowed()
        store = self._runtime.task_store
        if store is None:
            raise RuntimeError("task_store is required to create tasks.")
        once = await create_task_once(
            cast("TaskStore", _HookTasks(self._runtime, store)), request, attempts=attempts
        )
        task = once.task
        self._record_action(
            "create_task_once",
            {
                "task_id": None if task is None else task.id,
                "type": request.type if task is None else task.type,
                "created": once.created,
            },
        )
        return once

    async def emit_custom_event(
        self,
        event_type: str,
        *,
        session_id: str | None = None,
        payload: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> Event:
        """Store a custom event.

        With an ``idempotency_key``, a second call with the same key, type and session
        stores nothing and returns the first event, whatever its payload.
        """

        self._require_publication_actions_allowed()
        event_type = validate_public_custom_event_type(event_type)
        emitted = await self._runtime.emit_hook_event(
            session_id=session_id or self._session.id,
            event_type=event_type,
            payload=payload,
            idempotency_key=idempotency_key,
        )
        self._record_action(
            "emit_custom_event",
            {
                "event_id": emitted.id,
                "event_type": str(emitted.type),
                "session_id": emitted.session_id,
            },
        )
        return copy_event(emitted)

    def _record_action(self, action_type: str, payload: dict[str, Any]) -> None:
        self._actions.append(
            {
                "type": action_type,
                "payload": copy_json_value(payload, "payload"),
            }
        )


class RuntimeHookContext(_HookActionContext):
    def __init__(
        self,
        *,
        runtime: RuntimeHookRuntime,
        hook_name: str,
        phase: RuntimeHookPhase,
        session: Session,
        terminal_event: Event,
        execution_profile: ExecutionProfileIdentity | None = None,
    ) -> None:
        super().__init__(
            runtime=runtime,
            hook_name=hook_name,
            phase=phase,
            session=session,
            execution_profile=execution_profile,
        )
        self._terminal_event = copy_event(terminal_event)

    @property
    def terminal_event(self) -> Event:
        return copy_event(self._terminal_event)


class ToolCallHookContext(_HookActionContext):
    def __init__(
        self,
        *,
        runtime: RuntimeHookRuntime,
        hook_name: str,
        phase: RuntimeHookPhase,
        session: Session,
        tool_event: Event,
        tool_name: str,
        tool_call_id: str,
        arguments: dict[str, Any],
        result: ToolResult,
        task_id: str | None,
        publication_actions_allowed: bool = True,
        execution_profile: ExecutionProfileIdentity | None = None,
    ) -> None:
        super().__init__(
            runtime=runtime,
            hook_name=hook_name,
            phase=phase,
            session=session,
            publication_actions_allowed=publication_actions_allowed,
            execution_profile=execution_profile,
        )
        self._tool_event = copy_event(tool_event)
        self._tool_name = require_clean_nonblank(tool_name, "tool_name")
        self._tool_call_id = require_clean_nonblank(tool_call_id, "tool_call_id")
        self._arguments = copy_durable_json_object(arguments, "arguments")
        self._result = _copy_tool_result(result)
        self._task_id = require_clean_nonblank(task_id, "task_id") if task_id is not None else None

    @property
    def tool_event(self) -> Event:
        return copy_event(self._tool_event)

    @property
    def tool_name(self) -> str:
        return self._tool_name

    @property
    def tool_call_id(self) -> str:
        return self._tool_call_id

    @property
    def arguments(self) -> dict[str, Any]:
        return copy_durable_json_object(self._arguments, "arguments")

    @property
    def result(self) -> ToolResult:
        return _copy_tool_result(self._result)

    @property
    def task_id(self) -> str | None:
        return self._task_id


class BeforeToolCallHookContext(_HookActionContext):
    """The `before_tool_call` view of a call: identity + arguments, no result yet.

    Distinct from `ToolCallHookContext` because before execution there is no result or result
    event. `arguments` is a read-only copy; mutating it is a no-op — a before-hook changes the
    call only by returning a `BeforeToolCallDecision`. Arguments satisfy the portable durable
    JSON contract before the hook can observe them.
    """

    def __init__(
        self,
        *,
        runtime: RuntimeHookRuntime,
        hook_name: str,
        phase: RuntimeHookPhase,
        session: Session,
        tool_name: str,
        tool_call_id: str,
        arguments: dict[str, Any],
        task_id: str | None,
        publication_actions_allowed: bool = True,
        execution_profile: ExecutionProfileIdentity | None = None,
    ) -> None:
        super().__init__(
            runtime=runtime,
            hook_name=hook_name,
            phase=phase,
            session=session,
            publication_actions_allowed=publication_actions_allowed,
            execution_profile=execution_profile,
        )
        self._tool_name = require_clean_nonblank(tool_name, "tool_name")
        self._tool_call_id = require_clean_nonblank(tool_call_id, "tool_call_id")
        self._arguments = copy_durable_json_object(arguments, "arguments")
        self._task_id = require_clean_nonblank(task_id, "task_id") if task_id is not None else None

    @property
    def tool_name(self) -> str:
        return self._tool_name

    @property
    def tool_call_id(self) -> str:
        return self._tool_call_id

    @property
    def arguments(self) -> dict[str, Any]:
        return copy_durable_json_object(self._arguments, "arguments")

    @property
    def task_id(self) -> str | None:
        return self._task_id


class BeforeToolCallDecision(BaseModel):
    """A `before_tool_call` hook's instruction for the call it just inspected.

    ``proceed`` runs the tool unchanged; ``proceed_modified`` runs it with ``modified_arguments``;
    ``short_circuit`` skips the tool and uses ``synthetic_result``; ``block`` skips the tool and
    returns an error result carrying ``block_reason``. Returning ``None`` from the hook equals
    ``proceed``. Modified arguments are validated and copied as portable durable JSON at
    construction.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    action: Literal["proceed", "proceed_modified", "short_circuit", "block"]
    modified_arguments: dict[str, Any] | None = None
    synthetic_result: ToolResult | None = None
    block_reason: str | None = None

    @field_validator("synthetic_result")
    @classmethod
    def _copy_synthetic_result(cls, value: ToolResult | None) -> ToolResult | None:
        return None if value is None else _copy_tool_result(value)

    @field_validator("modified_arguments", mode="before")
    @classmethod
    def _copy_modified_arguments(cls, value: Any) -> dict[str, Any] | None:
        return None if value is None else copy_durable_json_object(value, "modified_arguments")

    @model_validator(mode="after")
    def _check_payload(self) -> BeforeToolCallDecision:
        if self.action == "proceed_modified" and self.modified_arguments is None:
            raise ValueError("proceed_modified requires modified_arguments.")
        if self.action == "short_circuit" and self.synthetic_result is None:
            raise ValueError("short_circuit requires synthetic_result.")
        if self.action == "block" and not (self.block_reason and self.block_reason.strip()):
            raise ValueError("block requires a non-blank block_reason.")
        if self.action != "proceed_modified" and self.modified_arguments is not None:
            raise ValueError("modified_arguments is only valid with proceed_modified.")
        if self.action != "short_circuit" and self.synthetic_result is not None:
            raise ValueError("synthetic_result is only valid with short_circuit.")
        if self.action != "block" and self.block_reason is not None:
            raise ValueError("block_reason is only valid with block.")
        return self


class AfterToolCallDecision(BaseModel):
    """An `after_tool_call` hook's instruction for the result it just inspected.

    ``pass_through`` leaves the result unchanged; ``modify`` replaces it with ``modified_result``
    before the result enters the transcript. Returning ``None`` from the hook equals ``pass_through``.
    """

    model_config = ConfigDict(extra="forbid")

    action: Literal["pass_through", "modify"]
    modified_result: ToolResult | None = None

    @field_validator("modified_result")
    @classmethod
    def _copy_modified_result(cls, value: ToolResult | None) -> ToolResult | None:
        return None if value is None else _copy_tool_result(value)

    @model_validator(mode="after")
    def _check_payload(self) -> AfterToolCallDecision:
        if self.action == "modify" and self.modified_result is None:
            raise ValueError("modify requires modified_result.")
        if self.action == "pass_through" and self.modified_result is not None:
            raise ValueError("pass_through must not carry modified_result.")
        return self


class RuntimeHook:
    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity | None:
        """Return a stable application declaration, or ``None`` when non-portable."""

        return None

    @property
    def name(self) -> str:
        return type(self).__name__

    async def after_session_completed(self, context: RuntimeHookContext) -> None:
        """Run after a session reaches completed state."""

    async def after_session_failed(self, context: RuntimeHookContext) -> None:
        """Run after a session reaches failed state."""

    async def after_session_interrupted(self, context: RuntimeHookContext) -> None:
        """Run after a session reaches interrupted state."""

    async def before_tool_call(
        self, context: BeforeToolCallHookContext
    ) -> BeforeToolCallDecision | None:
        """Run after policy authorization, before the tool executes.

        Return ``None`` to proceed unchanged, or a `BeforeToolCallDecision` to modify the
        arguments, short-circuit with a synthetic result, or block the call.
        """
        return None

    async def after_tool_call(self, context: ToolCallHookContext) -> AfterToolCallDecision | None:
        """Run after the tool executes, before its result enters the transcript.

        Return ``None`` to pass the result through unchanged, or an `AfterToolCallDecision` to
        replace it.

        After a crash it can be called again for the same call. Build the key of anything else
        the hook does from ``context.tool_event.payload["idempotency_key"]``, which stays the
        same. ``context.tool_event.id`` changes when the call runs again.
        """
        return None


def _runtime_hook_supports_phase(
    *,
    hook: RuntimeHook,
    phase: RuntimeHookPhase,
) -> bool:
    """Return whether a hook overrides the method for ``phase``."""

    method_name = _runtime_hook_method_name(phase)
    hook_method = getattr(type(hook), method_name)
    default_method = getattr(RuntimeHook, method_name)
    return hook_method is not default_method


def _runtime_hook_event(
    *,
    event_type: EventType,
    hook_name: str,
    scope: str,
    phase: RuntimeHookPhase,
    session: Session,
    terminal_event: Event,
    agent_name: str,
    environment_name: str | None,
    payload: dict[str, Any],
) -> Event:
    """Build the canonical lifecycle event for one runtime-hook invocation."""

    event_payload = {
        "hook_name": require_durable_clean_nonblank(hook_name, "runtime_hook.name"),
        "scope": require_clean_nonblank(scope, "runtime_hook.scope"),
        "phase": phase.value,
        "terminal_event_id": terminal_event.id,
        "terminal_event_type": str(terminal_event.type),
        **copy_json_value(payload, "payload"),
    }
    event = Event(
        type=event_type,
        session_id=session.id,
        agent_name=require_clean_nonblank(agent_name, "agent_name"),
        environment_name=environment_name,
        payload=event_payload,
    )
    if event_id_is_runtime_generated(terminal_event):
        event = event_with_runtime_payload_authority(event, "terminal_event_id")
    return event


def _runtime_hook_method_name(phase: RuntimeHookPhase) -> str:
    if phase == RuntimeHookPhase.AFTER_SESSION_COMPLETED:
        return "after_session_completed"
    if phase == RuntimeHookPhase.AFTER_SESSION_FAILED:
        return "after_session_failed"
    if phase == RuntimeHookPhase.AFTER_SESSION_INTERRUPTED:
        return "after_session_interrupted"
    if phase == RuntimeHookPhase.BEFORE_TOOL_CALL:
        return "before_tool_call"
    if phase == RuntimeHookPhase.AFTER_TOOL_CALL:
        return "after_tool_call"
    raise ValueError(f"Unsupported runtime hook phase: {phase}")


def _copy_tool_result(result: ToolResult) -> ToolResult:
    if type(result) is not ToolResult:
        raise TypeError("Tool hook result requires a ToolResult.")
    return ToolResult(
        content=result.content,
        structured=copy_json_value(result.structured, "structured"),
        artifacts=copy_json_value(result.artifacts, "artifacts"),
        is_error=result.is_error,
        no_outside_content=result.no_outside_content,
    )
