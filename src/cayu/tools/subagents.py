from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Mapping
from datetime import UTC, datetime
from enum import StrEnum
from functools import partial
from hashlib import sha256
from math import isfinite
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from cayu._task_wait import await_shielded_task_outcome, unexpected_child_cancellation_error
from cayu._validation import (
    _RESERVED_LABEL_PREFIX,
    canonical_durable_json_bytes,
    copy_durable_metadata,
    copy_json_object,
    copy_json_value,
    require_clean_nonblank,
    require_nonblank,
    require_unicode_scalar_json,
    require_unicode_scalar_text,
)
from cayu.approvals.user_input import (
    PENDING_USER_INPUT_CHECKPOINT_KEY,
    user_input_lifecycle_authority_from_checkpoint,
)
from cayu.approvals.wakes import (
    WAKE_SCHEDULED_INTERRUPTION_TYPE,
    pending_session_wake_from_checkpoint,
)
from cayu.budgets.base import copy_request_budget_limits
from cayu.budgets.run_limits import RunLimits, copy_run_limits
from cayu.configuration import DEFAULT_MAX_STEPS, MAX_STEPS
from cayu.events import Event, EventType
from cayu.messages import Message, MessageRole, TextPart
from cayu.runtime._child_session_identity import (
    ChildSessionKind,
    ChildSessionRecoveryMatcher,
    generate_child_session_id,
)
from cayu.runtime._durable_subagents import (
    DurableSubagentSubmissionIntent,
    durable_subagent_submission_committed_during_cancellation,
    durable_subagent_submission_from_checkpoint,
    durable_subagent_submission_receipt_from_checkpoint,
    durable_subagent_submission_seed_from_checkpoint,
    durable_subagent_submission_unsettled_during_cancellation,
    is_durable_subagent_preparation_rejected,
    is_durable_subagent_submission_unsettled,
    require_durable_subagent_intent_matches_seed,
    require_durable_subagent_receipt_matches_intent,
    require_durable_subagent_receipt_matches_seed,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions._execution_profile_checkpoint import (
    execution_profile_from_session_metadata,
)
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.invocation import (
    SessionExecutionSource,
    SessionInvocation,
    TaskExecutionSource,
    inherited_session_invocation,
)
from cayu.sessions.pending_actions import woken_round_awaits_manual_recovery
from cayu.sessions.queries import SessionOrder, SessionQuery
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.requests import (
    InterruptSessionRequest,
    RunRequest,
    run_request_with_runtime_generated_authority,
    run_request_with_runtime_invocation,
)
from cayu.sessions.store import SessionStore
from cayu.sessions.transcript_queries import TranscriptQuery
from cayu.tasks.records import Task, TaskStatus
from cayu.tasks.store import TaskStore
from cayu.tools._errors import structured_invalid_arguments, tool_argument_validation
from cayu.tools._redaction import (
    InvocationRedactorSnapshot,
    active_secret_redactor_snapshot,
    record_ambiguous_secret_output,
)
from cayu.tools._terminal_bounds import (
    DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES,
    bounded_terminal_result,
    json_payload_bytes,
    prefix_within_json_bytes,
    tool_result_fits,
    tool_terminal_payload_bound,
)
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.display import ToolDisplay
from cayu.tools.policy import metadata_with_taint_labels, taint_labels_from_metadata
from cayu.vaults import SecretRedactor

if TYPE_CHECKING:
    from cayu.tasks.dispatch import DispatchHandle

logger = logging.getLogger(__name__)

DEFAULT_SUBAGENT_RESULT_MAX_CHARS = 12_000
MAX_SUBAGENT_RESULT_MAX_CHARS = 200_000
DEFAULT_SUBAGENT_RESULT_WAIT_TIMEOUT_S = 30.0
MAX_SUBAGENT_RESULT_WAIT_TIMEOUT_S = 600.0
# subagent_result all=true keeps this much of its bound for the header, the
# continuation notice and the ids of children it did not return.
_ALL_RESULTS_RESERVED_BYTES = 32 * 1024
_MAX_LISTED_REMAINING_CHILDREN = 100
_MAX_OFFSET = 1_000_000
SUBAGENT_CANCEL_CLEANUP_TIMEOUT_S = 10.0
# Poll for terminal status with exponential backoff instead of a fixed tight
# interval: a background subagent may run for many seconds, and reloading every
# child every 50ms wastes store round-trips. Start responsive, then back off.
SUBAGENT_RESULT_POLL_MIN_INTERVAL_S = 0.05
SUBAGENT_RESULT_POLL_MAX_INTERVAL_S = 1.0
# Page size for enumerating a parent's background children. ``SessionQuery.limit``
# caps at 1000; we keyset-paginate rather than truncate at a single page.
_SUBAGENT_CHILD_LIST_PAGE_SIZE = 1000
_SUBAGENT_TERMINAL_STATUSES = {
    SessionStatus.COMPLETED,
    SessionStatus.FAILED,
    SessionStatus.INTERRUPTED,
}
BACKGROUND_SUBAGENT_FAILURE_ARTIFACT_TYPE = "cayu.subagent_background_failure.v1"
_MAX_BACKGROUND_FAILURE_RECORDS = 1000


def _wall_clock() -> datetime:
    return datetime.now(UTC)


def _runtime_clock(ctx: ToolContext) -> Callable[[], datetime]:
    """The application's clock in a tool call; the wall clock outside the runtime."""

    return lambda: ctx._runtime_now() or datetime.now(UTC)


class BackgroundSubagentTaskRegistry:
    """Strong-reference registry for background subagent drain tasks.

    ``asyncio`` only keeps weak references to running tasks, so background
    subagent drains must be pinned here until they finish or the parent is
    torn down (``cancel_parent``). Drain failures are logged and recorded so
    ``subagent_result`` can report them instead of the error being silently
    swallowed.
    """

    def __init__(self) -> None:
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._children_by_parent: dict[str, set[str]] = {}
        self._failures: dict[str, dict[str, Any]] = {}

    def register(
        self,
        task: asyncio.Task[None],
        *,
        parent_session_id: str,
        child_session_id: str,
    ) -> None:
        parent_session_id = require_clean_nonblank(parent_session_id, "parent_session_id")
        child_session_id = require_clean_nonblank(child_session_id, "child_session_id")
        if not isinstance(task, asyncio.Task):
            raise TypeError("Background subagent registry requires an asyncio.Task.")
        if child_session_id in self._tasks:
            raise ValueError(f"Background subagent task already registered: {child_session_id}")
        self._tasks[child_session_id] = task
        self._children_by_parent.setdefault(parent_session_id, set()).add(child_session_id)
        task.add_done_callback(
            partial(
                self._finalize_task,
                parent_session_id=parent_session_id,
                child_session_id=child_session_id,
            )
        )

    def active_tasks(self, parent_session_id: str) -> tuple[asyncio.Task[None], ...]:
        child_ids = self._children_by_parent.get(parent_session_id, set())
        return tuple(
            self._tasks[child_id] for child_id in sorted(child_ids) if child_id in self._tasks
        )

    def failure(self, child_session_id: str) -> dict[str, Any] | None:
        record = self._failures.get(child_session_id)
        if record is None:
            return None
        return copy_json_value(record, "background_failure")

    async def drain(self, *, timeout_s: float = 10.0) -> bool:
        """Observe registry-wide stream settlement without cancelling children.

        Callers must first stop external dispatch. This does not seal the registry
        or prove remote-effect/environment cleanup; Runtime cleanup drains still
        apply after streams settle. A timeout or cancelled waiter retains owners
        for a later call. Failed streams count as settled, not successful.
        """
        if type(timeout_s) not in {int, float} or not isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be a finite positive number.")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        while True:
            tasks = tuple(task for task in self._tasks.values() if not task.done())
            if not tasks:
                return True
            remaining = deadline - loop.time()
            if remaining <= 0:
                return False
            # Unlike wait_for/gather cancellation, wait never cancels children.
            # Refresh afterward: a finishing child may have registered more work.
            await asyncio.wait(tasks, timeout=remaining)

    async def cancel_parent(self, parent_session_id: str) -> None:
        """Cancel and drain every background subagent task for a parent session."""
        tasks = self.active_tasks(parent_session_id)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _finalize_task(
        self,
        task: asyncio.Task[None],
        *,
        parent_session_id: str,
        child_session_id: str,
    ) -> None:
        self._tasks.pop(child_session_id, None)
        children = self._children_by_parent.get(parent_session_id)
        if children is not None:
            children.discard(child_session_id)
            if not children:
                self._children_by_parent.pop(parent_session_id, None)
        if task.cancelled():
            return
        error = task.exception()
        if error is None:
            return
        self._failures[child_session_id] = {
            "type": BACKGROUND_SUBAGENT_FAILURE_ARTIFACT_TYPE,
            "parent_session_id": parent_session_id,
            "child_session_id": child_session_id,
            "error": str(error),
            "error_type": type(error).__name__,
        }
        while len(self._failures) > _MAX_BACKGROUND_FAILURE_RECORDS:
            del self._failures[next(iter(self._failures))]
        logger.error(
            "Background subagent %s (parent %s) failed while draining runtime events.",
            child_session_id,
            parent_session_id,
            exc_info=error,
        )


_default_background_registry = BackgroundSubagentTaskRegistry()


def default_background_subagent_registry() -> BackgroundSubagentTaskRegistry:
    """Shared registry used when subagent tools are not given an explicit one."""
    return _default_background_registry


class _SubagentCancelledError(asyncio.CancelledError):
    """Cancelled subagent execution with optional cleanup diagnostics."""

    def __init__(
        self,
        message: str = "Subagent execution was cancelled.",
        *,
        artifacts: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.artifacts = copy_json_value([] if artifacts is None else artifacts, "artifacts")


class SubagentContextMode(StrEnum):
    TASK_ONLY = "task_only"


class SubagentExecutionMode(StrEnum):
    FOREGROUND = "foreground"
    BACKGROUND = "background"
    DURABLE = "durable"


class SubagentSpec(BaseModel):
    """Model-facing subagent target backed by a Cayu agent registration.

    ``environment_name`` selects the registered environment the child runs in.
    ``None`` inherits the parent's environment. Point it at an environment
    factory to give every spawned child its own allocation: the factory is
    called with the child's session id and reconnects the same allocation
    when the child is recovered.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    agent_name: str
    description: str = ""
    context_mode: SubagentContextMode = SubagentContextMode.TASK_ONLY
    mode: SubagentExecutionMode = SubagentExecutionMode.FOREGROUND
    environment_name: str | None = None
    max_steps: StrictInt | None = Field(default=DEFAULT_MAX_STEPS, ge=1, le=MAX_STEPS)
    result_max_chars: StrictInt = Field(
        default=DEFAULT_SUBAGENT_RESULT_MAX_CHARS,
        ge=1,
        le=MAX_SUBAGENT_RESULT_MAX_CHARS,
    )
    limits: RunLimits = Field(default_factory=RunLimits)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("agent_name")
    @classmethod
    def validate_agent_name(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("environment_name")
    @classmethod
    def validate_environment_name(cls, value: str | None, info) -> str | None:
        if value is None:
            return value
        return require_clean_nonblank(value, info.field_name)

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str, info) -> str:
        if value == "":
            return value
        return require_nonblank(value, info.field_name)

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return copy_durable_metadata(value, "metadata")

    @field_validator("limits")
    @classmethod
    def copy_limits(cls, value: RunLimits) -> RunLimits:
        return copy_run_limits(value)


class SubagentRuntime(Protocol):
    def run(self, request: RunRequest) -> AsyncIterator[Event]:
        """Run a child Cayu session and stream its events."""

    def interrupt_session(self, request: InterruptSessionRequest) -> AsyncIterator[Event]:
        """Interrupt a child Cayu session and stream interruption events."""

    async def _submit_durable_subagent(
        self,
        *,
        context: ToolContext,
        request: RunRequest,
        agent_alias: str,
        tool_name: str,
        spawn_fingerprint: str,
        effective_arguments: dict[str, Any],
    ) -> DispatchHandle:
        """Persist one prepared child and task-backed execution handoff."""

    async def _reconcile_durable_subagent(
        self,
        *,
        parent_session: Session,
        tool_name: str,
        tool_round_id: str,
        tool_call_id: str,
        idempotency_key: str,
        effective_arguments: dict[str, Any],
    ) -> Session | ToolResult | None:
        """Finish or reject one marker-backed submission during parent recovery."""


class SubagentTool(Tool, ChildSessionRecoveryMatcher):
    """Model-facing delegation tool backed by normal Cayu child sessions."""

    def __init__(
        self,
        runtime: SubagentRuntime,
        *,
        agents: Mapping[str, SubagentSpec | str],
        name: str = "subagent",
        description: str | None = None,
        background_registry: BackgroundSubagentTaskRegistry | None = None,
        session_store: SessionStore | None = None,
        execution_profile_identity: ExecutionProfileBehaviorIdentity | None = None,
        max_terminal_payload_bytes: int | None = None,
    ) -> None:
        if background_registry is not None and not isinstance(
            background_registry, BackgroundSubagentTaskRegistry
        ):
            raise TypeError("background_registry must be a BackgroundSubagentTaskRegistry.")
        if session_store is not None and not isinstance(session_store, SessionStore):
            raise TypeError("session_store must be a SessionStore.")
        self._runtime = runtime
        runtime_session_store = getattr(runtime, "session_store", None)
        self._session_store = (
            session_store
            if session_store is not None
            else (
                runtime_session_store if isinstance(runtime_session_store, SessionStore) else None
            )
        )
        self._background_registry = (
            background_registry
            if background_registry is not None
            else default_background_subagent_registry()
        )
        self._agents = _copy_subagent_specs(agents)
        aliases = sorted(self._agents)
        if not aliases:
            raise ValueError("SubagentTool requires at least one subagent.")
        tool_description = description or _subagent_tool_description(self._agents)
        super().__init__(
            ToolSpec(
                display=ToolDisplay(verb="Started", noun="subagent"),
                name=require_clean_nonblank(name, "name"),
                # Spawns nested sessions; never overlaps other tools in a round.
                parallel_safe=False,
                effect=ToolEffect.EXTERNAL,
                description=tool_description,
                execution_profile_identity=execution_profile_identity,
                max_terminal_payload_bytes=_subagent_terminal_payload_bound(
                    max_terminal_payload_bytes, self._agents
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "agent": {
                            "type": "string",
                            "enum": aliases,
                            "description": "Subagent to run.",
                        },
                        "task": {
                            "type": "string",
                            "description": "Delegated task for the subagent.",
                        },
                        "metadata": {
                            "type": "object",
                            "description": "Optional JSON metadata for the child session.",
                            "additionalProperties": True,
                        },
                    },
                    "required": ["agent", "task"],
                    "additionalProperties": False,
                },
            )
        )

    @property
    def background_task_registry(self) -> BackgroundSubagentTaskRegistry:
        """Existing process-local owner; default registries may span applications."""
        return self._background_registry

    @bounded_terminal_result
    @structured_invalid_arguments
    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        with tool_argument_validation():
            agent_alias, task, metadata = _subagent_arguments(args)
        spec = self._agents.get(agent_alias)
        if spec is None:
            return ToolResult(
                content=f"Unknown subagent: {agent_alias}",
                structured={
                    "agent": agent_alias,
                    "available_agents": sorted(self._agents),
                },
                is_error=True,
            )
        if spec.context_mode != SubagentContextMode.TASK_ONLY:
            return ToolResult(
                content=f"Unsupported subagent context mode: {spec.context_mode.value}",
                structured={
                    "agent": agent_alias,
                    "context_mode": spec.context_mode.value,
                },
                is_error=True,
            )

        child_session_id = generate_child_session_id(
            kind=ChildSessionKind.SUBAGENT,
            parent_session_id=ctx.session_id,
            logical_spawn_id=ctx.idempotency_key,
        )
        causal_budget_id = ctx.causal_budget_id or ctx.session_id
        environment_name = _subagent_environment_name(spec, ctx.environment_name)
        child_metadata: dict[str, Any] = {
            **copy_durable_metadata(spec.metadata),
            **metadata,
            "subagent": {
                "agent": agent_alias,
                "agent_name": spec.agent_name,
                "context_mode": spec.context_mode.value,
                "mode": spec.mode.value,
                "parent_session_id": ctx.session_id,
                # Durable parent->child link recorded on the child row at spawn, so a parent that crashes
                # before its spawn tool call's TOOL_CALL_COMPLETED persists can still re-attach the child
                # during recovery instead of resolving it as unknown. Recovery matches on idempotency_key
                # (encodes session+tool_round+tool_call), which is round-scoped; tool_call_id is kept for
                # human/debug readability. Both come from the runtime-owned ToolContext.
                "tool_call_id": ctx.metadata.get("tool_call_id"),
                "idempotency_key": ctx.idempotency_key,
            },
        }
        spawn_fingerprint = _subagent_spawn_fingerprint(
            agent_alias=agent_alias,
            spec=spec,
            parent_session_id=ctx.session_id,
            causal_budget_id=causal_budget_id,
            environment_name=environment_name,
            task=task,
            metadata=child_metadata,
        )
        subagent_metadata = child_metadata["subagent"]
        if not isinstance(subagent_metadata, dict):  # pragma: no cover - construction invariant
            raise AssertionError("Subagent metadata must be an object.")
        subagent_metadata["spawn_fingerprint"] = spawn_fingerprint
        # Propagate the parent session's taint across the subagent boundary so the child's
        # TaintAwareToolPolicy gates protected tools it would otherwise run untainted. Merge with
        # any labels the child metadata already carries rather than clobbering them.
        parent_taint_labels = taint_labels_from_metadata(ctx.metadata)
        if parent_taint_labels:
            child_metadata = metadata_with_taint_labels(
                child_metadata,
                parent_taint_labels | taint_labels_from_metadata(child_metadata),
            )
        request = RunRequest(
            agent_name=spec.agent_name,
            session_id=child_session_id,
            parent_session_id=ctx.session_id,
            causal_budget_id=causal_budget_id,
            environment_name=environment_name,
            messages=[Message.text("user", task)],
            metadata=child_metadata,
            budget_limits=copy_request_budget_limits(ctx._causal_budget_limits_for_builtin()),
        )
        run_default_overrides: dict[str, object] = {}
        if "max_steps" in spec.model_fields_set:
            run_default_overrides["max_steps"] = spec.max_steps
        if "limits" in spec.model_fields_set:
            run_default_overrides["limits"] = spec.limits
        if run_default_overrides:
            request = request.model_copy(update=run_default_overrides)
        request = run_request_with_runtime_generated_authority(
            request,
            "session_id",
            "parent_session_id",
            "causal_budget_id",
        )
        request = run_request_with_runtime_invocation(
            request,
            source=SessionExecutionSource.SUBAGENT,
        )
        from cayu.runtime._child_session_identity import run_request_with_subagent_lineage

        request = run_request_with_subagent_lineage(request)
        structured = _subagent_result_payload(
            agent_alias=agent_alias,
            spec=spec,
            parent_session_id=ctx.session_id,
            child_session_id=child_session_id,
            causal_budget_id=causal_budget_id,
        )
        if spec.mode == SubagentExecutionMode.DURABLE:
            submission_task = asyncio.create_task(
                self._runtime._submit_durable_subagent(
                    context=ctx,
                    request=request,
                    agent_alias=agent_alias,
                    tool_name=self.spec.name,
                    spawn_fingerprint=spawn_fingerprint,
                    effective_arguments=args,
                )
            )
            try:
                submission = await await_shielded_task_outcome(submission_task)
            except Exception as exc:
                if is_durable_subagent_submission_unsettled(
                    exc,
                    parent_session_id=ctx.session_id,
                    tool_name=self.spec.name,
                    idempotency_key=ctx.idempotency_key,
                ):
                    raise
                failure = (
                    {
                        "error_type": "DurableSubagentPreparationRejected",
                        "failure_code": "preparation_rejected",
                    }
                    if is_durable_subagent_preparation_rejected(exc)
                    else {"error_type": type(exc).__name__}
                )
                return ToolResult(
                    content=f"Durable subagent {agent_alias} could not be submitted.",
                    structured={
                        **structured,
                        "status": "submission_failed",
                        **failure,
                    },
                    is_error=True,
                )
            if submission.cancellation is not None:
                if submission.error is None and submission.result is not None:
                    handle = submission.result
                    result = _durable_subagent_queued_result(
                        structured=structured,
                        agent_alias=agent_alias,
                        child_session_id=child_session_id,
                        handle=handle,
                    )
                    raise durable_subagent_submission_committed_during_cancellation(
                        result=result,
                        cancellation=submission.cancellation,
                        subsequent_cancellation=submission.subsequent_cancellation,
                        cancellation_requests_consumed=(submission.cancellation_requests_consumed),
                    ) from None
                current_task = asyncio.current_task()
                if submission.error is not None and is_durable_subagent_submission_unsettled(
                    submission.error,
                    parent_session_id=ctx.session_id,
                    tool_name=self.spec.name,
                    idempotency_key=ctx.idempotency_key,
                ):
                    raise durable_subagent_submission_unsettled_during_cancellation(
                        unsettled=submission.error,
                        cancellation=submission.cancellation,
                        subsequent_cancellation=submission.subsequent_cancellation,
                        cancellation_requests_consumed=(submission.cancellation_requests_consumed),
                    ) from None
                if current_task is not None:
                    for _ in range(submission.cancellation_requests_consumed):
                        current_task.cancel()
                if submission.error is not None:
                    raise submission.cancellation from submission.error
                raise submission.cancellation
            if submission.error is not None:
                if isinstance(submission.error, asyncio.CancelledError):
                    raise unexpected_child_cancellation_error(
                        submission.error,
                        operation="Durable subagent submission",
                    ) from submission.error
                if isinstance(submission.error, Exception):
                    if is_durable_subagent_submission_unsettled(
                        submission.error,
                        parent_session_id=ctx.session_id,
                        tool_name=self.spec.name,
                        idempotency_key=ctx.idempotency_key,
                    ):
                        raise submission.error
                    failure = (
                        {
                            "error_type": "DurableSubagentPreparationRejected",
                            "failure_code": "preparation_rejected",
                        }
                        if is_durable_subagent_preparation_rejected(submission.error)
                        else {"error_type": type(submission.error).__name__}
                    )
                    return ToolResult(
                        content=f"Durable subagent {agent_alias} could not be submitted.",
                        structured={
                            **structured,
                            "status": "submission_failed",
                            **failure,
                        },
                        is_error=True,
                    )
                raise submission.error
            handle = submission.result
            if handle is None:
                raise RuntimeError("Durable subagent submission returned no dispatch handle.")
            return _durable_subagent_queued_result(
                structured=structured,
                agent_alias=agent_alias,
                child_session_id=child_session_id,
                handle=handle,
            )
        existing_result = await self._existing_child_result(
            child_session_id=child_session_id,
            agent_alias=agent_alias,
            spec=spec,
            parent_session_id=ctx.session_id,
            causal_budget_id=causal_budget_id,
            environment_name=environment_name,
            spawn_fingerprint=spawn_fingerprint,
            structured=structured,
        )
        if existing_result is not None:
            return existing_result
        if spec.mode == SubagentExecutionMode.BACKGROUND:
            try:
                first_event = await _start_background_subagent(
                    self._runtime.run(request),
                    registry=self._background_registry,
                    parent_session_id=ctx.session_id,
                    child_session_id=child_session_id,
                )
            except Exception as exc:
                return ToolResult(
                    content=f"Subagent {agent_alias} could not be started: {exc}",
                    structured={
                        **structured,
                        "status": "start_failed",
                        "error": str(exc),
                        "error_type": type(exc).__name__,
                    },
                    is_error=True,
                )
            return ToolResult(
                content=(f"Subagent {agent_alias} started in background as {child_session_id}."),
                structured={
                    **structured,
                    "status": "started",
                    "first_event_type": str(first_event.type),
                    "events": 1,
                },
            )

        child_task = asyncio.create_task(
            _collect_subagent_result(
                self._runtime.run(request),
                max_chars=spec.result_max_chars,
            )
        )
        try:
            result = await asyncio.shield(child_task)
        except asyncio.CancelledError:
            # The delivered request must remain visible to the enclosing
            # runtime/timeout owner. Awaiting cleanup does not require uncancel;
            # its own timeout accounts only for the request it introduces.
            cleanup_error: Exception | None = None
            try:
                async with asyncio.timeout(SUBAGENT_CANCEL_CLEANUP_TIMEOUT_S):
                    await _interrupt_child_session(
                        runtime=self._runtime,
                        child_session_id=child_session_id,
                        child_task=child_task,
                    )
            except Exception as exc:
                cleanup_error = exc
            finally:
                # Backstop: the child collector must never outlive the tool
                # call, even when cleanup itself timed out or was cancelled.
                if not child_task.done():
                    child_task.cancel()
            if cleanup_error is not None:
                raise _SubagentCancelledError(
                    artifacts=[
                        {
                            "type": "cayu.subagent_cleanup_error.v1",
                            "child_session_id": child_session_id,
                            "error": str(cleanup_error),
                            "error_type": type(cleanup_error).__name__,
                        }
                    ]
                ) from cleanup_error
            raise
        if self._session_store is not None:
            # Live and reconstructed calls consume the same durable projection,
            # not a different answer assembled from process-local stream deltas.
            durable_result = await self._existing_child_result(
                child_session_id=child_session_id,
                agent_alias=agent_alias,
                spec=spec,
                parent_session_id=ctx.session_id,
                causal_budget_id=causal_budget_id,
                environment_name=environment_name,
                spawn_fingerprint=spawn_fingerprint,
                structured=structured,
            )
            if durable_result is None:
                raise RuntimeError("Foreground child disappeared before result projection.")
            return durable_result
        return _foreground_tool_result(result, agent_alias=agent_alias, structured=structured)

    async def _existing_child_result(
        self,
        *,
        child_session_id: str,
        agent_alias: str,
        spec: SubagentSpec,
        parent_session_id: str,
        causal_budget_id: str,
        environment_name: str | None,
        spawn_fingerprint: str,
        structured: dict[str, Any],
    ) -> ToolResult | None:
        session_store = self._session_store
        if session_store is None:
            return None
        child = await session_store.load(child_session_id)
        if child is None:
            return None
        parent = await session_store.load(parent_session_id)
        if not _matches_subagent_spawn(
            child,
            parent_invocation=None if parent is None else parent.invocation,
            agent_alias=agent_alias,
            spec=spec,
            parent_session_id=parent_session_id,
            causal_budget_id=causal_budget_id,
            environment_name=environment_name,
            spawn_fingerprint=spawn_fingerprint,
        ):
            return ToolResult(
                content=(
                    f"Subagent identity conflict for {child_session_id}; Cayu refused "
                    "to attach or overwrite the existing session."
                ),
                structured={
                    **structured,
                    "status": "identity_conflict",
                    "outcome_unknown": True,
                },
                is_error=True,
            )
        if child.status not in _SUBAGENT_TERMINAL_STATUSES:
            return ToolResult(
                content=(
                    f"Subagent {child_session_id} already exists with status "
                    f"{child.status.value}; Cayu refused to start a duplicate child."
                ),
                structured={
                    **structured,
                    "status": child.status.value,
                    "reused": True,
                    "outcome_unknown": True,
                },
                is_error=True,
            )
        if spec.mode is SubagentExecutionMode.FOREGROUND:
            return await self._foreground_result_from_child(
                child, agent_alias=agent_alias, spec=spec
            )
        summary = await _summarize_child_session(
            session_store,
            child,
            max_chars=spec.result_max_chars,
            background_failure=self._background_registry.failure(child_session_id),
        )
        summary = {**structured, **summary, "reused": True}
        return _tool_result_from_child_summary(summary)

    async def project_recoverable_child(self, child: Session) -> ToolResult | None:
        subagent = child.metadata.get("subagent")
        if type(subagent) is not dict or subagent.get("mode") != "foreground":
            return None
        agent_alias = subagent.get("agent")
        spec = self._agents.get(agent_alias) if type(agent_alias) is str else None
        if spec is None or spec.mode is not SubagentExecutionMode.FOREGROUND:
            raise RuntimeError("Foreground recovery has no matching registered specification.")
        if child.status not in _SUBAGENT_TERMINAL_STATUSES:
            # The pending-child lifecycle is handled separately from terminal
            # projection. Never manufacture a successful result for live work.
            return None
        # Outside run there is no invocation registry to redact with, so the
        # projection is fitted by omitting whole parts, never by cutting text.
        return _omit_to_fit_foreground_tool_result(
            await self._foreground_result_from_child(child, agent_alias=agent_alias, spec=spec),
            self.spec.max_terminal_payload_bytes,
        )

    async def _foreground_result_from_child(
        self, child: Session, *, agent_alias: str, spec: SubagentSpec
    ) -> ToolResult:
        store = self._session_store
        if store is None:
            raise RuntimeError("Foreground recovery requires a durable session store.")
        if child.parent_session_id is None:
            raise RuntimeError("Foreground child has no parent authority.")
        current = await store.load(child.id)
        if current != child:
            raise RuntimeError("Foreground child changed before result projection.")
        text, truncated = await _load_last_assistant_text(
            store, child.id, max_chars=spec.result_max_chars
        )
        summary = await store.summarize_events(child.id)
        outcome = await store.summarize_outcome(child.id)
        terminal = None if outcome.terminal_event is None else outcome.terminal_event.event
        expected = {
            SessionStatus.COMPLETED: EventType.SESSION_COMPLETED,
            SessionStatus.FAILED: EventType.SESSION_FAILED,
            SessionStatus.INTERRUPTED: EventType.SESSION_INTERRUPTED,
        }.get(child.status)
        if terminal is None or terminal.type != expected:
            raise RuntimeError("Foreground child lacks consistent terminal evidence.")
        if await store.load(child.id) != child:
            raise RuntimeError("Foreground child changed during result projection.")
        projected = _foreground_tool_result(
            _SubagentResult(
                text=text,
                text_truncated=truncated,
                event_count=summary.total_events,
                terminal=terminal,
            ),
            agent_alias=agent_alias,
            structured=_subagent_result_payload(
                agent_alias=agent_alias,
                spec=spec,
                parent_session_id=child.parent_session_id,
                child_session_id=child.id,
                causal_budget_id=child.causal_budget_id,
            ),
        )
        return projected

    def matches_recoverable_child(
        self,
        child: Session,
        *,
        parent_invocation: SessionInvocation,
        parent_session_id: str,
        causal_budget_id: str,
        environment_name: str | None,
        tool_call_id: str,
        idempotency_key: str,
        arguments: dict[str, Any],
        require_fingerprint: bool,
    ) -> bool:
        """Match a recovered child; ``environment_name`` is the parent's environment."""

        try:
            agent_alias, task, metadata = _subagent_arguments(arguments)
        except (TypeError, ValueError):
            return False
        spec = self._agents.get(agent_alias)
        if spec is None or spec.context_mode is not SubagentContextMode.TASK_ONLY:
            return False
        child_environment_name = _subagent_environment_name(spec, environment_name)
        child_metadata: dict[str, Any] = {
            **copy_durable_metadata(spec.metadata),
            **metadata,
            "subagent": {
                "agent": agent_alias,
                "agent_name": spec.agent_name,
                "context_mode": spec.context_mode.value,
                "mode": spec.mode.value,
                "parent_session_id": parent_session_id,
                "tool_call_id": tool_call_id,
                "idempotency_key": idempotency_key,
            },
        }
        expected_fingerprint = _subagent_spawn_fingerprint(
            agent_alias=agent_alias,
            spec=spec,
            parent_session_id=parent_session_id,
            causal_budget_id=causal_budget_id,
            environment_name=child_environment_name,
            task=task,
            metadata=child_metadata,
        )
        if not _matches_subagent_spawn(
            child,
            parent_invocation=parent_invocation,
            agent_alias=agent_alias,
            spec=spec,
            parent_session_id=parent_session_id,
            causal_budget_id=causal_budget_id,
            environment_name=child_environment_name,
            spawn_fingerprint=expected_fingerprint,
            require_fingerprint=require_fingerprint,
        ):
            return False
        subagent = child.metadata.get("subagent")
        return (
            isinstance(subagent, dict)
            and subagent.get("tool_call_id") == tool_call_id
            and subagent.get("idempotency_key") == idempotency_key
        )

    async def reconcile_recoverable_child(
        self,
        child: Session | None,
        *,
        parent_session: Session,
        tool_name: str,
        tool_round_id: str,
        tool_call_id: str,
        idempotency_key: str,
        arguments: dict[str, Any],
    ) -> Session | ToolResult | None:
        if not any(spec.mode is SubagentExecutionMode.DURABLE for spec in self._agents.values()):
            return child
        reconciled = await self._runtime._reconcile_durable_subagent(
            parent_session=parent_session,
            tool_name=tool_name,
            tool_round_id=tool_round_id,
            tool_call_id=tool_call_id,
            idempotency_key=idempotency_key,
            effective_arguments=arguments,
        )
        return child if reconciled is None else reconciled

    def recoverable_child_environment_name(
        self,
        *,
        arguments: dict[str, Any],
        parent_environment_name: str | None,
    ) -> str | None:
        try:
            agent_alias, _task, _metadata = _subagent_arguments(arguments)
        except (TypeError, ValueError):
            return parent_environment_name
        spec = self._agents.get(agent_alias)
        if spec is None:
            return parent_environment_name
        return _subagent_environment_name(spec, parent_environment_name)

    def matches_recoverable_submission(
        self,
        *,
        parent_session: Session,
        tool_name: str,
        tool_round_id: str,
        tool_call_id: str,
        idempotency_key: str,
        arguments: dict[str, Any],
        spawn_fingerprint: str,
    ) -> bool:
        del tool_round_id
        if tool_name != self.spec.name:
            return False
        try:
            agent_alias, task, metadata = _subagent_arguments(arguments)
        except (TypeError, ValueError):
            return False
        spec = self._agents.get(agent_alias)
        if spec is None or spec.mode is not SubagentExecutionMode.DURABLE:
            return False
        child_metadata: dict[str, Any] = {
            **copy_durable_metadata(spec.metadata),
            **metadata,
            "subagent": {
                "agent": agent_alias,
                "agent_name": spec.agent_name,
                "context_mode": spec.context_mode.value,
                "mode": spec.mode.value,
                "parent_session_id": parent_session.id,
                "tool_call_id": tool_call_id,
                "idempotency_key": idempotency_key,
            },
        }
        return spawn_fingerprint == _subagent_spawn_fingerprint(
            agent_alias=agent_alias,
            spec=spec,
            parent_session_id=parent_session.id,
            causal_budget_id=parent_session.causal_budget_id,
            environment_name=_subagent_environment_name(spec, parent_session.environment_name),
            task=task,
            metadata=child_metadata,
        )


class SubagentResultTool(Tool):
    """Fetch or wait for asynchronous subagent results from durable child sessions."""

    def __init__(
        self,
        session_store: SessionStore,
        *,
        name: str = "subagent_result",
        description: str | None = None,
        default_timeout_s: float = DEFAULT_SUBAGENT_RESULT_WAIT_TIMEOUT_S,
        background_registry: BackgroundSubagentTaskRegistry | None = None,
        task_store: TaskStore | None = None,
        execution_profile_identity: ExecutionProfileBehaviorIdentity | None = None,
        max_terminal_payload_bytes: int | None = None,
    ) -> None:
        if not isinstance(session_store, SessionStore):
            raise TypeError("SubagentResultTool requires a SessionStore.")
        if task_store is not None and not isinstance(task_store, TaskStore):
            raise TypeError("task_store must be a TaskStore.")
        if background_registry is not None and not isinstance(
            background_registry, BackgroundSubagentTaskRegistry
        ):
            raise TypeError("background_registry must be a BackgroundSubagentTaskRegistry.")
        if not isinstance(default_timeout_s, int | float) or isinstance(default_timeout_s, bool):
            raise TypeError("default_timeout_s must be a number.")
        if default_timeout_s < 0 or default_timeout_s > MAX_SUBAGENT_RESULT_WAIT_TIMEOUT_S:
            raise ValueError(
                "default_timeout_s must be between 0 and "
                f"{MAX_SUBAGENT_RESULT_WAIT_TIMEOUT_S:g} seconds."
            )
        self._session_store = session_store
        self._task_store = task_store
        self._background_registry = (
            background_registry
            if background_registry is not None
            else default_background_subagent_registry()
        )
        self._default_timeout_s = float(default_timeout_s)
        super().__init__(
            ToolSpec(
                display=ToolDisplay(verb="Read subagent results"),
                name=require_clean_nonblank(name, "name"),
                effect=ToolEffect.NONE,
                description=description
                or (
                    "Fetch results from background or durable Cayu subagents. Use "
                    "child_session_id for one child, or all=true to wait for every "
                    "asynchronous subagent started by the current session. When all=true "
                    "returns only some children, call again with offset=next_offset."
                ),
                execution_profile_identity=execution_profile_identity,
                max_terminal_payload_bytes=tool_terminal_payload_bound(
                    max_terminal_payload_bytes,
                    default=DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES,
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "child_session_id": {
                            "type": "string",
                            "description": "Asynchronous child session id returned by subagent.",
                        },
                        "all": {
                            "type": "boolean",
                            "description": "When true, fetch all asynchronous subagents for this session.",
                            "default": False,
                        },
                        "offset": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": _MAX_OFFSET,
                            "description": (
                                "With all=true, skip this many asynchronous subagents, in the "
                                "order they started. Use next_offset from the previous result."
                            ),
                            "default": 0,
                        },
                        "wait": {
                            "type": "boolean",
                            "description": "Wait until requested subagent work reaches a terminal status.",
                            "default": True,
                        },
                        "timeout_s": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": MAX_SUBAGENT_RESULT_WAIT_TIMEOUT_S,
                            "description": "Maximum wait time in seconds.",
                            "default": self._default_timeout_s,
                        },
                        "max_chars": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": MAX_SUBAGENT_RESULT_MAX_CHARS,
                            "description": "Maximum assistant-result characters per child.",
                            "default": DEFAULT_SUBAGENT_RESULT_MAX_CHARS,
                        },
                    },
                    "additionalProperties": False,
                },
            )
        )

    @bounded_terminal_result
    @structured_invalid_arguments
    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        with tool_argument_validation():
            all_children = _bool_argument(args, "all", default=False)
            wait = _bool_argument(args, "wait", default=True)
            timeout_s = _timeout_argument(
                args,
                "timeout_s",
                default=self._default_timeout_s,
            )
            max_chars = _int_argument(
                args,
                "max_chars",
                default=DEFAULT_SUBAGENT_RESULT_MAX_CHARS,
                minimum=1,
                maximum=MAX_SUBAGENT_RESULT_MAX_CHARS,
            )
            offset = _int_argument(args, "offset", default=0, minimum=0, maximum=_MAX_OFFSET)
            child_session_id = args.get("child_session_id")
            if all_children:
                if child_session_id is not None:
                    raise ValueError("Use either child_session_id or all=true, not both.")
            elif offset:
                raise ValueError("offset is only valid with all=true.")
            else:
                if type(child_session_id) is not str:
                    raise ValueError("subagent_result requires child_session_id unless all=true.")
                child_session_id = require_clean_nonblank(
                    child_session_id,
                    "child_session_id",
                )
                child_session_id = require_unicode_scalar_text(
                    child_session_id,
                    "child_session_id",
                )
        if all_children:
            return await self._run_all(
                ctx=ctx,
                wait=wait,
                timeout_s=timeout_s,
                max_chars=max_chars,
                offset=offset,
            )
        assert isinstance(child_session_id, str)
        return await self._run_one(
            ctx=ctx,
            child_session_id=child_session_id,
            wait=wait,
            timeout_s=timeout_s,
            max_chars=max_chars,
        )

    async def _run_one(
        self,
        *,
        ctx: ToolContext,
        child_session_id: str,
        wait: bool,
        timeout_s: float,
        max_chars: int,
    ) -> ToolResult:
        loaded_child = await self._load_authorized_subagent_child(ctx, child_session_id)
        if isinstance(loaded_child, ToolResult):
            return loaded_child
        child = await _wait_for_subagent_terminal(
            self._session_store,
            loaded_child,
            task_store=self._task_store,
            wait=wait,
            timeout_s=timeout_s,
            clock=_runtime_clock(ctx),
        )
        summary = await _summarize_child_session(
            self._session_store,
            child,
            max_chars=max_chars,
            background_failure=self._background_registry.failure(child.id),
            task_store=self._task_store,
            clock=_runtime_clock(ctx),
        )
        return _tool_result_from_child_summary(summary)

    async def _run_all(
        self,
        *,
        ctx: ToolContext,
        wait: bool,
        timeout_s: float,
        max_chars: int,
        offset: int,
    ) -> ToolResult:
        children = await _list_background_subagent_children(
            self._session_store,
            parent_session_id=ctx.session_id,
        )
        if not children:
            return ToolResult(
                content="No asynchronous subagents were started by this session.",
                structured={
                    "parent_session_id": ctx.session_id,
                    "children": [],
                    "retrieval_status": "empty",
                },
            )
        total = len(children)
        children = children[offset:]
        if not children:
            return ToolResult(
                content=(
                    f"This session started {total} asynchronous subagents; none remain "
                    f"after offset {offset}."
                ),
                structured={
                    "parent_session_id": ctx.session_id,
                    "children": [],
                    "retrieval_status": "empty",
                    "offset": offset,
                    "total_children": total,
                    "next_offset": None,
                },
            )
        if wait:
            children = await _wait_for_all_subagents_terminal(
                self._session_store,
                children,
                task_store=self._task_store,
                timeout_s=timeout_s,
                clock=_runtime_clock(ctx),
            )
        # Return children in order while their results fit the declared bound,
        # and name where the rest begin instead of failing the whole call.
        budget = (
            DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES
            if self.spec.max_terminal_payload_bytes is None
            else self.spec.max_terminal_payload_bytes
        ) - _ALL_RESULTS_RESERVED_BYTES
        lines = ["Asynchronous subagent results:"]
        summaries: list[dict[str, Any]] = []
        used = 0
        has_error = False
        shrunk_with: InvocationRedactorSnapshot | None = None
        # Pages are measured as published: the runtime redacts them before it
        # enforces the bound, and a placeholder can outgrow its secret.
        snapshot = active_secret_redactor_snapshot(ctx)
        redactor = snapshot.redactor
        for child in children:
            summary = await _summarize_child_session(
                self._session_store,
                child,
                max_chars=max_chars,
                background_failure=self._background_registry.failure(child.id),
                task_store=self._task_store,
                clock=_runtime_clock(ctx),
            )
            line, rendered_is_error = _subagent_result_line(summary)
            cost = _published_bytes(redactor, summary, line)
            if used + cost > budget:
                if summaries:
                    break
                # Cut only text redacted with the current registry, so a cut
                # never splits a registered secret.
                shrunk_with = snapshot
                if redactor.has_values:
                    summary = redactor.redact_json(summary)
                summary = _shrunk_child_summary(summary, budget)
                line, rendered_is_error = _subagent_result_line(summary)
                cost = _published_bytes(redactor, summary, line)
            summaries.append(summary)
            lines.append(line)
            used += cost
            has_error = has_error or rendered_is_error
        if shrunk_with is not None:
            record_ambiguous_secret_output(ctx, shrunk_with)
        returned = offset + len(summaries)
        next_offset = returned if returned < total else None
        structured: dict[str, Any] = {
            "parent_session_id": ctx.session_id,
            "retrieval_status": "ready"
            if all(summary["retrieval_status"] == "ready" for summary in summaries)
            else "not_ready",
            "children": summaries,
        }
        if offset or next_offset is not None:
            remaining = [child.id for child in children[len(summaries) :]]
            structured.update(
                {
                    "offset": offset,
                    "total_children": total,
                    "next_offset": next_offset,
                    "remaining_child_session_ids": remaining[:_MAX_LISTED_REMAINING_CHILDREN],
                }
            )
            if next_offset is not None:
                lines.append(
                    f"{len(remaining)} more asynchronous subagents did not fit in this result. "
                    f"Call subagent_result with all=true and offset={next_offset} for the next "
                    "ones, or with child_session_id for one child."
                )
        return ToolResult(content="\n".join(lines), structured=structured, is_error=has_error)

    async def _load_authorized_subagent_child(
        self,
        ctx: ToolContext,
        child_session_id: str,
    ) -> Session | ToolResult:
        child = await self._session_store.load(child_session_id)
        if child is None:
            return ToolResult(
                content=f"Subagent session not found: {child_session_id}",
                structured={"child_session_id": child_session_id},
                is_error=True,
            )
        if child.parent_session_id != ctx.session_id:
            return ToolResult(
                content="Subagent result is not available to this parent session.",
                structured={
                    "child_session_id": child_session_id,
                    "parent_session_id": ctx.session_id,
                },
                is_error=True,
            )
        if not _is_background_subagent_session(child):
            return ToolResult(
                content=f"Session is not an asynchronous subagent child: {child_session_id}",
                structured={"child_session_id": child_session_id},
                is_error=True,
            )
        return child


def _subagent_terminal_payload_bound(
    value: int | None, agents: Mapping[str, SubagentSpec]
) -> int | None:
    """The bound ``subagent`` declares, or ``None`` while a foreground child may need it.

    A foreground child returns its final output through the parent's round, so
    without an application bound ``subagent`` declares none and its call
    reserves the largest terminal result Cayu can store. The child's own rounds
    join the parent's capacity family and are admitted ahead of queued rounds;
    one is refused only when the process's staged capacity cannot fit it.
    ``subagent`` declares the default bound when every child is asynchronous.
    """

    if value is not None:
        return tool_terminal_payload_bound(value, default=DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES)
    if any(spec.mode is SubagentExecutionMode.FOREGROUND for spec in agents.values()):
        return None
    return DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES


def _copy_subagent_specs(
    agents: Mapping[str, SubagentSpec | str],
) -> dict[str, SubagentSpec]:
    if not isinstance(agents, Mapping):
        raise TypeError("SubagentTool agents must be a mapping.")
    copied: dict[str, SubagentSpec] = {}
    for alias, spec in agents.items():
        clean_alias = require_clean_nonblank(alias, "agents.alias")
        if type(spec) is str:
            copied[clean_alias] = SubagentSpec(agent_name=spec)
        elif type(spec) is SubagentSpec:
            copied[clean_alias] = spec.model_copy(deep=True)
        else:
            raise TypeError("SubagentTool agents must map aliases to SubagentSpec or agent names.")
    return copied


def _subagent_arguments(args: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    agent_alias = require_unicode_scalar_text(
        _string_argument(args, "agent", clean=True),
        "agent",
    )
    task = require_unicode_scalar_text(
        _string_argument(args, "task", clean=False),
        "task",
    )
    raw_metadata = args.get("metadata", {})
    metadata = require_unicode_scalar_json(
        copy_json_object(
            {} if raw_metadata is None else raw_metadata,
            "metadata",
        ),
        "metadata",
    )
    # Never let the model seed Cayu-reserved metadata through tool arguments.
    metadata = {
        key: value for key, value in metadata.items() if not key.startswith(_RESERVED_LABEL_PREFIX)
    }
    return agent_alias, task, metadata


def _string_argument(args: dict[str, Any], field_name: str, *, clean: bool) -> str:
    value = args.get(field_name)
    if not isinstance(value, str):
        raise ValueError(f"SubagentTool argument {field_name!r} must be a string.")
    if clean:
        return require_clean_nonblank(value, field_name)
    return require_nonblank(value, field_name)


def _bool_argument(args: dict[str, Any], field_name: str, *, default: bool) -> bool:
    value = args.get(field_name, default)
    if not isinstance(value, bool):
        raise ValueError(f"SubagentResultTool argument {field_name!r} must be a bool.")
    return value


def _timeout_argument(args: dict[str, Any], field_name: str, *, default: float) -> float:
    value = args.get(field_name, default)
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise ValueError(f"SubagentResultTool argument {field_name!r} must be a number.")
    timeout_s = float(value)
    if timeout_s < 0 or timeout_s > MAX_SUBAGENT_RESULT_WAIT_TIMEOUT_S:
        raise ValueError(
            f"SubagentResultTool argument {field_name!r} must be between 0 and "
            f"{MAX_SUBAGENT_RESULT_WAIT_TIMEOUT_S:g}."
        )
    return timeout_s


def _int_argument(
    args: dict[str, Any],
    field_name: str,
    *,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    value = args.get(field_name, default)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"SubagentResultTool argument {field_name!r} must be an integer.")
    if value < minimum or value > maximum:
        raise ValueError(
            f"SubagentResultTool argument {field_name!r} must be between {minimum} and {maximum}."
        )
    return value


def _subagent_tool_description(agents: Mapping[str, SubagentSpec]) -> str:
    lines = ["Delegate bounded work to a configured Cayu subagent."]
    for alias, spec in sorted(agents.items()):
        detail = f"{alias}: {spec.agent_name} ({spec.mode.value})"
        if spec.description:
            detail = f"{detail} - {spec.description}"
        lines.append(detail)
    return "\n".join(lines)


def _subagent_result_payload(
    *,
    agent_alias: str,
    spec: SubagentSpec,
    parent_session_id: str,
    child_session_id: str,
    causal_budget_id: str,
) -> dict[str, Any]:
    return {
        "agent": agent_alias,
        "agent_name": spec.agent_name,
        "context_mode": spec.context_mode.value,
        "mode": spec.mode.value,
        "parent_session_id": parent_session_id,
        "child_session_id": child_session_id,
        "causal_budget_id": causal_budget_id,
        "result_max_chars": spec.result_max_chars,
    }


def _durable_subagent_queued_result(
    *,
    structured: dict[str, Any],
    agent_alias: str,
    child_session_id: str,
    handle: DispatchHandle,
) -> ToolResult:
    """Return the exact public acknowledgement for one committed durable handoff."""

    return ToolResult(
        content=f"Subagent {agent_alias} was durably queued as {child_session_id}.",
        structured={
            **structured,
            "status": "queued",
            "dispatch_id": handle.dispatch_id,
            "queue_task_id": handle.metadata.get("queue_task_id"),
            "dispatch_status": handle.status.value,
        },
    )


def _subagent_environment_name(
    spec: SubagentSpec,
    parent_environment_name: str | None,
) -> str | None:
    """Return the child's environment: the spec's override, else the parent's."""

    if spec.environment_name is not None:
        return spec.environment_name
    return parent_environment_name


def _subagent_spawn_fingerprint(
    *,
    agent_alias: str,
    spec: SubagentSpec,
    parent_session_id: str,
    causal_budget_id: str,
    environment_name: str | None,
    task: str,
    metadata: dict[str, Any],
) -> str:
    material = {
        "version": "cayu-subagent-spawn-v1",
        "agent": agent_alias,
        "agent_name": spec.agent_name,
        "context_mode": spec.context_mode.value,
        "mode": spec.mode.value,
        "parent_session_id": parent_session_id,
        "causal_budget_id": causal_budget_id,
        "environment_name": environment_name,
        "task": task,
        "metadata": metadata,
        "max_steps": spec.max_steps,
        "result_max_chars": spec.result_max_chars,
        "limits": spec.limits.model_dump(mode="json"),
    }
    return "sha256:" + sha256(canonical_durable_json_bytes(material, "subagent_spawn")).hexdigest()


def _matches_subagent_spawn(
    child: Session,
    *,
    parent_invocation: SessionInvocation | None,
    agent_alias: str,
    spec: SubagentSpec,
    parent_session_id: str,
    causal_budget_id: str,
    environment_name: str | None,
    spawn_fingerprint: str,
    require_fingerprint: bool = True,
) -> bool:
    subagent = child.metadata.get("subagent")
    return (
        parent_invocation is not None
        and child.invocation
        == inherited_session_invocation(
            parent_invocation,
            source=SessionExecutionSource.SUBAGENT,
        )
        and isinstance(subagent, dict)
        and child.agent_name == spec.agent_name
        and child.parent_session_id == parent_session_id
        and child.causal_budget_id == causal_budget_id
        and child.environment_name == environment_name
        and subagent.get("agent") == agent_alias
        and subagent.get("agent_name") == spec.agent_name
        and subagent.get("context_mode") == spec.context_mode.value
        and subagent.get("mode") == spec.mode.value
        and subagent.get("parent_session_id") == parent_session_id
        and (
            subagent.get("spawn_fingerprint") == spawn_fingerprint
            if require_fingerprint
            else "spawn_fingerprint" not in subagent
        )
    )


class _SubagentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    text_truncated: bool
    event_count: int
    terminal: Event | None


def _omit_to_fit_foreground_tool_result(projected: ToolResult, max_bytes: int | None) -> ToolResult:
    """Fit a recovered foreground child's result without cutting any text.

    Recovery and a resumed child wait project the result outside ``run``, with
    no invocation registry to redact with first, and a cut could leave part of a
    secret that the runtime's later redaction no longer matches. A failed
    child's terminal payload is omitted first; if the text still does not fit,
    it is omitted too, and the child session keeps it.
    """

    if tool_result_fits(projected, max_bytes):
        return projected
    structured = dict(projected.structured or {})
    if "terminal_payload" in structured:
        structured["terminal_payload"] = None
        structured["terminal_payload_omitted"] = True
        projected = projected.model_copy(update={"structured": structured})
        if tool_result_fits(projected, max_bytes):
            return projected
    child_session_id = structured.get("child_session_id")
    structured["result_omitted"] = True
    structured["result_truncated"] = True
    return projected.model_copy(
        update={
            "content": (
                f"The subagent's result is larger than this tool returns ({max_bytes} bytes) "
                f"and was omitted. Child session {child_session_id} holds it."
            ),
            "structured": structured,
        }
    )


def _foreground_tool_result(
    result: _SubagentResult, *, agent_alias: str, structured: dict[str, Any]
) -> ToolResult:
    """One model-facing contract for live and durably reconstructed foreground work."""

    structured = {
        **structured,
        "status": None if result.terminal is None else str(result.terminal.type),
        "events": result.event_count,
        "result_truncated": result.text_truncated,
    }
    if result.terminal is None:
        return ToolResult(
            content="Subagent finished without a terminal session event.",
            structured=structured,
            is_error=True,
        )
    if result.terminal.type == EventType.SESSION_COMPLETED:
        return ToolResult(
            content=result.text or f"Subagent {agent_alias} completed.",
            structured=structured,
        )
    error = result.terminal.payload.get("error")
    return ToolResult(
        content=str(error or f"Subagent {agent_alias} did not complete: {result.terminal.type}"),
        structured={
            **structured,
            "terminal_payload": copy_json_value(result.terminal.payload, "terminal_payload"),
        },
        is_error=True,
    )


async def _list_background_subagent_children(
    session_store: SessionStore,
    *,
    parent_session_id: str,
) -> list[Session]:
    children: list[Session] = []
    cursor: str | None = None
    while True:
        result = await session_store.list_sessions(
            SessionQuery(
                parent_session_id=parent_session_id,
                limit=_SUBAGENT_CHILD_LIST_PAGE_SIZE,
                cursor=cursor,
                order_by=SessionOrder.CREATED_AT_ASC,
            )
        )
        children.extend(
            session for session in result.sessions if _is_background_subagent_session(session)
        )
        cursor = result.next_cursor
        if cursor is None:
            break
    return children


def _is_background_subagent_session(session: Session) -> bool:
    subagent = session.metadata.get("subagent")
    return isinstance(subagent, dict) and subagent.get("mode") in {
        SubagentExecutionMode.BACKGROUND.value,
        SubagentExecutionMode.DURABLE.value,
    }


async def _wait_for_subagent_terminal(
    session_store: SessionStore,
    child: Session,
    *,
    wait: bool,
    timeout_s: float,
    task_store: TaskStore | None = None,
    clock: Callable[[], datetime] = _wall_clock,
) -> Session:
    if not wait or await _subagent_settled(session_store, child, task_store, clock):
        return child
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    loaded = child
    delay = SUBAGENT_RESULT_POLL_MIN_INTERVAL_S
    while not await _subagent_settled(session_store, loaded, task_store, clock):
        if await _durable_task_stops_result_wait(session_store, task_store, loaded, clock):
            refreshed = await session_store.load(loaded.id)
            if refreshed is None:
                raise RuntimeError(f"Subagent session disappeared: {loaded.id}")
            loaded = refreshed
            return loaded
        now = loop.time()
        if now >= deadline:
            return loaded
        await asyncio.sleep(min(delay, deadline - now))
        refreshed = await session_store.load(loaded.id)
        if refreshed is None:
            raise RuntimeError(f"Subagent session disappeared: {loaded.id}")
        loaded = refreshed
        delay = min(delay * 2, SUBAGENT_RESULT_POLL_MAX_INTERVAL_S)
    return loaded


async def _wait_for_all_subagents_terminal(
    session_store: SessionStore,
    children: list[Session],
    *,
    timeout_s: float,
    task_store: TaskStore | None = None,
    clock: Callable[[], datetime] = _wall_clock,
) -> list[Session]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    loaded_by_id = {child.id: child for child in children}
    # Only children that have not yet reached a terminal status need reloading;
    # terminal children are done and are never polled again.
    pending = {
        child_id
        for child_id, child in loaded_by_id.items()
        if not await _subagent_settled(session_store, child, task_store, clock)
    }
    delay = SUBAGENT_RESULT_POLL_MIN_INTERVAL_S
    while pending:
        for child_id in list(pending):
            if await _durable_task_stops_result_wait(
                session_store,
                task_store,
                loaded_by_id[child_id],
                clock,
            ):
                refreshed = await session_store.load(child_id)
                if refreshed is None:
                    raise RuntimeError(f"Subagent session disappeared: {child_id}")
                loaded_by_id[child_id] = refreshed
                pending.discard(child_id)
        if not pending:
            break
        now = loop.time()
        if now >= deadline:
            break
        await asyncio.sleep(min(delay, deadline - now))
        for child_id in list(pending):
            refreshed = await session_store.load(child_id)
            if refreshed is None:
                raise RuntimeError(f"Subagent session disappeared: {child_id}")
            loaded_by_id[child_id] = refreshed
            if await _subagent_settled(session_store, refreshed, task_store, clock):
                pending.discard(child_id)
        delay = min(delay * 2, SUBAGENT_RESULT_POLL_MAX_INTERVAL_S)
    return list(loaded_by_id.values())


async def _subagent_settled(
    session_store: SessionStore,
    child: Session,
    task_store: TaskStore | None,
    clock: Callable[[], datetime],
) -> bool:
    """A child is settled once terminal, unless it sleeps in ``sleep_until`` on a live wake."""

    if child.status not in _SUBAGENT_TERMINAL_STATUSES:
        return False
    wake = await _child_wake(session_store, task_store, child, clock)
    return wake is None or wake[1]


async def _child_wake(
    session_store: SessionStore,
    task_store: TaskStore | None,
    child: Session,
    clock: Callable[[], datetime],
) -> tuple[datetime, bool] | None:
    """An interrupted child's ``sleep_until`` deadline and whether its retries are spent.

    ``None`` when it does not sleep. A wake whose attempt failed after it closed still
    waits, handed over, on a retry, unless its woken round stopped on a tool a person
    must settle. A wake whose retry window is spent no longer continues on its own.
    """

    if child.status is not SessionStatus.INTERRUPTED:
        return None
    checkpoint = await session_store.load_checkpoint(child.id)
    asleep = pending_session_wake_from_checkpoint(checkpoint)
    if asleep is not None:
        wake_id, deadline = asleep.wake_id, asleep.timer.deadline
    else:
        if checkpoint is None or checkpoint.get(PENDING_USER_INPUT_CHECKPOINT_KEY) is None:
            return None
        handed_over, _ = user_input_lifecycle_authority_from_checkpoint(
            checkpoint, current_run_epoch=child.run_epoch
        )
        if handed_over is None or handed_over.wake is None:
            return None
        if await woken_round_awaits_manual_recovery(session_store, child.id, handed_over.input_id):
            return None
        wake_id, deadline = handed_over.input_id, handed_over.wake.deadline
    from cayu.tasks.session_wakes import wake_retries_spent

    spent = task_store is not None and await wake_retries_spent(task_store, wake_id, now=clock())
    return deadline, spent


async def _continues_after_wake(session_store: SessionStore, child: Session) -> bool:
    """Whether a child still at work last stopped to sleep, so its wake continues it.

    A durable child's queue work ends with that pause; its continuation after the
    wake runs outside the queue.
    """

    if child.status in _SUBAGENT_TERMINAL_STATUSES:
        return False
    stopped = await session_store.query_events(
        EventQuery(
            session_id=child.id,
            event_type=EventType.SESSION_INTERRUPTED,
            order_by=EventOrder.SEQUENCE_DESC,
            limit=1,
        )
    )
    return bool(stopped) and (
        stopped[0].event.payload.get("interruption_type") == WAKE_SCHEDULED_INTERRUPTION_TYPE
    )


async def _durable_task_stops_result_wait(
    session_store: SessionStore,
    task_store: TaskStore | None,
    child: Session,
    clock: Callable[[], datetime] = _wall_clock,
) -> bool:
    """Stop polling once exact queue evidence proves progress is impossible or conflicting."""

    if not isinstance(child, Session):
        return False
    task_summary = await _durable_subagent_task_summary(
        session_store,
        task_store,
        child,
    )
    authority_status = task_summary.get("task_authority_status")
    if authority_status in {"malformed", "conflict"}:
        return True
    if authority_status != "verified" or task_summary.get("task_status") not in {
        TaskStatus.COMPLETED.value,
        TaskStatus.FAILED.value,
        TaskStatus.CANCELLED.value,
    }:
        return False
    # A sleeping child's queue work ended with its pause; its wake continues it.
    return not (
        task_summary.get("task_status") == TaskStatus.COMPLETED.value
        and (
            await _child_wake(session_store, task_store, child, clock)
            or await _continues_after_wake(session_store, child)
        )
    )


async def _summarize_child_session(
    session_store: SessionStore,
    child: Session,
    *,
    max_chars: int,
    background_failure: dict[str, Any] | None = None,
    task_store: TaskStore | None = None,
    clock: Callable[[], datetime] = _wall_clock,
) -> dict[str, Any]:
    task_summary = await _durable_subagent_task_summary(
        session_store,
        task_store,
        child,
    )
    if task_summary.get("task_authority_status") in {"malformed", "conflict"}:
        return {
            "agent": None,
            "agent_name": child.agent_name,
            "child_session_id": child.id,
            "parent_session_id": child.parent_session_id,
            "causal_budget_id": child.causal_budget_id,
            "status": child.status.value,
            "retrieval_status": "authority_conflict",
            "result_text": "",
            "result_truncated": False,
            "events": 0,
            "terminal_event_type": None,
            "terminal_payload": None,
            "background_failure": None,
            "is_error": True,
            **task_summary,
        }
    # Tail-limited retrieval: fetch only the last assistant message and an event
    # summary/outcome instead of reloading the child's full transcript and every
    # event, which scales badly for long-horizon subagents.
    result_text, result_truncated = await _load_last_assistant_text(
        session_store, child.id, max_chars=max_chars
    )
    event_summary = await session_store.summarize_events(child.id)
    outcome = await session_store.summarize_outcome(child.id)
    terminal_record = outcome.terminal_event
    terminal_event = terminal_record.event if terminal_record is not None else None
    subagent = child.metadata.get("subagent")
    subagent_metadata = subagent if isinstance(subagent, dict) else {}
    terminal_payload = (
        copy_json_value(terminal_event.payload, "terminal_payload")
        if terminal_event is not None
        else None
    )
    wake = await _child_wake(session_store, task_store, child, clock)
    wake_at = None if wake is None else wake[0]
    sleeping = wake is not None and not wake[1]
    ready = child.status in _SUBAGENT_TERMINAL_STATUSES and not sleeping
    summary = {
        "agent": subagent_metadata.get("agent"),
        "agent_name": child.agent_name,
        "child_session_id": child.id,
        "parent_session_id": child.parent_session_id,
        "causal_budget_id": child.causal_budget_id,
        "status": (
            child.status.value if wake is None else "needs_recovery" if wake[1] else "sleeping"
        ),
        "retrieval_status": "ready" if ready else "not_ready",
        "result_text": result_text,
        "result_truncated": result_truncated,
        "events": event_summary.total_events,
        "terminal_event_type": None if terminal_event is None else str(terminal_event.type),
        "terminal_payload": terminal_payload,
        "background_failure": (
            None
            if background_failure is None
            else copy_json_value(background_failure, "background_failure")
        ),
        "is_error": ready and child.status in {SessionStatus.FAILED, SessionStatus.INTERRUPTED},
    }
    if wake_at is not None:
        summary["wake_at"] = wake_at.isoformat().replace("+00:00", "Z")
    summary.update(task_summary)
    if (
        task_summary.get("task_authority_status") == "verified"
        and task_summary.get("task_status") == TaskStatus.COMPLETED.value
        and not ready
        and wake is None
        and not await _continues_after_wake(session_store, child)
    ):
        summary["retrieval_status"] = "queue_conflict"
        summary["is_error"] = True
    elif (
        task_summary.get("task_authority_status") == "verified"
        and task_summary.get("task_status") in {TaskStatus.FAILED.value, TaskStatus.CANCELLED.value}
        and not ready
    ):
        summary["retrieval_status"] = "queue_terminal"
        summary["is_error"] = True
    return summary


async def project_terminal_subagent_result(
    session_store: SessionStore,
    child_session_id: str,
    *,
    task_store: TaskStore | None = None,
    expected_task_id: str | None = None,
    max_chars: int = DEFAULT_SUBAGENT_RESULT_MAX_CHARS,
) -> dict[str, Any]:
    """Project one bounded child result after domain authorization.

    This read-only primitive deliberately does not decide whether an application
    caller may inspect ``child_session_id``. Applications must establish that
    authorization from their own durable state before calling it. Cayu still
    validates the child/session/task authority and returns the same bounded
    result semantics used by :class:`SubagentResultTool`.
    """

    if not isinstance(session_store, SessionStore):
        raise TypeError("project_terminal_subagent_result requires a SessionStore.")
    if task_store is not None and not isinstance(task_store, TaskStore):
        raise TypeError("task_store must be a TaskStore.")
    child_session_id = require_unicode_scalar_text(
        require_clean_nonblank(child_session_id, "child_session_id"),
        "child_session_id",
    )
    if expected_task_id is not None:
        expected_task_id = require_unicode_scalar_text(
            require_clean_nonblank(expected_task_id, "expected_task_id"),
            "expected_task_id",
        )
        if task_store is None:
            raise ValueError("expected_task_id requires task_store.")
    if not isinstance(max_chars, int) or isinstance(max_chars, bool):
        raise TypeError("max_chars must be an integer.")
    if max_chars < 1 or max_chars > MAX_SUBAGENT_RESULT_MAX_CHARS:
        raise ValueError(
            f"max_chars must be between 1 and {MAX_SUBAGENT_RESULT_MAX_CHARS} characters."
        )

    child = await session_store.load(child_session_id)
    if child is None:
        raise KeyError(f"Unknown child session: {child_session_id}")
    summary = await _summarize_child_session(
        session_store,
        child,
        max_chars=max_chars,
        task_store=task_store,
    )
    if expected_task_id is not None and summary.get("queue_task_id") != expected_task_id:
        raise ValueError("Child session does not bind the expected durable task.")
    material = copy_json_object(summary, "subagent_result_projection")
    return {
        **material,
        "projection_fingerprint": sha256(
            canonical_durable_json_bytes(material, "subagent_result_projection")
        ).hexdigest(),
    }


async def _durable_subagent_task_summary(
    session_store: SessionStore,
    task_store: TaskStore | None,
    child: Session,
) -> dict[str, Any]:
    """Return bounded queue evidence without trusting child metadata alone."""

    subagent = child.metadata.get("subagent")
    if not isinstance(subagent, dict) or subagent.get("mode") != "durable":
        return {}
    linkage = subagent.get("durable_dispatch")
    if type(linkage) is not dict:
        return {"task_authority_status": "malformed", "task_status": None}
    queue_task_id = linkage.get("queue_task_id")
    queue_task_type = linkage.get("queue_task_type")
    dispatch_id = linkage.get("dispatch_id")
    idempotency_key = subagent.get("idempotency_key")
    if not all(
        type(value) is str and value
        for value in (queue_task_id, queue_task_type, dispatch_id, idempotency_key)
    ):
        return {"task_authority_status": "malformed", "task_status": None}
    base = {
        "queue_task_id": queue_task_id,
        "queue_task_type": queue_task_type,
    }
    session_authority = await _validated_durable_subagent_session_authority(
        session_store,
        child,
        queue_task_id=queue_task_id,
        queue_task_type=queue_task_type,
        dispatch_id=dispatch_id,
        idempotency_key=idempotency_key,
    )
    if session_authority is None:
        return {**base, "task_authority_status": "conflict", "task_status": None}
    if task_store is None:
        return {**base, "task_authority_status": "unavailable", "task_status": None}
    task = await task_store.load_task(queue_task_id)
    if task is None:
        return {**base, "task_authority_status": "missing", "task_status": None}
    intent, parent = session_authority
    if not _task_matches_durable_subagent_child(
        task,
        child=child,
        parent=parent,
        intent=intent,
        queue_task_id=queue_task_id,
        queue_task_type=queue_task_type,
        dispatch_id=dispatch_id,
        idempotency_key=idempotency_key,
    ):
        return {
            **base,
            "task_authority_status": "conflict",
            "task_status": None,
        }
    return {
        **base,
        "task_authority_status": "verified",
        "task_status": task.status.value,
    }


async def _validated_durable_subagent_session_authority(
    session_store: SessionStore,
    child: Session,
    *,
    queue_task_id: str,
    queue_task_type: str,
    dispatch_id: str,
    idempotency_key: str,
) -> tuple[DurableSubagentSubmissionIntent, Session] | None:
    try:
        from cayu.sessions.records import _queued_dispatch_session_instance_fingerprint

        parent = await session_store.load(child.parent_session_id or "")
        if parent is None:
            return None
        parent_checkpoint = await session_store.load_checkpoint(parent.id)
        parent_intent = durable_subagent_submission_from_checkpoint(
            parent_checkpoint,
            idempotency_key=idempotency_key,
        )
        parent_seed = durable_subagent_submission_seed_from_checkpoint(
            parent_checkpoint,
            idempotency_key=idempotency_key,
        )
        parent_receipt = durable_subagent_submission_receipt_from_checkpoint(
            parent_checkpoint,
            idempotency_key=idempotency_key,
        )
        child_checkpoint = await session_store.load_checkpoint(child.id)
        child_intent = durable_subagent_submission_from_checkpoint(
            child_checkpoint,
            idempotency_key=idempotency_key,
        )
        if child_intent is None:
            return None
        if parent_intent is not None and parent_seed is not None and parent_receipt is None:
            require_durable_subagent_intent_matches_seed(parent_intent, parent_seed)
            if child_intent != parent_intent:
                return None
        elif parent_intent is None and parent_receipt is not None:
            require_durable_subagent_receipt_matches_intent(parent_receipt, child_intent)
            if parent_seed is not None:
                require_durable_subagent_intent_matches_seed(child_intent, parent_seed)
                require_durable_subagent_receipt_matches_seed(parent_receipt, parent_seed)
        else:
            return None
        parent_instance_fingerprint = _queued_dispatch_session_instance_fingerprint(parent)
    except (KeyError, RuntimeError, TypeError, ValueError):
        return None
    subagent = child.metadata.get("subagent")
    linkage = subagent.get("durable_dispatch") if isinstance(subagent, dict) else None
    intent = child_intent
    if not (
        intent.queue_task_id == queue_task_id
        and intent.queue_task_type == queue_task_type
        and intent.child_session_id == child.id
        and intent.parent_session_id == child.parent_session_id
        and intent.parent_session_instance_fingerprint == parent_instance_fingerprint
        and intent.dispatch_id == dispatch_id
        and intent.idempotency_key == idempotency_key
        and child.causal_budget_id == intent.causal_budget_id
        and child.agent_name == intent.agent_name
        and child.provider_name == intent.child_provider_name
        and child.model == intent.child_model
        and child.environment_name == intent.environment_name
        and execution_profile_from_session_metadata(child.metadata)
        == intent.child_execution_profile
        and child.invocation
        == inherited_session_invocation(
            parent.invocation,
            source=SessionExecutionSource.SUBAGENT,
        )
        and isinstance(linkage, dict)
        and linkage.get("parent_task_id") == intent.parent_task_id
        and linkage.get("parent_run_epoch") == intent.parent_run_epoch
        and linkage.get("model_step_id") == intent.model_step_id
        and linkage.get("model_attempt_id") == intent.model_attempt_id
        and linkage.get("tool_round_id") == intent.tool_round_id
        and linkage.get("tool_call_id") == intent.tool_call_id
        and linkage.get("dispatch_id") == intent.dispatch_id
        and linkage.get("queue_task_id") == intent.queue_task_id
        and linkage.get("queue_task_type") == intent.queue_task_type
    ):
        return None
    return intent, parent


def _task_matches_durable_subagent_child(
    task: Task,
    *,
    child: Session,
    parent: Session,
    intent: DurableSubagentSubmissionIntent,
    queue_task_id: str,
    queue_task_type: str,
    dispatch_id: str,
    idempotency_key: str,
) -> bool:
    if (
        type(task) is not Task
        or task.id != queue_task_id
        or task.type != queue_task_type
        or task.session_id is not None
    ):
        return False
    envelope = task.input.get("dispatch")
    if type(envelope) is not dict:
        return False
    try:
        from cayu.sessions.records import _queued_dispatch_session_instance_fingerprint
        from cayu.tasks.dispatch import (
            _new_prepared_subagent_dispatch_envelope,
            _QueuedDispatchEnvelope,
        )

        parsed_envelope = _QueuedDispatchEnvelope.model_validate(envelope)
        expected_envelope = _new_prepared_subagent_dispatch_envelope(
            intent=intent,
            session_instance_fingerprint=_queued_dispatch_session_instance_fingerprint(child),
        )
    except (RuntimeError, TypeError, ValueError):
        return False
    return (
        parsed_envelope == expected_envelope
        and intent.queue_task_id == task.id
        and intent.queue_task_type == task.type
        and intent.parent_task_id == task.parent_task_id
        and intent.dispatch_id == dispatch_id
        and intent.idempotency_key == idempotency_key
        and task.invocation.source is TaskExecutionSource.TASK_DISPATCH
        and task.invocation.origin == child.invocation.origin
        and task.invocation.root_invocation_id == child.invocation.root_invocation_id
        and task.invocation.root_session_id == child.invocation.root_session_id
        and child.invocation
        == inherited_session_invocation(
            parent.invocation,
            source=SessionExecutionSource.SUBAGENT,
        )
    )


async def _load_last_assistant_text(
    session_store: SessionStore,
    session_id: str,
    *,
    max_chars: int,
) -> tuple[str, bool]:
    """Return the last assistant message's text, tail-truncated to ``max_chars``.

    Uses a role-filtered, offset-based transcript query so only the final
    assistant message is materialized instead of the whole transcript.
    """
    head = await session_store.query_transcript(
        TranscriptQuery(session_id=session_id, role=MessageRole.ASSISTANT, offset=0, limit=1)
    )
    total = head.total_records
    if total == 0:
        return "", False
    if total == 1:
        records = head.records
    else:
        tail = await session_store.query_transcript(
            TranscriptQuery(
                session_id=session_id,
                role=MessageRole.ASSISTANT,
                offset=total - 1,
                limit=1,
            )
        )
        records = tail.records
    if not records:
        return "", False
    message = records[-1].message
    text = "".join(part.text for part in message.content if type(part) is TextPart).strip()
    if len(text) <= max_chars:
        return text, False
    return text[:max_chars], True


def _published_bytes(redactor: SecretRedactor, summary: dict[str, Any], line: str) -> int:
    """Bytes one child adds to subagent_result all=true once the runtime redacts it."""

    if redactor.has_values:
        summary = redactor.redact_json(summary)
        line = redactor.redact_text(line)
    return json_payload_bytes(summary) + json_payload_bytes(line)


def _subagent_result_line(summary: dict[str, Any]) -> tuple[str, bool]:
    """Render one child for subagent_result all=true; return the line and its error flag."""

    status = summary["status"]
    child_id = summary["child_session_id"]
    agent = summary.get("agent") or summary.get("agent_name") or "subagent"
    if "task_authority_status" in summary:
        rendered = _tool_result_from_child_summary(summary)
        return f"- {agent} ({child_id}, {status}): {rendered.content}", rendered.is_error
    is_error = summary.get("is_error") is True
    if summary["retrieval_status"] == "ready":
        text = summary["result_text"] or f"Subagent ended with status {status}."
        return f"- {agent} ({child_id}, {status}): {text}", is_error
    if summary.get("background_failure") is not None:
        failure = summary["background_failure"]
        return (
            f"- {agent} ({child_id}, {status}): background failure: {failure['error']}",
            True,
        )
    return f"- {agent} ({child_id}, {status}): still running", is_error


def _shrunk_child_summary(summary: dict[str, Any], max_bytes: int) -> dict[str, Any]:
    """Cut one child's summary so it and its rendered line fit in ``max_bytes``."""

    shrunk = dict(summary)
    if shrunk.get("terminal_payload") is not None:
        shrunk["terminal_payload"] = None
        shrunk["terminal_payload_omitted"] = True
    text = shrunk.get("result_text")
    if type(text) is str and text:
        shrunk["result_text"] = ""
        base = json_payload_bytes(shrunk) + json_payload_bytes(_subagent_result_line(shrunk)[0])
        # The text appears twice: in the summary and in the rendered line.
        kept = prefix_within_json_bytes(text, max(0, (max_bytes - base) // 2 - 64))
        shrunk["result_text"] = kept
        if kept != text:
            shrunk["result_truncated"] = True
    return shrunk


def _tool_result_from_child_summary(summary: dict[str, Any]) -> ToolResult:
    status = summary["status"]
    if summary.get("task_authority_status") in {"malformed", "conflict"}:
        return ToolResult(
            content="Durable subagent queue evidence conflicts with its child session.",
            structured=summary,
            is_error=True,
        )
    if summary["retrieval_status"] == "queue_conflict":
        return ToolResult(
            content=(
                "Durable subagent queue completion conflicts with a nonterminal child session."
            ),
            structured=summary,
            is_error=True,
        )
    if summary["retrieval_status"] == "queue_terminal":
        return ToolResult(
            content=(
                f"Durable subagent queue work ended with status "
                f"{summary['task_status']} before its child session became terminal."
            ),
            structured=summary,
            is_error=True,
        )
    if summary["retrieval_status"] != "ready":
        background_failure = summary.get("background_failure")
        if background_failure is not None:
            return ToolResult(
                content=(
                    f"Subagent {summary['child_session_id']} background execution failed: "
                    f"{background_failure['error']}"
                ),
                structured=summary,
                is_error=True,
            )
        if status == "sleeping":
            return ToolResult(
                content=(
                    f"Subagent {summary['child_session_id']} is sleeping until "
                    f"{summary['wake_at']}; it continues on its own then."
                ),
                structured=summary,
            )
        return ToolResult(
            content=(
                f"Subagent {summary['child_session_id']} is still running with status {status}."
            ),
            structured=summary,
        )
    if status == "needs_recovery":
        return ToolResult(
            content=(
                f"Subagent {summary['child_session_id']} slept until {summary['wake_at']}, but "
                "its wake ran out of retries; continue it with deliver_session_wake."
            ),
            structured=summary,
            is_error=True,
        )
    if summary["is_error"]:
        terminal_payload = summary.get("terminal_payload")
        error = terminal_payload.get("error") if isinstance(terminal_payload, dict) else None
        return ToolResult(
            content=str(error or f"Subagent ended with status {status}."),
            structured=summary,
            is_error=True,
        )
    result_text = summary["result_text"] or f"Subagent completed with status {status}."
    return ToolResult(content=result_text, structured=summary)


async def _collect_subagent_result(
    events: AsyncIterator[Event],
    *,
    max_chars: int,
) -> _SubagentResult:
    # Mirror the retrieval path (`_load_last_assistant_text`): the result is the LAST
    # assistant message's text, tail-truncated to `max_chars`. Accumulate deltas
    # per model turn and reset on each `MODEL_STARTED` so we keep only the final
    # message instead of the first `max_chars` of every turn concatenated.
    message_chunks: list[str] = []
    event_count = 0
    terminal: Event | None = None
    async for event in events:
        event_count += 1
        if event.type == EventType.MODEL_STARTED:
            message_chunks = []
        elif event.type == EventType.MODEL_TEXT_DELTA:
            delta = event.payload.get("delta")
            if isinstance(delta, str):
                message_chunks.append(delta)
        if event.type in {
            EventType.SESSION_COMPLETED,
            EventType.SESSION_FAILED,
            EventType.SESSION_INTERRUPTED,
        }:
            terminal = event
    text = "".join(message_chunks).strip()
    text_truncated = len(text) > max_chars
    if text_truncated:
        text = text[:max_chars]
    return _SubagentResult(
        text=text,
        text_truncated=text_truncated,
        event_count=event_count,
        terminal=terminal,
    )


async def _interrupt_child_session(
    *,
    runtime: SubagentRuntime,
    child_session_id: str,
    child_task: asyncio.Task[Any],
    reason: str = "Parent session interrupted during subagent call.",
    source: str = "subagent_tool",
) -> None:
    try:
        async for _event in runtime.interrupt_session(
            InterruptSessionRequest(
                session_id=child_session_id,
                reason=reason,
                metadata={"source": source},
            )
        ):
            pass
    finally:
        if not child_task.done():
            child_task.cancel()
        # ``asyncio.wait`` (unlike ``await child_task``) never raises the
        # child's own exception and never swallows an outer cancellation, so
        # the bounded-cleanup timeout and parent cancellation stay effective
        # while we drain the collector.
        await asyncio.wait([child_task])
        if not child_task.cancelled():
            # Retrieve a failed collector's exception so asyncio does not log
            # "Task exception was never retrieved" during teardown.
            child_task.exception()


async def _start_background_subagent(
    events: AsyncIterator[Event],
    *,
    registry: BackgroundSubagentTaskRegistry,
    parent_session_id: str,
    child_session_id: str,
) -> Event:
    first_event: asyncio.Future[Event] = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(_drain_background_subagent(events, first_event))
    registry.register(
        task,
        parent_session_id=parent_session_id,
        child_session_id=child_session_id,
    )
    return await first_event


async def _drain_background_subagent(
    events: AsyncIterator[Event],
    first_event: asyncio.Future[Event],
) -> None:
    try:
        async for _event in events:
            if not first_event.done():
                first_event.set_result(_event)
        if not first_event.done():
            first_event.set_exception(RuntimeError("Subagent produced no runtime events."))
    except Exception as exc:
        if not first_event.done():
            first_event.set_exception(exc)
        raise
