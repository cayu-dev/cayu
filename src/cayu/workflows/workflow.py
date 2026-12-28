"""Workflow helpers for resumable fan-out, typed edges, and gated item loops.

Each ``step`` wraps one ``app.run`` and journals progress under the workflow run
id. Every context has an ``attempt_id``; the attempt fence stops older contexts
before they can continue journaling or running side effects.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterable
from contextvars import ContextVar
from datetime import datetime
from enum import Enum
from hashlib import sha256
from typing import Any, Literal
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

from cayu._clock import normalize_utc_datetime
from cayu._owner_cancellation import keeps_owner_cancellation
from cayu._task_wait import (
    await_shielded_task_outcome,
    capture_awaitable_outcome,
    redeliver_task_cancellation,
)
from cayu._validation import (
    canonical_durable_json_bytes,
    copy_durable_json_object,
    copy_json_value,
    copy_label_map,
    require_clean_nonblank,
)
from cayu.applications import CayuApp
from cayu.budgets.aggregates import summary_usage_metrics_from_event_payload
from cayu.budgets.base import BudgetLimit, copy_request_budget_limits
from cayu.budgets.run_limits import RunLimits, copy_run_limits
from cayu.budgets.usage import (
    ModelCompletionPurpose,
    add_aggregate_usage,
    build_aggregate_usage_metrics,
)
from cayu.configuration import DEFAULT_MAX_STEPS, MAX_STEPS
from cayu.context.structured_output import (
    STRUCTURED_OUTPUT_TOOL_NAME,
    StructuredOutputSpec,
    StructuredOutputStrategy,
    validate_structured_output_text,
    validate_structured_output_tool_arguments,
)
from cayu.context.thinking import ThinkingConfig
from cayu.deadlines import (
    ExecutionDeadline,
    ExecutionDeadlineExceeded,
    _deadline_expired_in_task,
    current_execution_deadline,
    deadline_stream,
    effective_deadline,
    resumed_execution_deadline,
)
from cayu.environments.shared_allocations import AllocationSharingScope, allocation_sharing_scope
from cayu.events import (
    Event,
    EventType,
    event_with_runtime_payload_authority,
    validate_public_custom_event_type,
)
from cayu.failure_evidence import (
    FailureEvidence,
    event_failure_evidence,
    exception_evidence,
    retain_child_failure_identity,
)
from cayu.messages import Message, MessageRole, TextPart, ToolCallPart
from cayu.providers.base import ModelFinishReason
from cayu.providers.retry_policy import RetryPolicy, copy_retry_policy
from cayu.runtime._child_session_identity import (
    ChildSessionKind,
    generate_child_session_id,
)
from cayu.runtime._failure_ownership import recover_unattended
from cayu.runtime._session_request_boundary import prepare_run_request
from cayu.sessions._model_failover import (
    ModelFailoverPolicy,
    ModelTarget,
    copy_optional_model_failover_policy,
)
from cayu.sessions.creation_claims import (
    RuntimeSessionCreateClaimAuthenticationDisposition,
    RuntimeSessionCreateClaimReference,
    RuntimeSessionCreateClaimReferenceKey,
    authenticate_runtime_session_create_claim_reference,
    run_request_with_runtime_session_create_claim_reference,
    runtime_session_create_claim_reference,
)
from cayu.sessions.invocation import SessionExecutionSource
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.recovery import IncompleteSessionRecoveryRequest
from cayu.sessions.requests import (
    RunRequest,
    run_request_with_runtime_generated_authority,
    run_request_with_runtime_invocation,
)
from cayu.vaults.redaction import contains_redacted_secret
from cayu.workflows._step_identity import (
    GATED_LOOP_STEP_ID_PREFIX,
    GATED_LOOP_STEP_ID_VERSION,
    gated_loop_step_id,
)
from cayu.workflows.base import Workflow, WorkflowSpec, copy_workflow_spec
from cayu.workflows.journal import (
    WORKFLOW_ATTEMPT_EVENT_TYPE,
    WORKFLOW_JOURNAL_PROVIDER,
    EventStoreJournal,
    WorkflowJournal,
    WorkflowJournalContext,
    WorkflowJournalReplayEvidence,
    copy_workflow_step_completion_snapshot,
    validate_workflow_journal_event_type,
)
from cayu.workflows.models import (
    CommandResult,
    GateOutcome,
    ParallelResult,
    StepError,
    StepFailure,
    StepResult,
    StepUsage,
    normalize_gate_outcome,
)

# gated_loop namespaces its per-item completion under this prefix so an item's
# resume key can never collide with an inner ``do`` step's own ``step_id``.
_GATED_ITEM_PREFIX = GATED_LOOP_STEP_ID_PREFIX
_LIVE_CHILD_STATUSES = {
    SessionStatus.PENDING,
    SessionStatus.RUNNING,
    SessionStatus.INTERRUPTING,
}
_MISSING = object()
logger = logging.getLogger(__name__)
# Set only while WorkflowBase.execute drives its own run one step at a time.
_EXECUTION_CONTEXTS: ContextVar[list[WorkflowContext] | None] = ContextVar(
    "cayu_workflow_execution_contexts", default=None
)


async def _reporting_contexts(
    stream: AsyncIterator[Event], contexts: list[WorkflowContext]
) -> AsyncIterator[Event]:
    """Drive ``stream`` so every context it builds is reported to ``contexts``.

    The variable is bound only while the producer runs, never across a yield
    to the consumer, so another execution's contexts never land here.
    """

    iterator = aiter(stream)
    try:
        while True:
            token = _EXECUTION_CONTEXTS.set(contexts)
            try:
                item = await anext(iterator)
            except StopAsyncIteration:
                return
            finally:
                _EXECUTION_CONTEXTS.reset(token)
            yield item
    finally:
        aclose = getattr(iterator, "aclose", None)
        if aclose is not None:
            token = _EXECUTION_CONTEXTS.set(contexts)
            try:
                await aclose()
            finally:
                _EXECUTION_CONTEXTS.reset(token)


JournalFactory = Callable[[WorkflowJournalContext], WorkflowJournal]


class DuplicateStepIdError(ValueError):
    """Raised when one workflow execution reuses a durable step id."""


class WorkflowSupersededError(RuntimeError):
    """Raised when a newer attempt has taken over the same workflow run id."""


class StepRunOptions(BaseModel):
    """Runtime controls forwarded from :func:`step` to the child ``RunRequest``.

    Workflow-owned lineage fields are derived from the journal anchor rather
    than exposed here, so parent/child budget roll-ups stay coherent.
    """

    model_config = ConfigDict(
        extra="forbid", arbitrary_types_allowed=True, hide_input_in_errors=True
    )

    execution_deadline: ExecutionDeadline = Field(
        default_factory=ExecutionDeadline, exclude_if=lambda boundary: boundary.expires_at is None
    )
    target: ModelTarget | None = None
    failover: ModelFailoverPolicy | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    environment_name: str | None = None
    labels: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    max_steps: StrictInt | None = Field(default=DEFAULT_MAX_STEPS, ge=1, le=MAX_STEPS)
    limits: RunLimits = Field(default_factory=RunLimits)
    budget_limits: tuple[BudgetLimit, ...] = Field(default_factory=tuple)
    retry_policy: RetryPolicy | None = None
    thinking: ThinkingConfig | None = None
    task_id: str | None = None
    task_worker_id: str | None = None
    task_lease_expires_at: datetime | None = None
    #: Which sessions share this step's environment allocation. ``None`` keeps
    #: the environment's registered scope; ``"parent"`` shares one sandbox with
    #: the workflow run's other ``"parent"`` steps. See
    #: ``cayu.environments.AllocationSharingScope``.
    allocation_scope: AllocationSharingScope | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: When a shared allocation's work reaches the source workspace.
    #: ``"on_release"`` (the default) copies it back once, when the workflow run
    #: releases the allocation; ``"after_step"`` also copies it back when this
    #: step's session ends, before the step's completion is journaled, and keeps
    #: the allocation live for the next step. A copy-back conflict fails the
    #: step with ``StepError``. No effect on an allocation the step doesn't share.
    copy_back: Literal["on_release", "after_step"] = Field(
        default="on_release", exclude_if=lambda value: value == "on_release"
    )
    #: Take turns with the run's other steps and commands that set it: wait for
    #: the run's writer turn, then hold it for the whole child session and its
    #: copy-back. Steps that don't set it still run alongside, and parallel
    #: steps sharing one allocation can then race on its files. Process-local.
    serialize_writers: StrictBool = Field(default=False, exclude_if=lambda value: value is False)

    @field_validator("allocation_scope", mode="before")
    @classmethod
    def validate_allocation_scope(cls, value: object) -> AllocationSharingScope | None:
        if value is None:
            return None
        return allocation_sharing_scope(value)

    @field_validator("failover", mode="before")
    @classmethod
    def copy_failover(cls, value: object) -> ModelFailoverPolicy | None:
        return copy_optional_model_failover_policy(value)

    @field_validator("environment_name", "task_id", "task_worker_id")
    @classmethod
    def validate_optional_nonblank(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, info.field_name)

    @field_validator("task_lease_expires_at")
    @classmethod
    def normalize_task_lease_expires_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return normalize_utc_datetime(value, "task_lease_expires_at")

    @field_validator("labels", mode="before")
    @classmethod
    def copy_labels(cls, value) -> dict[str, str]:
        return copy_label_map(value, "labels", allow_reserved=False)

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return copy_durable_json_object(value, "metadata")

    @field_validator("limits")
    @classmethod
    def copy_limits(cls, value: RunLimits) -> RunLimits:
        return copy_run_limits(value)

    @field_validator("budget_limits", mode="before")
    @classmethod
    def copy_budget_limits(cls, value) -> tuple[BudgetLimit, ...]:
        return copy_request_budget_limits(value)

    @field_validator("retry_policy")
    @classmethod
    def copy_retry_policy(cls, value: RetryPolicy | None) -> RetryPolicy | None:
        if value is None:
            return None
        return copy_retry_policy(value)

    @field_validator("thinking")
    @classmethod
    def validate_thinking(cls, value: ThinkingConfig | None) -> ThinkingConfig | None:
        if value is not None and type(value) is not ThinkingConfig:
            raise TypeError("thinking must be a ThinkingConfig instance.")
        return value

    @model_validator(mode="after")
    def validate_task_worker_handoff(self) -> StepRunOptions:
        if self.task_worker_id is not None and self.task_id is None:
            raise ValueError("StepRunOptions.task_worker_id requires task_id.")
        if (self.task_worker_id is None) != (self.task_lease_expires_at is None):
            raise ValueError(
                "StepRunOptions.task_worker_id and task_lease_expires_at must be supplied together."
            )
        return self


def _default_journal_factory(
    context: WorkflowJournalContext,
) -> WorkflowJournal:
    return EventStoreJournal(
        context.session_store,
        context.session_id,
        context.workflow_name,
        event_emitter=context.emit_events,
        step_event_reserver=context.reserve_step_started,
    )


def _json_safe(value: Any) -> Any:
    """Coerce arbitrary gate detail into something an ``Event.payload`` accepts."""
    try:
        return copy_json_value(value, "detail")
    except ValueError:
        return str(value)


def _current_task_is_cancelling() -> bool:
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0


class _StepRunEventState:
    def __init__(self) -> None:
        self.text_buffer: list[str] = []
        self.final_text = ""
        self.output: Any = None
        self.output_validated = False
        self.failure: str | None = None
        self.interrupted: str | None = None
        self.evidence = FailureEvidence()
        self.run_epoch: int | None = None
        self._reset_model_calls()

    def _reset_model_calls(self) -> None:
        self.finish_reason: ModelFinishReason | None = None
        self.raw_finish_reason: str | None = None
        self.usage = build_aggregate_usage_metrics()
        self.model_calls = 0
        self.unmeasured_model_calls = 0

    def _record_model_completed(self, payload: dict[str, Any]) -> None:
        self.model_calls += 1
        try:
            metrics = summary_usage_metrics_from_event_payload(payload)
        except (TypeError, ValueError):
            metrics = None
        if metrics is None:
            self.unmeasured_model_calls += 1
        else:
            self.usage = add_aggregate_usage(self.usage, metrics)
        if payload.get("purpose") == ModelCompletionPurpose.CONTEXT_COMPACTION.value:
            # A compaction summary is not the step's answer; its tokens still count.
            return
        completion = payload.get("completion")
        completion = completion if type(completion) is dict else {}
        raw_finish_reason = completion.get("raw_finish_reason")
        self.raw_finish_reason = raw_finish_reason if type(raw_finish_reason) is str else None
        finish_reason = completion.get("finish_reason")
        if type(finish_reason) is not str:
            # Completions recorded before finish reasons were durable carry none.
            self.finish_reason = None
            return
        try:
            self.finish_reason = ModelFinishReason(finish_reason)
        except ValueError:
            self.finish_reason = ModelFinishReason.UNKNOWN

    def step_usage(self) -> StepUsage:
        return StepUsage(
            input_tokens=self.usage.input_tokens,
            output_tokens=self.usage.output_tokens,
            reasoning_tokens=self.usage.reasoning_output_tokens,
            cached_input_tokens=self.usage.cache.cached_input_tokens,
            total_tokens=self.usage.total_tokens,
            model_calls=self.model_calls,
            unmeasured_model_calls=self.unmeasured_model_calls,
        )

    def step_result(self, *, step_id: str, session_id: str, output: Any) -> StepResult:
        return StepResult(
            step_id=step_id,
            session_id=session_id,
            text=self.final_text,
            output=output,
            finish_reason=self.finish_reason,
            raw_finish_reason=self.raw_finish_reason,
            usage=self.step_usage(),
        )

    def record(self, event: Event) -> None:
        event_type = event.type
        if event_type == EventType.SESSION_STARTED:
            # Each run of the child starts the step's model calls afresh; a
            # resume or recovery of that run (session.resumed) keeps adding to it.
            self._reset_model_calls()
        if event_type in {EventType.SESSION_STARTED, EventType.SESSION_RESUMED}:
            epoch = event.payload.get("run_epoch")
            self.run_epoch = epoch if type(epoch) is int and epoch >= 0 else None
            self.failure = self.interrupted = None
            self.evidence = FailureEvidence()
        if event_type in {EventType.SESSION_FAILED, EventType.SESSION_INTERRUPTED}:
            self.evidence = event_failure_evidence(
                event.payload,
                session_id=event.session_id,
                event_id=event.id,
                interrupted=event_type == EventType.SESSION_INTERRUPTED,
            )
        elif event_type == EventType.SESSION_COMPLETED and self.run_epoch is not None:
            # Cancellation can arrive after native completion but before the
            # workflow receives the result. Preserve the exact terminal of the
            # executing epoch; completion alone is not settlement authority.
            self.evidence = FailureEvidence(
                session_id=event.session_id,
                run_epoch=self.run_epoch,
                terminal_event_id=event.id,
            )
        if event_type == EventType.MODEL_STARTED:
            self.text_buffer = []
        elif event_type == EventType.MODEL_TEXT_DELTA:
            self.text_buffer.append(str(event.payload.get("delta", "")))
        elif event_type == EventType.MODEL_COMPLETED:
            self.final_text = "".join(self.text_buffer)
            self._record_model_completed(event.payload)
        elif event_type == EventType.STRUCTURED_OUTPUT_VALIDATED:
            self.output = event.payload.get("output")
            self.output_validated = True
        elif event_type == EventType.SESSION_FAILED:
            self.failure = str(event.payload.get("error", "session failed"))
        elif event_type == EventType.SESSION_INTERRUPTED:
            self.interrupted = str(event.payload.get("interruption_type") or "interrupted")


class _GeneratedChildOwnership(Enum):
    NOT_GENERATED = "not_generated"
    UNCREATED = "uncreated"
    CREATED_UNATTACHED = "created_unattached"
    ATTACHED = "attached"

    @property
    def is_generated(self) -> bool:
        return self is not _GeneratedChildOwnership.NOT_GENERATED

    @property
    def is_created(self) -> bool:
        return self in {
            _GeneratedChildOwnership.CREATED_UNATTACHED,
            _GeneratedChildOwnership.ATTACHED,
        }


class WorkflowContext:
    """Per-run binding for helper state, journal access, and attempt fencing."""

    def __init__(
        self,
        *,
        app: CayuApp,
        spec: WorkflowSpec,
        session_id: str,
        journal: WorkflowJournal,
    ) -> None:
        self.app = app
        self.spec = copy_workflow_spec(spec)
        self._workflow_name = self.spec.name
        self.session_id = require_clean_nonblank(session_id, "session_id")
        self.journal = journal
        self.attempt_id = uuid4().hex
        self._session_create_reference_key = RuntimeSessionCreateClaimReferenceKey(
            key_id="workflow-attempt",
            secret=secrets.token_bytes(32),
        )
        self._auto_loop_name_used = False
        self._gated_loop_names: set[str] = set()
        self._claimed_step_ids: set[str] = set()
        self._claimed_step_ids_lock = asyncio.Lock()
        self._fence_established = False
        self._fence_lock = asyncio.Lock()
        self._execution_deadline = current_execution_deadline()
        self._anchor_loaded = False
        self._anchor = None

    async def execution_deadline(self) -> ExecutionDeadline:
        """Live boundary, including the durable anchor on recovery."""
        anchor = await self.app.session_store.load(self.session_id)
        self._execution_deadline = effective_deadline(
            self._execution_deadline,
            anchor.execution_deadline if anchor is not None else ExecutionDeadline(),
            current_execution_deadline(),
        )
        return self._execution_deadline

    async def remaining_seconds(self) -> float | None:
        return (await self.execution_deadline()).remaining_seconds()

    @property
    def workflow_name(self) -> str:
        return self._workflow_name

    def next_gated_loop_name(self) -> str:
        """Return the one safe automatic loop namespace.

        Additional loops need explicit names because resume replays ``run`` from
        the top, and call-order-derived names can shift when control flow shifts.
        """
        if self._auto_loop_name_used:
            raise ValueError(
                "Only one gated_loop per workflow run may use the automatic "
                "name; pass an explicit name= to every additional gated_loop "
                "so resume namespaces do not depend on execution order."
            )
        self._auto_loop_name_used = True
        return "loop0"

    def _register_gated_loop_name(self, loop_name: str) -> None:
        if loop_name in self._gated_loop_names:
            raise ValueError(
                f"Duplicate gated_loop name {loop_name!r} in workflow "
                f"{self.workflow_name!r}. Each loop needs a distinct namespace "
                "or completed items cross-skip between loops."
            )
        self._gated_loop_names.add(loop_name)

    async def _check_fence(self, *, establish: bool = True) -> None:
        """Verify this context is still the newest attempt.

        Terminal and custom events use ``establish=False`` so an older context
        cannot become newest merely by trying to publish a late event.
        """
        if not self._fence_established:
            async with self._fence_lock:
                if not self._fence_established:
                    if establish:
                        # ``event`` stamps attempt_id into every payload; the
                        # marker needs nothing more.
                        await self.journal.append(self.event(WORKFLOW_ATTEMPT_EVENT_TYPE))
                        self._fence_established = True
                    else:
                        latest = await self.journal.latest_attempt_id()
                        if latest is not None and latest != self.attempt_id:
                            self._raise_superseded(latest)
                        if latest is None:
                            await self.journal.append(self.event(WORKFLOW_ATTEMPT_EVENT_TYPE))
                            self._fence_established = True
        latest = await self.journal.latest_attempt_id()
        if latest is not None and latest != self.attempt_id:
            self._raise_superseded(latest)

    def _raise_superseded(self, latest_attempt_id: str) -> None:
        raise WorkflowSupersededError(
            f"Workflow run {self.session_id!r} was taken over by a newer "
            f"attempt ({latest_attempt_id!r}); this attempt ({self.attempt_id!r}) "
            "stops to avoid double-executing steps."
        )

    async def _append_current_attempt_event(self, event: Event) -> None:
        """Append a public workflow event only while this attempt is current."""
        if await self.journal.append_current_attempt(event, attempt_id=self.attempt_id):
            return
        latest = await self.journal.latest_attempt_id()
        if latest is not None:
            self._raise_superseded(latest)
        raise WorkflowSupersededError(
            f"Workflow run {self.session_id!r} no longer owns attempt "
            f"{self.attempt_id!r}; event {str(event.type)!r} was not journaled."
        )

    async def _workflow_anchor(self):
        """Load the run's anchor session once; it never changes during a run."""
        if not self._anchor_loaded:
            self._anchor = await self.app.session_store.load(self.session_id)
            self._anchor_loaded = True
        return self._anchor

    def event(
        self,
        event_type: EventType | str,
        *,
        payload: dict[str, Any] | None = None,
        agent_name: str | None = None,
    ) -> Event:
        """Build a workflow/custom event stamped with this context's attempt id."""
        validate_workflow_journal_event_type(event_type)
        return event_with_runtime_payload_authority(
            Event(
                type=event_type,
                session_id=self.session_id,
                workflow_name=self.workflow_name,
                agent_name=agent_name,
                payload={**(payload or {}), "attempt_id": self.attempt_id},
            ),
            "attempt_id",
        )

    async def _claim_step_id(self, step_id: str) -> None:
        """Reserve a durable step id for this in-process workflow execution."""
        async with self._claimed_step_ids_lock:
            if step_id in self._claimed_step_ids:
                raise DuplicateStepIdError(
                    _workflow_step_duplicate_message(
                        workflow_name=self.workflow_name,
                        step_id=step_id,
                    )
                )
            self._claimed_step_ids.add(step_id)

    async def _release_step_id(self, step_id: str) -> None:
        async with self._claimed_step_ids_lock:
            self._claimed_step_ids.discard(step_id)

    async def emit_custom_event(
        self,
        event_type: str,
        *,
        payload: dict[str, Any] | None = None,
        agent_name: str | None = None,
    ) -> Event:
        """Journal + return one custom workflow event.

        ``custom.cayu.`` is reserved so user events cannot forge or mask attempt
        fence markers.
        """
        event_type = validate_public_custom_event_type(event_type)
        await self._check_fence(establish=False)
        event = self.event(event_type, payload=payload, agent_name=agent_name)
        await self._append_current_attempt_event(event)
        return event

    async def start(self, payload: dict[str, Any] | None = None) -> Event:
        """Journal + return the ``workflow.started`` event. Use ``yield await``."""
        await self._check_fence()
        # From here this attempt owns the run's shared allocations. They are
        # recorded under this attempt, which the fence checks is still newest.
        self.app._environment_lifecycle.shared_allocations.open_owner(
            self.session_id, attempt_id=self.attempt_id, fence=self._shared_allocation_fence
        )
        boundary = await self.execution_deadline()
        boundary.require_admission("workflow_start")
        event = self.event(
            EventType.WORKFLOW_STARTED,
            payload={
                "workflow": self.workflow_name,
                **(payload or {}),
                **(
                    {"execution_deadline": boundary.inspection()}
                    if boundary.expires_at is not None
                    else {}
                ),
            },
        )
        await self._append_current_attempt_event(event)
        return event

    async def _shared_allocation_fence(self) -> None:
        await self._check_fence(establish=False)

    async def release_environments(self, *, outcome: str = "completed") -> None:
        """Release the allocations this run's steps share (copy-back, then disposal).

        ``completed()`` calls it first; call it yourself when the run ends some
        other way, for example in a ``finally`` around a run that can raise.
        ``WorkflowBase.execute`` does that for you. Steps that ran with
        ``allocation_scope="session"`` own their allocations and are unaffected.
        A superseded attempt raises instead of releasing what the newer one uses.
        """
        await self._check_fence(establish=False)
        await self.app._environment_lifecycle.shared_allocations.end_owner(
            self.session_id,
            outcome=require_clean_nonblank(outcome, "outcome"),
            attempt_id=self.attempt_id,
        )

    async def completed(self, payload: dict[str, Any] | None = None) -> Event:
        """Journal + return the ``workflow.completed`` event. Use ``yield await``.

        Releases the allocations this run's steps share first, so their work
        reaches the source workspace before the run reports completion.
        """
        await self._check_fence(establish=False)
        (await self.execution_deadline()).require_admission("workflow_completion")
        await self.release_environments(outcome="completed")
        event = self.event(
            EventType.WORKFLOW_COMPLETED,
            payload={"workflow": self.workflow_name, **(payload or {})},
        )
        await self._append_current_attempt_event(event)
        return event


class WorkflowBase(Workflow):
    """Base class for workflows authored as async generators."""

    def __init__(
        self,
        app: CayuApp,
        *,
        spec: WorkflowSpec | None = None,
        journal_factory: JournalFactory | None = None,
    ) -> None:
        if not isinstance(app, CayuApp):
            raise TypeError("WorkflowBase requires a CayuApp.")
        resolved_spec = spec if spec is not None else getattr(type(self), "spec", None)
        if not isinstance(resolved_spec, WorkflowSpec):
            raise ValueError(
                "A WorkflowBase needs a WorkflowSpec — set a class-level `spec` "
                "or pass `spec=` to the constructor."
            )
        self.app = app
        self.spec = copy_workflow_spec(resolved_spec)
        self._journal_factory = journal_factory or _default_journal_factory
        if journal_factory is not None:
            # Recovery asks this journal whether a crashed run has ended, so it
            # can dispose of the sandboxes the run's steps shared.
            app._environment_lifecycle.shared_allocations.register_workflow_journal(
                self.spec.name, journal_factory
            )

    @keeps_owner_cancellation
    async def execute(
        self, session_id: str, *, execution_deadline: ExecutionDeadline | None = None
    ):
        """Execute with Runtime cancellation and the original durable expiry on resume."""
        anchor = await self.app.session_store.load(session_id)
        boundary = effective_deadline(
            execution_deadline or ExecutionDeadline(),
            current_execution_deadline(),
            anchor.execution_deadline if anchor is not None else ExecutionDeadline(),
        )
        if anchor is not None:
            if (
                execution_deadline is not None
                and execution_deadline.expires_at is not None
                and (
                    anchor.execution_deadline.expires_at is None
                    or execution_deadline.expires_at < anchor.execution_deadline.expires_at
                )
            ):
                raise ValueError("Cannot tighten an existing workflow on resume; create a child.")
            boundary = resumed_execution_deadline(anchor.execution_deadline)
        boundary.require_admission("workflow")
        outcome: str | None = "failed"
        # The contexts this execution's own run builds, so cleanup acts as
        # this execution's attempt and never as another execution's.
        contexts: list[WorkflowContext] = []
        try:
            async with contextlib.aclosing(
                deadline_stream(
                    _reporting_contexts(self.run(session_id), contexts),
                    boundary,
                    independent_deadline=execution_deadline,
                )
            ) as stream:
                async for event in stream:
                    yield event
            outcome = "completed"
        except WorkflowSupersededError:
            # A newer attempt owns the run, and the sandbox its steps use.
            outcome = None
            raise
        except (asyncio.CancelledError, GeneratorExit):
            outcome = "interrupted"
            raise
        finally:
            # A run that ended without completed() still releases what its
            # steps shared; completed() already released the rest.
            # Release only as the attempt this execution ran, so a newer attempt
            # that took the run over keeps its sandbox however this one ended.
            context = next(
                (built for built in reversed(contexts) if built.session_id == session_id), None
            )
            try:
                if outcome is not None and context is not None:
                    await self.app._environment_lifecycle.shared_allocations.end_owner(
                        session_id, outcome=outcome, attempt_id=context.attempt_id
                    )
            except Exception:
                if outcome == "completed":
                    raise
                logger.warning(
                    "Releasing shared environments of workflow run %s failed.",
                    session_id,
                    exc_info=True,
                )

    def context(self, session_id: str) -> WorkflowContext:
        """Build the per-run context (and its journal) for one workflow run."""
        session_id = require_clean_nonblank(session_id, "session_id")
        context_spec = copy_workflow_spec(self.spec)
        journal_context = WorkflowJournalContext(
            session_store=self.app.session_store,
            session_id=session_id,
            workflow_name=context_spec.name,
            emit_events=self.app._workflow_event_emitter(session_id),
            reserve_step_started=self.app._workflow_step_reserver(
                session_id,
                context_spec.name,
            ),
        )
        journal = self._journal_factory(journal_context)
        context = WorkflowContext(
            app=self.app,
            spec=context_spec,
            session_id=session_id,
            journal=journal,
        )
        reported = _EXECUTION_CONTEXTS.get()
        if reported is not None:
            reported.append(context)
        return context


def _resolve_structured_output(
    schema: dict[str, Any] | None,
    structured_output: StructuredOutputSpec | None,
    step_id: str,
) -> StructuredOutputSpec | None:
    if schema is not None and structured_output is not None:
        raise ValueError("Pass either `schema=` or `structured_output=`, not both.")
    if structured_output is not None:
        return structured_output
    if schema is None:
        return None
    return StructuredOutputSpec(
        name=step_id,
        json_schema=schema,
        strategy=StructuredOutputStrategy.TOOL,
        max_retries=2,
        repair_prompt=(
            "Call the structured-output tool again with an `output` value that "
            "matches the schema exactly."
        ),
    )


def _workflow_step_duplicate_message(
    *,
    workflow_name: str,
    step_id: str,
) -> str:
    return (
        f"Duplicate step_id {step_id!r} in workflow {workflow_name!r}. "
        "Each logical step in one workflow execution needs a distinct step_id."
    )


def _workflow_lineage_from_anchor(
    ctx: WorkflowContext,
    anchor,
) -> tuple[str | None, str]:
    if (
        anchor is not None
        and anchor.provider_name == WORKFLOW_JOURNAL_PROVIDER
        and anchor.metadata.get("cayu.workflow") == ctx.workflow_name
    ):
        return ctx.session_id, anchor.causal_budget_id or ctx.session_id
    return None, ctx.session_id


class _StepInvocation(Coroutine[Any, Any, StepResult]):
    def __init__(
        self,
        ctx: WorkflowContext,
        *,
        agent: str,
        step_id: str,
        prompt: str | None,
        messages: list[Message] | None,
        schema: dict[str, Any] | None,
        structured_output: StructuredOutputSpec | None,
        session_id: str | None,
        run_options: StepRunOptions | None,
    ) -> None:
        self.ctx = ctx
        self.step_id = require_clean_nonblank(step_id, "step_id")
        if self.step_id.startswith(_GATED_ITEM_PREFIX):
            raise ValueError(
                f"step_id {self.step_id!r} uses the reserved {_GATED_ITEM_PREFIX!r} "
                "namespace; gated_loop journals its items there, and a matching "
                "step_id would make the loop silently skip that item on resume."
            )
        self.workflow_name = ctx.workflow_name
        self._agent = agent
        self._prompt = prompt
        self._messages = messages
        self._schema = schema
        self._structured_output = structured_output
        self._session_id = session_id
        self._run_options = run_options
        self._parallel_claimed = False
        self._coro: Coroutine[Any, Any, StepResult] | None = None

    async def claim_for_parallel(self) -> None:
        if self._coro is not None:
            raise TypeError("parallel() received a step() awaitable that was already started.")
        await self.ctx._claim_step_id(self.step_id)
        self._parallel_claimed = True

    async def release_parallel_claim(self) -> None:
        if self._parallel_claimed:
            await self.ctx._release_step_id(self.step_id)
            self._parallel_claimed = False

    def _ensure_coro(self) -> Coroutine[Any, Any, StepResult]:
        if self._coro is None:
            self._coro = _run_step_in_turn(
                self.ctx,
                agent=self._agent,
                step_id=self.step_id,
                prompt=self._prompt,
                messages=self._messages,
                schema=self._schema,
                structured_output=self._structured_output,
                session_id=self._session_id,
                run_options=self._run_options,
                preclaimed_step_id=self._parallel_claimed,
            )
        return self._coro

    def send(self, value: Any) -> Any:
        return self._ensure_coro().send(value)

    def throw(self, *args: Any) -> Any:
        return self._ensure_coro().throw(*args)

    def close(self) -> None:
        if self._coro is not None:
            self._coro.close()

    def __await__(self):
        return self._ensure_coro().__await__()


def step(
    ctx: WorkflowContext,
    *,
    agent: str,
    step_id: str,
    prompt: str | None = None,
    messages: list[Message] | None = None,
    schema: dict[str, Any] | None = None,
    structured_output: StructuredOutputSpec | None = None,
    session_id: str | None = None,
    run_options: StepRunOptions | None = None,
) -> Coroutine[Any, Any, StepResult]:
    """Run one child agent session and return a typed :class:`StepResult`.

    Progress is journaled under the workflow run id. Child failures and
    interruptions raise :class:`StepError`; takeover raises
    :class:`WorkflowSupersededError`.
    """
    if not isinstance(ctx, WorkflowContext):
        raise TypeError("step() requires a WorkflowContext.")
    return _StepInvocation(
        ctx,
        agent=agent,
        step_id=step_id,
        prompt=prompt,
        messages=messages,
        schema=schema,
        structured_output=structured_output,
        session_id=session_id,
        run_options=run_options,
    )


async def _run_step_in_turn(
    ctx: WorkflowContext,
    *,
    run_options: StepRunOptions | None,
    step_id: str,
    **options: Any,
) -> StepResult:
    """Run the step, holding the run's writer turn throughout when it asks for one."""
    if type(run_options) is not StepRunOptions or not run_options.serialize_writers:
        return await _run_step(ctx, run_options=run_options, step_id=step_id, **options)
    turns = ctx.app._environment_lifecycle.shared_allocations.writer_turns
    async with turns.turn(ctx.session_id, holder=step_id):
        return await _run_step(ctx, run_options=run_options, step_id=step_id, **options)


async def _run_step(
    ctx: WorkflowContext,
    *,
    agent: str,
    step_id: str,
    prompt: str | None,
    messages: list[Message] | None,
    schema: dict[str, Any] | None,
    structured_output: StructuredOutputSpec | None,
    session_id: str | None,
    run_options: StepRunOptions | None,
    preclaimed_step_id: bool,
) -> StepResult:
    agent = require_clean_nonblank(agent, "agent")
    step_id = require_clean_nonblank(step_id, "step_id")
    if (prompt is None) == (messages is None):
        raise ValueError("Pass exactly one of `prompt=` or `messages=`.")
    if run_options is not None and type(run_options) is not StepRunOptions:
        raise TypeError("run_options must be a StepRunOptions instance.")
    opts = run_options or StepRunOptions()
    spec = _resolve_structured_output(schema, structured_output, step_id)
    run_messages = messages if messages is not None else [Message.text("user", prompt or "")]
    if not preclaimed_step_id:
        await ctx._claim_step_id(step_id)
    await ctx._check_fence()

    completed_child_session_id, started_child_session_id = await ctx.journal.step_replay_ids(
        step_id=step_id,
        attempt_id=ctx.attempt_id,
    )
    if completed_child_session_id is not None:
        completed_child = await ctx.app.session_store.load(completed_child_session_id)
        if completed_child is not None and completed_child.status == SessionStatus.COMPLETED:
            return await _step_result_from_completed_child(
                ctx,
                step_id=step_id,
                child_session_id=completed_child_session_id,
                structured_output=spec,
            )

    (await ctx.execution_deadline()).require_admission("workflow_step")
    child_session_id = session_id
    child_session_has_runtime_authority = False
    generated_child_ownership = _GeneratedChildOwnership.NOT_GENERATED
    generated_child_claim_id: str | None = None
    retry_deadline = ExecutionDeadline()
    failed_started_child_session_id: str | None = None
    if child_session_id is None and started_child_session_id is not None:
        started_child = await ctx.app.session_store.load(started_child_session_id)
        if started_child is not None and started_child.status == SessionStatus.FAILED:
            failed_started_child_session_id = started_child_session_id
            retry_deadline = started_child.execution_deadline
        if started_child is None or started_child.status != SessionStatus.FAILED:
            if started_child is not None and started_child.status in _LIVE_CHILD_STATUSES:
                await recover_unattended(
                    ctx.app,
                    IncompleteSessionRecoveryRequest(
                        session_id=started_child_session_id,
                        reason="workflow_step_replay_recovered_started_child",
                        metadata={"workflow": ctx.workflow_name, "step_id": step_id},
                    ),
                )
            child_session_id = started_child_session_id
            # The durable workflow journal, rather than this invocation's
            # caller, selected the replay identity.
            child_session_has_runtime_authority = True
    if child_session_id is None:
        generated_child_claim_id = sha256(
            canonical_durable_json_bytes(
                [
                    "cayu-workflow-step-spawn-v1",
                    ctx.workflow_name,
                    step_id,
                    failed_started_child_session_id,
                ],
                "workflow step spawn identity",
            )
        ).hexdigest()
        child_session_id = generate_child_session_id(
            kind=ChildSessionKind.WORKFLOW_STEP,
            parent_session_id=ctx.session_id,
            logical_spawn_id=generated_child_claim_id,
        )
        child_session_has_runtime_authority = True
        generated_child_ownership = _GeneratedChildOwnership.UNCREATED

    # Resume onto an already-started child reuses its journaled STARTED record;
    # appending a second one would leave unpaired started/completed events.
    started_event: Event | None = None
    if child_session_id != started_child_session_id:
        started_event = ctx.event(
            EventType.WORKFLOW_STEP_STARTED,
            agent_name=agent,
            payload={
                "step_id": step_id,
                "agent": agent,
                "child_session_id": child_session_id,
            },
        )
        if child_session_has_runtime_authority:
            started_event = event_with_runtime_payload_authority(
                started_event,
                "child_session_id",
            )
        if not generated_child_ownership.is_generated:
            replayed = await _reserve_step_started(
                ctx,
                step_id=step_id,
                started_event=started_event,
                structured_output=spec,
            )
            if replayed is not None:
                return replayed
            started_event = None
    # The shipped journal anchors a session under the workflow run id, ensured
    # by the attempt-fence append above. When present, record lineage so budget
    # roll-ups and parent/child views span the whole workflow; custom journals
    # that do not anchor a session still keep children budget-linked to the
    # workflow id.
    anchor = await ctx._workflow_anchor()
    parent_session_id, causal_budget_id = _workflow_lineage_from_anchor(ctx, anchor)
    request = RunRequest(
        execution_deadline=effective_deadline(
            await ctx.execution_deadline(), retry_deadline, opts.execution_deadline
        ),
        agent_name=agent,
        session_id=child_session_id,
        messages=run_messages,
        structured_output=spec,
        target=opts.target,
        failover=opts.failover,
        environment_name=opts.environment_name,
        labels=opts.labels,
        metadata=opts.metadata,
        budget_limits=opts.budget_limits,
        retry_policy=opts.retry_policy,
        task_id=opts.task_id,
        task_worker_id=opts.task_worker_id,
        task_lease_expires_at=opts.task_lease_expires_at,
        parent_session_id=parent_session_id,
        causal_budget_id=causal_budget_id,
    )
    run_default_overrides: dict[str, object] = {}
    if "max_steps" in opts.model_fields_set:
        run_default_overrides["max_steps"] = opts.max_steps
    if "limits" in opts.model_fields_set:
        run_default_overrides["limits"] = opts.limits
    if "thinking" in opts.model_fields_set:
        run_default_overrides["thinking"] = opts.thinking
    if run_default_overrides:
        request = request.model_copy(update=run_default_overrides)
    request_authority: list[str] = []
    if child_session_has_runtime_authority:
        request_authority.append("session_id")
    if parent_session_id is not None:
        # A parent is returned only when the journal anchor was positively
        # loaded and identified as this workflow's runtime-owned session.
        request_authority.extend(("parent_session_id", "causal_budget_id"))
    if request_authority:
        request = run_request_with_runtime_generated_authority(
            request,
            *request_authority,
        )
    request = run_request_with_runtime_invocation(
        request,
        source=SessionExecutionSource.WORKFLOW_STEP,
    )
    session_create_claim: object | None = None
    session_create_reference: RuntimeSessionCreateClaimReference | None = None
    if generated_child_ownership.is_generated:
        if generated_child_claim_id is None:  # pragma: no cover - state invariant
            raise AssertionError("Generated workflow child is missing its durable claim id.")
        session_create_reference = runtime_session_create_claim_reference(
            request,
            operation_id=generated_child_claim_id,
            key=ctx._session_create_reference_key,
        )
        request, session_create_claim = run_request_with_runtime_session_create_claim_reference(
            request,
            session_create_reference,
            operation_id=generated_child_claim_id,
            key=ctx._session_create_reference_key,
        )
        # Compute the exact redacted request fingerprint for pre-create
        # reconstruction without exposing runtime-owned metadata to adapters
        # that wrap the public app.run boundary.
        prepare_run_request(request, redactor=ctx.app._secret_redactor)

    # Narrow the attempt-fence-to-create window after all request preparation.
    # A newer workflow attempt should win before either contender mutates the
    # session store, especially when both derive the same durable child id.
    await ctx._check_fence(establish=False)
    # Steps that share an allocation scope keep it until this workflow run ends.
    # Claimed with no await after the fence check, so a superseded attempt
    # can never take ownership back from a newer one.
    shared_allocations = ctx.app._environment_lifecycle.shared_allocations
    shared_allocations.open_owner(
        ctx.session_id, attempt_id=ctx.attempt_id, fence=ctx._shared_allocation_fence
    )
    if opts.allocation_scope is not None:
        shared_allocations.assign_session_scope(
            child_session_id, opts.allocation_scope, owner_session_id=ctx.session_id
        )
    if opts.copy_back == "after_step":
        shared_allocations.assign_session_copy_back(
            child_session_id, owner_session_id=ctx.session_id
        )
    existing_child = await ctx.app.session_store.load(child_session_id)
    if existing_child is not None:
        if generated_child_ownership.is_generated:
            deferred_input = await ctx.app.session_store.load_deferred_interaction_input(
                child_session_id
            )
            if (
                session_create_reference is None
                or generated_child_claim_id is None
                or (
                    authenticate_runtime_session_create_claim_reference(
                        existing_child,
                        deferred_input,
                        session_create_claim,
                        session_create_reference,
                        request=request,
                        operation_id=generated_child_claim_id,
                        parent_session=anchor if parent_session_id is not None else None,
                        key=ctx._session_create_reference_key,
                    ).disposition
                    is not RuntimeSessionCreateClaimAuthenticationDisposition.MATCHING_SESSION
                )
            ):
                raise StepError(
                    f"generated child session identity collision: {child_session_id!r}",
                    step_id=step_id,
                    session_id=child_session_id,
                )
            if started_event is None:  # pragma: no cover - generated-child invariant
                raise AssertionError("Reconstructed workflow child is missing its start event.")
            replayed = await _reserve_step_started(
                ctx,
                step_id=step_id,
                started_event=started_event,
                structured_output=spec,
            )
            if replayed is not None:
                return replayed
            generated_child_ownership = _GeneratedChildOwnership.ATTACHED
            if existing_child.status in _LIVE_CHILD_STATUSES:
                await recover_unattended(
                    ctx.app,
                    IncompleteSessionRecoveryRequest(
                        session_id=child_session_id,
                        reason="workflow_step_reconstructed_unacknowledged_child",
                        metadata={"workflow": ctx.workflow_name, "step_id": step_id},
                    ),
                )
                reloaded_child = await ctx.app.session_store.load(child_session_id)
                if reloaded_child is None:  # pragma: no cover - store contract violation
                    raise StepError(
                        "generated workflow child disappeared during recovery",
                        step_id=step_id,
                        session_id=child_session_id,
                    )
                existing_child = reloaded_child
        if existing_child.status == SessionStatus.COMPLETED:
            result = await _step_result_from_completed_child(
                ctx,
                step_id=step_id,
                child_session_id=child_session_id,
                structured_output=spec,
            )
            # The child ended but its step wasn't journaled, so its copy-back
            # may not have happened (or conflicted); copy back before journaling.
            await _copy_back_after_step(
                ctx,
                opts,
                step_id=step_id,
                child_session_id=child_session_id,
                child=existing_child,
            )
            await _append_step_completed(ctx, agent, result)
            return result
        if existing_child.status == SessionStatus.INTERRUPTED:
            replay_state = await _child_failure_state(ctx, child_session_id)
            interrupted = replay_state.interrupted or "interrupted"
            raise StepError(
                f"child session interrupted ({interrupted}); "
                f"resolve the pause on session {child_session_id!r} before re-running",
                evidence=replay_state.evidence,
                workflow_attempt_id=ctx.attempt_id,
                step_id=step_id,
                session_id=child_session_id,
            )
        if existing_child.status == SessionStatus.FAILED:
            replay_state = await _child_failure_state(ctx, child_session_id)
            raise StepError(
                f"child session already failed: {child_session_id!r}",
                evidence=replay_state.evidence,
                workflow_attempt_id=ctx.attempt_id,
                step_id=step_id,
                session_id=child_session_id,
            )
        raise StepError(
            f"child session {child_session_id!r} already exists with status "
            f"{existing_child.status.value}; wait for it to finish or use a distinct session id",
            step_id=step_id,
            session_id=child_session_id,
        )

    try:
        request.execution_deadline.require_admission("workflow_step")
    except ExecutionDeadlineExceeded as exc:
        (await ctx.execution_deadline()).require_admission("workflow_step")
        raise StepError(
            str(exc),
            step_id=step_id,
            session_id=child_session_id,
            workflow_attempt_id=ctx.attempt_id,
            evidence=exception_evidence(exc),
        ) from exc
    state = _StepRunEventState()
    capture_structured_output = spec is not None
    if capture_structured_output:
        ctx.app._session_engine.prepare_workflow_structured_output(child_session_id)
    run_stream = ctx.app.run(request)

    async def close_unattached_generated_child() -> None:
        if generated_child_ownership is _GeneratedChildOwnership.CREATED_UNATTACHED:
            await _close_unattached_generated_child(
                ctx,
                child_session_id=child_session_id,
                run_stream=run_stream,
                step_id=step_id,
            )

    async def authenticate_unacknowledged_generated_child() -> bool:
        nonlocal generated_child_ownership
        if (
            generated_child_ownership is not _GeneratedChildOwnership.UNCREATED
            or session_create_claim is None
            or session_create_reference is None
            or generated_child_claim_id is None
        ):
            return False
        created = await ctx.app.session_store.load(child_session_id)
        deferred_input = await ctx.app.session_store.load_deferred_interaction_input(
            child_session_id
        )
        if (
            authenticate_runtime_session_create_claim_reference(
                created,
                deferred_input,
                session_create_claim,
                session_create_reference,
                request=request,
                operation_id=generated_child_claim_id,
                parent_session=anchor if parent_session_id is not None else None,
                key=ctx._session_create_reference_key,
            ).disposition
            is not RuntimeSessionCreateClaimAuthenticationDisposition.MATCHING_SESSION
        ):
            return False
        generated_child_ownership = _GeneratedChildOwnership.CREATED_UNATTACHED
        assert created is not None  # authenticated exact create claim
        state.run_epoch = created.run_epoch
        if started_event is None:  # pragma: no cover - generated-child invariant
            raise AssertionError("Unacknowledged workflow child is missing its start event.")
        if not await ctx.journal.append_step_started(
            started_event,
            attempt_id=ctx.attempt_id,
        ):
            generated_child_ownership = _GeneratedChildOwnership.UNCREATED
            latest_attempt_id = await ctx.journal.latest_attempt_id()
            if latest_attempt_id is not None:
                ctx._raise_superseded(latest_attempt_id)
            raise WorkflowSupersededError(
                f"Workflow step {step_id!r} no longer owns its durable reservation."
            )
        generated_child_ownership = _GeneratedChildOwnership.ATTACHED
        return True

    async def recover_authenticated_unacknowledged_child(*, reason: str) -> bool:
        if not await authenticate_unacknowledged_generated_child():
            return False
        await recover_unattended(
            ctx.app,
            IncompleteSessionRecoveryRequest(
                session_id=child_session_id,
                reason=reason,
                metadata={"workflow": ctx.workflow_name, "step_id": step_id},
            ),
        )
        return True

    def observed_child_failure_evidence(exc: BaseException) -> FailureEvidence:
        evidence = exception_evidence(exc)
        if state.run_epoch is None:
            # A requested/generated id alone is not proof a child was created.
            return evidence
        evidence = evidence.model_copy(
            update={
                "session_id": child_session_id,
                "run_epoch": state.run_epoch,
                "terminal_event_id": None,
            }
        )
        return evidence

    async def collect_child_failure_evidence(exc: BaseException) -> FailureEvidence:
        evidence = observed_child_failure_evidence(exc)
        retain_child_failure_identity(exc, evidence)
        if state.run_epoch is None:
            return evidence
        # A missing terminal or failed diagnostic read must retain known identity
        # without promoting it into settlement evidence. Stream IDs may be aliases.
        with contextlib.suppress(Exception):
            durable = await _child_failure_state(ctx, child_session_id)
            if (
                durable.run_epoch in (None, state.run_epoch)
                and durable.evidence.session_id == child_session_id
                and durable.evidence.run_epoch == state.run_epoch
            ):
                evidence = evidence.model_copy(
                    update={
                        "terminal_event_id": durable.evidence.terminal_event_id,
                        "secondary_failures": evidence.secondary_failures
                        or durable.evidence.secondary_failures,
                    }
                )
        return evidence

    try:
        if started_event is not None:
            # The store's session create is the atomic ownership boundary for a
            # runtime-generated id. Pause after that create succeeds, then bind
            # only the proven-owned child to the workflow journal. A concurrent
            # foreign create therefore fails before any durable workflow event
            # can reference its identity or any model request can begin.
            first_event = await anext(run_stream)
            generated_child_ownership = _GeneratedChildOwnership.CREATED_UNATTACHED
            state.record(first_event)
            replayed = await _reserve_step_started(
                ctx,
                step_id=step_id,
                started_event=started_event,
                structured_output=spec,
            )
            if replayed is not None:
                await _close_unattached_generated_child(
                    ctx,
                    child_session_id=child_session_id,
                    run_stream=run_stream,
                    step_id=step_id,
                )
                if capture_structured_output:
                    ctx.app._session_engine.discard_workflow_structured_output(child_session_id)
                return replayed
            generated_child_ownership = _GeneratedChildOwnership.ATTACHED
        async for event in run_stream:
            state.record(event)
    except asyncio.CancelledError as cancellation:
        if capture_structured_output:
            ctx.app._session_engine.discard_workflow_structured_output(child_session_id)

        cancellation_evidence = observed_child_failure_evidence(cancellation)
        close_failed = False

        async def settle_cancelled_child(signal: asyncio.CancelledError) -> None:
            nonlocal generated_child_ownership, cancellation_evidence, close_failed
            try:
                aclose = getattr(run_stream, "aclose", None)
                if aclose is not None:
                    try:
                        await aclose()
                    except (Exception, asyncio.CancelledError):
                        close_failed = True
                await authenticate_unacknowledged_generated_child()
                if (
                    not generated_child_ownership.is_generated
                    or generated_child_ownership.is_created
                ):
                    await recover_unattended(
                        ctx.app,
                        IncompleteSessionRecoveryRequest(
                            session_id=child_session_id,
                            reason="workflow_step_cancelled",
                            metadata={"workflow": ctx.workflow_name, "step_id": step_id},
                        ),
                    )
            finally:
                cancellation_evidence = await collect_child_failure_evidence(signal)

        signal = cancellation
        settlement_task = asyncio.create_task(
            capture_awaitable_outcome(lambda: settle_cancelled_child(signal))
        )
        settlement = await await_shielded_task_outcome(
            settlement_task,
            cancellation=cancellation,
        )
        settlement_failure = settlement.error or (
            settlement.result.error if settlement.result is not None else None
        )
        if settlement_failure is not None:
            cancellation.add_note(
                f"Workflow child cancellation settlement failed: {type(settlement_failure).__name__}."
            )
        authoritative_cancellation = settlement.cancellation or cancellation
        retain_child_failure_identity(
            authoritative_cancellation,
            cancellation_evidence.model_copy(
                update={
                    "secondary_failures": cancellation_evidence.secondary_failures
                    or close_failed
                    or settlement_failure is not None,
                }
            ),
        )
        await redeliver_task_cancellation(
            settlement.cancellation_requests_consumed,
            cancellation=authoritative_cancellation,
        )
        if authoritative_cancellation is cancellation:
            raise
        raise authoritative_cancellation from None
    except StepError:
        if capture_structured_output:
            ctx.app._session_engine.discard_workflow_structured_output(child_session_id)
        raise
    except WorkflowSupersededError:
        if capture_structured_output:
            ctx.app._session_engine.discard_workflow_structured_output(child_session_id)
        await close_unattached_generated_child()
        raise
    except Exception as exc:
        if capture_structured_output:
            ctx.app._session_engine.discard_workflow_structured_output(child_session_id)
        reconcile_deadline = exception_evidence(exc).classification == "deadline"
        if generated_child_ownership is _GeneratedChildOwnership.UNCREATED or reconcile_deadline:
            reconciliation_evidence = observed_child_failure_evidence(exc)

            async def reconcile_child_failure(signal: Exception) -> None:
                nonlocal reconciliation_evidence
                try:
                    if generated_child_ownership is _GeneratedChildOwnership.UNCREATED:
                        await recover_authenticated_unacknowledged_child(
                            reason="workflow_step_create_acknowledgement_lost"
                        )
                    elif reconcile_deadline:
                        # Native stream timeouts arrive as ordinary exceptions.
                        # Reuse owned recovery to reconcile completion publication
                        # before collecting the exact invocation's terminal ID.
                        await recover_unattended(
                            ctx.app,
                            IncompleteSessionRecoveryRequest(
                                session_id=child_session_id,
                                reason="workflow_step_deadline",
                                metadata={"workflow": ctx.workflow_name, "step_id": step_id},
                            ),
                        )
                finally:
                    # Authentication may establish identity before recovery fails.
                    # Keep lookup inside the shield, including repeated cancellation.
                    reconciliation_evidence = observed_child_failure_evidence(signal)
                    reconciliation_evidence = await collect_child_failure_evidence(signal)
                    retain_child_failure_identity(signal, reconciliation_evidence)

            reconciliation_signal = exc
            reconciliation_task = asyncio.create_task(
                capture_awaitable_outcome(lambda: reconcile_child_failure(reconciliation_signal))
            )
            reconciliation = await await_shielded_task_outcome(reconciliation_task)
            reconciliation_failure = reconciliation.error or (
                reconciliation.result.error if reconciliation.result is not None else None
            )
            if reconciliation.cancellation is not None:
                retain_child_failure_identity(
                    reconciliation.cancellation,
                    reconciliation_evidence.model_copy(
                        update={
                            "secondary_failures": reconciliation_evidence.secondary_failures
                            or reconciliation_failure is not None,
                        }
                    ),
                )
                if reconciliation_failure is not None:
                    reconciliation.cancellation.add_note(
                        "Workflow child create reconciliation failed: "
                        f"{type(reconciliation_failure).__name__}."
                    )
                raise reconciliation.cancellation from None
            if reconciliation_failure is not None:
                exc.add_note(
                    "Workflow child create reconciliation failed: "
                    f"{type(reconciliation_failure).__name__}."
                )
        else:
            await close_unattached_generated_child()
        if (
            isinstance(exc, BaseExceptionGroup)
            and exc.subgroup(
                (asyncio.CancelledError, DuplicateStepIdError, WorkflowSupersededError)
            )
            is not None
        ):
            raise
        evidence = await collect_child_failure_evidence(exc)
        retain_child_failure_identity(exc, evidence)
        (await ctx.execution_deadline()).require_admission("workflow_step_completion")
        raise StepError(
            str(exc),
            evidence=evidence,
            workflow_attempt_id=ctx.attempt_id,
            step_id=step_id,
            session_id=child_session_id,
        ) from exc
    except BaseException as exc:
        if capture_structured_output:
            ctx.app._session_engine.discard_workflow_structured_output(child_session_id)
        await close_unattached_generated_child()
        if isinstance(exc, BaseExceptionGroup):
            retain_child_failure_identity(exc, await collect_child_failure_evidence(exc))
        raise

    raw_output_available = False
    raw_output = None
    if capture_structured_output:
        (
            raw_output_available,
            raw_output,
        ) = ctx.app._session_engine.take_workflow_structured_output(child_session_id)
    if state.failure is not None or state.interrupted is not None:
        try:
            (await ctx.execution_deadline()).require_admission("workflow_step_completion")
        except BaseException as exc:
            retain_child_failure_identity(exc, await collect_child_failure_evidence(exc))
            raise
        # Public stream IDs can be presentation aliases. Only a store event is
        # a durable reference, and it must belong to the observed run epoch.
        evidence = state.evidence.model_copy(update={"terminal_event_id": None})
        with contextlib.suppress(Exception):
            durable_state = await _child_failure_state(ctx, child_session_id)
            if state.run_epoch is not None and durable_state.evidence.run_epoch == state.run_epoch:
                evidence = durable_state.evidence
        state.evidence = evidence
    if state.failure is not None:
        raise StepError(
            state.failure,
            step_id=step_id,
            session_id=child_session_id,
            evidence=state.evidence,
            workflow_attempt_id=ctx.attempt_id,
        )
    if state.interrupted is not None:
        if _current_task_is_cancelling():
            raise asyncio.CancelledError()
        raise StepError(
            f"child session interrupted ({state.interrupted}); "
            f"resolve the pause on session {child_session_id!r} before re-running",
            evidence=state.evidence,
            workflow_attempt_id=ctx.attempt_id,
            step_id=step_id,
            session_id=child_session_id,
        )

    if raw_output_available:
        output = raw_output
    elif state.output_validated:
        output = await _resolve_structured_step_output(
            ctx,
            child_session_id,
            spec,
            state.output,
        )
    else:
        output = state.output
    result = state.step_result(step_id=step_id, session_id=child_session_id, output=output)
    await _copy_back_after_step(ctx, opts, step_id=step_id, child_session_id=child_session_id)
    await _append_step_completed(ctx, agent, result)
    return result


async def _copy_back_after_step(
    ctx: WorkflowContext,
    opts: StepRunOptions,
    *,
    step_id: str,
    child_session_id: str,
    child: Session | None = None,
) -> None:
    """Copy the step's shared work back to the source, for ``copy_back="after_step"``.

    It runs before ``workflow.step.completed`` is journaled, so a step whose
    completion is journaled has had its copy-back. A conflict or other failure
    raises ``StepError`` and journals nothing: the allocation keeps the work,
    marked as unpublished so a failed run's release doesn't dispose of it, and
    a resumed run retries the copy-back before journaling this step.
    """
    if opts.copy_back != "after_step":
        return
    if child is None:
        child = await ctx.app.session_store.load(child_session_id)
    if child is None:
        return
    await ctx._check_fence(establish=False)
    try:
        await ctx.app._environment_lifecycle.shared_allocations.copy_back_session(
            child.id, owner_session_id=ctx.session_id, environment_name=child.environment_name
        )
    except Exception as exc:
        raise StepError(
            f"step {step_id!r} finished, but copying its shared work back to the source "
            f"failed ({type(exc).__name__}); the work stays in the shared allocation",
            step_id=step_id,
            session_id=child.id,
            evidence=exception_evidence(exc),
            workflow_attempt_id=ctx.attempt_id,
        ) from exc


async def _reserve_step_started(
    ctx: WorkflowContext,
    *,
    step_id: str,
    started_event: Event,
    structured_output: StructuredOutputSpec | None,
) -> StepResult | None:
    if await ctx.journal.append_step_started(
        started_event,
        attempt_id=ctx.attempt_id,
    ):
        return None
    completed_child_session_id, _ = await ctx.journal.step_replay_ids(
        step_id=step_id,
        attempt_id=ctx.attempt_id,
    )
    if completed_child_session_id is not None:
        completed_child = await ctx.app.session_store.load(completed_child_session_id)
        if completed_child is not None and completed_child.status == SessionStatus.COMPLETED:
            return await _step_result_from_completed_child(
                ctx,
                step_id=step_id,
                child_session_id=completed_child_session_id,
                structured_output=structured_output,
            )
    raise WorkflowSupersededError(
        f"Workflow step {step_id!r} in run {ctx.session_id!r} was already "
        "reserved by another attempt; this attempt stops to avoid "
        "double-executing the child session."
    )


async def _close_unattached_generated_child(
    ctx: WorkflowContext,
    *,
    child_session_id: str,
    run_stream: AsyncIterator[Event],
    step_id: str,
) -> None:
    aclose = getattr(run_stream, "aclose", None)
    if aclose is not None:
        await aclose()
    await recover_unattended(
        ctx.app,
        IncompleteSessionRecoveryRequest(
            session_id=child_session_id,
            reason="workflow_step_reservation_lost",
            metadata={"workflow": ctx.workflow_name, "step_id": step_id},
        ),
    )


async def _append_step_completed(
    ctx: WorkflowContext,
    agent: str,
    result: StepResult,
) -> None:
    completed_event = event_with_runtime_payload_authority(
        ctx.event(
            EventType.WORKFLOW_STEP_COMPLETED,
            agent_name=agent,
            payload={
                "step_id": result.step_id,
                "child_session_id": result.session_id,
                "has_output": result.has_output,
            },
        ),
        "child_session_id",
    )
    if not await ctx.journal.append_current_attempt(
        completed_event,
        attempt_id=ctx.attempt_id,
    ):
        latest = await ctx.journal.latest_attempt_id()
        if latest is not None:
            ctx._raise_superseded(latest)
        raise WorkflowSupersededError(
            f"Workflow run {ctx.session_id!r} no longer owns attempt "
            f"{ctx.attempt_id!r}; step completion was not journaled."
        )


async def _step_result_from_completed_child(
    ctx: WorkflowContext,
    *,
    step_id: str,
    child_session_id: str,
    structured_output: StructuredOutputSpec | None,
) -> StepResult:
    state = _StepRunEventState()
    for event in await ctx.app.session_store.load_events(child_session_id):
        state.record(event)
    output = (
        await _resolve_structured_step_output(
            ctx,
            child_session_id,
            structured_output,
            state.output,
        )
        if state.output_validated
        else state.output
    )
    if structured_output is not None and contains_redacted_secret(output):
        raise StepError(
            "completed child structured output contains redacted workload-secret data and "
            "cannot be reconstructed safely after process recovery",
            step_id=step_id,
            session_id=child_session_id,
        )
    return state.step_result(step_id=step_id, session_id=child_session_id, output=output)


async def _resolve_structured_step_output(
    ctx: WorkflowContext,
    child_session_id: str,
    spec: StructuredOutputSpec | None,
    fallback: Any,
) -> Any:
    if spec is None:
        return fallback
    recovered = await _raw_structured_output_from_transcript(ctx, child_session_id, spec)
    if recovered is not _MISSING:
        return recovered
    return fallback


async def _raw_structured_output_from_transcript(
    ctx: WorkflowContext,
    child_session_id: str,
    spec: StructuredOutputSpec,
) -> Any:
    transcript = await ctx.app.session_store.load_transcript(child_session_id)
    latest: Any = _MISSING
    if spec.strategy == StructuredOutputStrategy.TOOL:
        for message in transcript:
            if message.role != MessageRole.ASSISTANT:
                continue
            for part in message.content:
                if isinstance(part, ToolCallPart) and part.tool_name == STRUCTURED_OUTPUT_TOOL_NAME:
                    validation = validate_structured_output_tool_arguments(part.arguments, spec)
                    if validation.valid:
                        latest = validation.output
        return latest

    for message in transcript:
        if message.role != MessageRole.ASSISTANT:
            continue
        text = "".join(part.text for part in message.content if isinstance(part, TextPart))
        if not text:
            continue
        validation = validate_structured_output_text(text, spec)
        if validation.valid:
            latest = validation.output
    return latest


async def _child_failure_state(ctx: WorkflowContext, child_session_id: str) -> _StepRunEventState:
    state = _StepRunEventState()
    for event in await ctx.app.session_store.load_events(child_session_id):
        state.record(event)
    return state


async def parallel(steps: Iterable[Awaitable[StepResult]]) -> ParallelResult:
    """Run steps concurrently and collect outcomes in submission order.

    Branch failures become :class:`StepFailure`, but duplicate-step and takeover
    signals propagate because the whole workflow must stop.
    """
    step_list = list(steps)
    try:
        current_execution_deadline().require_admission("workflow_parallel")
    except ExecutionDeadlineExceeded:
        _close_unscheduled_awaitables(step_list)
        raise
    await _preclaim_parallel_step_ids(step_list)
    tasks = [asyncio.ensure_future(step) for step in step_list]
    if not tasks:
        return ParallelResult()

    task_indexes = {task: index for index, task in enumerate(tasks)}
    pending = set(tasks)
    gathered: list[StepResult | BaseException | None] = [None] * len(tasks)
    try:
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                current_execution_deadline().require_admission("workflow_parallel_completion")
                index = task_indexes[task]
                invocation = step_list[index]
                if isinstance(invocation, _StepInvocation):
                    (await invocation.ctx.execution_deadline()).require_admission(
                        "workflow_parallel_completion"
                    )
                if isinstance(task, asyncio.Task) and task.cancelling() > 0:
                    raise asyncio.CancelledError()
                if task.cancelled():
                    if not isinstance(task, asyncio.Task):
                        # A Future is cancelled only through cancel(); unlike a
                        # Task, it cannot raise CancelledError on its own.
                        raise asyncio.CancelledError()
                    # No cancel() request: the branch raised CancelledError
                    # itself. Preserve the existing branch-local semantics.
                    converted = StepError(
                        "step raised CancelledError without being cancelled",
                        step_id=invocation.step_id
                        if isinstance(invocation, _StepInvocation)
                        else None,
                        workflow_attempt_id=invocation.ctx.attempt_id
                        if isinstance(invocation, _StepInvocation)
                        else None,
                    )
                    converted.__cause__ = asyncio.CancelledError()
                    gathered[index] = converted
                    continue
                try:
                    gathered[index] = task.result()
                except (DuplicateStepIdError, WorkflowSupersededError):
                    # Stop-the-workflow signals, not branch failures: a
                    # superseded run downgraded to a StepFailure would let a
                    # filter-and-continue caller keep double-running steps.
                    raise
                except BaseException as exc:
                    child_deadline_group = False
                    if isinstance(exc, BaseExceptionGroup):
                        if (
                            exc.subgroup((DuplicateStepIdError, WorkflowSupersededError))
                            is not None
                        ):
                            raise
                        if _deadline_expired_in_task(exc, task):
                            # A child timeout may preserve its cancellation with
                            # cleanup errors. Never collect other BaseExceptions
                            # (SystemExit, KeyboardInterrupt, etc.) with it.
                            _, fatal = exc.split((Exception, asyncio.CancelledError))
                            child_deadline_group = fatal is None
                        if (
                            exc.subgroup(asyncio.CancelledError) is not None
                            and not child_deadline_group
                        ):
                            raise
                    if not isinstance(exc, Exception) and not child_deadline_group:
                        raise
                    gathered[index] = exc
    finally:
        if pending:
            for task in pending:
                task.cancel()
        # Retrieve every completed exception, including siblings completed in
        # the same batch as a propagated stop signal.
        await asyncio.gather(*tasks, return_exceptions=True)

    current_execution_deadline().require_admission("workflow_parallel_completion")
    results: list[StepResult | StepFailure] = []
    for outcome in gathered:
        if isinstance(outcome, StepResult):
            results.append(outcome)
        elif isinstance(outcome, StepError):
            results.append(
                StepFailure(
                    evidence=outcome.evidence,
                    workflow_attempt_id=outcome.workflow_attempt_id,
                    error=outcome.message,
                    error_type=type(outcome.__cause__ or outcome).__name__,
                    step_id=outcome.step_id,
                    session_id=outcome.session_id,
                )
            )
        elif isinstance(outcome, BaseException):
            evidence = exception_evidence(outcome)
            results.append(
                StepFailure(
                    error=str(outcome),
                    error_type=type(outcome).__name__,
                    evidence=evidence,
                    session_id=evidence.session_id,
                )
            )
        else:  # pragma: no cover - gather only yields results or exceptions
            raise TypeError("parallel() steps must resolve to StepResult values.")
    return ParallelResult(results=tuple(results))


async def _preclaim_parallel_step_ids(steps: list[Awaitable[StepResult]]) -> None:
    acquired: list[_StepInvocation] = []
    seen: set[tuple[str, str, str]] = set()
    try:
        for candidate in steps:
            if not isinstance(candidate, _StepInvocation):
                continue
            key = (candidate.ctx.session_id, candidate.workflow_name, candidate.step_id)
            if key in seen:
                raise DuplicateStepIdError(
                    _workflow_step_duplicate_message(
                        workflow_name=candidate.workflow_name,
                        step_id=candidate.step_id,
                    )
                )
            seen.add(key)
            await candidate.claim_for_parallel()
            acquired.append(candidate)
    except BaseException:
        for invocation in reversed(acquired):
            await invocation.release_parallel_claim()
        _close_unscheduled_awaitables(steps)
        raise


def _close_unscheduled_awaitables(steps: list[Awaitable[StepResult]]) -> None:
    for candidate in steps:
        close = getattr(candidate, "close", None)
        if callable(close):
            close()


async def pipeline(
    initial: Any,
    stages: Iterable[Callable[[Any], Awaitable[StepResult]]],
) -> StepResult:
    """Chain stages, feeding each :class:`StepResult` into the next stage."""
    stage_list = list(stages)
    if not stage_list:
        raise ValueError("pipeline() requires at least one stage.")
    value: Any = initial
    result: StepResult | None = None
    for stage in stage_list:
        result = await stage(value)
        if not isinstance(result, StepResult):
            raise TypeError("Each pipeline stage must return a StepResult.")
        value = result
    assert result is not None
    return result


async def gated_loop(
    ctx: WorkflowContext,
    items: Iterable[Any],
    *,
    do: Callable[[Any], Awaitable[StepResult]],
    gate: Callable[[Any, StepResult], Awaitable[GateOutcome | CommandResult | bool]],
    on_pass: Callable[[Any, StepResult, GateOutcome], Awaitable[None]] | None = None,
    on_fail: Callable[[Any, StepResult, GateOutcome], Awaitable[None]] | None = None,
    key: Callable[[Any], str] | None = None,
    name: str | None = None,
):
    """Process items sequentially with resumable pass/fail journaling.

    A gate may return a :class:`GateOutcome`, a bool, or the
    :class:`CommandResult` of a :func:`~cayu.workflows.command` step.
    Use stable item keys when the item list can change across resumes. Hooks run
    before the item completion is journaled, so ``on_pass`` and ``on_fail`` must
    tolerate at-least-once execution after a crash.
    """
    explicit_loop_name = (
        require_clean_nonblank(name, "gated_loop name") if name is not None else None
    )
    if not isinstance(ctx.journal, WorkflowJournalReplayEvidence):
        raise TypeError(
            "Evidence-safe gated_loop replay requires the optional "
            "WorkflowJournalReplayEvidence capability; custom journals using the "
            "former ID-only contract must expose a canonical completion snapshot."
        )
    await ctx._check_fence()
    completed_snapshot = copy_workflow_step_completion_snapshot(
        await ctx.journal.completed_step_snapshot(attempt_id=ctx.attempt_id),
        session_id=ctx.session_id,
        workflow_name=ctx.workflow_name,
        attempt_id=ctx.attempt_id,
    )
    completed = completed_snapshot.step_ids
    loop_name = explicit_loop_name or ctx.next_gated_loop_name()
    ctx._register_gated_loop_name(loop_name)
    seen_item_keys: set[str] = set()
    for index, item in enumerate(items):
        raw_key = key(item) if key is not None else str(index)
        item_key = require_clean_nonblank(raw_key, "gated_loop key")
        if item_key in seen_item_keys:
            raise ValueError(f"Duplicate gated_loop key {item_key!r}.")
        seen_item_keys.add(item_key)
        journal_id = gated_loop_step_id(loop_name, item_key)
        if journal_id in completed:
            continue

        await ctx._check_fence()
        started_event = ctx.event(
            EventType.WORKFLOW_STEP_STARTED,
            payload={
                "step_id": journal_id,
                "step_id_version": GATED_LOOP_STEP_ID_VERSION,
                "loop_name": loop_name,
                "item_key": item_key,
                "kind": "gated_loop",
            },
        )
        if not await ctx.journal.append_step_started(
            started_event,
            attempt_id=ctx.attempt_id,
        ):
            latest = await ctx.journal.latest_attempt_id()
            if latest is not None:
                ctx._raise_superseded(latest)
            raise WorkflowSupersededError(
                f"Workflow loop item {journal_id!r} in run {ctx.session_id!r} was already reserved."
            )
        yield started_event

        result = await do(item)
        if not isinstance(result, StepResult):
            raise TypeError("gated_loop `do` must return a StepResult.")
        outcome = normalize_gate_outcome(await gate(item, result))

        if outcome.passed:
            if on_pass is not None:
                await on_pass(item, result, outcome)
            verdict = "pass"
        else:
            if on_fail is not None:
                await on_fail(item, result, outcome)
            verdict = "fail"

        completed_event = ctx.event(
            EventType.WORKFLOW_STEP_COMPLETED,
            payload={
                "step_id": journal_id,
                "step_id_version": GATED_LOOP_STEP_ID_VERSION,
                "loop_name": loop_name,
                "item_key": item_key,
                "kind": "gated_loop",
                "passed": outcome.passed,
                "outcome": verdict,
                "detail": _json_safe(outcome.detail),
                "child_session_id": result.session_id,
            },
        )
        if not await ctx.journal.append_current_attempt(
            completed_event,
            attempt_id=ctx.attempt_id,
        ):
            latest = await ctx.journal.latest_attempt_id()
            if latest is not None:
                ctx._raise_superseded(latest)
            raise WorkflowSupersededError(
                f"Workflow loop item {journal_id!r} in run {ctx.session_id!r} "
                "no longer owns the current attempt."
            )
        yield completed_event
