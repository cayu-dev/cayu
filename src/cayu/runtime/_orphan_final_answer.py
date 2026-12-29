"""Complete an orphaned session whose last stored model step already ended the turn.

When a worker dies after the model's final answer (plain text, validated
structured output, or a completing tool result) is already durable and before
the session reaches ``COMPLETED``, orphan reconciliation finishes the turn and
commits ``COMPLETED`` rather than interrupting the attempt and forcing callers
such as ``run_once`` to pay for another model call.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from itertools import takewhile
from typing import Any

from cayu.budgets._run_limit_accounting import has_run_limit_accounting_authority
from cayu.budgets.base import (
    BudgetCheck,
    BudgetLimit,
    BudgetPolicy,
    _effective_budget_limit_id,
    budget_limits_for_session,
    request_budget_execution_profile_ids,
    request_budget_limits_for_session,
)
from cayu.budgets.billing import UNRESOLVED_BILLING_IDENTITY, resolved_billing_identity
from cayu.budgets.run_limits import has_run_limits
from cayu.budgets.usage import SessionUsageSummary, build_aggregate_usage_metrics
from cayu.context.structured_output import (
    StructuredOutputSpec,
    StructuredOutputStrategy,
    StructuredOutputValidation,
)
from cayu.environments.bindings import SyncBinding, WorkspaceBinding, _should_sync_back
from cayu.environments.local_workspace import LocalWorkspaceEnvironmentFactory
from cayu.events import Event, EventType
from cayu.execution_profiles import (
    ExecutionProfileComponentClass,
    ExecutionProfileIdentityStrength,
    _available_component,
    event_with_execution_profile_authority,
)
from cayu.execution_units import ModelAttemptIdentity
from cayu.messages import StructuredOutputPart, detach_message
from cayu.observability.hooks import RuntimeHookPhase
from cayu.providers.base import ModelFinishReason
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime._environment_allocation import ENVIRONMENT_FACTORY_RECONNECT_CHECKPOINT_KEY
from cayu.runtime._environment_lifecycle import EnvironmentLifecycle, _command_binding_key
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._invocation_lifecycle import InvocationContext
from cayu.runtime._model_completion_contracts import (
    ModelCompletionBoundaryReconciliation,
    ModelCompletionRecoveryContext,
    model_completion_recovery_context_from_stage,
)
from cayu.runtime._outcome_decision_settlement import (
    OwedOutcome,
    completion_terminal_payload,
    owed_terminal_event,
    owed_turn_event,
)
from cayu.runtime._pending_tool_round_recovery import PendingToolRoundRecovery
from cayu.runtime._recovery_ownership import RecoveryOwnership
from cayu.runtime._recovery_requests import RecoveryTerminalEventRequest
from cayu.runtime._run_limit_accounting import restore_run_limit_accounting_context
from cayu.runtime._run_limits import (
    RunLimitController,
    SessionUsageTracker,
    _first_budget_limit_outcome,
)
from cayu.runtime._session_finalization import (
    _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY,
    SessionFinalization,
)
from cayu.runtime._session_outcome_publication import (
    SessionOutcomeContext,
    SessionOutcomeState,
)
from cayu.runtime._session_steering import (
    SessionSteeringBoundaryReached,
    steering_operation_key,
    steering_receipt_from_record,
)
from cayu.runtime._shared_allocation_records import SHARED_ALLOCATIONS_CHECKPOINT_KEY
from cayu.runtime._structured_output_tool_round import (
    _structured_output_event,
    _structured_output_validating_event,
    has_recoverable_structured_output_round,
)
from cayu.runtime._terminal_event_publication import TerminalEventPublication
from cayu.runtime._tool_completion import (
    load_recorded_tool_completion_policy,
    pending_round_has_completion_success,
)
from cayu.runtime.loop_policies import LoopPolicy
from cayu.runtime.stop_policy import first_reached_limit
from cayu.runtime.tool_completion import ToolCompletionResult
from cayu.sessions._completion_finalization import pending_completion_finalization_from_checkpoint
from cayu.sessions._invocation_terminal_decision import (
    invocation_terminal_decision_from_checkpoint,
)
from cayu.sessions._model_completion_publication import ModelStepPublicationCheckpoint
from cayu.sessions._pending_tool_round import PendingToolRound
from cayu.sessions._pending_tool_round_reader import load_pending_tool_round
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.messaging import (
    SessionMessageCursor,
    SessionMessageQuery,
    SessionMessageQueueStatus,
    SessionQueuedMessagesPending,
)
from cayu.sessions.records import Session, SessionStatus, SessionStatusConflict
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryResult,
)
from cayu.sessions.store import SessionStore
from cayu.tasks.queries import TaskOrder, TaskQuery
from cayu.tasks.records import TaskStatus
from cayu.tasks.store import TaskStore
from cayu.vaults.redaction import SecretRedactor

_NON_TURN_CLASSIFICATIONS = frozenset({"failed", "filtered", "invalid", "length"})
_EMPTY_INVOCATION_POLICIES_COMPONENT = _available_component(
    ExecutionProfileComponentClass.INVOCATION_POLICIES,
    ExecutionProfileIdentityStrength.STRUCTURAL,
    [],
)
_TERMINAL_TASK_STATUSES = frozenset({TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED})
_TASK_PAGE_SIZE = 1000

ClosedRoundCompletionCheck = Callable[
    [
        Session,
        ModelCompletionBoundaryReconciliation,
        ModelCompletionRecoveryContext,
        InvocationContext,
        runtime_records.RegisteredAgentState,
    ],
    Awaitable[tuple[bool, ToolCompletionResult | None]],
]


def _has_loop_policies(
    *,
    app_loop_policies: Sequence[LoopPolicy],
    registered_agent: runtime_records.RegisteredAgentState,
    invocation_context: InvocationContext,
) -> bool:
    """Whether any loop policy applied to this run, registered or per-request."""

    if app_loop_policies or registered_agent.loop_policies:
        return True
    try:
        recorded = invocation_context.profile.component(
            ExecutionProfileComponentClass.INVOCATION_POLICIES
        )
    except KeyError:
        return True
    return recorded != _EMPTY_INVOCATION_POLICIES_COMPONENT


def _binding_owes_copy_back(
    binding: WorkspaceBinding,
    bound_workspace: Any | None,
) -> bool:
    if bound_workspace is not None:
        return binding._completion_requires_successful_finalization(bound_workspace)
    if isinstance(binding, SyncBinding):
        return _should_sync_back(binding.sync_back, "completed")
    return (
        type(binding)._completion_requires_successful_finalization
        is not WorkspaceBinding._completion_requires_successful_finalization
    )


async def _owes_workspace_copy_back(
    *,
    session_store: SessionStore,
    environment_lifecycle: EnvironmentLifecycle,
    session: Session,
    checkpoint: dict[str, Any] | None,
    registered_environment: runtime_records.RegisteredEnvironment | None,
) -> bool:
    """Whether completing this session could skip workspace copy-back or disposal."""

    if pending_completion_finalization_from_checkpoint(checkpoint) is not None:
        return True
    if session.environment_name is None:
        return False
    if registered_environment is None:
        return True
    binding = registered_environment.environment.binding
    if binding is not None and _binding_owes_copy_back(
        binding, registered_environment.bound_workspace
    ):
        return True
    if not registered_environment.factory_backed:
        return False
    factory = registered_environment.factory
    if not (
        isinstance(factory, LocalWorkspaceEnvironmentFactory) and factory._binding_factory is None
    ):
        # Fail closed for any custom or sandbox-allocating EnvironmentFactory:
        # recovery without creating the environment cannot prove no copy-back or
        # container disposal is owed.
        return True
    env_name = registered_environment.spec.name
    if (
        await session_store.load_session_operation(session.id, _command_binding_key(env_name))
        is not None
    ):
        return True
    if (
        await environment_lifecycle.durable_live_allocation_fingerprint(
            session_id=session.id,
            environment_name=env_name,
        )
        is not None
    ):
        return True
    if checkpoint is not None:
        reconnect = checkpoint.get(ENVIRONMENT_FACTORY_RECONNECT_CHECKPOINT_KEY)
        if isinstance(reconnect, dict) and reconnect:
            return True
        shared = checkpoint.get(SHARED_ALLOCATIONS_CHECKPOINT_KEY)
        if isinstance(shared, dict) and shared:
            return True
    return False


async def _has_non_terminal_attached_task(
    *,
    session_store: SessionStore,
    task_store: TaskStore | None,
    session_id: str,
    interaction_id: str,
    semantics_task_id: str | None,
    pending_round_task_id: str | None,
) -> bool:
    """Whether any task attached to this session is non-terminal or unverifiable."""

    durable_task_ids: set[str] = set()
    if semantics_task_id is not None:
        durable_task_ids.add(semantics_task_id)
    if pending_round_task_id is not None:
        durable_task_ids.add(pending_round_task_id)
    started_records = await session_store.query_events(
        EventQuery(
            session_id=session_id,
            interaction_id=interaction_id,
            event_type=EventType.TASK_STARTED,
            order_by=EventOrder.SEQUENCE_DESC,
            limit=1,
        )
    )
    if started_records:
        started_task_id = started_records[0].event.payload.get("task_id")
        if isinstance(started_task_id, str) and started_task_id:
            durable_task_ids.add(started_task_id)

    if task_store is None:
        return bool(durable_task_ids)

    for task_id in durable_task_ids:
        task = await task_store.load_task(task_id)
        if task is not None and task.status not in _TERMINAL_TASK_STATUSES:
            return True

    offset = 0
    while True:
        page = await task_store.list_tasks(
            TaskQuery(
                session_id=session_id,
                limit=_TASK_PAGE_SIZE,
                offset=offset,
                order_by=TaskOrder.CREATED_AT_ASC,
            )
        )
        if any(task.status not in _TERMINAL_TASK_STATUSES for task in page):
            return True
        if len(page) < _TASK_PAGE_SIZE:
            return False
        offset += len(page)


async def _has_accepted_steering_stop(
    session_store: SessionStore,
    session: Session,
    interaction_id: str,
) -> bool:
    record = await session_store.load_session_operation(
        session.id,
        steering_operation_key(session.instance_id, interaction_id),
    )
    return record is not None and steering_receipt_from_record(record) is not None


async def _has_queued_messages(session_store: SessionStore, session: Session) -> bool:
    cursor: SessionMessageCursor | None = None
    while True:
        page = await session_store.inspect_session_messages(
            SessionMessageQuery(session_id=session.id, cursor=cursor),
            expected_authorized_session_instance_id=session.instance_id,
        )
        if any(row.status in {None, SessionMessageQueueStatus.QUEUED} for row in page.records):
            return True
        cursor = page.next_cursor
        if cursor is None:
            return False


def _at_published_step(
    pointer: ModelStepPublicationCheckpoint,
    pending_round: PendingToolRound | None,
    transcript_cursor: int,
) -> bool:
    """Whether the transcript ends at the published step or its closed tool round."""

    end = pointer.transcript_end_cursor
    if pointer.tool_round_id is not None and pending_round is None:
        end += 2 if pointer.assistant_message_deferred else 1
    return transcript_cursor == end


async def _is_latest_model_step(
    session_store: SessionStore,
    session_id: str,
    interaction_id: str,
    logical_step_id: str,
) -> tuple[bool, int | None]:
    records = await session_store.query_events(
        EventQuery(
            session_id=session_id,
            interaction_id=interaction_id,
            event_type=EventType.MODEL_STARTED,
            order_by=EventOrder.SEQUENCE_DESC,
            limit=1,
        )
    )
    if not records:
        return False, None
    payload = records[0].event.payload
    step = payload.get("step")
    return (
        payload.get("model_step_id") == logical_step_id,
        step if type(step) is int else None,
    )


async def _turn_interaction_ids(
    session_store: SessionStore,
    session: Session,
    interaction_id: str,
) -> list[str]:
    starts = (EventType.INTERACTION_STARTED, EventType.INTERACTION_RESUMED)
    ends = (
        EventType.SESSION_COMPLETED,
        EventType.SESSION_FAILED,
        EventType.SESSION_INTERRUPTED,
    )
    records = await session_store.query_events(
        EventQuery(
            session_id=session.id,
            event_types=(*starts, EventType.TURN_COMPLETED, *ends),
            order_by=EventOrder.SEQUENCE_DESC,
            limit=5000,
        )
    )
    if not records or records[0].event.type not in starts:
        return [interaction_id]
    opened = takewhile(lambda event: event.type in starts, (record.event for record in records))
    ids = [
        *[
            event.interaction_id
            for event in reversed(list(opened))
            if event.interaction_id is not None
        ],
        interaction_id,
    ]
    return list(dict.fromkeys(ids))


async def _recorded_structured_output_repairs(
    session_store: SessionStore,
    session_id: str,
    interaction_id: str,
    step_id: str,
) -> int:
    records = await session_store.query_events(
        EventQuery(
            session_id=session_id,
            interaction_id=interaction_id,
            event_type=EventType.STRUCTURED_OUTPUT_RETRY,
            order_by=EventOrder.SEQUENCE_DESC,
            limit=1,
        )
    )
    if not records:
        return 0
    attempt = records[0].event.payload["attempt"]
    return attempt - 1 if records[0].event.payload.get("model_step_id") == step_id else attempt


async def _prepare_native_structured_output(
    *,
    session_store: SessionStore,
    session: Session,
    interaction_id: str,
    pointer: ModelStepPublicationCheckpoint,
    transcript_messages: Sequence[Any],
    spec: StructuredOutputSpec,
) -> tuple[bool, bool, StructuredOutputValidation | None]:
    """Read the durable native structured-output verdict without emitting events yet.

    Live staging validates unredacted text and attaches a ``StructuredOutputPart``
    with the redacted output iff raw validation passed. Relying on that durable
    part avoids both false acceptance and false rejection from re-validating
    redacted text.

    Returns ``(is_valid, already_validating, validation_to_emit)``.
    ``validation_to_emit`` is ``None`` when ``STRUCTURED_OUTPUT_VALIDATED`` is
    already durable for this model step.
    """

    records = await session_store.query_events(
        EventQuery(
            session_id=session.id,
            interaction_id=interaction_id,
            event_types=(
                EventType.STRUCTURED_OUTPUT_VALIDATING,
                EventType.STRUCTURED_OUTPUT_VALIDATED,
                EventType.STRUCTURED_OUTPUT_RETRY,
                EventType.STRUCTURED_OUTPUT_FAILED,
            ),
            order_by=EventOrder.SEQUENCE_DESC,
            limit=5000,
        )
    )
    step_events = [
        record.event
        for record in records
        if record.event.payload.get("model_step_id") == pointer.logical_step_id
    ]
    if any(
        event.type in {EventType.STRUCTURED_OUTPUT_RETRY, EventType.STRUCTURED_OUTPUT_FAILED}
        for event in step_events
    ):
        return False, False, None
    if any(event.type is EventType.STRUCTURED_OUTPUT_VALIDATED for event in step_events):
        return True, True, None
    if not transcript_messages:
        return False, False, None
    structured_part = next(
        (
            part
            for part in transcript_messages[-1].content
            if isinstance(part, StructuredOutputPart) and part.name == spec.name
        ),
        None,
    )
    if structured_part is None:
        return False, False, None
    validation = StructuredOutputValidation(valid=True, output=structured_part.output)
    already_validating = any(
        event.type is EventType.STRUCTURED_OUTPUT_VALIDATING for event in step_events
    )
    return True, already_validating, validation


def _request_budgets_match_profile(
    *,
    invocation_context: InvocationContext,
    request_budget_limits: Sequence[BudgetLimit],
    registered_agent: runtime_records.RegisteredAgentState,
    session: Session,
) -> bool:
    try:
        recorded = invocation_context.profile.component(
            ExecutionProfileComponentClass.INVOCATION_BUDGET_POLICY
        )
    except KeyError:
        return False
    expected_ids = request_budget_execution_profile_ids(
        limits=request_budget_limits,
        agent_name=registered_agent.spec.name,
        causal_budget_id=session.causal_budget_id,
    )
    expected = _available_component(
        ExecutionProfileComponentClass.INVOCATION_BUDGET_POLICY,
        ExecutionProfileIdentityStrength.STRUCTURAL,
        {"limit_ids": list(expected_ids)},
    )
    return recorded == expected


async def _budget_notify_already_emitted(
    *,
    session_store: SessionStore,
    session: Session,
    interaction_id: str,
    limit: BudgetLimit,
    check: BudgetCheck,
    now: datetime,
    request_scoped: bool,
) -> bool:
    if request_scoped or limit.scope in {"session", "run"}:
        return await session_store.event_exists(
            EventQuery(
                session_id=session.id,
                interaction_id=interaction_id,
                event_type=EventType.BUDGET_LIMIT_REACHED,
                budget_limit_id=check.budget_limit_id,
                limit=1,
            )
        )
    since, until = limit.window.bounds(now)
    agent_name: str | None = None
    causal_budget_id: str | None = None
    if limit.scope == "agent":
        if not limit.key:
            return False
        agent_name = limit.key
    elif limit.scope == "causal":
        if not limit.key:
            return False
        causal_budget_id = limit.key
    elif limit.scope != "app":
        return False
    return await session_store.event_exists(
        EventQuery(
            causal_budget_id=causal_budget_id,
            event_type=EventType.BUDGET_LIMIT_REACHED,
            budget_limit_id=check.budget_limit_id,
            agent_name=agent_name,
            since=since,
            until=until,
            limit=1,
        )
    )


async def _post_model_limits_allow_completion(
    *,
    session_store: SessionStore,
    run_limit_controller: RunLimitController,
    clock: Callable[[], datetime],
    session: Session,
    interaction_id: str,
    invocation_context: InvocationContext,
    registered_agent: runtime_records.RegisteredAgentState,
    registered_provider: runtime_records.RegisteredProvider,
    budget_policy: BudgetPolicy | None,
    semantics: ModelCompletionRecoveryContext,
    completion_event: Event,
) -> tuple[bool, tuple[BudgetCheck, ...]]:
    """Reapply post-model run-limit and budget checks without writing events.

    Returns ``(False, ())`` (retain interruption) if any hard run limit or
    interrupting budget cap is reached or cannot be established from durable
    state. Reached ``action="notify"`` budgets do not block completion; any
    notification not yet present in durable history is returned for emission
    once every completion guard has passed.
    """

    now = clock()
    if (
        session.execution_deadline is not None
        and session.execution_deadline.expires_at is not None
        and now >= session.execution_deadline.expires_at
    ):
        return False, ()
    limits = semantics.limits
    request_budget_limits = request_budget_limits_for_session(
        limits=semantics.budget_limits,
        agent_name=registered_agent.spec.name,
        causal_budget_id=session.causal_budget_id,
    )
    if not _request_budgets_match_profile(
        invocation_context=invocation_context,
        request_budget_limits=request_budget_limits,
        registered_agent=registered_agent,
        session=session,
    ):
        return False, ()
    run_started_at = 0.0
    run_baseline: SessionUsageSummary | None = None
    run_budget_authorities = None
    if has_run_limit_accounting_authority(limits, request_budget_limits):
        accounting = semantics.run_limit_accounting
        if accounting is None or accounting.pause_started_at is not None:
            return False, ()
        try:
            run_started_at, run_baseline, run_budget_authorities = (
                restore_run_limit_accounting_context(
                    accounting,
                    session_id=session.id,
                    budget_limits=request_budget_limits,
                    now=now,
                )
            )
        except Exception:
            return False, ()

    usage_tracker = run_limit_controller.usage_tracker(session.id)
    pricing_provider_name = (
        registered_provider.provider.billing_provider_name or registered_provider.name
    )
    event_model = completion_event.payload.get("model") or completion_event.payload.get(
        "requested_model"
    )
    effective_model = event_model if type(event_model) is str and event_model else session.model
    billing_identity_state = (
        resolved_billing_identity(semantics.billing_identity)
        if semantics.billing_identity is not None
        else UNRESOLVED_BILLING_IDENTITY
    )
    pending_notify_checks: list[BudgetCheck] = []
    seen_notify_ids: set[str] = set()

    if has_run_limits(limits):
        snapshot = await usage_tracker.usage_snapshot()
        usage_summary = snapshot.summary
        usage_for_limits = usage_summary
        if limits.scope == "run" and run_baseline is not None:
            current, baseline = usage_summary.usage, run_baseline.usage
            usage_for_limits = SessionUsageSummary(
                session_id=session.id,
                tool_calls=max(0, usage_summary.tool_calls - run_baseline.tool_calls),
                unmeasured_model_attempts=max(
                    0,
                    usage_summary.unmeasured_model_attempts
                    - run_baseline.unmeasured_model_attempts,
                ),
                usage=build_aggregate_usage_metrics(
                    input_tokens=max(0, current.input_tokens - baseline.input_tokens),
                    output_tokens=max(0, current.output_tokens - baseline.output_tokens),
                    total_tokens=max(0, current.total_tokens - baseline.total_tokens),
                ),
            )
        elapsed_seconds = int(
            run_limit_controller.elapsed_seconds(
                session=session, limits=limits, started_at=run_started_at
            )
        )
        decision = first_reached_limit(
            limits=limits,
            usage=usage_for_limits,
            elapsed_seconds=elapsed_seconds,
            pending_tool_calls=0,
        )
        if decision is not None:
            return False, ()

    if request_budget_limits:
        try:
            for budget_limit in request_budget_limits:
                started_at = None
                if budget_limit.scope == "run":
                    if run_budget_authorities is None:
                        return False, ()
                    authority = run_budget_authorities.get(_effective_budget_limit_id(budget_limit))
                    if authority is None:
                        return False, ()
                    started_at = authority.started_at
                cost_summary = await run_limit_controller._cost_for_budget(
                    session_id=session.id,
                    limit=budget_limit,
                    additional_events=[],
                    now=now,
                    started_at=started_at,
                    tracker=usage_tracker,
                )
                outcome = _first_budget_limit_outcome(
                    session=session,
                    limit=budget_limit,
                    cost_summary=cost_summary,
                    cost_baseline=None,
                    effective_at=now,
                    billing_identity_state=billing_identity_state,
                    pricing_provider_name=pricing_provider_name,
                    model=effective_model,
                )
                if outcome is None:
                    continue
                if budget_limit.action != "notify":
                    return False, ()
                if outcome.check.budget_limit_id not in seen_notify_ids and not (
                    await _budget_notify_already_emitted(
                        session_store=session_store,
                        session=session,
                        interaction_id=interaction_id,
                        limit=budget_limit,
                        check=outcome.check,
                        now=now,
                        request_scoped=True,
                    )
                ):
                    seen_notify_ids.add(outcome.check.budget_limit_id)
                    pending_notify_checks.append(outcome.check)
        except Exception:
            return False, ()

    try:
        policy_limits = (
            *await run_limit_controller._at_managed_amounts(
                budget_limits_for_session(
                    policy=budget_policy,
                    agent_name=registered_agent.spec.name,
                    causal_budget_id=session.causal_budget_id,
                )
            ),
            *await run_limit_controller.fork_lineage_budget_limits(session),
            *await run_limit_controller._at_managed_amounts(run_limit_controller.ceilings()),
        )
        for policy_limit in policy_limits:
            _, check = await run_limit_controller.check_policy_limit(
                policy_limit,
                session_id=session.id,
                provider_name=pricing_provider_name,
                model=effective_model,
                billing_identity_state=billing_identity_state,
                usage_tracker=usage_tracker,
                now=now,
            )
            if not check.limit_reached:
                continue
            if policy_limit.action != "notify":
                return False, ()
            if check.budget_limit_id not in seen_notify_ids and not (
                await _budget_notify_already_emitted(
                    session_store=session_store,
                    session=session,
                    interaction_id=interaction_id,
                    limit=policy_limit,
                    check=check,
                    now=now,
                    request_scoped=False,
                )
            ):
                seen_notify_ids.add(check.budget_limit_id)
                pending_notify_checks.append(check)
    except Exception:
        return False, ()

    return True, tuple(pending_notify_checks)


async def complete_orphaned_final_answer(
    *,
    session_store: SessionStore,
    task_store: TaskStore | None,
    environment_lifecycle: EnvironmentLifecycle,
    session_finalization: SessionFinalization,
    pending_tool_round_recovery: PendingToolRoundRecovery,
    recovery_ownership: RecoveryOwnership,
    terminal_event_publication: TerminalEventPublication | None,
    run_limit_controller: RunLimitController,
    event_writer: RuntimeEventWriter,
    secret_redactor: SecretRedactor,
    clock: Callable[[], datetime],
    app_loop_policies: Sequence[LoopPolicy],
    closed_round_completion: ClosedRoundCompletionCheck,
    external_cleanup: bool,
    session: Session,
    previous_status: SessionStatus,
    checkpoint: dict[str, Any] | None,
    registered_agent: runtime_records.RegisteredAgentState,
    registered_provider: runtime_records.RegisteredProvider,
    registered_environment: runtime_records.RegisteredEnvironment | None,
    budget_policy: BudgetPolicy | None,
    environment_name: str | None,
    invocation_context: InvocationContext | None,
    claim_id: str,
    model_boundary: ModelCompletionBoundaryReconciliation,
    pending_approval: Any | None,
    pending_user_input: Any | None,
    pending_tool_round: PendingToolRound | None,
    pending_wake: Any | None,
    actions: list[IncompleteSessionRecoveryAction],
    events: list[Event],
) -> IncompleteSessionRecoveryResult | None:
    """Finish an orphaned turn whose last stored model step already ended it.

    Returns an ``IncompleteSessionRecoveryResult`` when the orphan is completed,
    or ``None`` when any guard requires today's interruption/abandonment path.
    """

    if (
        external_cleanup
        or session.status is not SessionStatus.RUNNING
        or invocation_context is None
        or invocation_context.work_attempt is not None
        or pending_approval is not None
        or pending_user_input is not None
        or pending_wake is not None
        or terminal_event_publication is None
    ):
        return None
    if checkpoint is not None and _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY in checkpoint:
        return None
    if _has_loop_policies(
        app_loop_policies=app_loop_policies,
        registered_agent=registered_agent,
        invocation_context=invocation_context,
    ):
        return None
    if await _owes_workspace_copy_back(
        session_store=session_store,
        environment_lifecycle=environment_lifecycle,
        session=session,
        checkpoint=checkpoint,
        registered_environment=registered_environment,
    ):
        return None

    stage = model_boundary.completed_stage
    pointer = model_boundary.pointer
    completion_event = model_boundary.completion_event
    transcript_cursor = model_boundary.transcript_cursor
    if (
        stage is None
        or pointer is None
        or completion_event is None
        or transcript_cursor is None
        or stage.purpose != "assistant-turn"
        or stage.publication is None
    ):
        return None

    interaction_id = invocation_context.binding.interaction_id
    semantics = model_completion_recovery_context_from_stage(stage)
    if (
        semantics is None
        or semantics.interaction_id != interaction_id
        or semantics.execution_profile_fingerprint != invocation_context.profile.fingerprint
        or semantics.finish_limit is not None
        or completion_event.interaction_id != interaction_id
    ):
        return None

    if await _has_accepted_steering_stop(session_store, session, interaction_id):
        return None

    if await _has_non_terminal_attached_task(
        session_store=session_store,
        task_store=task_store,
        session_id=session.id,
        interaction_id=interaction_id,
        semantics_task_id=semantics.task_id,
        pending_round_task_id=(None if pending_tool_round is None else pending_tool_round.task_id),
    ):
        return None

    classification_type = pointer.classification.get("type")
    if classification_type in _NON_TURN_CLASSIFICATIONS:
        return None
    completion_payload = completion_event.payload.get("completion")
    if (
        isinstance(completion_payload, dict)
        and completion_payload.get("finish_reason") == ModelFinishReason.LENGTH.value
    ):
        return None

    if not _at_published_step(pointer, pending_tool_round, transcript_cursor):
        return None

    is_latest_step, started_step = await _is_latest_model_step(
        session_store, session.id, interaction_id, pointer.logical_step_id
    )
    if not is_latest_step:
        return None

    limits_ok, pending_notify_checks = await _post_model_limits_allow_completion(
        session_store=session_store,
        run_limit_controller=run_limit_controller,
        clock=clock,
        session=session,
        interaction_id=interaction_id,
        invocation_context=invocation_context,
        registered_agent=registered_agent,
        registered_provider=registered_provider,
        budget_policy=budget_policy,
        semantics=semantics,
        completion_event=completion_event,
    )
    if not limits_ok:
        return None

    if await _has_queued_messages(session_store, session):
        return None

    tool_completion_result: ToolCompletionResult | None = None
    native_validation_to_emit: tuple[bool, StructuredOutputValidation] | None = None

    if pointer.tool_round_id is None:
        if (
            classification_type == "continue"
            or pending_tool_round is not None
            or not pointer.assistant_message_published
        ):
            return None
        if semantics.structured_output is not None:
            if semantics.structured_output.strategy is not StructuredOutputStrategy.NATIVE:
                return None
            valid, already_validating, validation = await _prepare_native_structured_output(
                session_store=session_store,
                session=session,
                interaction_id=interaction_id,
                pointer=pointer,
                transcript_messages=stage.publication.transcript_messages,
                spec=semantics.structured_output,
            )
            if not valid:
                return None
            if validation is not None:
                native_validation_to_emit = (already_validating, validation)
    elif pending_tool_round is not None:
        should_close_round = False
        if has_recoverable_structured_output_round(pending_tool_round):
            if (
                pending_tool_round.structured_output == semantics.structured_output
                and pending_tool_round.structured_output_validation is not None
                and pending_tool_round.structured_output_validation.valid
            ):
                should_close_round = True
        elif semantics.tool_completion is not None:
            policy = await load_recorded_tool_completion_policy(
                session_store,
                session,
                checkpoint,
                execution_profile=invocation_context.profile,
                max_steps=semantics.max_steps,
                limits=semantics.limits,
                retry_policy=semantics.retry_policy,
                context=semantics,
            )
            if policy is not None and await pending_round_has_completion_success(
                session_store,
                session,
                pending_tool_round,
                policy=policy,
                interaction_id=interaction_id,
            ):
                should_close_round = True
        if not should_close_round:
            return None

        snapshot = await session_store.load_transcript_snapshot(session.id)
        async for event in pending_tool_round_recovery.recover_pending_tool_round(
            session=session,
            invocation_context=invocation_context,
            registered_agent=registered_agent,
            registered_environment=registered_environment,
            messages=[detach_message(record.message) for record in snapshot.records],
            execution_profile=invocation_context.profile,
            incomplete_recovery_claimed=True,
            expected_transcript_cursor=snapshot.cursor,
        ):
            events.append(event)
        checkpoint, pending_tool_round = await load_pending_tool_round(session_store, session.id)
        if pending_tool_round is not None:
            return None
        actions.append(IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND)
        closed_receipt = await session_store.load_runtime_publication_receipt(
            session.id, f"tool-round:{pointer.tool_round_id}"
        )
        updated_boundary = ModelCompletionBoundaryReconciliation(
            state=model_boundary.state,
            session=session,
            pointer=pointer,
            completion_event=completion_event,
            pending_tool_round=None,
            transcript_cursor=snapshot.cursor,
            recovery_events=model_boundary.recovery_events,
            completed_stage=stage,
            closed_tool_receipt=closed_receipt,
            structured_output_events=model_boundary.structured_output_events,
        )
        completes, tool_completion_result = await closed_round_completion(
            session, updated_boundary, semantics, invocation_context, registered_agent
        )
        if not completes:
            return None
    else:
        completes, tool_completion_result = await closed_round_completion(
            session, model_boundary, semantics, invocation_context, registered_agent
        )
        if not completes:
            return None

    attempt_id = completion_event.payload.get("model_attempt_id") or stage.intent.get(
        "model_attempt_id"
    )
    execution_identity = (
        ModelAttemptIdentity(
            model_step_id=pointer.logical_step_id,
            model_attempt_id=attempt_id,
        )
        if isinstance(attempt_id, str) and attempt_id
        else None
    )

    for notify_check in pending_notify_checks:
        notify_event = await run_limit_controller._emit_budget_limit_reached(
            session=session,
            agent_name=registered_agent.spec.name,
            environment_name=environment_name,
            check=notify_check,
            execution_identity=execution_identity,
            execution_profile_fingerprint=invocation_context.profile.fingerprint,
        )
        events.append(notify_event)

    if native_validation_to_emit is not None:
        assert semantics.structured_output is not None
        already_validating, validation = native_validation_to_emit
        step_value = completion_event.payload.get("step")
        step = step_value if type(step_value) is int else (started_step or 1)
        attempt = (
            await _recorded_structured_output_repairs(
                session_store, session.id, interaction_id, pointer.logical_step_id
            )
            + 1
        )
        if not already_validating:
            validating_event = await event_writer.emit(
                event_with_execution_profile_authority(
                    _structured_output_validating_event(
                        session=session,
                        registered_agent=registered_agent,
                        environment_name=environment_name,
                        spec=semantics.structured_output,
                        step=step,
                        attempt=attempt,
                        execution_identity=execution_identity,
                    ),
                    invocation_context.profile,
                )
            )
            events.append(validating_event)
        validated_event = await event_writer.emit(
            event_with_execution_profile_authority(
                _structured_output_event(
                    event_type=EventType.STRUCTURED_OUTPUT_VALIDATED,
                    session=session,
                    registered_agent=registered_agent,
                    environment_name=environment_name,
                    spec=semantics.structured_output,
                    validation=validation,
                    step=step,
                    attempt=attempt,
                    execution_identity=execution_identity,
                    redactor=secret_redactor,
                ),
                invocation_context.profile,
            )
        )
        events.append(validated_event)

    turn_interaction_ids = await _turn_interaction_ids(session_store, session, interaction_id)
    usage_tracker = SessionUsageTracker(session_store, session_id=session.id)
    outcome_state = SessionOutcomeState(session=session)
    outcome_context = SessionOutcomeContext(
        state=outcome_state,
        registered_agent=registered_agent,
        registered_environment=registered_environment,
        execution_profile=invocation_context.profile,
        invocation_context=invocation_context,
        environment_name=environment_name,
        run_started_at=0.0,
        turn_usage_tracker=usage_tracker,
        active_run=None,
        task_id=None,
        task_worker_id=None,
        task_lease_expires_at=None,
        task_handoff_id=None,
        request_loop_policies=(),
    )
    try:
        (
            session,
            interaction_event,
            completed,
        ) = await session_finalization.publish_interaction_transition(
            session=session,
            invocation_context=invocation_context,
            agent_name=registered_agent.spec.name,
            environment_name=environment_name,
            to_status=SessionStatus.COMPLETED,
            only_if_no_queued_messages=True,
            abort_if_queued_messages=True,
            from_statuses={SessionStatus.RUNNING},
            execution_profile=invocation_context.profile,
            expected_recovery_claim_id=claim_id,
            tool_completion_result=tool_completion_result,
            owed_outcome=OwedOutcome(
                context=outcome_context,
                terminal_event=Event(
                    type=EventType.SESSION_COMPLETED,
                    session_id=session.id,
                    agent_name=registered_agent.spec.name,
                    environment_name=environment_name,
                    payload=completion_terminal_payload(tool_completion_result),
                ),
                turn_completed_payload={
                    "status": SessionStatus.COMPLETED.value,
                    "interaction_ids": turn_interaction_ids,
                },
                install_under_recovery_claim=True,
            ),
        )
    except (SessionQueuedMessagesPending, SessionSteeringBoundaryReached):
        return None
    except SessionStatusConflict:
        current = await session_store.load(session.id)
        if current is not None and current.status is SessionStatus.INTERRUPTING:
            return None
        raise

    if not completed:
        return None
    decision = outcome_state.outcome_decision
    if decision is None:
        decision = invocation_terminal_decision_from_checkpoint(
            await session_store.load_checkpoint(session.id)
        )
    if decision is None:
        raise RuntimeError("Orphaned completion transition did not install its terminal decision.")
    if interaction_event is not None:
        events.append(interaction_event)

    turn_events = await session_finalization.emit_turn_completed_once(
        session=session,
        registered_agent=registered_agent,
        environment_name=environment_name,
        status=SessionStatus.COMPLETED,
        run_started_at=0.0,
        usage_tracker=usage_tracker,
        active_run=None,
        invocation_context=invocation_context,
        prepared_turn_completed=owed_turn_event(decision, session),
        settle_interaction=False,
        exact_replay=True,
    )
    events.extend(turn_events)

    async for event in terminal_event_publication.publish_recovered(
        RecoveryTerminalEventRequest(
            event=owed_terminal_event(decision, session),
            phase=RuntimeHookPhase.AFTER_SESSION_COMPLETED,
            session=session,
            registered_agent=registered_agent,
            registered_environment=registered_environment,
            execution_profile=invocation_context.profile,
            invocation_context=invocation_context,
        )
    ):
        events.append(event)

    current = await recovery_ownership.require_session(session.id)
    return IncompleteSessionRecoveryResult(
        session_id=session.id,
        previous_status=previous_status,
        status=current.status,
        actions=(
            *actions,
            IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_EVIDENCE,
        ),
        events=tuple(events),
        message="Completed from the stored final answer without another model call.",
    )
