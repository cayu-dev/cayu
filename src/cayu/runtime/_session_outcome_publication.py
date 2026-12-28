"""Interaction outcome publication composed below ordinary turn scheduling."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, TypeVar

from cayu._exception_groups import (
    exception_cause,
    iter_exception_tree,
    set_exception_cause,
)
from cayu._task_wait import await_shielded_task_outcome, capture_awaitable_outcome
from cayu._validation import (
    copy_json_value,
)
from cayu.approvals.user_input import (
    event_with_pending_user_input_authority,
    pending_user_input_interruption_payload,
    public_pending_user_input_event_payload,
)
from cayu.approvals.wakes import (
    WAKE_SCHEDULED_INTERRUPTION_TYPE,
    pending_session_wake_digest,
    public_pending_wake_payload,
)
from cayu.context.base import (
    automatic_compaction_failure_payload,
)
from cayu.deadlines import (
    ExecutionDeadlineExceeded,
)
from cayu.events import (
    Event,
    EventType,
    copy_event,
    event_with_runtime_envelope_authority,
    event_with_runtime_generated_id,
    event_with_runtime_payload_authority,
)
from cayu.exceptions import (
    _is_runtime_interaction_lifecycle_publication_rejection,
)
from cayu.execution_profiles import (
    ExecutionProfileIdentity,
    event_with_execution_profile_authority,
)
from cayu.failure_evidence import exception_evidence
from cayu.observability.hooks import (
    RuntimeHookPhase,
)
from cayu.providers.base import (
    MANUAL_MODEL_STREAM_RECOVERY_DISPOSITION,
    ModelStreamDeadlineError,
)
from cayu.runtime import _approval_support as approval_support
from cayu.runtime import _resume_ledger as resume_ledger
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime._continuation_task_failure import (
    RuntimeTaskFailureIdentity,
    RuntimeTaskFailureTerminalizationPending,
    retain_runtime_task_failure_terminalization_pending,
    runtime_task_failure_event_id,
    runtime_task_failure_payload,
    runtime_task_failure_terminalization_request_sha256,
)
from cayu.runtime._diagnostics import (
    ExceptionDiagnostic,
    exception_diagnostic,
    task_failure_payload_from_diagnostic,
    task_update_error_payload,
)
from cayu.runtime._durable_subagents import (
    is_durable_subagent_submission_unsettled,
)
from cayu.runtime._environment_lifecycle import (
    EnvironmentBindingFinalizeResult,
    EnvironmentLifecycle,
    exception_failure_payload,
)
from cayu.runtime._event_writer import (
    RuntimeEventWriter,
)
from cayu.runtime._foreground_child_wait import (
    ForegroundChildActionRequired,
    event_with_foreground_child_wait_authority,
)
from cayu.runtime._foreground_gate_continuation import ForegroundGatePolicyOwner
from cayu.runtime._interaction_events import (
    build_interaction_started_event,
)
from cayu.runtime._invocation_lifecycle import (
    InvocationContext,
)
from cayu.runtime._outcome_decision_settlement import (
    OwedOutcome,
    bind_owed_terminal_to_run_operation,
    completed_task_event,
    completion_terminal_payload,
    owed_decision_install,
    owed_terminal_event,
    owed_turn_event,
    prepared_outcome,
)
from cayu.runtime._owed_copy_back import (
    clear_ended_marker,
    failed_run_marker,
    refresh_failed_copy_back,
)
from cayu.runtime._provider_operation_start_owner import is_ambiguous_provider_operation_start_error
from cayu.runtime._run_limits import (
    ModelCompletionBudgetSettlementPending,
    SessionUsageTracker,
    budget_provider_cleanup_failure,
)
from cayu.runtime._session_control import (
    ActiveSessionRun,
    SessionControl,
)
from cayu.runtime._session_finalization import (
    _INTERRUPTION_TYPE_RUNTIME_INTERRUPTED,
    SessionFinalization,
    _interaction_transition_failure_diagnostics,
    _interaction_transition_replay_failures,
    _is_interaction_transition_run_fence,
    _pending_interaction_action_kind,
    _raise_primary_with_secondary_failure,
    _task_event,
)
from cayu.runtime._session_task_lifecycle import SessionTaskLifecycle
from cayu.runtime._terminal_event_publication import (
    TerminalEventPublication,
)
from cayu.runtime._tool_invocation.admission import ToolApprovalRequired
from cayu.runtime._tool_round_executor import (
    SessionWakeScheduled,
    UserInputRequired,
)
from cayu.runtime._work_attempt_session_mutation import (
    record_work_attempt_execution_stop,
)
from cayu.runtime.loop_policies import (
    BeforeStopDecision,
    LoopPolicy,
)
from cayu.runtime.provider_operations import (
    ProviderOperationEvidenceError,
    ProviderOperationInspectionStatus,
    inspect_provider_operation,
    load_recoverable_provider_operation,
)
from cayu.runtime.tool_completion import (
    ToolCompletionResult,
)
from cayu.sessions import _tool_call_evidence as tool_call_evidence
from cayu.sessions._checkpoint_mutations import (
    SessionRuntimePublicationConflict,
)
from cayu.sessions._checkpoint_preservation import (
    _invocation_lifecycle_authority_mutation_scope,
)
from cayu.sessions._completion_finalization import (
    PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY,
    checkpoint_with_owed_copy_back,
)
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
)
from cayu.sessions._invocation_scope import (
    _current_session_interaction_id,
    _mark_session_invocation_terminal_event,
    attribute_event_to_current_interaction,
)
from cayu.sessions._invocation_terminal_decision import (
    InvocationTerminalDecision,
    InvocationTerminalOutcome,
    build_invocation_terminal_decision,
    checkpoint_with_invocation_terminal_decision,
    invocation_terminal_decision_matches_active_profile,
    settled_invocation_terminal_decision_from_checkpoint,
)
from cayu.sessions._paired_writes import unsettled_owed_decision
from cayu.sessions._terminal_evidence import (
    _INTERRUPTION_TYPE_TOOL_APPROVAL_REQUIRED,
    _INTERRUPTION_TYPE_USER_INPUT_REQUIRED,
    _session_run_operation_from_checkpoint,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.interactions import (
    INTERACTION_LIFECYCLE_EVENT_TYPES,
    INTERACTION_TERMINAL_EVENT_TYPES,
    InteractionStatus,
)
from cayu.sessions.records import (
    PendingActionKind,
    Session,
    SessionStatus,
    SessionStatusConflict,
)
from cayu.sessions.store import SessionStore
from cayu.tasks.records import Task, TaskStatus
from cayu.tasks.store import TaskStore
from cayu.tasks.terminalization import TaskTerminalizationConflict
from cayu.vaults.redaction import SecretRedactor
from cayu.workspaces.observation_recovery import (
    restore_workspace_observation_cancellation_requests,
    retain_workspace_observation_pending_cancellation_requests,
)

logger = logging.getLogger(__name__)

_ResultT = TypeVar("_ResultT")

# Work that something can still take up in a failed session while its interaction is
# open. A later dispatch recovers a tool round, or waits for a foreground child again.
# Incomplete-session recovery interrupts the session for an approval that the round's
# recovery wrote, and a stop or a close then retires it. Nothing moves a failed session
# on from an external-event wait, a question or a sleep, so their failure is claimed.
_OPEN_AFTER_A_FAILURE = frozenset({"tool_recovery", "waiting_on_child_action", "tool_approval"})


@dataclass(slots=True)
class SessionOutcomeState:
    """Invocation-local session and task progress shared across outcome yields."""

    session: Session
    task_started: bool = False
    task_start_attempted: bool = False
    task_finished: bool = False
    outcome_decision: InvocationTerminalDecision | None = None
    """The decision this invocation's terminal transition carried."""
    finalization_marker: dict[str, Any] | None = None
    """The workspace marker that the same transition carried beside a failure's decision."""
    completion_publication_started: bool = False
    completion_finalization_started: bool = False
    copy_back_failed: bool = False
    """Whether a retry of the copy-back can have left its marker for the linked task."""


@dataclass(frozen=True, slots=True)
class SessionOutcomeContext:
    """Current runtime bindings captured when an interaction outcome is published."""

    state: SessionOutcomeState
    registered_agent: runtime_records.RegisteredAgentState
    registered_environment: runtime_records.RegisteredEnvironment | None
    execution_profile: ExecutionProfileIdentity
    invocation_context: InvocationContext
    environment_name: str | None
    run_started_at: float
    turn_usage_tracker: SessionUsageTracker
    active_run: ActiveSessionRun[SessionUsageTracker] | None
    task_id: str | None
    task_worker_id: str | None
    task_lease_expires_at: datetime | None
    task_handoff_id: str | None
    request_loop_policies: tuple[LoopPolicy, ...]
    on_outcome_decided: Callable[[], None] | None = None
    """Called once a failure or interruption transition commits, before its first yield."""


class SessionOutcomePublication:
    """Sequence interaction outcomes, task settlement and terminal hook publication."""

    def __init__(
        self,
        *,
        session_store: SessionStore,
        task_store: TaskStore | None,
        session_tasks: SessionTaskLifecycle,
        session_finalization: SessionFinalization,
        terminal_event_publication: TerminalEventPublication,
        environment_lifecycle: EnvironmentLifecycle,
        event_writer: RuntimeEventWriter,
        session_control: SessionControl[SessionUsageTracker],
        foreground_gate_policy_owner: ForegroundGatePolicyOwner,
        secret_redactor: SecretRedactor,
        clock: Callable[[], datetime],
    ) -> None:
        self.session_store = session_store
        self.task_store = task_store
        self._session_tasks = session_tasks
        self._session_finalization = session_finalization
        self._terminal_event_publication = terminal_event_publication
        self._environment_lifecycle = environment_lifecycle
        self._event_writer = event_writer
        self._session_control = session_control
        self._foreground_gate_policy_owner = foreground_gate_policy_owner
        self._secret_redactor = secret_redactor
        self._clock = clock

    async def complete_session(
        self,
        context: SessionOutcomeContext,
        completed_session: Session,
        completion_finalization_marker: dict[str, Any] | None,
        tool_completion_result: ToolCompletionResult | None,
    ) -> AsyncGenerator[Event, None]:
        state = context.state
        registered_agent = context.registered_agent
        registered_environment = context.registered_environment
        execution_profile = context.execution_profile
        invocation_context = context.invocation_context
        environment_name = context.environment_name
        run_started_at = context.run_started_at
        turn_usage_tracker = context.turn_usage_tracker
        active_run = context.active_run
        task_id = context.task_id
        task_worker_id = context.task_worker_id
        task_handoff_id = context.task_handoff_id

        def completion_payload() -> dict[str, Any]:
            return completion_terminal_payload(tool_completion_result)

        state.session = completed_session
        prefinalized_completion: EnvironmentBindingFinalizeResult | None = None
        binding = (
            None if registered_environment is None else registered_environment.environment.binding
        )
        completion_critical = (
            binding is not None
            and registered_environment is not None
            and registered_environment.bound_workspace is not None
            and binding._completion_requires_successful_finalization(
                registered_environment.bound_workspace
            )
        )
        if completion_critical and not (
            state.session.status is SessionStatus.COMPLETED and state.outcome_decision is not None
        ):
            assert registered_environment is not None
            if execution_profile is None:
                raise RuntimeError(
                    "Completion-critical workspace finalization lost its execution profile."
                )
            completion_marker = completion_finalization_marker
            if completion_marker is None:
                raise RuntimeError(
                    "Completion-critical workspace finalization lost its durable marker."
                )
            self._environment_lifecycle.note_completion_marker(state.session.id, completion_marker)
            completion_event = await self._terminal_event_publication.bind_to_run_operation(
                Event(
                    type=EventType.SESSION_COMPLETED,
                    payload=completion_payload(),
                    session_id=state.session.id,
                    agent_name=registered_agent.spec.name,
                    environment_name=environment_name,
                ),
                session=state.session,
            )
            prefinalized_completion = await self._environment_lifecycle.finalize_terminal_event(
                event=completion_event,
                session=state.session,
                registered_environment=registered_environment,
                execution_profile=execution_profile,
                invocation_context=invocation_context,
            )
            finalize_error = prefinalized_completion.event.payload.get("binding_finalize_error")
            if type(finalize_error) is dict:
                # Capture conditional-write progress made before a partial
                # failure so a restarted worker resumes at the exact
                # revision boundary. A stale pre-attempt marker remains
                # replay-safe if this refresh itself cannot be acknowledged.
                await refresh_failed_copy_back(
                    self._environment_lifecycle,
                    state.session,
                    registered_environment,
                    execution_profile,
                    task_id,
                )
                error_message = finalize_error.get("error")
                error_type = finalize_error.get("error_type")
                if type(error_message) is not str or type(error_type) is not str:
                    raise RuntimeError(
                        "Workspace finalization failure lost its durable diagnostic."
                    )
                # A binding reports when its output (copy-back) had committed
                # before a later phase, such as closing its runner, failed.
                workspace_output_committed = (
                    finalize_error.get("workspace_output_committed") is True
                )
                failure_diagnostic = ExceptionDiagnostic(
                    message=error_message, error_type=error_type
                )

                async for event in self._publish_failed_completion(
                    context,
                    prefinalized_completion,
                    failure_diagnostic,
                    workspace_output_committed=workspace_output_committed,
                ):
                    yield event
                return
            transition = await self.session_store.load_invocation_settlement_transition(
                state.session.id,
                expected_session_instance_id=state.session.instance_id,
                expected_active_invocation_profile=invocation_context.active_profile,
            )
            if transition is None or transition.event.type is not EventType.INTERACTION_COMPLETED:
                raise RuntimeError("Completion finalization lost its interaction settlement.")
            receipt = await self.session_store.load_interaction_transition_receipt(
                state.session.id,
                transition=transition,
                expected_recovery_claim_id=invocation_context.recovery_claim_id,
            )
            if receipt is None:
                raise RuntimeError("Completion finalization lost its transition receipt.")
            completion_decision = None
            if receipt.status_changed:
                # Unlike terminal-only queue completion, this publication is
                # not shielded through terminal proof. Transfer the copy-back
                # marker's remaining work to a durable completion decision.
                await owed_decision_install(
                    checkpoint=await self.session_store.load_checkpoint(state.session.id),
                    session_finalization=self._session_finalization,
                    owed=OwedOutcome(context=context, terminal_event=prefinalized_completion.event),
                    interaction_event=transition.event,
                )
                completion_decision = state.outcome_decision
                assert completion_decision is not None
            try:
                state.session = await self._environment_lifecycle.complete_completion_finalization(
                    session=state.session,
                    expected_marker=completion_marker,
                    completion_decision=completion_decision,
                )
            except SessionStatusConflict:
                if not await self._session_control.is_interrupting(state.session.id):
                    raise
                async for event in self._publish_stop_over_completion(
                    context, prefinalized_completion
                ):
                    yield event
                return
            if completion_decision is not None:
                prefinalized_completion = replace(
                    prefinalized_completion,
                    event=owed_terminal_event(completion_decision, state.session),
                )
        # The completion transition fixed the identity of every event it still owes.
        owed = state.outcome_decision
        if completion_critical and prefinalized_completion is None and owed is not None:
            # Copy-back already committed; replay publication, not finalization.
            prefinalized_completion = EnvironmentBindingFinalizeResult(
                event=owed_terminal_event(owed, state.session), events=[]
            )
        # A restarted publication replays whatever the first one made durable.
        replay = state.completion_publication_started
        state.completion_publication_started = True
        if owed is not None and (
            owed.session_instance_id != state.session.instance_id
            or owed.run_epoch != state.session.run_epoch
        ):
            raise SessionRunFenced("The completion's decision belongs to another invocation.")
        task: Task | None = None
        if task_id is not None and invocation_context.work_attempt is None:
            await self._session_control.raise_if_interrupted(state.session.id)
            completed_task = (
                None
                if owed is None or self.task_store is None
                else await self.task_store.load_task(task_id)
            )
            if completed_task is not None and completed_task.status is TaskStatus.COMPLETED:
                # A restarted publication finishes the decision it was cut short in.
                task = completed_task
            else:
                try:
                    task = await self._session_tasks.complete_task(
                        task_id=task_id,
                        task_worker_id=task_worker_id,
                        task_handoff_id=task_handoff_id,
                        session=state.session,
                        registered_agent=registered_agent,
                        registered_environment=registered_environment,
                    )
                except TaskTerminalizationConflict:
                    if owed is None:
                        raise
                    # A cancellation requested after the session committed its
                    # completion still decides the task; the session side of
                    # the decision is finished regardless, so its fence is released.
        if task is not None:
            state.task_finished = True
            if active_run is not None:
                active_run.task_finished = True
            task_completed = _task_event(
                event_type=EventType.TASK_COMPLETED,
                task=task,
                session=state.session,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
            )
            if owed is not None:
                task_completed = completed_task_event(owed, task_completed)
            yield await (
                self._event_writer.emit_exact_replay(task_completed)
                if replay
                else self._event_writer.emit(task_completed)
            )
        for event in await self._session_finalization.emit_turn_completed_once(
            session=state.session,
            registered_agent=registered_agent,
            environment_name=environment_name,
            status=SessionStatus.COMPLETED,
            run_started_at=run_started_at,
            usage_tracker=turn_usage_tracker,
            active_run=active_run,
            invocation_context=invocation_context,
            prepared_turn_completed=(
                None if owed is None else owed_turn_event(owed, state.session)
            ),
            exact_replay=replay,
        ):
            yield event
        if prefinalized_completion is not None:
            terminal_event = prefinalized_completion.event
        elif owed is not None:
            terminal_event = owed_terminal_event(owed, state.session)
        else:
            terminal_event = Event(
                type=EventType.SESSION_COMPLETED,
                payload=completion_payload(),
                session_id=state.session.id,
                agent_name=registered_agent.spec.name,
                environment_name=environment_name,
            )
        state.completion_finalization_started = True
        terminal_stream = self._terminal_event_publication.emit(
            event=terminal_event,
            phase=RuntimeHookPhase.AFTER_SESSION_COMPLETED,
            session=state.session,
            registered_agent=registered_agent,
            registered_environment=registered_environment,
            execution_profile=execution_profile,
            invocation_context=invocation_context,
            environment_finalize_result=prefinalized_completion,
        )
        async with contextlib.aclosing(terminal_stream) as owned_terminal_stream:
            async for event in owned_terminal_stream:
                yield event

    async def _publish_failed_completion(
        self,
        context: SessionOutcomeContext,
        finalized: EnvironmentBindingFinalizeResult,
        diagnostic: ExceptionDiagnostic,
        *,
        workspace_output_committed: bool,
    ) -> AsyncGenerator[Event, None]:
        """Fail a completed turn whose copy-back failed, unless a stop was stored first.

        Everything the failure writes is stored before a cancellation is raised and
        before the consumer gets the first event: no decision is stored from which a
        later settlement could write the rest. The events are delivered after that, where
        the caller can cancel a sink that hangs. Their stored handoffs then deliver them.
        """

        state = context.state
        active_run = context.active_run
        stored: list[Event] = []

        async def store(event: Event) -> Event:
            event = attribute_event_to_current_interaction(event)
            stored.append(await self._event_writer.persist_exact_replay(event))
            return stored[-1]

        state.copy_back_failed = True

        async def fail_unless_stopped() -> None:
            # The interaction is closed, so only the status decides between this
            # failure and a stop. The task fails after it, once no stop can win.
            state.session = await self.session_store.transition_status(
                state.session.id,
                from_statuses={SessionStatus.RUNNING},
                to_status=SessionStatus.FAILED,
            )
            if context.task_id is not None and context.invocation_context.work_attempt is None:
                task = await self._session_finalization.fail_task(
                    task_id=context.task_id,
                    task_worker_id=context.task_worker_id,
                    task_handoff_id=context.task_handoff_id,
                    session=state.session,
                    error=task_failure_payload_from_diagnostic(
                        diagnostic,
                        session_id=state.session.id,
                        additional_fields={
                            "phase": "workspace_finalize",
                            "workspace_output_committed": workspace_output_committed,
                        },
                    ),
                )
                state.task_finished = True
                if active_run is not None:
                    active_run.task_finished = True
                await store(
                    _task_event(
                        event_type=EventType.TASK_FAILED,
                        task=task,
                        session=state.session,
                        registered_agent=context.registered_agent,
                        registered_environment=context.registered_environment,
                    )
                )
            stored.extend(
                await self._session_finalization.emit_turn_completed_once(
                    session=state.session,
                    registered_agent=context.registered_agent,
                    environment_name=context.environment_name,
                    status=SessionStatus.FAILED,
                    run_started_at=context.run_started_at,
                    usage_tracker=context.turn_usage_tracker,
                    active_run=active_run,
                    invocation_context=context.invocation_context,
                    settle_interaction=False,
                    deliver=False,
                )
            )
            failed_payload = copy_json_value(finalized.event.payload, "payload")
            failed_payload.update(
                {
                    "error": diagnostic.message,
                    "error_type": diagnostic.error_type,
                    "failure_phase": "workspace_finalize",
                    "workspace_output_committed": workspace_output_committed,
                }
            )
            failed_event = copy_event(finalized.event).model_copy(
                update={"type": EventType.SESSION_FAILED, "payload": failed_payload},
                deep=True,
            )
            terminal = await store(
                event_with_runtime_envelope_authority(failed_event, "session_id")
            )
            await self._terminal_event_publication.clear_run_operation_after_terminal_event(
                session=state.session, terminal_event=terminal
            )
            await clear_ended_marker(self._environment_lifecycle, state.session.id)

        failing = await await_shielded_task_outcome(
            asyncio.create_task(capture_awaitable_outcome(fail_unless_stopped))
        )
        error = failing.error if failing.result is None else failing.result.error
        if isinstance(error, SessionStatusConflict) and (
            await self._session_control.is_interrupting(state.session.id)
        ):
            # The stop was stored first. The copy-back stays owed by its marker.
            async for event in self._publish_stop_over_completion(context, finalized):
                yield event
            return
        if stored and stored[-1].type is EventType.SESSION_FAILED:
            # The child marked it for itself. This task releases the run's fence.
            _mark_session_invocation_terminal_event(stored[-1])
        restore_workspace_observation_cancellation_requests(failing.cancellation_requests_consumed)
        if error is not None:
            raise error
        if failing.cancellation is not None:
            raise failing.cancellation
        cancellation = finalized.cancellation
        try:
            try:
                delivered = await self._event_writer.fan_out_atomically_persisted(stored)
            except Exception as delivery_failure:
                delivered = stored
                logger.warning(
                    "A failed completion is durable but its side-effect delivery remains "
                    "pending: session_id=%s error_type=%s",
                    state.session.id,
                    type(delivery_failure).__name__,
                )
            for event in (*delivered[:-1], *finalized.events, delivered[-1]):
                yield event
            # A hook is the application's code, so the caller may still cancel it.
            async with contextlib.aclosing(
                self._terminal_event_publication.replay(
                    event=stored[-1],
                    phase=RuntimeHookPhase.AFTER_SESSION_FAILED,
                    session=state.session,
                    registered_agent=context.registered_agent,
                    registered_environment=context.registered_environment,
                    execution_profile=context.execution_profile,
                    invocation_context=context.invocation_context,
                    yield_terminal_event=False,
                )
            ) as hook_events:
                async for event in hook_events:
                    yield event
        except Exception as hook_failure:
            if cancellation is None:
                raise
            retain_workspace_observation_pending_cancellation_requests(
                cancellation, finalized.cancellation_requests_consumed
            )
            raise cancellation from hook_failure
        if cancellation is not None:
            retain_workspace_observation_pending_cancellation_requests(
                cancellation, finalized.cancellation_requests_consumed
            )
            raise cancellation

    async def _publish_stop_over_completion(
        self,
        context: SessionOutcomeContext,
        finalized: EnvironmentBindingFinalizeResult,
    ) -> AsyncGenerator[Event, None]:
        """Publish the stop that was stored while a completed turn copied its work back.

        Everything the stop writes is written before the consumer gets the first event.
        """

        state = context.state
        # The completion lost, so nothing may finish its decision.
        state.outcome_decision = None
        stopped = await self.session_store.load(state.session.id)
        if (
            stopped is None
            or stopped.instance_id != state.session.instance_id
            or stopped.run_epoch != state.session.run_epoch
        ):
            raise SessionRunFenced("A stopped completion lost its exact session authority.")
        events = [
            event
            async for event in self._session_finalization.handle_session_interrupted(
                session=stopped,
                registered_agent=context.registered_agent,
                registered_environment=context.registered_environment,
                environment_name=context.environment_name,
                execution_profile=context.execution_profile,
                invocation_context=context.invocation_context,
                run_started_at=context.run_started_at,
                turn_usage_tracker=context.turn_usage_tracker,
                active_run=context.active_run,
            )
        ]
        for event in (*finalized.events, *events):
            yield event

    async def publish_stop_interruption(
        self,
        context: SessionOutcomeContext,
        decision: BeforeStopDecision,
    ) -> AsyncGenerator[Event, None]:
        state = context.state
        terminal_event = Event(
            type=EventType.SESSION_INTERRUPTED,
            session_id=state.session.id,
            agent_name=context.registered_agent.spec.name,
            environment_name=context.environment_name,
            payload={
                "interruption_type": _INTERRUPTION_TYPE_RUNTIME_INTERRUPTED,
                "reason": decision.reason,
                "policy_metadata": copy_json_value(decision.metadata, "policy_metadata"),
            },
        )
        async with contextlib.aclosing(
            self.publish_interrupted_outcome(context, terminal_event, enclosed=True)
        ) as outcome_events:
            async for event in outcome_events:
                yield event

    async def publish_interrupted_outcome(
        self,
        context: SessionOutcomeContext,
        terminal_event: Event,
        *,
        enclosed: bool = False,
        foreground_child: bool = False,
        run_publishes_stop: bool = False,
    ) -> AsyncGenerator[Event, None]:
        """Commit an interruption with the decision of what it owes, then publish that.

        ``enclosed`` publishes from inside the run's own cleanup; every pause is
        published from its sibling handlers instead. ``run_publishes_stop`` lets a
        stop that lands first win: the pause then commits only while the session
        runs, and the run publishes the stop.
        """

        state = context.state
        if enclosed:
            (
                state.session,
                interaction_event,
                _,
            ) = await self._session_finalization.publish_interaction_transition(
                session=state.session,
                invocation_context=context.invocation_context,
                agent_name=context.registered_agent.spec.name,
                environment_name=context.environment_name,
                to_status=SessionStatus.INTERRUPTED,
                execution_profile=context.execution_profile,
                owed_outcome=await prepared_outcome(
                    context, terminal_event, self._session_finalization
                ),
            )
        else:
            try:
                (
                    state.session,
                    interaction_event,
                    _,
                ) = await self._session_finalization.publish_sibling_interaction_transition(
                    session=state.session,
                    invocation_context=context.invocation_context,
                    registered_agent=context.registered_agent,
                    registered_environment=context.registered_environment,
                    environment_name=context.environment_name,
                    to_status=SessionStatus.INTERRUPTED,
                    from_statuses=(
                        {SessionStatus.RUNNING} if foreground_child or run_publishes_stop else None
                    ),
                    # The engine settles a stop that cancels the child pause's write, and
                    # publishes again an approval pause that a plain cancellation ended.
                    finalize_unsettled_cancellation=not (foreground_child or run_publishes_stop),
                    run_publishes_stop=run_publishes_stop,
                    execution_profile=context.execution_profile,
                    owed_outcome=await prepared_outcome(
                        context, terminal_event, self._session_finalization
                    ),
                )
            except (SessionStatusConflict, SessionRunFenced):
                if not foreground_child:
                    raise
                # A stop may have won with just its marker (status conflict) or
                # already elected a terminal decision (run fence).
                current = await self.session_store.load(state.session.id)
                if (
                    current is None
                    or current.instance_id != state.session.instance_id
                    or current.run_epoch != state.session.run_epoch
                    or current.status is not SessionStatus.INTERRUPTING
                ):
                    raise
                state.outcome_decision = None
                if context.on_outcome_decided is not None:
                    context.on_outcome_decided()
                async for event in self._session_finalization.handle_session_interrupted(
                    session=current,
                    registered_agent=context.registered_agent,
                    registered_environment=context.registered_environment,
                    environment_name=context.environment_name,
                    execution_profile=context.execution_profile,
                    invocation_context=context.invocation_context,
                    run_started_at=context.run_started_at,
                    turn_usage_tracker=context.turn_usage_tracker,
                    active_run=context.active_run,
                ):
                    yield event
                return
        decision = _decided_by(state, interaction_event)
        # A due timer can hand the wake over to user input while we yield.
        # Its new checkpoint cannot reclassify the pause we already committed.
        wake_decided = (
            decision is not None
            and interaction_event is not None
            and interaction_event.type is EventType.INTERACTION_PAUSED
            and interaction_event.payload.get("pending_action_kind") == PendingActionKind.WAKE
            and decision.terminal_payload.get("interruption_type")
            == WAKE_SCHEDULED_INTERRUPTION_TYPE
        )
        # A transition installing its own decision already retained the publisher.
        if decision is None and context.on_outcome_decided is not None:
            context.on_outcome_decided()
        if interaction_event is not None:
            yield interaction_event
        for event in await self._session_finalization.emit_turn_completed_once(
            session=state.session,
            registered_agent=context.registered_agent,
            environment_name=context.environment_name,
            status=SessionStatus.INTERRUPTED,
            run_started_at=context.run_started_at,
            usage_tracker=context.turn_usage_tracker,
            active_run=context.active_run,
            invocation_context=context.invocation_context,
            settle_interaction=not wake_decided,
            prepared_turn_completed=(
                None if decision is None else owed_turn_event(decision, state.session)
            ),
        ):
            yield event
        async for event in self._terminal_event_publication.emit(
            event=(
                terminal_event if decision is None else owed_terminal_event(decision, state.session)
            ),
            phase=RuntimeHookPhase.AFTER_SESSION_INTERRUPTED,
            session=state.session,
            registered_agent=context.registered_agent,
            registered_environment=context.registered_environment,
            execution_profile=context.execution_profile,
            invocation_context=context.invocation_context,
        ):
            yield event

    async def start_linked_task_if_needed(
        self,
        context: SessionOutcomeContext,
        *,
        only_if_exists: bool = False,
    ) -> Event | None:
        state = context.state
        registered_agent = context.registered_agent
        registered_environment = context.registered_environment
        invocation_context = context.invocation_context
        active_run = context.active_run
        task_id = context.task_id
        task_worker_id = context.task_worker_id
        task_lease_expires_at = context.task_lease_expires_at
        task_handoff_id = context.task_handoff_id

        if task_id is None or state.task_started or invocation_context.work_attempt is not None:
            return None
        if self.task_store is None:
            raise RuntimeError("task_store is required when RunRequest.task_id is set.")
        if only_if_exists and await self.task_store.load_task(task_id) is None:
            return None
        state.task_start_attempted = True
        task = await self._session_tasks.start_task(
            task_id=task_id,
            session=state.session,
            worker_id=task_worker_id,
            lease_expires_at=task_lease_expires_at,
            handoff_id=task_handoff_id,
        )
        state.task_started = True
        if active_run is not None:
            active_run.task_started = True
        from cayu.runtime._task_group_invocation import bind_invocation

        await bind_invocation(
            self.task_store,
            task_id=task_id,
            context=invocation_context,
            redactor=self._secret_redactor,
        )
        return await self._event_writer.emit(
            _task_event(
                event_type=EventType.TASK_STARTED,
                task=task,
                session=state.session,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
            )
        )

    async def pause_for_tool_approval(
        self,
        context: SessionOutcomeContext,
        exc: ToolApprovalRequired,
        materialize_deferred_messages_after_failure: Callable[[], Awaitable[None]],
    ) -> AsyncGenerator[Event, None]:
        state = context.state
        registered_agent = context.registered_agent
        environment_name = context.environment_name

        await materialize_deferred_messages_after_failure()
        terminal_event = approval_support.event_with_pending_approval_authority(
            Event(
                type=EventType.SESSION_INTERRUPTED,
                session_id=state.session.id,
                agent_name=registered_agent.spec.name,
                environment_name=environment_name,
                payload={
                    "interruption_type": _INTERRUPTION_TYPE_TOOL_APPROVAL_REQUIRED,
                    "model_step_id": exc.approval.model_step_id,
                    "model_attempt_id": exc.approval.model_attempt_id,
                    "tool_round_id": exc.approval.tool_round_id,
                    **approval_support.bounded_pending_approval_event_payload(
                        exc.approval,
                        redactor=self._secret_redactor,
                    ),
                },
            ),
            exc.approval,
        )
        async with contextlib.aclosing(
            self.publish_interrupted_outcome(context, terminal_event, run_publishes_stop=True)
        ) as outcome_events:
            async for event in outcome_events:
                yield event

    async def pause_for_user_input(
        self,
        context: SessionOutcomeContext,
        exc: UserInputRequired,
        materialize_deferred_messages_after_failure: Callable[[], Awaitable[None]],
    ) -> AsyncGenerator[Event, None]:
        state = context.state
        registered_agent = context.registered_agent
        environment_name = context.environment_name

        await materialize_deferred_messages_after_failure()
        terminal_event = event_with_pending_user_input_authority(
            Event(
                type=EventType.SESSION_INTERRUPTED,
                session_id=state.session.id,
                agent_name=registered_agent.spec.name,
                environment_name=environment_name,
                payload={
                    "interruption_type": _INTERRUPTION_TYPE_USER_INPUT_REQUIRED,
                    "model_step_id": exc.pending.model_step_id,
                    "model_attempt_id": exc.pending.model_attempt_id,
                    "tool_round_id": exc.pending.tool_round_id,
                    **pending_user_input_interruption_payload(exc.pending),
                },
            ),
            exc.pending,
        )
        async with contextlib.aclosing(
            self.publish_interrupted_outcome(context, terminal_event)
        ) as outcome_events:
            async for event in outcome_events:
                yield event

    async def pause_for_wake(
        self,
        context: SessionOutcomeContext,
        exc: SessionWakeScheduled,
        materialize_deferred_messages_after_failure: Callable[[], Awaitable[None]],
    ) -> AsyncGenerator[Event, None]:
        """Settle a ``sleep_until`` pause as an interruption no person needs to act on."""

        state = context.state
        registered_agent = context.registered_agent
        environment_name = context.environment_name
        wake = exc.wake
        pending = wake.continuation

        await materialize_deferred_messages_after_failure()
        terminal_event = event_with_runtime_payload_authority(
            Event(
                type=EventType.SESSION_INTERRUPTED,
                session_id=state.session.id,
                agent_name=registered_agent.spec.name,
                environment_name=environment_name,
                payload={
                    "interruption_type": WAKE_SCHEDULED_INTERRUPTION_TYPE,
                    "model_step_id": pending.model_step_id,
                    "model_attempt_id": pending.model_attempt_id,
                    "tool_round_id": pending.tool_round_id,
                    "wake_id": wake.wake_id,
                    "tool_call_id": pending.tool_call_id,
                    "source_run_epoch": pending.source_run_epoch,
                    "pause_digest": pending_session_wake_digest(wake),
                    "execution_profile_fingerprint": pending.execution_profile_fingerprint,
                    "wake": public_pending_wake_payload(wake),
                    # The round this wake resumes, as recovery evidence for its
                    # continuation; it is not a request for anyone's input.
                    "continuation": public_pending_user_input_event_payload(pending),
                },
            ),
            "model_step_id",
            "model_attempt_id",
            "tool_round_id",
            "wake_id",
            "tool_call_id",
            "execution_profile_fingerprint",
        )
        async with contextlib.aclosing(
            self.publish_interrupted_outcome(context, terminal_event)
        ) as outcome_events:
            async for event in outcome_events:
                yield event

    async def pause_for_foreground_child(
        self,
        context: SessionOutcomeContext,
        exc: ForegroundChildActionRequired,
        materialize_deferred_messages_after_failure: Callable[[], Awaitable[None]],
    ) -> AsyncGenerator[Event, None]:
        state = context.state
        registered_agent = context.registered_agent
        environment_name = context.environment_name
        request_loop_policies = context.request_loop_policies

        self._foreground_gate_policy_owner.retain_wait(
            state.session, exc.wait, request_loop_policies
        )
        await materialize_deferred_messages_after_failure()
        terminal_event = event_with_foreground_child_wait_authority(
            Event(
                type=EventType.SESSION_INTERRUPTED,
                session_id=state.session.id,
                agent_name=registered_agent.spec.name,
                environment_name=environment_name,
                payload=exc.interruption_evidence(),
            ),
            exc.wait,
        )
        async with contextlib.aclosing(
            self.publish_interrupted_outcome(context, terminal_event, foreground_child=True)
        ) as outcome_events:
            async for event in outcome_events:
                yield event

    async def _stream_deadline_settles_as_failure(
        self,
        context: SessionOutcomeContext,
        exc: Exception,
    ) -> bool:
        """Whether an ordinary synchronous stream deadline can fail the session.

        The dispatched request's outcome stays unknown: the stage is settled as
        ``provider_effect_outcome_unknown`` with its reservations charged in
        full, and the request is never sent again. Only an unmixed deadline on
        an assistant turn qualifies; anything else keeps its fenced recovery.
        """

        if type(exc) is not ModelStreamDeadlineError:
            return False
        if exc.recovery_disposition != MANUAL_MODEL_STREAM_RECOVERY_DISPOSITION:
            return False
        if context.invocation_context.work_attempt is not None:
            return False
        active = await self.session_store.load_active_model_completion_stage(
            context.state.session.id
        )
        if (
            active is None
            or active.stage.state != "in_flight"
            or active.stage.purpose != "assistant-turn"
            or active.stage.intent.get("provider_operation_start") is not None
        ):
            return False
        try:
            return (
                await load_recoverable_provider_operation(self.session_store, active.stage) is None
            )
        except ProviderOperationEvidenceError:
            return False

    async def fail(
        self,
        context: SessionOutcomeContext,
        exc: Exception,
        materialize_deferred_messages_after_failure: Callable[[], Awaitable[None]],
    ) -> AsyncGenerator[Event, None]:
        state = context.state
        registered_agent = context.registered_agent
        registered_environment = context.registered_environment
        execution_profile = context.execution_profile
        invocation_context = context.invocation_context
        environment_name = context.environment_name
        run_started_at = context.run_started_at
        turn_usage_tracker = context.turn_usage_tracker
        active_run = context.active_run
        task_id = context.task_id
        task_worker_id = context.task_worker_id
        task_handoff_id = context.task_handoff_id

        owed = state.outcome_decision and unsettled_owed_decision(
            await self.session_store.load_checkpoint(state.session.id)
        )
        if owed is not None and owed == state.outcome_decision:
            # The outcome committed: its decision finishes it, never a failure.
            raise exc
        if (
            isinstance(exc, ExecutionDeadlineExceeded)
            and invocation_context.work_attempt is not None
        ):
            try:
                if self.task_store is None:
                    raise RuntimeError("Governed deadline stop requires its task store.")
                await record_work_attempt_execution_stop(
                    self.task_store,
                    admission=invocation_context.work_attempt.admission,
                    reason="elapsed_limit",
                    redactor=self._secret_redactor,
                )
            except BaseException as stop_failure:
                _raise_primary_with_secondary_failure(
                    exc,
                    stop_failure,
                    group_message="Execution deadline and durable stop publication failed.",
                )
        if any(
            isinstance(candidate, ModelStreamDeadlineError)
            for candidate in iter_exception_tree(exc)
        ):
            try:
                settles_as_failure = await self._stream_deadline_settles_as_failure(context, exc)
            except BaseException as eligibility_failure:
                _raise_primary_with_secondary_failure(
                    exc,
                    eligibility_failure,
                    group_message="Stream deadline and settlement eligibility check failed.",
                )
            if not settles_as_failure:
                # Keep provider operations, contracted tasks and combined
                # failures fenced for incomplete-session recovery.
                raise exc
        ambiguous_provider_start = is_ambiguous_provider_operation_start_error(exc)
        if not ambiguous_provider_start:
            provider_operation = await inspect_provider_operation(
                self.session_store,
                state.session.id,
            )
            ambiguous_provider_start = (
                provider_operation.status is ProviderOperationInspectionStatus.AMBIGUOUS_SUBMISSION
            )
        if ambiguous_provider_start:
            (
                interrupted_session,
                interaction_interrupted_event,
                _,
            ) = await self._session_finalization.publish_sibling_interaction_transition(
                session=state.session,
                invocation_context=invocation_context,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
                environment_name=environment_name,
                to_status=SessionStatus.INTERRUPTED,
                execution_profile=execution_profile,
                from_statuses={
                    SessionStatus.RUNNING,
                    SessionStatus.INTERRUPTING,
                },
            )
            if interaction_interrupted_event is not None:
                yield interaction_interrupted_event
            async for event in self._terminal_event_publication.emit(
                event=Event(
                    type=EventType.SESSION_INTERRUPTED,
                    session_id=state.session.id,
                    agent_name=registered_agent.spec.name,
                    environment_name=environment_name,
                    payload={
                        "interruption_type": "provider_operation_unavailable",
                        "recovery_reason": "ambiguous_submission",
                        "duplicate_request_risk": True,
                    },
                ),
                phase=RuntimeHookPhase.AFTER_SESSION_INTERRUPTED,
                session=interrupted_session,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
                execution_profile=execution_profile,
                invocation_context=invocation_context,
            ):
                yield event
            return
        if is_durable_subagent_submission_unsettled(
            exc,
            parent_session_id=state.session.id,
        ):
            raise exc
        if _is_interaction_transition_run_fence(exc):
            raise exc
        if _is_runtime_interaction_lifecycle_publication_rejection(
            exc,
            session_id=state.session.id,
            interaction_id=_current_session_interaction_id(state.session.id),
            runtime_authority=self._session_finalization.interaction_publication_authority,
        ):
            # A terminal interaction cannot be represented using the observed
            # wall clock. Preserve the live session, linked task, and durable
            # run-operation marker so normal incomplete-session recovery owns
            # the eventual terminal classification.
            raise exc
        try:
            failure_interaction_observed_at = (
                await self._session_finalization.failure_interaction_observed_at(state.session)
            )
        except Exception as preflight_failure:
            _raise_primary_with_secondary_failure(
                exc,
                preflight_failure,
                group_message=(
                    "Run failure evidence and interaction terminalization preflight failure."
                ),
            )
        failure_diagnostic = exception_diagnostic(
            exc,
            redactor=self._secret_redactor,
        )
        runtime_failure_identity: RuntimeTaskFailureIdentity | None = None
        failure_interaction_id = _current_session_interaction_id(state.session.id)
        if (
            task_id is not None
            and invocation_context.work_attempt is None
            and failure_interaction_id is not None
            and failure_interaction_observed_at is not None
        ):
            runtime_failure_identity = RuntimeTaskFailureIdentity(
                task_id=task_id,
                session_id=state.session.id,
                session_instance_id=state.session.instance_id,
                run_epoch=state.session.run_epoch,
                interaction_id=failure_interaction_id,
                execution_profile_fingerprint=execution_profile.fingerprint,
                observed_at=failure_interaction_observed_at,
            )

        def build_session_failure_payload(
            error: BaseException = exc,
        ) -> dict[str, Any]:
            failure_payload = exception_failure_payload(
                error,
                diagnostic=failure_diagnostic,
                redactor=self._secret_redactor,
            )
            failure_payload["failure_evidence"] = (
                exception_evidence(error)
                .model_copy(
                    update={
                        "session_id": state.session.id,
                        "run_epoch": state.session.run_epoch,
                        "terminal_event_id": None,
                    }
                )
                .model_dump(mode="json")
            )
            provider_cleanup_failure = budget_provider_cleanup_failure(error)
            if provider_cleanup_failure is not None:
                provider_cleanup_diagnostic = exception_diagnostic(
                    provider_cleanup_failure,
                    empty_message="provider iterator cleanup failed",
                    nonportable_message=(
                        "Provider iterator cleanup failed with a non-portable diagnostic."
                    ),
                    redactor=self._secret_redactor,
                )
                failure_payload["provider_cleanup_failure"] = {
                    **provider_cleanup_diagnostic.payload_fields(),
                    "phase": "provider_iterator_cleanup",
                }
            transition_replay_failures = _interaction_transition_replay_failures(error)
            if transition_replay_failures is not None:
                failure_payload["interaction_transition_failures"] = (
                    _interaction_transition_failure_diagnostics(
                        transition_replay_failures,
                        redactor=self._secret_redactor,
                    )
                )
            if type(error) is ModelStreamDeadlineError:
                # Content-free deadline evidence. The stage settlement keeps the
                # provider outcome unknown; say so where the failure is read.
                failure_payload.update(error.deadline_evidence.payload())
                failure_payload["provider_error_code"] = error.error_code
                failure_payload["provider_effect_outcome"] = "unknown"
            if isinstance(error, resume_ledger.ToolCallEvidenceConflict):
                failure_payload[tool_call_evidence.TOOL_EVIDENCE_CONFLICT_PAYLOAD_KEY] = True
            compaction_failure = automatic_compaction_failure_payload(
                error, redactor=self._secret_redactor
            )
            if compaction_failure is not None:
                failure_payload["compaction_failure"] = compaction_failure
            if runtime_failure_identity is not None:
                failure_payload["runtime_task_failure_id"] = runtime_failure_identity.failure_id
            return failure_payload

        payload = build_session_failure_payload() if runtime_failure_identity is not None else None
        prepared_failure_turn_completed = (
            None
            if runtime_failure_identity is None
            else await self._session_finalization.prepare_turn_completed_event(
                session=state.session,
                registered_agent=registered_agent,
                environment_name=environment_name,
                status=SessionStatus.FAILED,
                run_started_at=run_started_at,
                usage_tracker=turn_usage_tracker,
                event_id=runtime_task_failure_event_id(
                    runtime_failure_identity,
                    "turn_completed",
                ),
                timestamp=runtime_failure_identity.observed_at,
            )
        )
        # Before the claim below: whoever finishes a claimed failure for a lost process
        # has only the decision, which does not say that input is still held back.
        await materialize_deferred_messages_after_failure()
        task_start_error: Exception | None = None
        if (
            not state.task_started
            and not state.task_start_attempted
            and task_id is not None
            and self.task_store is not None
        ):
            # Start the task before the claim below, which only a started task's
            # failure takes. Failing it unclaimed would let a stop commit between
            # the two stores' writes.
            try:
                task_start_event = await self.start_linked_task_if_needed(
                    context, only_if_exists=True
                )
                if task_start_event is not None:
                    yield task_start_event
            except Exception as task_exc:
                task_start_error = task_exc
                if payload is not None:
                    # The claimed decision fixes this payload.
                    payload.update(
                        task_update_error_payload(task_exc, redactor=self._secret_redactor)
                    )
        prepared_runtime_task_error: dict[str, Any] | None = None
        failure_terminal_decision: InvocationTerminalDecision | None = None
        failure_checkpoint: dict[str, Any] | None = None
        claims_failure = (
            runtime_failure_identity is not None
            and state.task_started
            and not state.task_finished
            and self.task_store is not None
        )
        if claims_failure:
            failure_checkpoint = await _despite_a_store_error(
                lambda: self.session_store.load_checkpoint(state.session.id)
            )
            # A claimed failure closes the interaction. One that something can still
            # take up is paused by the transition below instead.
            pending_kind = _pending_interaction_action_kind(
                failure_checkpoint, run_epoch=state.session.run_epoch
            )
            claims_failure = pending_kind not in _OPEN_AFTER_A_FAILURE
        if claims_failure:
            if (
                runtime_failure_identity is None
                or task_id is None
                or payload is None
                or prepared_failure_turn_completed is None
            ):
                raise AssertionError("Runtime failure lost its terminal evidence.") from exc
            failure_operation = _session_run_operation_from_checkpoint(failure_checkpoint)
            if (
                failure_operation is not None
                and failure_operation.run_epoch != state.session.run_epoch
            ):
                raise SessionRunFenced("Task failure lost its queued run-operation epoch.") from exc
            failure_terminal_event_id, payload = bind_owed_terminal_to_run_operation(
                checkpoint=failure_checkpoint,
                terminal_event_id=runtime_task_failure_event_id(
                    runtime_failure_identity, "session_failed"
                ),
                terminal_payload=payload,
            )
            compaction_failure = automatic_compaction_failure_payload(
                exc, redactor=self._secret_redactor
            )
            diagnostic_task_error = task_failure_payload_from_diagnostic(
                failure_diagnostic,
                session_id=state.session.id,
                additional_fields=(
                    {"compaction_failure": compaction_failure}
                    if compaction_failure is not None
                    else None
                ),
            )
            prepared_runtime_task_error = runtime_task_failure_payload(
                identity=runtime_failure_identity,
                diagnostic_payload=diagnostic_task_error,
                session_failure_payload=payload,
                session_terminal_event_id=failure_terminal_event_id,
                turn_completed_payload=prepared_failure_turn_completed.payload,
            )
            task_terminalization_request_sha256 = (
                None
                if task_worker_id is None
                else runtime_task_failure_terminalization_request_sha256(
                    task_id=task_id,
                    task_worker_id=task_worker_id,
                    task_handoff_id=task_handoff_id,
                    session_id=state.session.id,
                    error=prepared_runtime_task_error,
                )
            )
            failure_terminal_decision = build_invocation_terminal_decision(
                outcome=InvocationTerminalOutcome.FAILED,
                session_id=state.session.id,
                session_instance_id=state.session.instance_id,
                run_epoch=state.session.run_epoch,
                profile_interaction_id=(invocation_context.active_profile.interaction_id),
                interaction_id=runtime_failure_identity.interaction_id,
                execution_profile_fingerprint=execution_profile.fingerprint,
                interaction_event_id=runtime_task_failure_event_id(
                    runtime_failure_identity,
                    "interaction_failed",
                ),
                terminal_event_id=failure_terminal_event_id,
                observed_at=runtime_failure_identity.observed_at,
                terminal_payload=payload,
                task_id=task_id,
                runtime_task_failure_id=runtime_failure_identity.failure_id,
                task_terminalization_request_sha256=(task_terminalization_request_sha256),
                task_error_payload=prepared_runtime_task_error,
                turn_completed_payload=prepared_failure_turn_completed.payload,
            )
            try:
                await self.claim_invocation_terminal_decision(
                    session=state.session,
                    decision=failure_terminal_decision,
                    finalization_marker=await failed_run_marker(
                        self._environment_lifecycle,
                        context.state.session.id,
                        context.registered_environment,
                        context.execution_profile,
                    ),
                )
            except (SessionRunFenced, SessionStatusConflict) as refused:
                # A stop that has moved the session on is published by whoever
                # publishes this failure. One that already ended it is replayed here.
                try:
                    winner_session = await self.session_store.load(state.session.id)
                    winner = settled_invocation_terminal_decision_from_checkpoint(
                        await self.session_store.load_checkpoint(state.session.id)
                    )
                except Exception as unread:
                    raise refused from unread
                if (
                    winner_session is not None
                    and winner_session.instance_id == state.session.instance_id
                    and winner_session.status is SessionStatus.INTERRUPTED
                    and winner is not None
                    and winner.outcome is InvocationTerminalOutcome.INTERRUPTED
                    and winner.session_id == state.session.id
                    and winner.session_instance_id == state.session.instance_id
                    and winner.run_epoch == state.session.run_epoch
                    and winner.interaction_id == runtime_failure_identity.interaction_id
                    and winner.execution_profile_fingerprint == execution_profile.fingerprint
                ):
                    async for (
                        interruption_event
                    ) in self._session_finalization.handle_session_interrupted(
                        session=winner_session,
                        registered_agent=registered_agent,
                        registered_environment=registered_environment,
                        environment_name=environment_name,
                        execution_profile=execution_profile,
                        invocation_context=invocation_context,
                        run_started_at=run_started_at,
                        turn_usage_tracker=turn_usage_tracker,
                        active_run=active_run,
                    ):
                        yield interruption_event
                    return
                raise
        task_failure_error = task_start_error if failure_terminal_decision is None else None
        # A claim has already refused every stop. Without one the session's own transition
        # decides between this failure and a stop, so it comes before the task's failure.
        if payload is None:
            payload = build_session_failure_payload()
        if task_failure_error is not None:
            payload.update(
                task_update_error_payload(
                    task_failure_error,
                    redactor=self._secret_redactor,
                )
            )
        if isinstance(exc, ExecutionDeadlineExceeded):
            payload["execution_deadline"] = exc.diagnostics
        session_failed_event = Event(
            type=EventType.SESSION_FAILED,
            session_id=state.session.id,
            agent_name=registered_agent.spec.name,
            environment_name=environment_name,
            payload=payload,
        )
        failure_decision: InvocationTerminalDecision | None = None
        if failure_terminal_decision is None:
            try:
                (
                    state.session,
                    interaction_failed_event,
                    _,
                ) = await self._session_finalization.publish_sibling_interaction_transition(
                    session=state.session,
                    invocation_context=invocation_context,
                    registered_agent=registered_agent,
                    registered_environment=registered_environment,
                    environment_name=environment_name,
                    to_status=SessionStatus.FAILED,
                    run_publishes_stop=True,
                    observed_at=failure_interaction_observed_at,
                    event_id=(
                        None
                        if runtime_failure_identity is None
                        else runtime_task_failure_event_id(
                            runtime_failure_identity,
                            "interaction_failed",
                        )
                    ),
                    execution_profile=execution_profile,
                    model_completion_failure=exc,
                    # A linked task's failure keeps the event identities its task carries.
                    owed_outcome=(
                        await prepared_outcome(
                            context,
                            session_failed_event,
                            self._session_finalization,
                            finalization_marker=await failed_run_marker(
                                self._environment_lifecycle,
                                context.state.session.id,
                                context.registered_environment,
                                context.execution_profile,
                            ),
                        )
                        if runtime_failure_identity is None
                        else None
                    ),
                )
            except ModelCompletionBudgetSettlementPending as accounting_pending:
                _raise_primary_with_secondary_failure(
                    exc,
                    accounting_pending,
                    group_message=("Session failure and model-completion budget recovery fence."),
                )
            failure_decision = _decided_by(state, interaction_failed_event)
            if failure_decision is not None and state.finalization_marker is not None:
                self._environment_lifecycle.note_completion_marker(
                    state.session.id, state.finalization_marker
                )
            if context.on_outcome_decided is not None:
                context.on_outcome_decided()
            if interaction_failed_event is not None:
                yield interaction_failed_event
        if (
            state.task_started
            and not state.task_finished
            and task_id is not None
            and self.task_store is not None
        ):
            try:
                task_error = prepared_runtime_task_error
                if task_error is None:
                    compaction_failure = automatic_compaction_failure_payload(
                        exc, redactor=self._secret_redactor
                    )
                    task_error = task_failure_payload_from_diagnostic(
                        failure_diagnostic,
                        session_id=state.session.id,
                        additional_fields=(
                            {"compaction_failure": compaction_failure}
                            if compaction_failure is not None
                            else None
                        ),
                    )
                task = await self._session_finalization.fail_task(
                    task_id=task_id,
                    task_worker_id=task_worker_id,
                    task_handoff_id=task_handoff_id,
                    session=state.session,
                    error=task_error,
                )
                state.task_finished = True
                if active_run is not None:
                    active_run.task_finished = True
                task_failed_event = _task_event(
                    event_type=EventType.TASK_FAILED,
                    task=task,
                    session=state.session,
                    registered_agent=registered_agent,
                    registered_environment=registered_environment,
                )
                if runtime_failure_identity is not None:
                    task_failed_event = event_with_runtime_generated_id(
                        event_with_execution_profile_authority(
                            event_with_runtime_payload_authority(
                                task_failed_event.model_copy(
                                    update={
                                        "id": runtime_task_failure_event_id(
                                            runtime_failure_identity,
                                            "task_failed",
                                        ),
                                        "interaction_id": (runtime_failure_identity.interaction_id),
                                        "timestamp": runtime_failure_identity.observed_at,
                                        "payload": {
                                            **task_failed_event.payload,
                                            "runtime_task_failure_id": (
                                                runtime_failure_identity.failure_id
                                            ),
                                        },
                                    }
                                ),
                                "runtime_task_failure_id",
                            ),
                            execution_profile,
                        )
                    )
                yield await self._event_writer.emit(task_failed_event)
                if state.copy_back_failed:
                    await clear_ended_marker(self._environment_lifecycle, state.session.id)
            except Exception as task_exc:
                task_failure_error = task_exc
        if (
            failure_terminal_decision is not None
            and task_failure_error is not None
            and not state.task_finished
        ):
            # Keep the elected decision active until the task mutation has
            # positively committed. Recovery can reconcile a commit-then-
            # raise result from the exact task evidence, while settling the
            # session here would discard the only owner of a pre-commit
            # failure and leave the task runnable behind a terminal session.
            assert failure_terminal_decision.runtime_task_failure_id is not None
            assert failure_terminal_decision.task_id is not None
            pending_terminalization = RuntimeTaskFailureTerminalizationPending(
                decision_id=failure_terminal_decision.decision_id,
                runtime_task_failure_id=(failure_terminal_decision.runtime_task_failure_id),
                task_id=failure_terminal_decision.task_id,
                session_id=failure_terminal_decision.session_id,
                session_instance_id=failure_terminal_decision.session_instance_id,
                run_epoch=failure_terminal_decision.run_epoch,
            )
            if not retain_runtime_task_failure_terminalization_pending(
                exc,
                pending_terminalization,
            ):
                set_exception_cause(
                    pending_terminalization,
                    BaseExceptionGroup(
                        "Session failure and linked task terminalization failure.",
                        [exc, task_failure_error],
                    ),
                )
                raise pending_terminalization from exception_cause(pending_terminalization)
            _raise_primary_with_secondary_failure(
                exc,
                task_failure_error,
                group_message=("Session failure and linked task terminalization failure."),
            )
        if task_failure_error is not None and task_failure_error is not task_start_error:
            payload.update(
                task_update_error_payload(
                    task_failure_error,
                    redactor=self._secret_redactor,
                )
            )
            session_failed_event = session_failed_event.model_copy(update={"payload": payload})
        failure_turn_events = await self._session_finalization.emit_turn_completed_once(
            session=state.session,
            registered_agent=registered_agent,
            environment_name=environment_name,
            status=SessionStatus.FAILED,
            run_started_at=run_started_at,
            usage_tracker=turn_usage_tracker,
            active_run=active_run,
            invocation_context=invocation_context,
            prepared_turn_completed=(
                prepared_failure_turn_completed
                if failure_decision is None
                else owed_turn_event(failure_decision, state.session)
            ),
            settle_interaction=failure_terminal_decision is None,
        )
        if failure_terminal_decision is None:
            for event in failure_turn_events:
                yield event
        if failure_decision is not None:
            session_failed_event = owed_terminal_event(failure_decision, state.session)
        elif runtime_failure_identity is not None:
            session_failed_event = event_with_runtime_generated_id(
                event_with_execution_profile_authority(
                    event_with_runtime_payload_authority(
                        session_failed_event.model_copy(
                            update={
                                "id": runtime_task_failure_event_id(
                                    runtime_failure_identity,
                                    "session_failed",
                                ),
                                "timestamp": runtime_failure_identity.observed_at,
                            }
                        ),
                        "runtime_task_failure_id",
                    ),
                    execution_profile,
                )
            )
        terminal_finalize_result: Any | None = None
        prepared_atomic_terminal_event: Event | None = None
        if failure_terminal_decision is not None:
            (
                terminal_finalize_result,
                prepared_atomic_terminal_event,
            ) = await self._session_finalization.prepare_terminal_event_for_atomic_transition(
                event=session_failed_event,
                session=state.session,
                registered_environment=registered_environment,
                execution_profile=execution_profile,
                invocation_context=invocation_context,
            )
            if (
                prepared_atomic_terminal_event.id != failure_terminal_decision.terminal_event_id
                or prepared_atomic_terminal_event.timestamp != failure_terminal_decision.observed_at
            ):
                raise SessionRuntimePublicationConflict(
                    "Finalized failure event changed its terminal decision identity."
                ) from exc
        if failure_terminal_decision is not None:
            try:
                (
                    state.session,
                    interaction_failed_event,
                    _,
                ) = await self._session_finalization.publish_sibling_interaction_transition(
                    session=state.session,
                    invocation_context=invocation_context,
                    registered_agent=registered_agent,
                    registered_environment=registered_environment,
                    environment_name=environment_name,
                    to_status=SessionStatus.FAILED,
                    from_statuses={SessionStatus.RUNNING},
                    observed_at=failure_interaction_observed_at,
                    event_id=failure_terminal_decision.interaction_event_id,
                    execution_profile=execution_profile,
                    model_completion_failure=exc,
                    terminal_event=prepared_atomic_terminal_event,
                    terminal_decision=failure_terminal_decision,
                )
            except ModelCompletionBudgetSettlementPending as accounting_pending:
                _raise_primary_with_secondary_failure(
                    exc,
                    accounting_pending,
                    group_message=("Session failure and model-completion budget recovery fence."),
                )
            if context.on_outcome_decided is not None:
                context.on_outcome_decided()
            # The claimed failure stored its turn before this transition.
            for event in failure_turn_events:
                yield event
            if interaction_failed_event is not None:
                yield interaction_failed_event
        if failure_terminal_decision is None:
            async for event in self._terminal_event_publication.emit(
                event=session_failed_event,
                phase=RuntimeHookPhase.AFTER_SESSION_FAILED,
                session=state.session,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
                execution_profile=execution_profile,
                invocation_context=invocation_context,
            ):
                yield event
        else:
            assert terminal_finalize_result is not None
            assert prepared_atomic_terminal_event is not None
            async for (
                event
            ) in self._session_finalization.emit_atomically_persisted_terminal_event_with_hooks(
                finalize_result=terminal_finalize_result,
                event=prepared_atomic_terminal_event,
                phase=RuntimeHookPhase.AFTER_SESSION_FAILED,
                session=state.session,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
                execution_profile=execution_profile,
                invocation_context=invocation_context,
            ):
                yield event

    async def emit_interaction_started(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        environment_name: str | None,
    ) -> Event:
        interaction_id = _current_session_interaction_id(session.id)
        if interaction_id is None:
            raise RuntimeError("Interaction identity is not active for the session.")
        return await self._event_writer.emit(
            build_interaction_started_event(
                clock=self._clock,
                session=session,
                registered_agent=registered_agent,
                environment_name=environment_name,
                interaction_id=interaction_id,
            )
        )

    async def emit_interaction_started_if_needed(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        environment_name: str | None,
    ) -> Event | None:
        interaction_id = _current_session_interaction_id(session.id)
        if interaction_id is None:
            raise RuntimeError("Interaction identity is not active for the session.")
        existing = await self.session_store.query_events(
            EventQuery(
                session_id=session.id,
                interaction_id=interaction_id,
                event_types=INTERACTION_LIFECYCLE_EVENT_TYPES,
                order_by=EventOrder.SEQUENCE_DESC,
                limit=1,
            )
        )
        if not existing:
            return await self.emit_interaction_started(
                session=session,
                registered_agent=registered_agent,
                environment_name=environment_name,
            )
        latest = existing[0]
        if latest.event.type in INTERACTION_TERMINAL_EVENT_TYPES:
            raise RuntimeError(f"Interaction is already terminal: {interaction_id}")
        if latest.event.type in {EventType.INTERACTION_STARTED, EventType.INTERACTION_RESUMED}:
            return None
        return await self._session_finalization.emit_interaction_state(
            session=session,
            registered_agent=registered_agent,
            environment_name=environment_name,
            event_type=EventType.INTERACTION_RESUMED,
            status=InteractionStatus.ACTIVE,
        )

    async def claim_invocation_terminal_decision(
        self,
        *,
        session: Session,
        decision: InvocationTerminalDecision,
        finalization_marker: dict[str, Any] | None = None,
    ) -> None:
        """Install one exact terminal winner before outcome-specific effects.

        ``finalization_marker`` names the bound workspace that a failed run leaves to
        finalize, unless one is owed already. It is stored in the same write.

        A failed write is made again: one that had committed replays its own decision,
        and one that a stop or another owner has overtaken since is refused.
        """

        stored_marker: dict[str, Any] | None = None

        def install_decision(
            current_session: Session,
            checkpoint: dict[str, Any] | None,
        ) -> dict[str, Any]:
            nonlocal stored_marker
            if (
                current_session.instance_id != session.instance_id
                or current_session.run_epoch != session.run_epoch
                or current_session.status is not SessionStatus.RUNNING
                or decision.session_id != current_session.id
                or decision.session_instance_id != current_session.instance_id
                or decision.run_epoch != current_session.run_epoch
            ):
                raise SessionRunFenced(
                    "Invocation terminal decision lost its exact session authority."
                )
            active_profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
            if (
                active_profile is None
                or active_profile.session_id != current_session.id
                or active_profile.run_epoch != current_session.run_epoch
                or not invocation_terminal_decision_matches_active_profile(
                    decision,
                    session_id=current_session.id,
                    session_instance_id=current_session.instance_id,
                    run_epoch=current_session.run_epoch,
                    interaction_id=active_profile.interaction_id,
                    execution_profile_fingerprint=active_profile.profile.fingerprint,
                )
            ):
                raise SessionRunFenced(
                    "Invocation terminal decision lost its execution-profile authority."
                )
            decided = checkpoint_with_invocation_terminal_decision(checkpoint, decision)
            if finalization_marker is not None:
                if PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY not in decided:
                    checkpoint_with_owed_copy_back(decided, finalization_marker)
                stored_marker = decided[PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY]
            return decided

        with _invocation_lifecycle_authority_mutation_scope():
            await _despite_a_store_error(
                lambda: self.session_store.publish_checkpoint_and_events(
                    session.id,
                    checkpoint_transform=install_decision,
                    events=[],
                    expected_statuses={SessionStatus.RUNNING},
                    expected_run_epoch=session.run_epoch,
                )
            )
        if stored_marker is not None:
            self._environment_lifecycle.note_completion_marker(session.id, stored_marker)


async def _despite_a_store_error(call: Callable[[], Awaitable[_ResultT]]) -> _ResultT:
    """Make a repeatable store call up to three times. A refusal is final."""

    for _ in range(2):
        try:
            return await call()
        except (SessionRunFenced, SessionStatusConflict):
            raise
        except Exception:
            continue
    return await call()


def _decided_by(
    state: SessionOutcomeState,
    interaction_event: Event | None,
) -> InvocationTerminalDecision | None:
    """The decision the transition that published ``interaction_event`` installed."""

    decision = state.outcome_decision
    if (
        interaction_event is None
        or decision is None
        or decision.interaction_event_id != interaction_event.id
    ):
        return None
    return decision
