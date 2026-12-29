"""Explicit external whole-turn boundary, called with native runtime authority."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, NamedTuple
from uuid import uuid4

from cayu.collaboration._capabilities import CapabilityDescriptor
from cayu.collaboration._contracts import OwnerRef
from cayu.external_waits import ExternalEventWaits, ExternalWaitContext, _snapshot
from cayu.runtime._external_wait_binding import binding_scope, load_prepared_continuation
from cayu.runtime._external_wait_execution_scope import execution_preparation_scope
from cayu.runtime._external_wait_observation import external_wait_tracker
from cayu.runtime._external_wait_receiver import ExternalWaitLatchReceiver
from cayu.runtime._session_continuation_owner import LATCH_FAMILY, SessionContinuationOwner
from cayu.runtime._session_run.closed_round_stop import (
    TURN_LIMITS as _TURN_LIMITS,
)
from cayu.runtime._session_run.closed_round_stop import detect_closed_tool_round_stop
from cayu.runtime.stop_policy import StopLimit
from cayu.sessions._external_wait_records import external_continuation_intent, external_wait_owner
from cayu.sessions.external_waits import (
    ExternalWaitConflict,
    ExternalWaitExecutionIntent,
    ExternalWaitRecord,
    ExternalWaitRegistration,
    ExternalWaitUnavailable,
)
from cayu.sessions.records import SessionStatus

if TYPE_CHECKING:
    from cayu.collaboration._ownership import _MutationOwners
    from cayu.runtime._model_completion_contracts import ModelCompletionRecoveryContext


class TaskTurnNotFinished(ExternalWaitUnavailable):
    """Recovery would run more of a task's turn without the task's claim, so it doesn't.

    A task's turn whose answer isn't complete is never continued blind: its wait is
    stopped instead and the session left to its task's handler.
    """

    def __init__(self) -> None:
        super().__init__(
            "External recovery doesn't continue a task's turn that hasn't finished its answer."
        )


class TurnWithoutBudget(ExternalWaitUnavailable):
    """A budget would end the turn again. It can go on once the budget has room."""

    def __init__(self, message: str, *, window_ends_in: timedelta | None = None) -> None:
        super().__init__(message)
        #: How long until the budget's calendar window ends, if it has one.
        self.window_ends_in = window_ends_in


class BudgetedRecovery(NamedTuple):
    """A turn that its budgets may end again when recovery goes on with it."""

    #: What was stored with the turn's last model step.
    semantics: ModelCompletionRecoveryContext
    #: Whether it needs another model call. Otherwise only its answer is checked again.
    calls_model: bool


class _ExternalExecutionToWait:
    def __init__(
        self,
        waits: ExternalEventWaits,
        registration: ExternalWaitRegistration,
        context: ExternalWaitContext,
        *,
        invocation_store,
        source_request_sha256: str | None = None,
        request_loop_policies=(),
        task_id: str | None = None,
        continuation_owners: _MutationOwners | None = None,
    ):
        self.waits = waits
        self.registration = _snapshot(registration, ExternalWaitRegistration)
        self.context = _snapshot(context, ExternalWaitContext)
        self.source_request_sha256 = source_request_sha256
        self.request_loop_policies = request_loop_policies
        self.task_id = task_id
        self._invocation_store = invocation_store
        self._preparation_owner_id = str(uuid4())
        # Cache only receiving evidence within this one invocation. Authorization,
        # cancellation and execution identity are still rechecked on every call;
        # parking and every dispatch retain their native writer/claim guards.
        self._prepared_invocation = None
        self._prepared = None
        scope = registration.correlation.request.scope
        self.owner = SessionContinuationOwner(
            store=waits.store,
            owner=OwnerRef(
                application_scope=scope.application_scope,
                owner_id="external-session-runtime",
                incarnation=str(scope.generation),
            ),
            receiver=ExternalWaitLatchReceiver(waits, self.registration, self.context),
            receiver_capability=CapabilityDescriptor(
                owner=external_wait_owner(self.registration),
                mutations=(),
                readbacks=(LATCH_FAMILY,),
            ),
            redactor=waits.redactor,
            track=external_wait_tracker(),
            owners=continuation_owners,
        )

    async def prepare_initial(self, request, profile, *, request_sha256):
        self.waits._authorize(self.registration.correlation.request, self.context, "service")
        if request.session_id is None or request.parent_session_id is not None:
            raise ValueError("External execution requires a top-level session identity.")
        command = self.waits._command(
            "prepare_execution",
            self.registration.correlation,
            registration=self.registration,
            preparation_owner_id=self._preparation_owner_id,
            execution_intent=ExternalWaitExecutionIntent(
                mode="run",
                request_sha256=request_sha256,
                source_request_sha256=self.source_request_sha256,
                profile_sha256=profile.fingerprint,
                session_id=request.session_id,
                task_id=request.task_id,
            ),
        )
        with execution_preparation_scope(command):
            retained = await self.waits._mutate(command)
        assert retained.execution is not None
        if retained.execution.preparation_owner_id != self._preparation_owner_id:
            raise ExternalWaitUnavailable(
                "External execution preparation belongs to another worker; reconcile it."
            )
        return retained.execution

    async def recovery_is_settled(self, retained: ExternalWaitRecord) -> bool:
        """Read positive completion/release evidence; this never authorizes takeover."""
        from cayu.runtime._checkpoint_store import (
            load_runtime_session_checkpoint_snapshot,
            runtime_checkpoint_session_store,
        )
        from cayu.sessions._session_continuation import (
            ContinuationConflict,
            continuation_writer_frontier,
        )
        from cayu.sessions._session_continuation_store import require_released_wait_invocation
        from cayu.sessions.store import _continuation_writer_was_released

        if retained.continuation is None:
            return False
        native = await load_prepared_continuation(self.waits.store, retained.continuation)
        if native is None or native.preparation != retained.continuation:
            return False
        if native.ticket.state in {"CONSUMED", "RETIRED"}:
            return True
        if native.ticket.state != "WAITING" and not (
            native.ticket.state == "ARMING" and self._cleanup_requested(retained)
        ):
            return False
        current, checkpoint = await load_runtime_session_checkpoint_snapshot(
            runtime_checkpoint_session_store(self.waits.store), native.ticket.session_id
        )
        writer, _ = continuation_writer_frontier(native)
        if current.instance_id != native.ticket.session_instance_id or (
            not _continuation_writer_was_released(current, checkpoint)
        ):
            return False
        if current.run_epoch != writer + 1:
            # Another recovery already stopped the turn and released it: it is at rest.
            return (
                self._cleanup_requested(retained)
                and current.status is SessionStatus.INTERRUPTED
                and current.run_epoch > writer + 1
            )
        try:
            require_released_wait_invocation(
                native.ticket,
                checkpoint,
                permit_operation=None,
                permit_commitment=None,
                record=native,
            )
        except ContinuationConflict:
            return False
        return True

    async def inspect_recovery(self, session):
        """Authenticate the retained wait before native recovery can acquire an epoch."""
        from cayu.runtime._continuation_recovery import require_resolved_native_pause
        from cayu.sessions._abandonment_checkpoint import ABANDONED_SESSION_CHECKPOINT_KEY
        from cayu.sessions._execution_profile_checkpoint import (
            execution_profile_from_session_metadata,
        )

        self.waits._authorize(self.registration.correlation.request, self.context, "service")
        retained = await self.waits.store._read_external_wait(
            self.registration.correlation.request.scope,
            self.registration.correlation.request.correlation_key,
        )
        profile = execution_profile_from_session_metadata(session.metadata)
        if (
            retained is None
            or retained.registration != self.registration
            or retained.execution is None
            or retained.execution.intent.session_id != session.id
            or retained.execution.session_instance_id != session.instance_id
            or profile is None
            or profile.fingerprint != retained.execution.intent.profile_sha256
            or retained.handoff != "pending"
            or retained.continuation is None
            or retained.execution_excluded
        ):
            raise ExternalWaitUnavailable("External recovery lost its exact retained execution.")
        native = await load_prepared_continuation(self.waits.store, retained.continuation)
        if (
            native is None
            or native.preparation != retained.continuation
            or native.ticket.state not in {"ARMING", "WAITING"}
            or native.consumption is not None
            or native.services
        ):
            raise ExternalWaitUnavailable("External recovery requires an unconsumed native wait.")
        checkpoint = await self._invocation_store.load_checkpoint(session.id)
        if ABANDONED_SESSION_CHECKPOINT_KEY in (checkpoint or {}):
            # Even bringing it to rest for a cleanup would turn it back from failed.
            raise ExternalWaitUnavailable("The session was closed; its turn is over.")
        cleanup_requested = self._cleanup_requested(retained)
        if not cleanup_requested:
            require_resolved_native_pause(checkpoint)
        self.waits._authorize(self.registration.correlation.request, self.context, "service")
        return native, cleanup_requested

    async def require_recoverable_result(
        self, session, checkpoint, native, registered_agent
    ) -> BudgetedRecovery | None:
        """Refuse a turn that ended before its result, while its session is at rest.

        ``recovered_result`` refuses it too, but only once recovery has claimed
        the session, which then stays running with nobody to run it. What is stored
        decides, so a process without the turn's environment or provider refuses it as
        well.

        Returns what to ask the turn's budgets with, once its last step is settled. None when
        recovery settles something else first, or parks the turn without asking them.
        """
        from cayu.events import EventType
        from cayu.runtime._model_completion_contracts import (
            model_completion_recovery_context_from_stage,
        )
        from cayu.sessions._checkpoint_mutations import (
            _apply_runtime_publication_checkpoint_mutation,
        )
        from cayu.sessions._model_completion_publication import (
            _NON_TURN_CLASSIFICATIONS,
            model_step_publication_from_checkpoint,
        )
        from cayu.sessions._pending_tool_round_reader import pending_tool_round_from_checkpoint

        interaction_id = native.ticket.interaction_id
        self.require_time_left(session)
        if session.status is SessionStatus.INTERRUPTED:
            ended = await self._latest(session, event_type=EventType.SESSION_INTERRUPTED)
            if ended is not None and ended.event.payload.get("limit") in _TURN_LIMITS:
                # Recovery goes on under the same limits, and what was used stays used.
                raise ExternalWaitUnavailable("The turn reached a limit of its own.")
        started = await self._latest(
            session, event_type=EventType.MODEL_STARTED, interaction_id=interaction_id
        )
        cursor = await self._invocation_store.load_transcript_cursor(session.id)
        unpublished = await self._unpublished_stage(session, interaction_id)
        if unpublished is not None and unpublished.publication is not None:
            # The model answered and only publishing that is owed, which recovery does
            # first. So the step it leaves decides, not the one before it.
            checkpoint = _apply_runtime_publication_checkpoint_mutation(
                unpublished.publication.mutation, checkpoint
            )
            cursor += len(unpublished.publication.transcript_messages)
        elif unpublished is not None and await self._is_at_provider(session, unpublished):
            # Its provider may have the answer. Only recovery can ask for it.
            await self._refuse_stopped(session, started)
            return None
        pointer = model_step_publication_from_checkpoint(checkpoint)
        pending = pending_tool_round_from_checkpoint(checkpoint)
        completion = None
        if (
            pointer is None
            or pointer.classification["type"] in _NON_TURN_CLASSIFICATIONS
            or not self._at_published_step(pointer, pending, cursor)
        ):
            raise ExternalWaitUnavailable("The turn ended before it had a result to recover.")
        if unpublished is None or pointer.stage_id != unpublished.stage_id:
            # The session keeps the last step of an earlier turn until this one has its own.
            completion = await self._latest(
                session, event_id=pointer.completion_event_id, interaction_id=interaction_id
            )
            if completion is None:
                raise ExternalWaitUnavailable("The turn ended before it had a result to recover.")
        if (
            pointer.tool_round_id is not None
            and pending is None
            and unpublished is None
            and completion is not None
        ):
            closed_stop = await detect_closed_tool_round_stop(
                self._invocation_store,
                session_id=session.id,
                interaction_id=interaction_id,
                pointer=pointer,
                completion_sequence=completion.sequence,
            )
            if closed_stop is not None:
                if closed_stop.kind == "limit":
                    raise ExternalWaitUnavailable("The turn reached a limit of its own.")
                raise ExternalWaitUnavailable("A loop policy ended the turn before its tool round.")
        stage = await self._invocation_store.load_model_completion_stage(
            session.id, pointer.stage_id
        )
        context = None if stage is None else model_completion_recovery_context_from_stage(stage)
        # A step that isn't published, or an open tool round, is settled by recovery first.
        settled = context is not None and unpublished is None and pending is None
        if settled and context.finish_limit is not None:
            return BudgetedRecovery(context, calls_model=False)
        answered = await self._answered(
            session, checkpoint, pointer, pending, started, registered_agent, stage, context
        )
        if answered:
            # Only the parking is left, whatever ended the turn. A closed tool round is parked
            # as it is, and any other answer goes through the turn's budgets again.
            return (
                BudgetedRecovery(context, calls_model=False)
                if settled and pointer.tool_round_id is None
                else None
            )
        # Recovering it goes on with another model call, or may have to.
        await self._refuse_stopped(session, started)
        if answered is None:
            return None
        if session.status is SessionStatus.FAILED:
            resumed = await self._latest(session, event_type=EventType.SESSION_RESUMED)
            if (
                resumed is None
                or resumed.event.payload.get("recovered_external_wait") is not True
                or (started is not None and started.sequence > resumed.sequence)
            ):
                raise ExternalWaitUnavailable("The turn failed before it was complete.")
            # An earlier recovery failed before it called the model: it can be asked again.
        if settled and context.task_id is not None:
            # Recovery stops the wait of a task's turn that hasn't finished, budget or not.
            return None
        return BudgetedRecovery(context, calls_model=True) if settled else None

    async def refused_by_budget(
        self, before, *, since, now, inactive_for_seconds
    ) -> TurnWithoutBudget | None:
        """Why a budget ended the turn again, or None when it didn't.

        Recovery leaves a session alone that is too fresh. When a budget ended that one, it
        can be tried once ``inactive_for_seconds`` have passed.
        """
        from cayu.budgets.base import BudgetWindow
        from cayu.events import EventType

        session = await self._invocation_store.load(before.id)
        if session is None or session.status is not SessionStatus.INTERRUPTED:
            return None
        fresh_for = None
        if session.run_epoch == before.run_epoch:
            fresh_for = timedelta(seconds=inactive_for_seconds) - (now - session.updated_at)
            if fresh_for <= timedelta(0):
                return None  # Something else kept it from running.
        ended = await self._latest(session, event_type=EventType.SESSION_INTERRUPTED)
        reached = await self._latest(session, event_type=EventType.BUDGET_LIMIT_REACHED)
        if ended is None or ended.event.payload.get("limit") != StopLimit.ESTIMATED_COST:
            return None
        why, left = ended.event.payload.get("message"), fresh_for
        if left is None and reached is not None and reached.event.payload.get("message") == why:
            window = BudgetWindow.model_validate(reached.event.payload["window_details"])
            if window.kind == "calendar" and (ends := window.until(since)) is not None:
                left = max(ends - now, timedelta(0))
        return TurnWithoutBudget(f"A budget ended the turn again: {why}", window_ends_in=left)

    @staticmethod
    async def require_budget(
        turn: BudgetedRecovery,
        *,
        session,
        controller,
        policy,
        registered_agent,
        registered_provider,
        routed: bool,
    ) -> None:
        """Refuse a turn that a budget would end again, before anything is written for it.

        A budget can be raised or start a new period, so each recovery asks again. A
        ``routed`` turn can make its next call to another model than the session's, so what
        that call reserves is left to the turn.
        """
        from cayu.budgets.base import budget_limits_for_session
        from cayu.runtime._budget_preview import recovered_turn_refusal
        from cayu.runtime._step_request import step_request_without_messages
        from cayu.session_metadata import only_answers

        # A run tells the ledger a changed amount before anything refuses it, for the other
        # workers. This process may be the only one that knows it, so a refused turn does too.
        await controller._at_managed_amounts(
            (
                *budget_limits_for_session(
                    policy=policy,
                    agent_name=session.agent_name,
                    causal_budget_id=session.causal_budget_id,
                ),
                *controller.ceilings(),
            ),
            renew=False,
        )
        if turn.semantics.finish_limit is not None:
            # The step was its last one because of a limit, so recovery ends the turn there again.
            # It is refused only here, once what its last call held is settled.
            raise ExternalWaitUnavailable("The turn finished up for a limit.")
        refused = await recovered_turn_refusal(
            controller,
            policy=policy,
            semantics=turn.semantics,
            session=session,
            provider=registered_provider.provider,
            provider_name=registered_provider.name,
            request=(
                step_request_without_messages(
                    registered_agent.spec,
                    model=session.model,
                    structured_output=turn.semantics.structured_output,
                    thinking=turn.semantics.thinking,
                    # A step that finishes up for a limit can only answer too, and whether the
                    # next one does is decided in the run: by its step, its limits and the time
                    # left. Only a turn with a structured output has such a step.
                    answers_only=only_answers(session.metadata)
                    or (
                        turn.semantics.structured_output is not None
                        and turn.semantics.limits.on_limit == "finish"
                    ),
                    hosted_tools=registered_agent.hosted_tools,
                )
                if turn.calls_model and not routed
                else None
            ),
        )
        if refused is not None:
            raise TurnWithoutBudget(
                f"The turn has no budget to go on: {refused.message}",
                window_ends_in=refused.window_ends_in,
            )

    @staticmethod
    def require_time_left(session) -> None:
        """Refuse a turn that its execution deadline would end before it did anything."""
        from cayu.deadlines import current_execution_deadline, effective_deadline

        if effective_deadline(current_execution_deadline(), session.execution_deadline).expired:
            raise ExternalWaitUnavailable("The turn's execution deadline has passed.")

    async def _unpublished_stage(self, session, interaction_id):
        """The turn's model step that isn't published yet, or None."""
        from cayu.runtime._model_completion_contracts import (
            model_completion_recovery_context_from_stage,
        )

        active = await self._invocation_store.load_active_model_completion_stage(session.id)
        if active is None or active.stage.purpose != "assistant-turn":
            return None
        context = model_completion_recovery_context_from_stage(active.stage)
        if context is None or context.interaction_id != interaction_id:
            return None
        return active.stage

    async def _is_at_provider(self, session, stage) -> bool:
        """Whether recovery will ask the provider for the answer to an unpublished step.

        False only when the step was never sent: recovery drops it and goes on from the step
        before it. A step that was sent and can't be asked about any more ends the turn, whatever
        came before it, so it is refused here.
        """
        from cayu.context.structured_output import StructuredOutputStrategy
        from cayu.events import EventType
        from cayu.providers import (
            ProviderOperationStartIdempotencySupport,
        )
        from cayu.runtime._model_completion_contracts import (
            model_completion_recovery_context_from_stage,
        )
        from cayu.runtime.provider_operations import (
            FINAL_PROVIDER_OPERATION_FAILURES,
            ProviderOperationCancellationStatus,
            ProviderOperationEvidenceError,
            load_provider_operation_cancellation_resolution,
            load_recoverable_provider_operation,
            load_recoverable_provider_operation_start,
        )

        store = self._invocation_store
        lost = "The turn ended before it had a result to recover."
        ended = "The provider ended the turn's model call without an answer."
        try:
            operation = await load_recoverable_provider_operation(store, stage)
            if operation is None:
                # Without its id, only a provider that finds it by the start's key has it.
                start = await load_recoverable_provider_operation_start(store, stage)
                if start is None and (
                    await store.load_model_completion_stage_dispatch(session.id, stage.stage_id)
                    is None
                ):
                    return False
                if (
                    start is None
                    or start.idempotency_support
                    is not ProviderOperationStartIdempotencySupport.EXACT
                ):
                    raise ExternalWaitUnavailable(lost)
            else:
                resolution = await load_provider_operation_cancellation_resolution(
                    store, stage, operation
                )
                if resolution is not None and (
                    resolution.status is ProviderOperationCancellationStatus.CANCELLED
                    or (
                        resolution.status is ProviderOperationCancellationStatus.FAILED
                        # The provider may have finished it, or run it still.
                        and resolution.error_type != "CancellationUnconfirmed"
                    )
                ):
                    raise ExternalWaitUnavailable(ended)
        except ProviderOperationEvidenceError as error:
            raise ExternalWaitUnavailable(lost) from error
        context = model_completion_recovery_context_from_stage(stage)
        if (
            context is not None
            and context.structured_output is not None
            and context.structured_output.strategy == StructuredOutputStrategy.NATIVE
        ):
            # Recovery doesn't take such an answer from the provider.
            raise ExternalWaitUnavailable(lost)
        # An earlier recovery may have asked already. Only what the provider said of the
        # operation itself is final. A reply that was cut off, couldn't be read or couldn't be
        # saved, or a provider that was away, says nothing of the next time.
        asked = await self._latest(
            session,
            event_type=EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED,
            model_step_id=stage.logical_step_id,
        )
        if (
            asked is not None
            and asked.event.payload.get("model_attempt_id") == stage.intent.get("model_attempt_id")
            and asked.event.payload.get("status") in FINAL_PROVIDER_OPERATION_FAILURES
        ):
            raise ExternalWaitUnavailable(ended)
        return True

    async def _refuse_stopped(self, session, started) -> None:
        """Refuse a turn that a person stopped, which may need another model call."""
        from cayu.events import EventType
        from cayu.sessions._terminal_evidence import _INTERRUPTION_TYPE_OPERATOR_REQUESTED

        stopped = await self._latest(session, event_type=EventType.SESSION_INTERRUPTED)
        if (
            stopped is not None
            # One before this turn's last model call stopped an earlier turn.
            and (started is None or stopped.sequence > started.sequence)
            and stopped.event.payload.get("interruption_type")
            == _INTERRUPTION_TYPE_OPERATOR_REQUESTED
        ):
            raise ExternalWaitUnavailable("A person stopped the turn before it was complete.")

    async def _answered(
        self, session, checkpoint, pointer, pending, started, registered_agent, stage, context
    ) -> bool | None:
        """Whether the turn's last model step completed it.

        None when that can't be told, because a tool that completes a turn isn't registered.
        """
        from cayu.runtime._tool_completion import tool_completion_requires_execution

        step_id = pointer.logical_step_id
        if started is not None and started.event.payload.get("model_step_id") != step_id:
            # Something asked for another step: a tool round, a repair or a stop gate.
            return False
        if pending is not None and pending.structured_output_validation is not None:
            return pending.structured_output_validation.valid
        if context is not None and context.structured_output is not None:
            valid = await self._valid_output(session, pointer, stage, context, started)
            if valid is not None:
                return valid
        if pointer.tool_round_id is None:
            # The provider can ask for another step too, without a tool call.
            return pointer.classification["type"] != "continue"
        if (
            context is not None
            and context.tool_completion is not None
            and any(
                registered_agent.executable_tool(name) is None
                for name in context.tool_completion.tool_names
            )
        ):
            # Recovery refuses this process by its profile, before it claims anything.
            return None
        return await tool_completion_requires_execution(
            self._invocation_store, session, checkpoint, registered_agent
        )

    async def recorded_repairs(self, session, interaction_id, step_id) -> int:
        """How many repairs of its structured output the turn had asked for before a step."""
        from cayu.events import EventType

        repair = await self._latest(
            session, event_type=EventType.STRUCTURED_OUTPUT_RETRY, interaction_id=interaction_id
        )
        if repair is None:
            return 0
        # The event has the number of the attempt that failed.
        attempt = repair.event.payload["attempt"]
        return attempt - 1 if repair.event.payload.get("model_step_id") == step_id else attempt

    async def _valid_output(self, session, pointer, stage, context, started) -> bool | None:
        """Whether the step's structured output is valid; None when it has none to check.

        Refuses the turn when it isn't and no attempt is left: recovery would fail it again
        each time.
        """
        from cayu.context.structured_output import (
            StructuredOutputStrategy,
            validate_structured_output_text,
        )
        from cayu.events import EventType
        from cayu.runtime.model_steps import assistant_text_content

        spec = context.structured_output
        checked = await self._latest(
            session,
            event_types=(
                EventType.STRUCTURED_OUTPUT_VALIDATED,
                EventType.STRUCTURED_OUTPUT_FAILED,
            ),
            model_step_id=pointer.logical_step_id,
        )
        if checked is not None:
            valid = checked.event.type is EventType.STRUCTURED_OUTPUT_VALIDATED
        elif pointer.tool_round_id is not None or pointer.classification["type"] == "continue":
            return None
        else:
            # The turn ended before the check, so make it here, as recovery will.
            messages = stage.publication.transcript_messages
            valid = (
                spec.strategy == StructuredOutputStrategy.NATIVE
                and bool(messages)
                and validate_structured_output_text(
                    assistant_text_content(messages[-1]), spec
                ).valid
            )
        if valid:
            return True
        repaired = await self._latest(
            session,
            event_type=EventType.STRUCTURED_OUTPUT_RETRY,
            model_step_id=pointer.logical_step_id,
        )
        step = None if started is None else started.event.payload["step"]
        if repaired is None and (
            await self.recorded_repairs(session, context.interaction_id, pointer.logical_step_id)
            >= spec.max_retries
            # A tool round stores its verdict and the next attempt together.
            or pointer.tool_round_id is not None
            or (context.max_steps is not None and step is not None and step >= context.max_steps)
        ):
            raise ExternalWaitUnavailable("The turn's answer was not valid.")
        return False

    @staticmethod
    def _at_published_step(pointer, pending_round, transcript_cursor) -> bool:
        """Whether the transcript ends at the published step, or at its closed tool round."""
        end = pointer.transcript_end_cursor
        if pointer.tool_round_id is not None and pending_round is None:
            end += 2 if pointer.assistant_message_deferred else 1
        return transcript_cursor == end

    async def _latest(self, session, **query):
        """The session's newest event that matches, or None."""
        from cayu.sessions.event_queries import EventOrder, EventQuery

        records = await self._invocation_store.query_events(
            EventQuery(session_id=session.id, order_by=EventOrder.SEQUENCE_DESC, limit=1, **query)
        )
        return records[0] if records else None

    @staticmethod
    def _stop_requested(retained):
        return retained.execution_retirement is not None or (
            retained.outcome is not None and retained.outcome.kind in {"cancelled", "unavailable"}
        )

    @classmethod
    def _cleanup_requested(cls, retained):
        """Whether recovery only brings the turn to rest, and runs none of it again.

        A deadline that leaves the session decides that too, but it doesn't stop a turn
        that is still running: that one goes on to its wait.
        """
        return cls._stop_requested(retained) or retained.left_on_timeout

    async def recovery_cleanup_requested(self, invocation):
        """Read a terminal control for this already authenticated recovered writer."""
        invocation.require_runtime_authority()
        self.waits._authorize(self.registration.correlation.request, self.context, "service")
        retained = await self.waits.store._read_external_wait(
            self.registration.correlation.request.scope,
            self.registration.correlation.request.correlation_key,
        )
        if (
            invocation.recovery_claim_id is None
            or retained is None
            or retained.registration != self.registration
            or retained.execution is None
            or retained.execution.intent.session_id != invocation.binding.session_id
            or retained.execution.session_instance_id != invocation.binding.session_instance_id
            or retained.execution.interaction_id != invocation.binding.interaction_id
            or retained.execution.intent.profile_sha256 != invocation.profile.fingerprint
        ):
            raise ExternalWaitUnavailable("External cleanup lost its recovered execution identity.")
        self.waits._authorize(self.registration.correlation.request, self.context, "service")
        return self._cleanup_requested(retained)

    async def recovered_result(self, invocation, boundary):
        """Bind native completion replay to this wait's genuine recovered writer.

        Returns the step's controls and how many repairs came before it, from which the
        attempts of the turn go on.
        """
        from cayu.runtime._model_completion_contracts import (
            model_completion_recovery_context_from_stage,
        )

        native = await self.prepare(invocation)
        stage, pointer = boundary.completed_stage, boundary.pointer
        semantics = None if stage is None else model_completion_recovery_context_from_stage(stage)
        if (
            native.recovery_writer is None
            or stage is None
            or pointer is None
            or stage.stage_id != pointer.stage_id
            or stage.source_run_epoch > invocation.binding.run_epoch
            or stage.source_run_epoch < native.ticket.writer_generation
            or semantics is None
            or semantics.interaction_id != invocation.binding.interaction_id
            or semantics.execution_profile_fingerprint != invocation.profile.fingerprint
            or not self._at_published_step(
                pointer, boundary.pending_tool_round, boundary.transcript_cursor
            )
            or (
                pointer.tool_round_id is not None
                and boundary.pending_tool_round is None
                and boundary.closed_tool_receipt is None
            )
        ):
            raise ExternalWaitUnavailable("External recovery has no exact completed model result.")
        # The stage was published by the task's own run, so it names the task. An
        # unfinished round would run again without the task's claim; a closed one is
        # refused by recovery unless it completed the turn.
        if semantics.task_id is not None:
            if boundary.pending_tool_round is not None:
                raise TaskTurnNotFinished()
            if pointer.tool_round_id is None:
                # A published model response may still need a repair or a
                # provider-requested follow-up. Only parking is claim-free.
                from cayu.events import EventType

                started = await self._latest(
                    boundary.session,
                    event_type=EventType.MODEL_STARTED,
                    interaction_id=semantics.interaction_id,
                )
                if not await self._answered(
                    boundary.session, None, pointer, None, started, None, stage, semantics
                ):
                    raise TaskTurnNotFinished()
        return semantics, await self.recorded_repairs(
            boundary.session, semantics.interaction_id, pointer.logical_step_id
        )

    async def service_task_id(self, retained, stage_id) -> str | None:
        """The task the waiting turn ran under, from its exact retained stage."""
        return (await self._service_semantics(retained, stage_id)).task_id

    async def service_request(self, retained, stage_id, *, task_claim=None):
        """Restore controls from the exact immutable stage retained before service.

        A turn that ran under a task continues only under a claim on that task:
        ``task_claim`` is the claiming worker and the handoff it claimed.
        """
        from cayu.messages import Message
        from cayu.sessions.requests import ResumeRequest

        if retained.projection_json is None:
            raise ExternalWaitUnavailable("External service has no retained execution controls.")
        semantics = await self._service_semantics(retained, stage_id)
        if (semantics.task_id is None) != (task_claim is None):
            raise ExternalWaitUnavailable(
                "External service of a task's session requires a claim on that task."
            )
        claim = (
            {}
            if task_claim is None
            else {"task_worker_id": task_claim[0], "task_handoff_id": task_claim[1]}
        )
        execution = retained.execution
        return ResumeRequest(
            session_id=execution.intent.session_id,
            messages=[Message.text("user", retained.projection_json)],
            max_steps=semantics.max_steps,
            limits=semantics.limits,
            budget_limits=semantics.budget_limits,
            retry_policy=semantics.retry_policy,
            structured_output=semantics.structured_output,
            tool_completion=semantics.tool_completion,
            thinking=semantics.thinking,
            metadata=semantics.request_metadata,
            loop_policies=self.request_loop_policies,
            **claim,
        )

    async def _service_semantics(self, retained, stage_id):
        from cayu.runtime._model_completion_contracts import (
            model_completion_recovery_context_from_stage,
        )

        if retained.execution is None or stage_id is None:
            raise ExternalWaitUnavailable("External service has no retained execution controls.")
        execution = retained.execution
        stage = await self.waits.store.load_model_completion_stage(
            execution.intent.session_id, stage_id
        )
        semantics = None if stage is None else model_completion_recovery_context_from_stage(stage)
        if (
            stage is None
            or stage.stage_id != stage_id
            or stage.state != "completed"
            or stage.purpose != "assistant-turn"
            or stage.session_id != execution.intent.session_id
            or semantics is None
            or semantics.interaction_id != execution.interaction_id
            or semantics.execution_profile_fingerprint != execution.intent.profile_sha256
        ):
            raise ExternalWaitUnavailable("External service execution controls conflict.")
        return semantics

    async def publish_structured_event(self, invocation, writer, event):
        """Reuse exact post-model validation evidence during native recovery."""
        from cayu._validation import canonical_durable_json_bytes
        from cayu.events import EventType, copy_event
        from cayu.sessions.event_queries import EventQuery

        invocation.require_runtime_authority()
        if invocation.recovery_claim_id is None:
            return await writer.emit(event)
        self.waits._authorize(self.registration.correlation.request, self.context, "service")
        expected = writer.prepare(event)
        step_id = expected.payload.get("model_step_id")
        attempt_id = expected.payload.get("model_attempt_id")
        if (
            expected.type
            not in {
                EventType.STRUCTURED_OUTPUT_VALIDATING,
                EventType.STRUCTURED_OUTPUT_VALIDATED,
                EventType.STRUCTURED_OUTPUT_FAILED,
                EventType.STRUCTURED_OUTPUT_RETRY,
            }
            or type(step_id) is not str
            or type(attempt_id) is not str
            or expected.session_id != invocation.binding.session_id
        ):
            raise ExternalWaitUnavailable("External structured replay lost its model identity.")
        records = await self.waits.store.query_events(
            EventQuery(
                session_id=expected.session_id,
                model_step_id=step_id,
                event_type=expected.type,
                limit=2,
            )
        )
        if not records:
            return await writer.emit(event)
        actual = records[0].event
        if (
            len(records) != 1
            or actual.session_id != expected.session_id
            or actual.type != expected.type
            or actual.interaction_id != invocation.binding.interaction_id
            or actual.agent_name != expected.agent_name
            or actual.environment_name != expected.environment_name
            or canonical_durable_json_bytes(actual.payload, "structured output evidence")
            != canonical_durable_json_bytes(expected.payload, "structured output evidence")
        ):
            raise ExternalWaitUnavailable(
                "External structured replay conflicts with durable evidence."
            )
        await writer.fan_out_persisted([actual])
        return copy_event(actual)

    async def prepare(self, invocation):
        return await self._prepare(invocation, cleanup_only=False)

    async def attach_cleanup_writer(self, invocation):
        if not await self.recovery_cleanup_requested(invocation):
            raise ExternalWaitUnavailable("External recovery has no terminal cleanup request.")
        return await self._prepare(invocation, cleanup_only=True)

    async def _prepare(self, invocation, *, cleanup_only):
        invocation.require_runtime_authority()
        self.waits._authorize(self.registration.correlation.request, self.context, "service")
        retained = await self.waits.store._read_external_wait(
            self.registration.correlation.request.scope,
            self.registration.correlation.request.correlation_key,
        )
        if (
            retained is None
            or retained.registration != self.registration
            or retained.execution is None
            or retained.execution_excluded
        ):
            raise ExternalWaitUnavailable("External execution preparation is unavailable.")
        execution = retained.execution
        binding = invocation.binding
        if (binding.session_id, binding.session_instance_id, binding.interaction_id) != (
            execution.intent.session_id,
            execution.session_instance_id,
            execution.interaction_id,
        ):
            raise PermissionError(
                "External execution does not match its retained runtime identity."
            )
        if invocation.profile.fingerprint != execution.intent.profile_sha256:
            raise ExternalWaitConflict("External recovery changed the retained execution profile.")
        # A turn that prepared before it was stopped still parks: its service then stops it.
        if cleanup_only or (
            self._stop_requested(retained) and self._prepared_invocation is not invocation
        ):
            if (
                not cleanup_only
                or invocation.recovery_claim_id is None
                or retained.continuation is None
            ):
                raise ExternalWaitUnavailable("External cleanup cannot prepare new execution.")
            native = await load_prepared_continuation(self.waits.store, retained.continuation)
            if (
                native is None
                or native.preparation != retained.continuation
                or native.ticket.state not in {"ARMING", "WAITING"}
                or native.consumption is not None
                or native.services
            ):
                raise ExternalWaitUnavailable("External cleanup lost its native wait boundary.")
        if (
            self._prepared_invocation is invocation
            and self._prepared is not None
            and retained.continuation == self._prepared.preparation
        ):
            return self._prepared
        if invocation.recovery_claim_id is not None and retained.continuation is not None:
            prepared = await self.owner.recover_writer(
                retained.continuation.intent, invocation=invocation
            )
        else:
            prepared = await self.owner.prepare(
                external_continuation_intent(self.registration), invocation=invocation
            )
            command = self.waits._command(
                "bind",
                self.registration.correlation,
                registration=self.registration,
                continuation=prepared.preparation,
            )
            with binding_scope(command, invocation):
                await self.waits._mutate(command)
        self._prepared_invocation = invocation
        self._prepared = prepared
        return prepared

    async def admit_resume(self, command, invocation):
        from cayu.runtime._external_wait_admission import (
            external_resume_admission,
            external_resume_preparation,
        )
        from cayu.sessions._invocation_lifecycle import _invocation_lifecycle_command_sha256
        from cayu.sessions.external_waits import external_wait_digest

        invocation.require_runtime_authority()
        self.waits._authorize(self.registration.correlation.request, self.context, "service")
        digest = _invocation_lifecycle_command_sha256(command)
        mutation = self.waits._command(
            "prepare_execution",
            self.registration.correlation,
            registration=self.registration,
            preparation_owner_id=self._preparation_owner_id,
            execution_intent=ExternalWaitExecutionIntent(
                mode="resume",
                request_sha256=digest,
                source_request_sha256=self.source_request_sha256,
                profile_sha256=command.target_active_profile.profile.fingerprint,
                session_id=command.session_id,
                expected_session_instance_id=command.expected_session_instance_id,
                expected_run_epoch=command.expected_run_epoch,
                admission_sha256=digest,
                task_id=self.task_id,
            ),
        )
        with external_resume_preparation(command), execution_preparation_scope(mutation):
            retained = await self.waits._mutate(mutation)
        execution = retained.execution
        assert execution is not None
        if execution.preparation_owner_id != self._preparation_owner_id:
            raise ExternalWaitUnavailable(
                "External resume belongs to another worker; reconcile it."
            )
        self.waits._authorize(self.registration.correlation.request, self.context, "service")
        with external_resume_admission(self.registration, execution, command):
            result = await self.waits._observe_operation(
                lambda: self._invocation_store.apply_invocation_lifecycle_command(command),
                key=("external-resume", external_wait_digest(execution)),
                expectation=digest.encode(),
            )
        return self._receive_admission(result)

    async def create_invocation(self, command, execution):
        from cayu.runtime._external_wait_creation import external_creation_scope
        from cayu.sessions._invocation_lifecycle import _invocation_lifecycle_command_sha256
        from cayu.sessions.external_waits import external_wait_digest

        self.waits._authorize(self.registration.correlation.request, self.context, "service")
        with external_creation_scope(self.registration, execution):
            result = await self.waits._observe_operation(
                lambda: self._invocation_store.apply_invocation_lifecycle_command(command),
                key=("external-create", external_wait_digest(execution)),
                expectation=_invocation_lifecycle_command_sha256(command).encode(),
            )
        return self._receive_admission(result)

    @staticmethod
    def _receive_admission(result):
        from cayu.sessions._invocation_lifecycle import InvocationMutationResult
        from cayu.sessions._invocation_scope import _activate_session_run_fence

        if type(result) is not InvocationMutationResult:
            raise RuntimeError("External execution received an invalid native admission.")
        # Admission runs in an owned task so cancellation cannot abandon its
        # mutation. Its context variables do not propagate back to this caller.
        # Restore the normal local fence only after positive native admission.
        _activate_session_run_fence(result.session)
        return result

    async def park(self, invocation):
        prepared = await self.prepare(invocation)
        if prepared.recovery_writer is not None:
            self._prepared = await self.owner.park_recovered(prepared.ticket, invocation=invocation)
        else:
            self._prepared = await self.owner.park(prepared.ticket, invocation=invocation)
