"""Publish a failure of a run's own setup, or the stop that reached the store first."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime

from cayu.events import Event, EventType
from cayu.runtime._environment_lifecycle import exception_failure_payload
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._invocation_lifecycle import InvocationContext
from cayu.runtime._run_limits import RunLimitController, SessionUsageTracker
from cayu.runtime._run_settlement import OutcomeStage, RunLedger, drain_event_stream
from cayu.runtime._session_control import (
    ActiveSessionRun,
    SessionControl,
    clear_current_task_cancellation,
)
from cayu.runtime._session_finalization import (
    SessionFinalization,
    _raise_primary_with_secondary_failure,
)
from cayu.runtime._session_interruption_cleanup import SessionInterruptionCleanup
from cayu.runtime._session_outcome_publication import (
    SessionOutcomeContext,
    SessionOutcomePublication,
    SessionOutcomeState,
)
from cayu.runtime._terminal_event_publication import TerminalEventPublication
from cayu.runtime._tool_round_executor import ToolRoundExecutor
from cayu.sessions import _pending_tool_round_reader as pending_round_reader
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.store import SessionStore
from cayu.vaults.redaction import SecretRedactor


@dataclass(frozen=True, slots=True)
class SetupTask:
    """The linked task of a run whose setup failed, and whether that run started it."""

    task_id: str | None
    worker_id: str | None
    lease_expires_at: datetime | None
    handoff_id: str | None
    started: bool


@dataclass(frozen=True, slots=True)
class SetupFailurePublication:
    """Give a setup failure the path that every later failure of a run takes."""

    session_store: SessionStore
    session_outcomes: SessionOutcomePublication
    session_finalization: SessionFinalization
    interruption_cleanup: SessionInterruptionCleanup
    session_control: SessionControl[SessionUsageTracker]
    terminal_event_publication: TerminalEventPublication
    event_writer: RuntimeEventWriter
    run_limit_controller: RunLimitController
    tool_round_executor: ToolRoundExecutor
    secret_redactor: SecretRedactor

    async def recovery_input_stays_private(self, session: Session) -> bool:
        # Recovery still owns deferred input while a model stage or tool
        # round from the recovered boundary remains open.
        if await self.session_store.load_active_model_completion_stage(session.id) is not None:
            return True
        _, open_round = await pending_round_reader.load_pending_tool_round(
            self.session_store,
            session.id,
            redactor=self.secret_redactor,
            consume_on_rejection=True,
            runtime_session=session,
        )
        return open_round is not None

    async def publish_recovery_input(
        self, session: Session, invocation_context: InvocationContext
    ) -> None:
        if await self.session_control.interrupt_requested(session.id):
            await self.close_round_of_stop(session, invocation_context)
        if not await self.recovery_input_stays_private(session):
            await self.session_store.materialize_deferred_interaction_input(session.id)

    async def publish(
        self,
        exc: Exception,
        *,
        session: Session,
        ledger: RunLedger,
        task: SetupTask,
        active_run: ActiveSessionRun[SessionUsageTracker] | None,
        input_stays_private: Callable[[], Awaitable[bool]] | None = None,
        initial_input: Callable[[bool], Awaitable[None]] | None = None,
        initial_write_failed: bool = False,
    ) -> list[Event]:
        """Settle the failure whole and return its events, or those of the stop that won.

        Nothing is yielded before the outcome is durable, so a consumer that closes
        the stream at one of these events loses nothing. ``input_stays_private`` says
        whether recovery still owns the session's open boundary. The failure then
        ends the session and leaves that boundary, its input and the task alone.
        """

        invocation = ledger.invocation_context
        environment = invocation.registered_environment
        environment_name = invocation.binding.environment_name

        async def publish_input() -> None:
            # A stop can win after this write but before failure commits.
            # Keep the same resumable input as an ordinary setup interruption.
            if initial_input is not None:
                try:
                    await initial_input(True)
                    return
                except Exception:
                    # The transcript writer itself can be the failing setup
                    # step. Preserve the original input for terminal evidence
                    # and let the failure settle its task in that case.
                    if not initial_write_failed or ledger.before_abandonment is None:
                        raise
            if ledger.before_abandonment is not None:
                await ledger.before_abandonment()

        async def fail() -> AsyncGenerator[Event, None]:
            # A stop can end any read here, so all of it runs under ``publish_failure``.
            # The hooks below can take long. Recovery leaves a run alone that is present.
            await self.session_control.execution_presence.ensure(session, task_id=task.task_id)
            if input_stays_private is not None and await self._keeps_boundary(
                exc, input_stays_private, publish_input
            ):
                outcome = self._fail_beside_open_boundary(exc, session)
            else:
                usage = self.run_limit_controller.usage_tracker(session.id)
                try:
                    await usage.mark_current_position()
                except Exception as unread:
                    _raise_primary_with_secondary_failure(
                        exc,
                        unread,
                        group_message="Setup failure and turn usage position failure.",
                    )
                outcome = self.session_outcomes.fail(
                    SessionOutcomeContext(
                        state=SessionOutcomeState(
                            session=session,
                            task_started=task.started,
                            task_start_attempted=task.started,
                        ),
                        registered_agent=invocation.registered_agent,
                        registered_environment=environment,
                        execution_profile=invocation.profile,
                        invocation_context=invocation,
                        environment_name=environment_name,
                        run_started_at=ledger.started_at,
                        turn_usage_tracker=usage,
                        active_run=active_run,
                        task_id=task.task_id,
                        task_worker_id=task.worker_id,
                        task_lease_expires_at=task.lease_expires_at,
                        task_handoff_id=task.handoff_id,
                        request_loop_policies=invocation.request_loop_policies,
                        on_outcome_decided=lambda: ledger.decided(
                            lambda: drain_event_stream(failure)
                        ),
                    ),
                    exc,
                    publish_input,
                )
            async with contextlib.aclosing(outcome):
                async for event in outcome:
                    yield event

        failure = fail()

        async def settle_stop(ended: BaseException, settled: list[Event]) -> None:
            stopped, promoted = await self.interruption_cleanup.stop_that_ended_pause(
                ended, session=session, ledger=ledger
            )
            if not stopped or (promoted and isinstance(ended, asyncio.CancelledError)):
                # Not a stop's doing. Settlement still publishes a stop it finds.
                raise ended
            clear_current_task_cancellation()
            settled.extend(await self.close_round_of_stop(session, invocation))
            if initial_input is not None:
                await initial_input(False)
            else:
                await publish_input()
            async for event in self.session_finalization.handle_session_interrupted(
                session=session,
                registered_agent=invocation.registered_agent,
                registered_environment=environment,
                environment_name=environment_name,
                execution_profile=invocation.profile,
                invocation_context=invocation,
            ):
                settled.append(event)

        async def close_undecided(stream: AsyncGenerator[Event, None]) -> None:
            # Settlement finishes a publication that ended after its outcome committed.
            if ledger.remainder is None:
                await stream.aclose()

        events: list[Event] = []
        async with contextlib.aclosing(
            self.interruption_cleanup.publish_failure(
                failure,
                session=session,
                ledger=ledger,
                settle_stop=settle_stop,
                on_published=lambda: ledger.advance(OutcomeStage.TERMINAL_PUBLISHED),
                close_undecided=close_undecided,
            )
        ) as published:
            async for event in published:
                events.append(event)
                async for queued in self.session_control.drain_out_of_band_events(session.id):
                    events.append(queued)
        return events

    async def close_round_of_stop(
        self, session: Session, invocation: InvocationContext
    ) -> list[Event]:
        """Close the tool round that a stopped setup was about to recover.

        Setup may be failing because the transcript can't be read, and closing reads
        it too. The stop is published all the same, and the next run then finds the
        round, as it does after a lost process.
        """

        events: list[Event] = []
        with contextlib.suppress(Exception):
            await self.tool_round_executor.clear_interrupted_approval(session.id)
            closing = self.interruption_cleanup.close_durable_pending_tool_round_after_interrupt(
                session=session,
                registered_agent=invocation.registered_agent,
                registered_environment=invocation.registered_environment,
                execution_profile=invocation.profile,
                invocation_context=invocation,
            )
            async with contextlib.aclosing(closing):
                async for event in closing:
                    events.append(event)
        return events

    async def acknowledge_return(self, task_id: str, invocation: InvocationContext) -> None:
        """Tell the task's group that a run which started the task late has returned.

        Call it once the fence is released. A run that starts its task on time
        acknowledges its own return.
        """

        from cayu.runtime._task_group_invocation import (
            observe_owner_return,
            prepare_invocation_obligation,
        )

        store = self.session_outcomes.task_store
        observation = await prepare_invocation_obligation(
            store, task_id=task_id, context=invocation, redactor=self.secret_redactor
        )
        if store is not None and observation is not None:
            await observe_owner_return(
                store, self.session_store, observation, redactor=self.secret_redactor
            )

    async def _keeps_boundary(
        self,
        exc: Exception,
        input_stays_private: Callable[[], Awaitable[bool]],
        publish_input: Callable[[], Awaitable[None]],
    ) -> bool:
        action = "recovery-state inspection"
        try:
            if await input_stays_private():
                return True
            action = "materialization"
            await publish_input()
        except Exception as error:
            exc.add_note(
                f"Deferred resume input remained private because {action} failed: "
                f"{type(error).__name__}: {error}"
            )
            return True
        return False

    async def _fail_beside_open_boundary(
        self, exc: Exception, session: Session
    ) -> AsyncGenerator[Event, None]:
        """Fail only the session, and only while no stop has moved it."""

        session = await self.session_store.transition_status(
            session.id, from_statuses={SessionStatus.RUNNING}, to_status=SessionStatus.FAILED
        )
        failure_event = await self.terminal_event_publication.bind_to_run_operation(
            Event(
                type=EventType.SESSION_FAILED,
                session_id=session.id,
                agent_name=session.agent_name,
                environment_name=session.environment_name,
                payload=exception_failure_payload(exc, redactor=self.secret_redactor),
            ),
            session=session,
        )
        persisted = await self.event_writer.emit(failure_event)
        await self.terminal_event_publication.clear_run_operation_after_terminal_event(
            session=session, terminal_event=persisted
        )
        yield persisted
