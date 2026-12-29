"""Admit a recovered invocation and retain cleanup until handoff settles.

A recovered invocation (a human-gate continuation, a manual recovery or a
recovery handoff) is settled like a run or resume: its exit owner records a
``RunLedger`` at admission and hands every exit to the one ``RunSettlement``,
which decides from durable state what the invocation still owes. Only the
release differs: the run fence or recovery claim is released once the
continuation is quiescent.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from cayu._validation import (
    copy_durable_metadata,
)
from cayu.budgets._run_limit_accounting import (
    rebase_run_limit_accounting_context,
)
from cayu.budgets.base import (
    BudgetLimit,
    request_budget_limits_for_session,
)
from cayu.budgets.run_limits import RunLimits
from cayu.collaboration.access import CollaborationAccessContext
from cayu.context.structured_output import (
    StructuredOutputSpec,
)
from cayu.context.thinking import ThinkingConfig
from cayu.events import (
    Event,
)
from cayu.execution_profiles import (
    ExecutionProfileIdentity,
)
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime._environment_lifecycle import (
    EnvironmentLifecycle,
)
from cayu.runtime._invocation_lifecycle import (
    InvocationContext,
)
from cayu.runtime._recovery_ownership import (
    RecoveryOwnership,
)
from cayu.runtime._recovery_requests import (
    RecoverySessionRunRequest,
)
from cayu.runtime._run_limits import (
    SessionUsageTracker,
)
from cayu.runtime._run_settlement import RunLedger, RunSettlement
from cayu.runtime._session_control import (
    SessionControl,
)
from cayu.runtime._session_finalization import (
    SessionFinalization,
)
from cayu.runtime._terminal_evidence_finalization import (
    TerminalEvidenceFinalization,
)
from cayu.runtime._transcript_view import DurableTranscript
from cayu.sessions import _pending_tool_round as pending_rounds
from cayu.sessions._execution_profile_checkpoint import (
    ActiveInvocationExecutionProfile,
    active_invocation_execution_profile_from_checkpoint,
    checkpoint_with_active_invocation_execution_profile,
)
from cayu.sessions._invocation_scope import (
    _activate_session_interaction,
    _activate_session_run_fence,
    _deactivate_session_interaction,
    _deactivate_session_run_fence,
)
from cayu.sessions._terminal_evidence import _checkpoint_with_session_run_operation
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.cleanup import (
    RecoveryCleanup,
)
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.interactions import (
    INTERACTION_LIFECYCLE_EVENT_TYPES,
    INTERACTION_TERMINAL_EVENT_TYPES,
)
from cayu.sessions.records import (
    CheckpointTransform,
    Session,
    SessionStatus,
)
from cayu.sessions.recovery import _incomplete_recovery_claim_from_checkpoint
from cayu.sessions.store import SessionStore
from cayu.tools.exposure import (
    ALL_REGISTERED_TOOLS_PROFILE_ID,
    ResolvedToolExposureAuthority,
)

if TYPE_CHECKING:
    from cayu.runtime._pending_profile_adoption import PendingProfileAdoption


def _completed_tool_round_model_step(step: int | None) -> int:
    """Retain consumed allowance from the authenticated pending round."""
    # An adopted step limit bounds future work, not already-consumed evidence.
    if type(step) is not int or step < 1:
        raise RuntimeError("Tool-round continuation has no valid consumed model-step evidence.")
    return step


def _continued_tool_exposure_profile_id(
    authority: ResolvedToolExposureAuthority | None,
) -> str:
    """Return the profile preceding a post-tool continuation model step."""

    if authority is None:
        # Pending rounds written before compact exposure authority was added used
        # the byte-compatible expose-all policy. Execution-profile validation
        # guarantees that the registered catalog and policy did not drift.
        return ALL_REGISTERED_TOOLS_PROFILE_ID
    if type(authority) is not ResolvedToolExposureAuthority:
        raise TypeError("authority must be a ResolvedToolExposureAuthority or None.")
    return authority.profile_id


@dataclass(frozen=True)
class _RecoveryInvocationSemantics:
    """Exact provider-dispatch semantics reconstructed for one continuation."""

    max_steps: int | None
    limits: RunLimits
    budget_limits: tuple[BudgetLimit, ...]
    retry_policy: RetryPolicy
    structured_output: StructuredOutputSpec | None
    thinking: ThinkingConfig | None


RecoveryMutationHook = Callable[[], Awaitable[None]]
# Runs inside the admitted run. It may return the session as it stored it
# afterwards (for example with a replaced execution deadline), which the
# continuation then uses instead of the admission's copy.
RecoveryAdmissionHook = Callable[[], Awaitable["Session | None"]]

RecoveryExecutionAdmissionHook = Callable[[Session], Awaitable[bool]]


class RecoveryAdmission:
    """Admit a recovered invocation and retain cleanup until handoff settles."""

    def __init__(
        self,
        *,
        clock: Callable[[], datetime],
        environment_lifecycle: EnvironmentLifecycle,
        recovery_ownership: RecoveryOwnership,
        run_settlement: RunSettlement,
        session_control: SessionControl[SessionUsageTracker],
        session_finalization: SessionFinalization,
        session_store: SessionStore,
        terminal_finalization: TerminalEvidenceFinalization,
    ) -> None:
        self._clock = clock
        self._environment_lifecycle = environment_lifecycle
        self._recovery_ownership = recovery_ownership
        self._run_settlement = run_settlement
        self._session_control = session_control
        self._session_finalization = session_finalization
        self._session_store = session_store
        self.terminal_finalization = terminal_finalization

    def ledger(self, invocation_context: InvocationContext) -> RunLedger:
        """Record the exit owner of one admitted recovered invocation.

        Created where the owner admits (or takes over) the invocation, in the
        task that will run its cleanup, so a grouped cancellation is classified
        against that task's own cancellation requests.

        The decision is the run path's, but unlike a run or resume ledger this
        one publishes no deferred interaction input before an abandonment and
        records no structured-output intent, exactly as recovery abandonment
        did before. A gate's deferred messages belong to its pending round
        until the gate's close publishes them; publishing them on abandonment
        needs the resume's per-boundary "still private while a round is open"
        rule for each gate, which this owner does not have.
        """

        binding = invocation_context.binding
        # A refusal recorded by an earlier owner of this session is not evidence
        # about this invocation (as when a run or resume enters its settlement).
        self._session_finalization.forget_refused_interaction_publications(binding.session_id)
        return RunLedger(
            session_id=binding.session_id,
            run_epoch=binding.run_epoch,
            invocation_context=invocation_context,
            # A stop that cancels this owner, also inside its failure's publication,
            # has no other publisher.
            failure_yields_to_stop=True,
        )

    async def cleanup_recovery_handoff(
        self,
        *,
        stream: AsyncGenerator[Event, None] | None,
        session_id: str,
        authoritative_failure: BaseException | None,
        ledger: RunLedger | None,
        release_run_fence: bool,
        abort_environment_setup: bool = True,
        execution_profile: ExecutionProfileIdentity | None = None,
        invocation_context: InvocationContext | None = None,
    ) -> None:
        """Close the continuation, settle its exit and release what this owner holds.

        ``ledger`` is the exit owner's: every exit is settled by ``RunSettlement``
        from durable state, whatever its shape. A nested continuation whose
        enclosing owner settles passes ``None``. ``invocation_context`` is the
        owner's current context (rebound to its resolved environment).
        """

        if ledger is not None:
            if invocation_context is not None:
                ledger.rebind(invocation_context)
            invocation_context = ledger.invocation_context
        cleanup_steps: list[tuple[str, RecoveryCleanup]] = []

        async def reload_invocation_context() -> None:
            # A nested continuation can atomically consume a queued message and
            # transfer the same run epoch from interaction A to interaction B.
            # Recovery entrypoints retain their original local A context, so
            # derive cleanup authority from the durable checkpoint before any
            # owner/fence cleanup observes it.  ``with_queued_interaction``
            # authenticates the complete stable profile and collaborator set;
            # incompatible durable state remains fail-closed below. It is a
            # cleanup step, so a failed read still lets the rest run.
            nonlocal invocation_context
            assert invocation_context is not None
            current_session = await self._session_store.load(session_id)
            current_checkpoint = await self._session_store.load_checkpoint(session_id)
            current_profile = active_invocation_execution_profile_from_checkpoint(
                current_checkpoint
            )
            if (
                current_session is not None
                and current_profile is not None
                and current_profile.run_epoch == invocation_context.active_profile.run_epoch
                and current_profile.interaction_id
                != invocation_context.active_profile.interaction_id
            ):
                invocation_context = invocation_context.with_queued_interaction(
                    current_session,
                    active_profile=current_profile,
                )
                if ledger is not None:
                    ledger.rebind(invocation_context)

        if invocation_context is not None:
            cleanup_steps.append(("recovered invocation context reload", reload_invocation_context))
        stream_quiescent = stream is None
        if stream is not None:

            async def close_stream() -> None:
                nonlocal stream_quiescent
                await stream.aclose()
                stream_quiescent = True

            cleanup_steps.append(("nested stream close", close_stream))
        if authoritative_failure is not None:
            cleanup_steps.append(
                (
                    "expired continuation effect preservation",
                    lambda: self._preserve_expired_continuation_effects(session_id),
                )
            )
        if ledger is not None:
            settled_ledger = ledger

            async def settle_recovered_invocation() -> None:
                try:
                    await self._run_settlement.settle_outcome(settled_ledger, authoritative_failure)
                finally:
                    # This invocation's refusals are retired with its exit.
                    self._session_finalization.forget_refused_interaction_publications(
                        settled_ledger.session_id
                    )

            cleanup_steps.append(("recovered invocation settlement", settle_recovered_invocation))
        if abort_environment_setup and authoritative_failure is not None:
            cleanup_steps.append(
                (
                    "environment setup abort",
                    lambda: self._environment_lifecycle.abort_environment_setup(
                        session_id=session_id,
                        original_error=authoritative_failure,
                        execution_profile=execution_profile,
                        invocation_context=invocation_context,
                    ),
                )
            )
        elif release_run_fence and invocation_context is not None:
            # An approval can pause without reentering the session engine.
            # Its terminal event finalized the binding, but the exit owner
            # still has to retire it for the published decision to settle.
            async def release_finalized() -> None:
                if stream_quiescent and invocation_context is not None:
                    await self._environment_lifecycle.abort_environment_setup(
                        session_id=session_id,
                        original_error=None,
                        invocation_context=invocation_context,
                        only_if_finalized=True,
                    )

            cleanup_steps.append(("finalized environment release", release_finalized))
        if release_run_fence:

            async def release_quiescent_fence() -> None:
                await self._environment_lifecycle.release_run_fence_after_environment_cleanup(
                    session_id=session_id,
                    execution_profile=execution_profile,
                    invocation_context=invocation_context,
                )

            async def release_after_stream() -> None:
                if not stream_quiescent and invocation_context is not None:
                    self._recovery_ownership.defer_cleanup_until_quiescent(
                        invocation_context=invocation_context,
                        operation="retained continuation run fence release",
                        cleanup=release_quiescent_fence,
                    )
                    return
                await release_quiescent_fence()

            cleanup_steps.append(("run fence release", release_after_stream))
        await self._recovery_ownership.run_cleanup_steps(
            authoritative_failure=authoritative_failure,
            steps=tuple(cleanup_steps),
        )

    async def _preserve_expired_continuation_effects(self, session_id: str) -> None:
        from cayu.approvals.user_input import user_input_lifecycle_authority_from_checkpoint
        from cayu.runtime._tool_effect_state import ToolEffectStateOwner
        from cayu.sessions._pending_tool_round_reader import load_pending_tool_round

        session = await self._session_store.load(session_id)
        if session is None or not session.execution_deadline.expired:
            return
        checkpoint, pending_round = await load_pending_tool_round(self._session_store, session_id)
        pending_input, _intent = user_input_lifecycle_authority_from_checkpoint(
            checkpoint, current_run_epoch=session.run_epoch, runtime_session=session
        )
        for pending in (pending_round, pending_input):
            if pending is not None:
                await ToolEffectStateOwner(self._session_store).preserve_unresolved(
                    session,
                    tool_round_id=pending.tool_round_id,
                    tool_call_ids=tuple(call.tool_call_id for call in pending.tool_calls),
                )

    async def cleanup_entrypoint_handoff(
        self,
        *,
        stream: AsyncGenerator[Event, None] | None,
        session_id: str,
        authoritative_failure: BaseException | None,
        ledger: RunLedger | None,
        release_run_fence: bool,
        abort_environment_setup: bool = True,
        execution_profile: ExecutionProfileIdentity | None = None,
        invocation_context: InvocationContext | None = None,
    ) -> None:
        try:
            await self.cleanup_recovery_handoff(
                stream=stream,
                session_id=session_id,
                authoritative_failure=authoritative_failure,
                ledger=ledger,
                release_run_fence=release_run_fence,
                abort_environment_setup=abort_environment_setup,
                execution_profile=execution_profile,
                invocation_context=invocation_context,
            )
        finally:
            # Cleanup can run in a shielded child task with copied context. The
            # public caller must never retain a stale run epoch after handoff.
            _deactivate_session_run_fence(session_id)
            _deactivate_session_interaction(session_id)

    async def activate_latest_open_interaction(self, session_id: str) -> str | None:
        records = await self._session_store.query_events(
            EventQuery(
                session_id=session_id,
                event_types=INTERACTION_LIFECYCLE_EVENT_TYPES,
                order_by=EventOrder.SEQUENCE_DESC,
                limit=1,
            )
        )
        if not records or records[0].event.type in INTERACTION_TERMINAL_EVENT_TYPES:
            return None
        interaction_id = records[0].event.interaction_id
        if interaction_id is None:
            raise RuntimeError("Interaction lifecycle event has no interaction identity.")
        _activate_session_interaction(session_id, interaction_id)
        return interaction_id

    async def transition_recovery_session_to_running(
        self,
        loaded_session: Session,
        *,
        checkpoint: dict[str, Any] | None,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment | None,
        from_statuses: set[SessionStatus] | None = None,
        checkpoint_transform: CheckpointTransform | None = None,
        execution_profile_snapshot: ActiveInvocationExecutionProfile | None = None,
        preserve_open_interaction_on_failure: bool = False,
        before_mutation: RecoveryMutationHook | None = None,
        before_resume: RecoveryExecutionAdmissionHook | None = None,
        after_admission: RecoveryAdmissionHook | None = None,
        on_admitted: Callable[[Session], None] | None = None,
        invocation_context: InvocationContext | None = None,
        profile_adoption: PendingProfileAdoption | None = None,
    ) -> tuple[Session, Event | None]:
        """Claim a paused session without leaving cancellation outcome-uncertain.

        With ``before_mutation``, ``WorkspaceInUse`` says before anything is stored that
        another session has the workspace, which each such claim goes on to reconnect.

        With ``profile_adoption``, ``execution_profile_snapshot`` is the adopted
        target and the checkpoint still holds the adoption's source profile; the
        claim admits the continued interaction under the target instead of
        rebinding the source.

        Session stores activate run fences in task-local context after the durable
        transition commits. Keeping the transition in a shielded child task lets it
        reach a definite result even if the caller is cancelled at that boundary.
        A successful claim is then activated in the caller's context. If cancellation
        arrived, the claim is finalized and released before that cancellation is
        propagated.
        """
        if type(preserve_open_interaction_on_failure) is not bool:
            raise TypeError("preserve_open_interaction_on_failure must be a bool.")
        if profile_adoption is not None and (
            execution_profile_snapshot is None
            or execution_profile_snapshot.profile is not profile_adoption.target.profile
        ):
            raise RuntimeError("Profile adoption conflicts with the claimed invocation profile.")
        if invocation_context is not None and (
            invocation_context.binding.session_id != loaded_session.id
            or invocation_context.binding.session_instance_id != loaded_session.instance_id
            or invocation_context.binding.run_epoch != loaded_session.run_epoch
            or registered_agent is not invocation_context.registered_agent
            or registered_environment is not invocation_context.registered_environment
            or execution_profile_snapshot is None
            or invocation_context.profile is not execution_profile_snapshot.profile
        ):
            raise RuntimeError("Recovery admission substituted frozen invocation authority.")
        expected_statuses = (
            {SessionStatus.INTERRUPTED} if from_statuses is None else set(from_statuses)
        )
        if before_mutation is not None:
            preflight_events = await self._session_store.query_events(
                EventQuery(
                    session_id=loaded_session.id,
                    event_types=INTERACTION_LIFECYCLE_EVENT_TYPES,
                    order_by=EventOrder.SEQUENCE_DESC,
                    limit=1,
                )
            )
            if (
                not preflight_events
                or preflight_events[0].event.type in INTERACTION_TERMINAL_EVENT_TYPES
            ):
                raise RuntimeError(
                    "Pending recovery state has no open interaction. "
                    "Pre-interaction prerelease recovery state is unsupported."
                )
            if preflight_events[0].event.interaction_id is None:
                raise RuntimeError("Interaction lifecycle event has no interaction identity.")
            await before_mutation()
            await self._environment_lifecycle.workspace_claims.require_free(
                loaded_session, registered_environment
            )
        if loaded_session.status in expected_statuses:
            (
                loaded_session,
                checkpoint,
            ) = await self.terminal_finalization.reconcile_before_continuation(
                session=loaded_session,
                checkpoint=checkpoint,
            )
            if execution_profile_snapshot is not None:
                reconciled_profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
                recorded_profile = (
                    execution_profile_snapshot
                    if profile_adoption is None
                    else profile_adoption.source
                )
                if (
                    reconciled_profile is None
                    or reconciled_profile.session_id != recorded_profile.session_id
                    or reconciled_profile.interaction_id != recorded_profile.interaction_id
                    or reconciled_profile.profile != recorded_profile.profile
                ):
                    raise RuntimeError(
                        "Active invocation profile changed during terminal-evidence recovery."
                    )
                execution_profile_snapshot = execution_profile_snapshot.model_copy(
                    update={"run_epoch": reconciled_profile.run_epoch}
                )
                if profile_adoption is not None:
                    profile_adoption = profile_adoption.at_run_epoch(reconciled_profile.run_epoch)
        session_id = loaded_session.id
        latest_events = await self._session_store.query_events(
            EventQuery(
                session_id=session_id,
                event_types=INTERACTION_LIFECYCLE_EVENT_TYPES,
                order_by=EventOrder.SEQUENCE_DESC,
                limit=1,
            )
        )
        if not latest_events or latest_events[0].event.type in INTERACTION_TERMINAL_EVENT_TYPES:
            raise RuntimeError(
                "Pending recovery state has no open interaction. "
                "Pre-interaction prerelease recovery state is unsupported."
            )
        interaction_id = latest_events[0].event.interaction_id
        if interaction_id is None:
            raise RuntimeError("Interaction lifecycle event has no interaction identity.")
        if (
            execution_profile_snapshot is not None
            and execution_profile_snapshot.interaction_id != interaction_id
        ):
            raise RuntimeError(
                "Active invocation execution profile belongs to another interaction."
            )
        run_operation_id = str(uuid4())

        def reject_active_incomplete_recovery(
            current_session: Session,
            checkpoint: dict[str, Any] | None,
        ) -> dict[str, Any] | None:
            # Expired recovery ownership is reconciled through the store-time
            # claim path above.  This final typed rebind must reject any marker
            # that appeared after that reconciliation instead of interpreting
            # its lease with a worker clock.
            if _incomplete_recovery_claim_from_checkpoint(checkpoint) is not None:
                raise RuntimeError("Session has an active incomplete-session recovery operation.")
            if checkpoint_transform is not None:
                checkpoint = checkpoint_transform(current_session, checkpoint)
            if execution_profile_snapshot is not None:
                recorded_profile = (
                    execution_profile_snapshot
                    if profile_adoption is None
                    else profile_adoption.source
                )
                current_profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
                if current_profile is None or current_profile != recorded_profile:
                    raise SessionRunFenced(
                        "Active invocation profile changed before continuation claimed it."
                    )
                checkpoint = checkpoint_with_active_invocation_execution_profile(
                    checkpoint,
                    session_id=current_session.id,
                    interaction_id=interaction_id,
                    run_epoch=current_session.run_epoch + 1,
                    profile=execution_profile_snapshot.profile,
                    expected=recorded_profile,
                )
            return _checkpoint_with_session_run_operation(
                checkpoint=checkpoint,
                current_session=current_session,
                operation_id=run_operation_id,
            )

        transition_task = asyncio.create_task(
            self._recovery_ownership.fence_or_rebind_active_invocation(
                session_id,
                statuses=expected_statuses,
                target_status=SessionStatus.RUNNING,
                checkpoint_transform=reject_active_incomplete_recovery,
                leaves=self._recovery_ownership.leaves_ending_runs(session_id),
                profile_adoption=profile_adoption,
                own_task=True,
            )
        )
        cancellation: asyncio.CancelledError | None = None
        transition_failure: BaseException | None = None
        while not transition_task.done():
            try:
                await asyncio.shield(transition_task)
            except asyncio.CancelledError as exc:
                if transition_task.cancelled():
                    transition_failure = exc
                    break
                if cancellation is None:
                    cancellation = exc
            except BaseException as exc:
                transition_failure = exc
                break

        session: Session | None = None
        if transition_failure is None:
            try:
                session = transition_task.result()
            except BaseException as exc:
                transition_failure = exc

        if session is None:
            if cancellation is not None:
                if transition_failure is not None:
                    cancellation.add_note(
                        "Continuation recovery transition also failed after cancellation: "
                        f"{type(transition_failure).__name__}."
                    )
                raise cancellation from transition_failure
            if transition_failure is None:
                raise RuntimeError("Continuation recovery transition completed without a session.")
            raise transition_failure

        self._session_control.note_admitted_run(
            session.id, (session.instance_id, session.run_epoch)
        )
        if on_admitted is not None:
            on_admitted(session)

        # The transition activated this epoch only in the child task's copied
        # context. The caller owns all subsequent writes and cleanup.
        _activate_session_run_fence(session)
        _activate_session_interaction(session.id, interaction_id)
        rebound_invocation_context = (
            None
            if invocation_context is None or execution_profile_snapshot is None
            else (
                invocation_context.with_rebound_session
                if profile_adoption is None
                else invocation_context.with_adopted_session
            )(
                session,
                active_profile=execution_profile_snapshot.model_copy(
                    update={"run_epoch": session.run_epoch}
                ),
            )
        )
        post_admission_authority_confirmed = after_admission is None
        try:
            if cancellation is not None:
                raise cancellation
            if after_admission is not None:
                admitted = await after_admission()
                post_admission_authority_confirmed = True
                if (
                    admitted is not None
                    and admitted.id == session.id
                    and admitted.instance_id == session.instance_id
                    and admitted.run_epoch == session.run_epoch
                ):
                    # Invocation authority carries no metadata, so it stays bound.
                    session = admitted
            # Continuations can execute accepted tools before entering the model
            # loop. Publish this epoch's owner before dispatching any such work.
            await self._session_control.execution_presence.ensure(session)
            if before_resume is not None and not await before_resume(session):
                return session, None
            resumed_event = await self._session_finalization.resume_recovery_interaction(
                session,
                registered_agent,
                registered_environment,
            )
        except BaseException as exc:
            try:
                cleanup_steps: list[tuple[str, RecoveryCleanup]] = []
                if not preserve_open_interaction_on_failure:
                    cleanup_steps.append(
                        (
                            "abandoned session finalization",
                            lambda: self._session_finalization.finalize_abandoned_session_by_id(
                                session.id,
                                registered_agent=registered_agent,
                                registered_environment=registered_environment,
                                execution_profile=(
                                    None
                                    if execution_profile_snapshot is None
                                    else execution_profile_snapshot.profile
                                ),
                                invocation_context=rebound_invocation_context,
                                run_terminal_hooks=post_admission_authority_confirmed,
                            ),
                        )
                    )
                cleanup_steps.append(
                    (
                        "run fence release",
                        lambda: (
                            self._environment_lifecycle.release_run_fence_after_environment_cleanup(
                                session_id=session.id,
                                execution_profile=(
                                    None
                                    if execution_profile_snapshot is None
                                    else execution_profile_snapshot.profile
                                ),
                                invocation_context=rebound_invocation_context,
                            )
                        ),
                    )
                )
                await self._recovery_ownership.run_cleanup_steps(
                    authoritative_failure=exc,
                    steps=tuple(cleanup_steps),
                )
            finally:
                _deactivate_session_run_fence(session.id)
                _deactivate_session_interaction(session.id)
            raise
        if cancellation is None:
            return session, resumed_event

        try:
            cleanup_steps = []
            if not preserve_open_interaction_on_failure:
                cleanup_steps.append(
                    (
                        "abandoned session finalization",
                        lambda: self._session_finalization.finalize_abandoned_session_by_id(
                            session.id,
                            registered_agent=registered_agent,
                            registered_environment=registered_environment,
                            execution_profile=(
                                None
                                if execution_profile_snapshot is None
                                else execution_profile_snapshot.profile
                            ),
                            invocation_context=rebound_invocation_context,
                        ),
                    )
                )
            cleanup_steps.append(
                (
                    "run fence release",
                    lambda: self._environment_lifecycle.release_run_fence_after_environment_cleanup(
                        session_id=session.id,
                        execution_profile=(
                            None
                            if execution_profile_snapshot is None
                            else execution_profile_snapshot.profile
                        ),
                        invocation_context=rebound_invocation_context,
                    ),
                )
            )
            await self._recovery_ownership.run_cleanup_steps(
                authoritative_failure=cancellation,
                steps=tuple(cleanup_steps),
            )
        finally:
            # Shielded cleanup runs in a copied context. Never leave the caller's
            # task-local epoch active if it catches and handles the cancellation.
            _deactivate_session_run_fence(session.id)
            _deactivate_session_interaction(session.id)
        raise cancellation

    async def prepare_recovered_tool_round_continuation(
        self,
        *,
        session: Session,
        pending_round: pending_rounds.PendingToolRound,
        invocation_semantics: _RecoveryInvocationSemantics,
        invocation_context: InvocationContext,
        request_metadata: dict[str, Any],
        task_worker_id: str | None,
        task_handoff_id: str | None,
        completed_model_step: int | None = None,
        participant_context: CollaborationAccessContext | None = None,
    ) -> RecoverySessionRunRequest:
        """Restore a claimed round without deciding its outcome or acquiring a new owner.

        Receipt settlement and operator recovery share continuation preparation.
        The caller retains the recovery claim, stream supervision, and cleanup.
        """
        if type(invocation_context) is not InvocationContext:
            raise TypeError("Recovered continuation requires authenticated invocation authority.")
        invocation_context._validate()
        invocation_context.with_admitted_session(session)
        if pending_round.agent_name != invocation_context.registered_agent.spec.name:
            raise RuntimeError("Recovered continuation belongs to another agent.")
        transcript = DurableTranscript.from_snapshot(
            await self._session_store.load_transcript_snapshot(session.id)
        )
        continued_run_limit_accounting = pending_round.run_limit_accounting
        if continued_run_limit_accounting is not None:
            recovery_events = await self._session_store.load_events(session.id)
            continued_run_limit_accounting = rebase_run_limit_accounting_context(
                continued_run_limit_accounting,
                session_id=session.id,
                limits=invocation_semantics.limits,
                budget_limits=request_budget_limits_for_session(
                    limits=invocation_semantics.budget_limits,
                    agent_name=invocation_context.registered_agent.spec.name,
                    causal_budget_id=session.causal_budget_id,
                ),
                events=recovery_events,
                reset_run_limits=False,
                reset_budgets=False,
                now=self._clock(),
            )
        return RecoverySessionRunRequest(
            session=session,
            participant_context=participant_context,
            invocation_context=invocation_context,
            transcript=transcript,
            messages_to_append=[],
            max_steps=invocation_semantics.max_steps,
            limits=invocation_semantics.limits,
            budget_limits=invocation_semantics.budget_limits,
            retry_policy=invocation_semantics.retry_policy,
            structured_output=invocation_semantics.structured_output,
            thinking=invocation_semantics.thinking,
            request_metadata=copy_durable_metadata(request_metadata, "recovery.request_metadata"),
            task_id=pending_round.task_id,
            task_worker_id=task_worker_id,
            task_handoff_id=task_handoff_id,
            start_event_type=None,
            start_event_payload={},
            start_task_on_enter=False,
            release_run_fence_on_exit=False,
            run_limit_accounting=continued_run_limit_accounting,
            completed_tool_round_model_step=_completed_tool_round_model_step(
                pending_round.model_step if completed_model_step is None else completed_model_step
            ),
            previous_tool_exposure_profile_id=(
                _continued_tool_exposure_profile_id(pending_round.tool_exposure)
            ),
        )
