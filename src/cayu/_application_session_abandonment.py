"""``CayuApp`` entrances that end sessions nobody will continue.

``recover_abandoned_sessions`` and ``reconcile_orphaned_sessions`` sweep sessions a
dead process left behind; ``abandon_session`` and ``close_session`` end one session.
Those go through ``SessionAbandonment``. ``discard_session_sandbox`` lets a session go on
or end without the files of a sandbox that can't give them back.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cayu._application_fork_workspaces import discard_unused_fork_branches
from cayu.approvals.actors import ResolutionActor, resolution_actor_payload
from cayu.runtime import _sandbox_discard
from cayu.runtime.application_lifecycle import _admitted_entrance, _tracked_entrance
from cayu.sessions.execution import execution_owned_by
from cayu.sessions.records import SessionStatusConflict
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
)

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.sessions.records import Session
    from cayu.sessions.recovery import IncompleteSessionRecoveryResult


class SessionAbandonmentEntrances:
    @_admitted_entrance
    @execution_owned_by("recovery")
    async def recover_abandoned_sessions(
        self: CayuApp,
        *,
        inactive_for_seconds: int = 3600,
        abandon_sessions_of_terminal_tasks: bool = False,
    ) -> tuple[IncompleteSessionRecoveryResult, ...]:
        """Recover running sessions whose process died and that nothing has resumed since.

        A continuation recovers its own session when it takes it over, so this
        is for conversations an application never returns to: run it at startup
        or on a schedule. It uses paginated incomplete-session recovery for
        running and interrupting sessions inactive for ``inactive_for_seconds``,
        which skips sessions with a live execution owner. Ordinary lost model
        calls are settled as unknown without redispatch, including their budget
        reservations; provider operations and contracted tasks keep their own
        recovery paths. Keep the window longer than the gap after which a
        conversation's next message would still take
        its session over, so that message's takeover replays interrupted calls.

        A session stopped on an unknown external tool outcome is left
        ``interrupted`` with ``pending_tool_effect``. With
        ``abandon_sessions_of_terminal_tasks``, such a session is abandoned
        as by :meth:`abandon_session` when it has at least one task and every
        one of its tasks is terminal, which requires a ``task_store``. The
        sweep then also revisits interrupted sessions whose tasks finished
        later, and abandoned sessions whose cleanup did not finish. Every sweep
        finishes a ``close_session`` that stopped before closing the children,
        and every completed, failed or paused turn whose process stopped before
        it completed its task, published its terminal events or released its
        session. Until then such a session refuses to run, resume or settle a
        pending approval or input.
        """

        return tuple(
            [
                await self._project_incomplete_recovery_result_for_public_api(result)
                for result in await self._session_abandonment.recover_abandoned(
                    inactive_for_seconds=inactive_for_seconds,
                    abandon_sessions_of_terminal_tasks=abandon_sessions_of_terminal_tasks,
                )
            ]
        )

    @_admitted_entrance
    @execution_owned_by("recovery")
    async def reconcile_orphaned_sessions(
        self: CayuApp, *, inactive_for_seconds: int = 3600
    ) -> tuple[IncompleteSessionRecoveryResult, ...]:
        """End the runs a lost worker left holding sessions ``running``.

        A session stays ``running`` when the worker that ran it dies, for example
        when a deploy replaces it. This reconciles each ``running`` or
        ``interrupting`` session inactive for ``inactive_for_seconds`` whose owner is
        provably gone: the store records its owner's execution lease as lapsed or its
        process as dead, or the session has tasks and every one is terminal. Such a
        session is recovered as :meth:`recover_abandoned_sessions` recovers it, left
        ``interrupted`` (with ``pending_tool_effect``, an inbox recovery item, when a
        tool call it was running has an unknown outcome). Where its environment isn't
        registered, as for a per-run environment only its worker registered, recovery
        can't take it over, so it fails as abandoned instead (``session.failed`` with
        ``error_type: "SessionAbandoned"`` and reason ``orphaned_session_reconciled``,
        listing any unknown tool calls, and a model call it was making in
        ``model_call_outcome_unknown``, or in ``model_call_settled`` when its recorded
        answer was published or its background provider operation cancelled); its
        environment binding stays recorded. Retained human gates and exact
        foreground-child obligations are interrupted without consuming their work,
        even when their environment is unavailable.

        The same abandonment ends a lost run whose execution profile changed and
        stored at least one changed component as opaque (process-local, without a
        declared ``execution_profile_identity``): no later process can match it,
        and its registered environment binding is released. A lost run whose
        changed components all had declared or structural identities stays
        ``running``, so the previous code can still continue it.

        An attested lost execution qualifies immediately, without the inactivity
        window, including registered environments and runs without attached tasks.
        Native invocation admission still protects a later successor; recovery
        does not mutate a task newly attached after selection. Unknown effects
        remain unknown. A live owner, unfinished attached task or unattested
        fresh run stays alone. Expired attached task owners are recovered by the
        task worker's separate handoff recovery.
        Missing terminal evidence and pending environment cleanup of an already
        committed abandonment are finished immediately: of any age on stores
        that keep failure-look marks (Memory, SQLite, PostgreSQL), and within
        the last seven days on custom stores without failure-look marks.
        Non-decision interrupted repairs (validated pending interruption
        markers, unfinished sandbox discards, unwithdrawn held calls, and
        unsaved bindings from a lost recovery) stay limited to the last seven
        days without the inactivity window; native admission still protects a
        live publisher. Fully published pauses are not selected by this repair.
        Unsettled committed terminal decisions on completed, failed, or paused
        turns are finished regardless of age, as
        :meth:`recover_abandoned_sessions` does. The server runs this on a
        schedule (``ServerLifecycleConfig``); call it yourself when you run
        Cayu without the server. Results list only the sessions it acted on.
        """

        return tuple(
            [
                await self._project_incomplete_recovery_result_for_public_api(result)
                for result in await self._session_abandonment.reconcile_orphaned(
                    inactive_for_seconds=inactive_for_seconds
                )
            ]
        )

    @_admitted_entrance
    @execution_owned_by("recovery")
    async def _reconcile_orphaned_session(self: CayuApp, session: Session) -> None:
        """Settle one session as :meth:`reconcile_orphaned_sessions` would, if its owner is lost."""

        await self._session_abandonment.reconcile_orphan(session)

    @_admitted_entrance
    @execution_owned_by("recovery")
    async def abandon_session(
        self: CayuApp,
        session_id: str,
        *,
        reason: str = "session_abandoned",
        metadata: dict[str, Any] | None = None,
        inactive_for_seconds: int = 0,
    ) -> IncompleteSessionRecoveryResult:
        """End a session stopped on an unknown tool outcome and release its environment.

        Use this when the application will never continue the session, for
        example after cancelling its work across a restart. The session may be
        ``interrupted`` with ``pending_tool_effect`` or not yet recovered after
        its process died. Each unknown external effect keeps its
        ``outcome_unknown`` record and is never dispatched again; the pending
        round is retained as evidence but leaves resumable work. The session
        then fails with a ``session.failed`` event whose payload has
        ``error_type: "SessionAbandoned"`` and lists the unknown calls, and
        recovery finalizes its environment binding through the factory. No
        model call is made.

        The result reports ``abandoned_tool_effect`` on success. A session
        with no unknown tool outcome is recovered normally and left as it
        was. Refuses while any task of the session is not terminal, and skips a
        session with a live execution owner or activity within
        ``inactive_for_seconds``. Repeating the call after an interruption
        finishes the cleanup. An abandoned session can no longer be resumed;
        fork it to continue its conversation.
        """

        if type(inactive_for_seconds) is not int or inactive_for_seconds < 0:
            raise ValueError("inactive_for_seconds must be a non-negative integer.")
        result = await self._session_abandonment.abandon(
            await self._resolve_public_session_id(session_id),
            reason=reason,
            metadata={} if metadata is None else metadata,
            inactive_for_seconds=inactive_for_seconds,
        )
        await _discard_ended_fork_workspace(self, result)
        return await self._project_incomplete_recovery_result_for_public_api(result)

    @_admitted_entrance
    @execution_owned_by("recovery")
    async def close_session(
        self: CayuApp,
        session_id: str,
        *,
        reason: str,
        closed_by: ResolutionActor | None = None,
        waiting_on: str | None = None,
    ) -> IncompleteSessionRecoveryResult:
        """End a pending or interrupted session nobody will continue, keeping its history.

        A ``running`` session is closed only when its owner is provably gone (a
        lapsed execution lease, a process that died, or every task of it finished),
        including where its environment isn't registered; a live one is refused.
        Closing calls no model, so the provider the session recorded needn't be
        registered.
        ``waiting_on`` is an approval or input ID the session must still wait on.
        ``docs/runtime-contracts.md`` says what it records, closes and refuses.
        """
        result = await self._session_abandonment.close(
            await self._resolve_public_session_id(session_id),
            reason=reason,
            closed_by=closed_by,
            waiting_on=waiting_on,
        )
        await _discard_ended_fork_workspace(self, result)
        return await self._project_incomplete_recovery_result_for_public_api(result)

    @_tracked_entrance
    async def free_session_workspace(self: CayuApp, session_id: str, *, reason: str) -> int:
        """Free the workspace that a lost worker of a session had for itself.

        For ``NativeBinding(exclusive_writes=True)``. It frees itself once Cayu can tell that
        every command of the worker has stopped. That can't be told after a restart of the
        container or the machine, from another host, or if a command's supervisor was killed.
        **Make sure first that nothing of the session still runs:** Cayu can't check it, and
        another session may write to the workspace right after this.

        Returns how many claims were freed. The application's log keeps the reason. Raises
        ``SessionStatusConflict`` if there is none, or while the session runs in a live process.
        """

        if type(reason) is not str or not reason.strip():
            raise ValueError("A reason is required to free a session's workspace.")
        internal_id = await self._resolve_public_session_id(session_id)
        try:
            return await self._environment_lifecycle.workspace_claims.free_writes(
                internal_id, reason=reason
            )
        except KeyError:
            raise KeyError(f"Session not found: {session_id}") from None

    @_admitted_entrance
    @execution_owned_by("recovery")
    async def discard_session_sandbox(
        self: CayuApp,
        session_id: str,
        *,
        reason: str,
        discarded_by: ResolutionActor | None = None,
        recover_first: bool = False,
    ) -> IncompleteSessionRecoveryResult:
        """Give up the files that a session's sandbox still owes, and remove the sandbox.

        For a session that can't go on or end because its workspace was never copied back
        and never will be, for example because its container is gone. **The files are lost,
        also when the sandbox could still have given them back.** With ``recover_first`` they
        are given up only if another try to copy them back fails; if it succeeds, the result
        is that recovery's. This never happens by itself or after a time.

        It also removes the sandbox that a lost worker left behind a failed session. If
        recovery finds nothing by which it could copy that sandbox's files back,
        ``recover_first`` leaves it alone, and the result says so.

        The result has the action ``discarded_sandbox`` and its message says what became of
        the sandbox: removed, already gone, or, if its provider didn't confirm that, its
        name, for a person to check. The history keeps who asked and why. An interrupted
        session can then be resumed with a new sandbox, or closed.

        Raises ``SessionStatusConflict`` if there is nothing to discard. While a live worker
        or recovery holds the session nothing is discarded, and the result says so. A worker
        that still tries to copy the files back holds it too; ``recover_first`` takes the
        session over from that worker, but never a session that is still running.
        """

        if type(reason) is not str or not reason.strip():
            raise ValueError("A reason is required to discard a session's sandbox.")
        if discarded_by is not None and type(discarded_by) is not ResolutionActor:
            raise TypeError("discarded_by must be a ResolutionActor.")
        internal_id = await self._resolve_public_session_id(session_id)

        async def load() -> tuple[Session, _sandbox_discard.OwedFiles]:
            session = await self._runtime_session_store.load(internal_id)
            if session is None:
                raise KeyError(f"Session not found: {session_id}")
            return session, await _sandbox_discard.require_something_to_discard(
                self._environment_lifecycle, session
            )

        session, owed = await load()
        if recover_first:
            settled = await _sandbox_discard.settled_by_recovery(
                self._session_recovery, self._environment_lifecycle, session
            )
            if settled is not None:
                return await self._project_incomplete_recovery_result_for_public_api(settled)
            session, still_owed = await load()
            if not owed.still(still_owed):
                raise SessionStatusConflict("The session went on, so nothing was given up.")
        discard = _sandbox_discard.SandboxDiscard(
            session_id=session.id,
            session_instance_id=session.instance_id,
            reason=reason,
            resolved_by=resolution_actor_payload(discarded_by),
        )
        with _sandbox_discard.only_this_run(session), _sandbox_discard.discarding(discard):
            result = await self._session_recovery.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session.id, inactive_for_seconds=0, reason="sandbox_discarded"
                )
            )
        return await self._project_incomplete_recovery_result_for_public_api(
            _sandbox_discard.with_way_on(
                result, await self._runtime_session_store.load_checkpoint(session.id)
            )
        )


_ENDED_ACTIONS = frozenset(
    {
        IncompleteSessionRecoveryAction.ABANDONED_TOOL_EFFECT,
        IncompleteSessionRecoveryAction.ABANDONED_ORPHANED_RUN,
        IncompleteSessionRecoveryAction.CLOSED,
    }
)


async def _discard_ended_fork_workspace(
    app: CayuApp, result: IncompleteSessionRecoveryResult
) -> None:
    """A fork that will never continue gives its isolated workspace branch back."""

    if _ENDED_ACTIONS.intersection(result.actions):
        await discard_unused_fork_branches(app)
