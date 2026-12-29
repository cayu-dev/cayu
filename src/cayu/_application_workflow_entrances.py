"""CayuApp entrances that workflow code uses to raise approvals and react to them.

``CayuApp`` inherits these; they live here so the application module stays
within its size limit. Each one composes existing parts: a proposal is an
ordinary session run, watchers are delivered by ``dispatch_event_watchers``,
and the shared-allocation entrances read and release the records a workflow
run keeps (``cayu.runtime._shared_allocation_operations``).
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from contextlib import aclosing
from typing import TYPE_CHECKING, Any, TypeVar

from cayu.observability.watchers import EventWatcher, EventWatcherRunResult
from cayu.runtime._event_watcher_delivery import (
    dispatch_event_watchers,
    newest_event_sequence,
    next_event_watcher_sequence,
    register_event_watchers,
)
from cayu.runtime.application_lifecycle import _admitted_entrance, _tracked_entrance

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.approvals.proposals import ToolCallPreview, ToolCallProposalOutcome
    from cayu.collaboration.access import CollaborationAccessContext
    from cayu.environments.shared_allocations import (
        SharedAllocationPage,
        SharedAllocationRelease,
        SharedAllocationReleaseMode,
    )
    from cayu.events import Event
    from cayu.runtime.loop_policies import LoopPolicy
    from cayu.sessions.invocation import InvocationOriginClaim
    from cayu.tools.exposure import ToolCapabilityCeiling


_T = TypeVar("_T")


class WorkflowEntrances:
    """Tool-call proposals and registered event watchers for ``CayuApp``."""

    _event_watchers: tuple[EventWatcher, ...] = ()

    def register_event_watcher(self: CayuApp, watcher: EventWatcher) -> EventWatcher:
        """Declare a watcher that the hosting process runs.

        Registration starts nothing. ``create_server``, ``mount_control_plane``
        (and so ``cayu serve``) run registered watchers for the server's
        lifetime, and ``cayu.observability.serve_event_watchers(app, stop)``
        runs them from a worker. Watcher names must be unique.
        """
        # Delivery accepts exactly EventWatcher; refuse anything else up front.
        if type(watcher) is not EventWatcher:
            raise TypeError("register_event_watcher requires an EventWatcher.")
        if self.lifecycle_state != "open":
            raise RuntimeError("Register event watchers before the application shuts down.")
        if any(existing.name == watcher.name for existing in self._event_watchers):
            raise ValueError(f"Event watcher already registered: {watcher.name}")
        self._event_watchers = (*self._event_watchers, watcher)
        return watcher

    @property
    def event_watchers(self) -> tuple[EventWatcher, ...]:
        """Watchers declared with ``register_event_watcher``, in registration order."""
        return self._event_watchers

    @_admitted_entrance
    async def _run_admitted_workflow_command(
        self: CayuApp, operation: Callable[[], Awaitable[_T]]
    ) -> _T:
        """Run one workflow ``command`` step as admitted application work.

        Shutdown waits for it like an agent step's run, and a sealed application
        refuses a new one unless admitted work started it.
        """
        return await operation()

    @_admitted_entrance
    async def run_event_watchers(
        self: CayuApp,
        watchers: Iterable[EventWatcher],
        *,
        limit: int = 100,
    ) -> list[EventWatcherRunResult]:
        """Deliver ordered durable events under renewable, fenced watcher leases."""
        return await dispatch_event_watchers(
            watchers,
            limit=limit,
            get_session_store=lambda: self.session_store,
            get_watcher_store=lambda: self.event_watcher_store,
            supervisor=self._event_watcher_supervisor,
            redactor=self._secret_redactor,
            project_record=self._project_persisted_event_record_for_exposure,
        )

    async def _register_event_watchers(self: CayuApp) -> None:
        """Let storage retention, in any process, know the watchers this application declares."""
        await register_event_watchers(
            self._event_watchers,
            store=self.event_watcher_store,
            supervisor=self._event_watcher_supervisor,
            redactor=self._secret_redactor,
        )

    # The two reads run_event_watchers_until_idle adds to run_event_watchers. Admitted, so
    # shutdown ends that call between passes and no read outlives the stores.
    @_admitted_entrance
    async def _next_event_watcher_sequence(self: CayuApp, watcher: EventWatcher) -> int | None:
        return await next_event_watcher_sequence(
            watcher,
            get_session_store=lambda: self.session_store,
            get_watcher_store=lambda: self.event_watcher_store,
            supervisor=self._event_watcher_supervisor,
        )

    @_admitted_entrance
    async def _newest_event_sequence(self: CayuApp) -> int:
        return await newest_event_sequence(
            lambda: self.session_store, self._event_watcher_supervisor
        )

    @_admitted_entrance
    async def propose_tool_call(
        self: CayuApp,
        agent_name: str,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        tool_call_id: str | None = None,
        **request_fields: Any,
    ) -> ToolCallProposalOutcome:
        """Raise one exact tool call for ``agent_name`` without a model turn.

        The call goes through the agent's tool policy like a model-raised call.
        When the policy requires approval, this returns ``pending_approval`` and
        the approval is resolved like any other, through
        ``resolve_tool_approval`` or the Developer dashboard; approval runs the
        tool and a denial is recorded. ``request_fields`` pass through to the
        ``RunRequest`` built by ``cayu.approvals.tool_call_proposal_request``.
        A proposal with a registered secret anywhere in its tool name, call ID,
        argument keys or values is refused, because it is recorded in the
        session transcript.

        The session keeps the exact call, its approval and its result until the session is
        deleted; with a durable session store they survive a restart. Pass your own
        ``session_id``, store only that, and read the rest back with
        ``read_tool_call_proposal``. A second proposal under the same id raises
        ``ValueError``; ``run_tool_call_once`` reads the first one back instead.
        """
        from cayu.approvals.proposals import (
            ToolCallProposalOutcome,
            _require_secret_free_proposal,
            _require_unredacted_proposal_message,
            tool_call_proposal_request,
        )

        _require_secret_free_proposal(
            self._secret_redactor,
            tool_name=tool_name,
            arguments=arguments,
            tool_call_id=tool_call_id,
        )
        self._get_registered_agent(agent_name)
        request = tool_call_proposal_request(
            agent_name, tool_name, arguments, tool_call_id=tool_call_id, **request_fields
        )
        _require_unredacted_proposal_message(self._secret_redactor, request)
        async with aclosing(self.run(request)) as stream:
            events = [event async for event in stream]
        return ToolCallProposalOutcome.from_events(events)

    @_admitted_entrance
    async def run_tool_call_once(
        self: CayuApp,
        agent_name: str,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        session_id: str,
        **request_fields: Any,
    ) -> ToolCallProposalOutcome:
        """Run one exact tool call without a model turn, however often this is called.

        ``session_id`` names the call: give each distinct effect its own, built from
        your own records and not from the attempt, and repeat it after a restart.

        - No session has that id: ``propose_tool_call`` runs the call, under the
          agent's tool policy, with the same ``request_fields``.
        - The call settled, or waits for a person: its outcome is read back. Nothing
          runs, so a failed, blocked or denied call stays as it is.
        - Its process died: this one takes the call over. A ``NONE`` or ``IDEMPOTENT``
          tool that had started runs again with the same ``ToolContext.idempotency_key``,
          if current policy allows it. The outcome of any other started call is unknown:
          it reads ``unsettled``, and is never sent again.
          An approved call that had started isn't replayed by default either: record what
          it did with ``recover_tool_approval``. When the tool policy opted in with
          ``replay_after_worker_loss=True`` on an ``IDEMPOTENT`` tool, a takeover replays
          it once with the approved arguments (including an approver's edits) and the
          original ``ToolContext.idempotency_key``, provided the recorded approval still
          holds (not expired, same execution profile, no stop or cancellation) and current
          policy doesn't deny it.
        - Another process is running it: raises ``SessionExecutionInProgress``. Call
          again later; after a crash that is once the lost process's lease expired.

        A session created for another agent, tool or arguments raises
        ``RunOnceMismatch``. Attach a call to a task with ``propose_tool_call``.
        One deleted with ``delete_session`` raises ``RunOnceSessionDeleted``: the call may
        have been made. Retention and ``SessionStore.delete_session`` leave nothing that
        says so, and the call runs again.

        The session is the record that the call was made and what it returned, kept until
        the session is deleted, so an application needs no "sent" column of its own. An
        approval cut off before the tool started can read ``pending_approval`` or
        ``unsettled``. This method doesn't finish it: repeat the same
        ``resolve_tool_approval`` request.
        """
        from cayu.runtime._tool_call_once import run_tool_call_once

        return await run_tool_call_once(
            self, agent_name, tool_name, arguments, session_id=session_id, fields=request_fields
        )

    @_admitted_entrance
    async def propose_tool_call_once(
        self: CayuApp,
        agent_name: str,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        subject: str,
        ask_again: Callable[[ToolCallProposalOutcome], bool] | None = None,
        **request_fields: Any,
    ) -> ToolCallProposalOutcome:
        """The current proposal about ``subject``, asking only when there is none.

        For work that comes to the same question on every pass. ``subject`` names what
        the question is about, such as ``f"pay-{invoice_id}"``, for this agent and tool.
        The proposals are sessions with IDs of their own, titled with the subject: read
        ``session_id`` from the outcome. The session store must implement ``load_last_numbered_session``.

        - Nobody asked yet: ``propose_tool_call`` asks, with the same ``request_fields``.
        - It waits, is being asked or carried out, ran, or was denied: it is returned. That
          holds when ``arguments`` differ from the ones it was asked with: they are used
          the next time the subject is asked about.
        - It waits, but approving it here would be refused (``approval_refusal``): it is
          closed with that reason and asked again. A person who answers first wins.
        - It ended otherwise (failed, blocked, expired, closed, abandoned, or stopped
          before anyone answered): ``ask_again`` gets that outcome and says whether to
          ask again. Left out, everything is asked again except what a person had
          approved and a call that may have had its effect.

        Two callers at once raise one proposal; the other may read it as ``unsettled``
        with no ``approval_id`` until it was asked. Once the last proposal was deleted
        with ``delete_session``, this raises ``RunOnceSessionDeleted``, whatever ``ask_again``
        says: what became of the call is unknown. Use another
        subject to ask again. ``docs/runtime-contracts.md`` has the
        table of every status. Attach a call to a task with ``propose_tool_call``.
        """
        from cayu.runtime._tool_call_subjects import propose_tool_call_once

        return await propose_tool_call_once(
            self,
            agent_name,
            tool_name,
            arguments,
            subject=subject,
            ask_again=ask_again,
            fields=request_fields,
        )

    @_tracked_entrance
    async def read_tool_call_proposal(
        self: CayuApp, session_id: str
    ) -> ToolCallProposalOutcome | None:
        """Where a proposal session's call stands now, or None when no such session exists.

        A deleted session is one that doesn't exist, whatever was decided in it: save the
        outcome first if you need it later (``cayu guide long-running``).

        It reads the session's persisted events as the public API shows them, so its
        identifiers are the ones ``propose_tool_call`` returned and
        ``resolve_tool_approval`` takes. A session that isn't a tool-call proposal
        raises ``ValueError``.

        For a call that still waits it also compares the session's execution profile
        with this application's, and ``approval_refusal`` says why approving the call
        here would be refused, if it would. A session whose deadline passed while the
        call waited has that as its reason.
        """
        from cayu.runtime._tool_call_proposal_reader import read_tool_call_proposal

        return await read_tool_call_proposal(self, session_id)

    @_admitted_entrance
    async def finish_tool_approval(
        self: CayuApp,
        session_id: str,
        *,
        approval_id: str,
        task_worker_id: str | None = None,
        task_handoff_id: str | None = None,
        loop_policies: Iterable[LoopPolicy] = (),
        context: CollaborationAccessContext | None = None,
    ) -> AsyncIterator[Event]:
        """Carry out a stored decision whose process was lost before the call started.

        ``resolve_tool_approval`` stores its request beside the decision, without the
        actor's claims and without fields that hold a secret, until the approval closes.
        This continues it from there as an equal request would, so the application doesn't
        have to keep the request. It recovers the session first when its owner is lost,
        except for a session attached to a task: recover that one, then pass its
        ``task_worker_id`` and ``task_handoff_id`` as for ``resolve_tool_approval``.

        It yields nothing when the approval has no stored decision or already closed.
        ``SessionExecutionInProgress`` says that its owner may still be working.
        ``ToolApprovalFinishRefused`` leaves everything as it is, and its ``refusal``
        says why: something other than recovery stopped the session, a call may have
        started, the approval has expired by now although the person approved in time,
        the request held a secret, or the request had ``loop_policies``, which only the
        caller can pass again. A changed tool or policy is refused as for any resolution.

        The age of an approval without an expiry isn't checked; when to call is the
        application's choice. ``resolved_by`` on the events stays the person who
        decided, and ``session.resumed`` names ``cayu:approval-recovery`` in
        ``finished_by``.
        """
        from cayu.runtime._stored_approval import finish_tool_approval

        private_session_id = await self._resolve_public_session_id(session_id)
        stream = finish_tool_approval(
            self,
            private_session_id,
            approval_id=await self._resolve_public_action_linkage(
                session_id=private_session_id, value=approval_id, field_name="approval_id"
            ),
            task_worker_id=task_worker_id,
            task_handoff_id=task_handoff_id,
            loop_policies=tuple(loop_policies),
            context=context,
        )
        async with aclosing(stream) as events:
            async for event in events:
                yield await self._project_emitted_event_for_public_api(event)

    @_admitted_entrance
    async def _finish_stored_approval(
        self: CayuApp, session_id: str, approval_id: str
    ) -> AsyncIterator[Event]:
        """One private ``finish_tool_approval`` that nobody asked for (see below)."""
        from cayu.runtime._stored_approval import finish_tool_approval

        stream = finish_tool_approval(
            self,
            session_id,
            approval_id=approval_id,
            task_worker_id=None,
            task_handoff_id=None,
            loop_policies=(),
            context=None,
            automatic=True,
        )
        async with aclosing(stream) as events:
            async for event in events:
                yield event

    @_tracked_entrance
    async def finish_stored_approvals(self: CayuApp) -> None:
        """Finish the decisions that lost processes left, and wait for their runs.

        A process calls this once, when it starts. ``cayu serve``, ``cayu worker`` and
        ``run_orphaned_session_reconciliation`` do it by themselves. It reads the store
        once, then finishes what it finds as ``finish_tool_approval`` does. The oldest
        decision starts first and none waits for another, so one that hangs or takes long
        doesn't hold up the rest.

        Each decision gets one such attempt, whatever process makes it. A
        shutdown of the server or the worker that cuts it off doesn't use it up. What it
        leaves alone is logged: what
        ``finish_tool_approval`` refuses, a session attached to a task, which the task's
        own recovery continues, and one that needs an access context.

        A session whose earlier run still holds it, for example to copy its workspace back,
        is left and logged too. This method doesn't come back to it: call it again once that
        run has let go, or its execution lease has expired. The reconciliation loop does that
        by itself.
        """
        from cayu.runtime._stored_approval_finisher import StoredApprovalFinisher

        finisher = StoredApprovalFinisher(self)
        await finisher.read_store()
        await finisher.settle()

    @_tracked_entrance
    async def preview_tool_call(
        self: CayuApp,
        agent_name: str,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        tool_call_id: str | None = None,
        session_id: str | None = None,
        invocation_origin: InvocationOriginClaim | None = None,
        tool_capability_ceiling: ToolCapabilityCeiling | None = None,
        labels: Mapping[str, str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ToolCallPreview:
        """What ``propose_tool_call`` with these values would decide, recording nothing.

        It runs the same checks (registered, exposed or proposal-only, inside the
        ceiling, arguments matching the schema, no registered secret) and calls the
        agent's tool policy with ``metadata["cayu:dry_run"] = True``. No session,
        event or approval is created and no tool runs. A policy reading live state
        decides from it as it is now, so the proposal itself can still differ.
        """
        from cayu.approvals.proposals import _require_secret_free_proposal
        from cayu.runtime._tool_call_preview import preview_tool_call

        _require_secret_free_proposal(
            self._secret_redactor,
            tool_name=tool_name,
            arguments=arguments,
            tool_call_id=tool_call_id,
        )
        return await preview_tool_call(
            self,
            agent_name,
            tool_name,
            dict(arguments or {}),
            tool_call_id=tool_call_id or "preview",
            session_id=session_id,
            invocation_origin=invocation_origin,
            tool_capability_ceiling=tool_capability_ceiling,
            labels=dict(labels or {}),
            metadata=dict(metadata or {}),
        )

    @_tracked_entrance
    async def list_shared_allocations(
        self: CayuApp,
        *,
        workflow_run_id: str | None = None,
        environment_name: str | None = None,
        limit: int = 100,
        cursor: str | None = None,
        inactive_for_seconds: int | None = None,
    ) -> SharedAllocationPage:
        """List the shared allocations workflow runs have recorded, newest run first.

        Each page reads up to ``limit`` workflow runs (at most 200) and returns
        every allocation they recorded, so it can be short or empty and still
        have a ``next_cursor``. ``workflow_run_id`` reads one run. Each entry
        says whether its run looks like it is running, has stopped, or has
        ended, judged as ``release_shared_allocation`` judges it with the same
        ``inactive_for_seconds``. Reconnect metadata and binding state are never returned; the
        factory's result metadata is, redacted, as its
        ``environment.factory.completed`` event already shows it.
        """
        from cayu.runtime._shared_allocation_operations import (
            MAX_SHARED_ALLOCATION_RUNS_PER_PAGE,
            inactivity_window,
            list_shared_allocations,
        )

        if type(limit) is not int or not 1 <= limit <= MAX_SHARED_ALLOCATION_RUNS_PER_PAGE:
            raise ValueError(
                f"limit must be an integer from 1 to {MAX_SHARED_ALLOCATION_RUNS_PER_PAGE}."
            )
        for name, value in (
            ("workflow_run_id", workflow_run_id),
            ("environment_name", environment_name),
            ("cursor", cursor),
        ):
            if value is not None and (type(value) is not str or not value.strip()):
                raise ValueError(f"{name} must be a non-blank string.")
        return await list_shared_allocations(
            self._environment_lifecycle.shared_allocations,
            session_store=self.session_store,
            redact=self.redact_json,
            now=self._clock(),
            workflow_run_id=workflow_run_id,
            environment_name=environment_name,
            limit=limit,
            cursor=cursor,
            inactive_for_seconds=inactivity_window(inactive_for_seconds),
        )

    @_admitted_entrance
    async def release_shared_allocation(
        self: CayuApp,
        allocation_id: str,
        *,
        mode: SharedAllocationReleaseMode | str,
        force: bool = False,
        inactive_for_seconds: int | None = None,
    ) -> SharedAllocationRelease:
        """Release one recorded shared allocation by hand: copy its work back, or discard it.

        For a workflow run that crashed and won't be resumed; a running run
        releases its own. ``mode`` is ``copy_back`` (reconnect, copy the work
        back to the source workspace as a completed run would, then dispose)
        or ``discard`` (dispose without copying back, as recovery does).

        Refused (``SharedAllocationReleaseRefused``, before anything changes)
        while this process runs the workflow run or holds the allocation; while
        the run looks like it is running elsewhere (a step session runs under
        a live owner, or it journaled something within
        ``inactive_for_seconds``, 900 by default), unless ``force``; when its
        environment isn't registered here; and for a copy-back of an
        allocation that can't be reconnected or holds no work. The record is
        fenced as ``reaping`` before disposal, so a run that resumes later
        starts a fresh allocation instead of reattaching. Raises ``KeyError``
        when no such allocation is recorded, which includes one already
        released.
        """
        from cayu.environments.shared_allocations import SharedAllocationReleaseMode
        from cayu.runtime._shared_allocation_operations import (
            inactivity_window,
            release_shared_allocation,
        )

        if type(allocation_id) is not str or not allocation_id.strip():
            raise ValueError("allocation_id must be a non-blank string.")
        try:
            resolved_mode = SharedAllocationReleaseMode(mode)
        except ValueError:
            raise ValueError("mode must be 'copy_back' or 'discard'.") from None
        if type(force) is not bool:
            raise TypeError("force must be a bool.")
        return await release_shared_allocation(
            self._environment_lifecycle.shared_allocations,
            allocation_id,
            session_store=self.session_store,
            redact=self.redact_json,
            now=self._clock(),
            mode=resolved_mode,
            force=force,
            inactive_for_seconds=inactivity_window(inactive_for_seconds),
        )

    @_tracked_entrance
    async def delete_task(
        self: CayuApp, task_id: str, *, allow_repeat: bool = False
    ) -> tuple[str, ...]:
        """Delete a finished task and what is stored with it; return the ids deleted.

        Its input, result, receipts, saved steps and progress go, and so does every
        attempt of its ``retry_policy``. Returns ``()`` when there is no such task. After
        a crash, call it again. Sessions the task's handler started stay: delete them
        with ``delete_session``.

        The work isn't queued again: the task's ``retry_key`` or event stays used and admits
        no further attempt, so a late repeat of the event queues nothing, and
        ``create_task_once`` returns ``task=None, created=False``. Creating a task with the
        deleted id raises ``TaskCreationResultDeleted``. The id, the key and the key's
        counts and times are all that is kept. ``allow_repeat=True`` drops those too; the
        same event then queues a new task.

        Raises ``TaskNotDeletable``, deleting nothing, for a task that:

        - hasn't finished (cancel it first), or shares its key with one that hasn't;
        - belongs to a session (deleting the session deletes it) or is part of a task graph;
        - Cayu counts for itself: a session wake, an external wait's task, or a probe for a
          running worker;
        - has a child task: delete the child first;
        - ran the latest occurrence of a series the store keeps, or, without
          ``allow_repeat``, any occurrence of a series it doesn't keep.
        """

        from cayu.tasks.deletion import delete_task

        return await delete_task(self, task_id, allow_repeat=allow_repeat)


__all__ = ["WorkflowEntrances"]
