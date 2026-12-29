"""Durable wake tasks that continue sessions asleep in ``sleep_until``.

``SleepUntilTool`` parks a session at its tool call under its own
``pending_wake`` pause and creates one durable task, due at the resolved
deadline. ``run_task_worker`` runs those tasks itself: when the task store makes
one due, the parked call receives its timer result and the same session
continues once. A failed attempt schedules a successor with capped backoff for
``SESSION_WAKE_RETRY_WINDOW`` after the deadline, and :func:`reconcile_session_wakes`
recreates any attempt a crash left out. The public names are exported from
``cayu.tasks``.

A session that a task owns parks that task: its worker hands the task off parked
on the wake, so no generic continuation claims it, and the wake attempt continues
it through a bound claim that presents the same wake. The continuation is part of
the owning task, which completes, fails or parks again as its session does.

A subagent sleeps the same way. Its foreground parent's call waits on it; the task
that owns the parent, if any, parks on the subagent's wake, whose attempt continues
the subagent and then each parent up the chain under its claim on that task.

A wake tool may also say when a call may wake before its deadline (``may_wake_early``).
Reconciliation asks it, and when it may, gives the wake early attempts of their own,
numbered after every attempt the deadline can have, so the attempt for the deadline is
left as it was. An early attempt delivers like any other.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, NoReturn

from cayu._fork_controller_errors import ForkControllerDenied
from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
from cayu.approvals.user_input import (
    PENDING_USER_INPUT_CHECKPOINT_KEY,
    PendingUserInput,
    UserInputResponse,
    session_wake_task_id,
    session_wake_tool_result,
    user_input_lifecycle_authority_from_checkpoint,
)
from cayu.approvals.wakes import early_waker, pending_session_wake_from_checkpoint
from cayu.events import EventType
from cayu.sessions._checkpoint_mutations import SessionRuntimePublicationConflict
from cayu.sessions._foreground_child_checkpoint import (
    MAX_FOREGROUND_CHAIN_DEPTH,
    ForegroundChildWait,
    foreground_child_state_from_checkpoint,
)
from cayu.sessions._pending_tool_round_reader import pending_tool_round_from_checkpoint
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.pending_action_contracts import PendingActionQuery
from cayu.sessions.pending_actions import woken_round_awaits_manual_recovery
from cayu.sessions.records import PendingActionKind, SessionStatus
from cayu.sessions.requests import InterruptSessionRequest
from cayu.tasks.creation import TaskCreate
from cayu.tasks.handoff import TaskParkedWait
from cayu.tasks.parked_continuation import (
    TERMINAL_TASK_STATUSES,
    ParkedOwnerBusy,
    attempt_is_live,
    continuation_suffix,
    declares_parked_handoffs,
    handed_off_owner,
    owning_task,
    release_parked_handoff,
    run_under_parked_claim,
)
from cayu.tasks.records import TaskStatus
from cayu.tasks.scheduling import TaskScheduleCancelRequest, TaskSchedulePolicy
from cayu.tools.base import tool_pauses_session

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.sessions.records import Session
    from cayu.tasks.records import Task
    from cayu.tasks.store import TaskStore
    from cayu.tools.base import Tool

SESSION_WAKE_TASK_TYPE = "cayu.session-wake.v1"
SESSION_WAKE_ACTOR_SUBJECT = "cayu:session-wake"
#: How long after its deadline a wake keeps retrying failed attempts.
SESSION_WAKE_RETRY_WINDOW = timedelta(hours=24)
_RETRY_BACKOFF = timedelta(seconds=30)
_MAX_RETRY_BACKOFF = timedelta(hours=1)
# Backoff and window bound the attempts; this only bounds a scan of malformed data.
_MAX_ATTEMPT_SCAN = 128
# Early attempts are numbered after it, up to as many again: a release that reads no
# early attempt refuses the number and fails the task, and makes no successor of it.
_EARLY = _MAX_ATTEMPT_SCAN
# Store and application clocks can disagree by a little. A due task whose deadline
# the application clock has not reached yet waits this long at most, holding its
# lease; a larger disagreement fails the attempt instead of resuming early.
MAX_WAKE_CLOCK_SKEW = timedelta(minutes=5)
# How long the attempt that continues a task-owned session holds its claim at once.
_CONTINUATION_LEASE_SECONDS = 300

_logger = logging.getLogger(__name__)

# The task claims a wake holds while it continues a sleeping subagent, by the session
# of each claimed task: the parents it continues settle under that claim.
_HELD_TASK_CLAIMS: ContextVar[Mapping[str, tuple[str, str, str | None]] | None] = ContextVar(
    "cayu_session_wake_task_claims", default=None
)


class SessionWakeOutcome(StrEnum):
    """What one wake delivery found and did."""

    CONTINUED = "continued"
    """This delivery resolved the sleeping call and continued the session."""

    ALREADY_DELIVERED = "already_delivered"
    """An earlier delivery already resolved the call; nothing ran again."""

    CLOSED = "closed"
    """The session is gone or no longer sleeping on this wake; nothing ran."""

    MANUAL_RECOVERY_REQUIRED = "manual_recovery_required"
    """The woken round stopped on a tool that started without a result.

    No later attempt continues it: the session's pending action is a manual
    recovery of that tool, which a person settles with ``recover_user_input``.
    """


class SessionWakeNotDue(RuntimeError):
    """The application clock has not reached the wake's deadline yet."""

    def __init__(self, deadline: datetime) -> None:
        self.deadline = deadline
        super().__init__(f"Session wake is not due until {deadline.isoformat()}.")


class SessionWakeOwnerBusy(ParkedOwnerBusy):
    """The task that owns the session has not handed it off yet; the wake is retried."""

    def __init__(self, task_id: str) -> None:
        super().__init__(
            task_id,
            f"Task {task_id} still holds the sleeping session; its wake continues it once "
            "the task is handed off.",
        )


class SessionWakeNotContinued(RuntimeError):
    """A delivery ended before the sleeping call received its result; it is retried."""

    def __init__(self, wake_id: str) -> None:
        self.wake_id = wake_id
        super().__init__("The session stopped before its sleeping call continued.")


def _attempt_task_id(wake_id: str, attempt: int) -> str:
    base = session_wake_task_id(wake_id)
    return base if attempt == 1 else f"{base}.{attempt}"


def _attempt_task(
    session_id: str,
    wake_id: str,
    deadline: datetime,
    attempt: int,
    available_at: datetime,
    retry_until: datetime | None = None,
) -> TaskCreate:
    return TaskCreate(
        task_id=_attempt_task_id(wake_id, attempt),
        type=SESSION_WAKE_TASK_TYPE,
        title="Wake a sleeping session",
        available_at=available_at,
        schedule_policy=TaskSchedulePolicy(),
        input={
            "session_id": session_id,
            "wake_id": wake_id,
            "deadline": deadline.astimezone(UTC).isoformat(),
            "attempt": attempt,
            # Fixed by the first attempt; ``None`` on the first attempt itself.
            "retry_until": None if retry_until is None else retry_until.astimezone(UTC).isoformat(),
        },
    )


def _successor(previous: Task) -> TaskCreate | None:
    """The attempt after ``previous``, fixed by it so every publisher builds the same one.

    ``None`` once the retry window is spent. The window starts when the first
    attempt ran, or at the deadline if it ran on time, so a wake whose workers
    were all down past the deadline still gets its retries.
    """

    session_id, wake_id, deadline, attempt, retry_until = _wake_task_identity(previous)
    if retry_until is None:
        first_ran = previous.started_at or previous.available_at or deadline
        retry_until = max(deadline, first_ran) + SESSION_WAKE_RETRY_WINDOW
    # An early attempt's backoff starts over; its window ends at the deadline.
    tried, last = (attempt - _EARLY, 2 * _EARLY) if attempt > _EARLY else (attempt, _EARLY)
    backoff = _RETRY_BACKOFF * min(2 ** (tried - 1), _MAX_RETRY_BACKOFF // _RETRY_BACKOFF)
    # The later of when it was due and when it ran: an attempt cancelled before
    # it was due still waits out its own due time first.
    base = max(
        moment
        for moment in (previous.available_at, previous.started_at, previous.created_at)
        if moment is not None
    )
    available_at = base + backoff
    if available_at > retry_until or attempt >= last:
        return None
    return _attempt_task(session_id, wake_id, deadline, attempt + 1, available_at, retry_until)


async def _publish_session_wake(app: CayuApp, pending: PendingUserInput) -> None:
    """Create the first wake attempt for a committed pause; a replay converges on it. A call
    that may wake already gets its early attempt too, so it goes on at once."""

    wake = pending.wake
    if wake is None:
        raise ValueError("Pending user input is not a session wake.")
    await app.create_task(
        _attempt_task(pending.session_id, pending.input_id, wake.deadline, 1, wake.deadline)
    )
    try:
        # What the call waits on may have ended before the pause was committed, when there was
        # no sleeping call to wake. Asked now, after the commit, it is seen here; ended later,
        # it finds this call asleep.
        await _ensure_early_attempt(app, pending, asleep=True)
    except Exception as exc:
        # Reconciliation on the worker's cadence asks again.
        _logger.warning(
            "Could not ask whether %s may wake early (%s).", pending.session_id, type(exc).__name__
        )


async def _open_wake(app: CayuApp, session: Session) -> tuple[PendingUserInput | None, bool]:
    """Return the session's open wake and whether it is still asleep.

    After ``wake-close`` the round waits, handed over, under the shared pause
    until a delivery continues it or an interruption supersedes it.
    """

    checkpoint = await app.session_store.load_checkpoint(session.id)
    asleep = pending_session_wake_from_checkpoint(checkpoint)
    if asleep is not None:
        return asleep.continuation, True
    if checkpoint is None or checkpoint.get(PENDING_USER_INPUT_CHECKPOINT_KEY) is None:
        return None, False
    pending, _ = user_input_lifecycle_authority_from_checkpoint(
        checkpoint,
        redactor=app._secret_redactor,
        current_run_epoch=session.run_epoch,
        runtime_session=session,
    )
    return (pending, False) if pending is not None and pending.wake is not None else (None, False)


async def _delivered(app: CayuApp, session_id: str, wake_id: str) -> bool:
    """The call took its timer result: its pause closed, or its round waits on a subagent."""

    receipt = await app.session_store.load_runtime_publication_receipt(
        session_id, f"user-input-close:{wake_id}"
    )
    if receipt is not None:
        return True
    # A subagent in the woken round paused for a person. The pause closes when
    # the subagent ends and the round continues from the accepted timer result.
    checkpoint = await app.session_store.load_checkpoint(session_id)
    if foreground_child_state_from_checkpoint(checkpoint)[0] is None:
        return False
    _, accepted = user_input_lifecycle_authority_from_checkpoint(checkpoint)
    return accepted is not None and accepted.input_id == wake_id


async def _needs_manual_recovery(app: CayuApp, session_id: str, wake_id: str) -> bool:
    """The woken round stopped on a tool a person must settle, so no attempt may retry it."""

    return await woken_round_awaits_manual_recovery(app.session_store, session_id, wake_id)


async def deliver_session_wake(
    app: CayuApp, *, session_id: str, wake_id: str
) -> SessionWakeOutcome:
    """Resolve one due wake with its timer result and continue the session once.

    Duplicate, late or competing deliveries return ``ALREADY_DELIVERED`` without
    running the model again. A wake whose session was interrupted, deleted or
    otherwise moved on returns ``CLOSED`` and changes nothing. A woken round that
    stopped on a tool that started without a result returns
    ``MANUAL_RECOVERY_REQUIRED``; settle that tool with ``recover_user_input``.
    Raises :class:`SessionWakeNotDue` before the deadline, and
    ``ForkControllerDenied``, leaving the wake open, for a fork controller's fork
    whose body agent isn't registered because the controller no longer enrolls
    the fork's agent.

    When a task owns the session, the delivery claims that task's parked handoff
    as its one trigger and continues the session under the task, which then
    completes, fails or parks again with it. A wake whose owning task has ended,
    for example because it was cancelled, stops the sleep instead and returns
    ``CLOSED``. Raises :class:`SessionWakeOwnerBusy` while the task's worker has
    not handed it off yet.
    """

    owner = await _wake_owner(app, session_id)
    if owner is not None:
        return await _deliver_to_owning_task(
            app, owner, session_id=session_id, wake_id=wake_id, worker_id=None
        )
    if await _stop_ended_chain(app, session_id):
        return SessionWakeOutcome.CLOSED
    return await _deliver(app, session_id=session_id, wake_id=wake_id)


async def _deliver(
    app: CayuApp,
    *,
    session_id: str,
    wake_id: str,
    task_worker_id: str | None = None,
    task_handoff_id: str | None = None,
    early: bool = False,
    asked: bool = False,
) -> SessionWakeOutcome:
    from cayu.runtime._session_wake_publication import close_pending_wake

    session = await app.session_store.load(session_id)
    if session is None:
        return SessionWakeOutcome.CLOSED
    if await _delivered(app, session_id, wake_id):
        return SessionWakeOutcome.ALREADY_DELIVERED
    pending, asleep = await _open_wake(app, session)
    if pending is None or pending.input_id != wake_id:
        return SessionWakeOutcome.CLOSED
    timer = pending.wake
    assert timer is not None
    if app._clock() < timer.deadline and not (
        early and (asked or await _wakes_early(app, pending, asleep=asleep))
    ):
        raise SessionWakeNotDue(timer.deadline)
    if not asleep and await _needs_manual_recovery(app, session_id, wake_id):
        return SessionWakeOutcome.MANUAL_RECOVERY_REQUIRED
    if pending.task_id is not None and task_worker_id is None:
        # Its task ended while it slept; never continue it without the task.
        await _stop_sleep(app, session_id)
        return SessionWakeOutcome.CLOSED
    refusal = app._agent_registry.unregistered_fork_refusal(session)
    if refusal is not None:
        # A controller's fork that runs as the controller's body agent, whose body
        # isn't registered because the controller no longer enrolls its agent (or
        # is gone). Nothing can continue, interrupt or fail it without that body,
        # so the wake is refused before it is consumed: it stays open, each
        # attempt records the reason, and once the host enrolls the agent again a
        # later attempt continues the fork.
        raise ForkControllerDenied(refusal)
    # A fork controller's session that its controller may no longer run is not
    # refused here: refusing would leave it asleep, retried and pending with no
    # ending. Its wake is delivered (the timer is the only result it gets), each
    # call left in its round is refused before it starts and runs nothing, and
    # its next model step is refused, so it fails with the reason, as any fork
    # the gate stops does.
    try:
        if asleep:
            # Before anything of the wake is stored: if the files that the last turn left
            # can't be saved, the session still sleeps, and a later delivery finds it so.
            await app._session_recovery.save_owed_files(session, goes_on=True)
            current = await app.session_store.load(session_id)
            if current is None or current.run_epoch != session.run_epoch:
                # Saving them took the session, or another delivery did meanwhile, and it may
                # sleep under another wake by now. So this wake is checked from the start.
                return await _deliver(
                    app,
                    session_id=session_id,
                    wake_id=wake_id,
                    task_worker_id=task_worker_id,
                    task_handoff_id=task_handoff_id,
                    early=early,
                    asked=asked,
                )
            await close_pending_wake(
                session_store=app.session_store,
                event_writer=app._event_writer,
                session=session,
                transition="woke",
            )
        response = UserInputResponse(
            session_id=session_id,
            input_id=wake_id,
            answer=session_wake_tool_result(pending),
            resolved_by=ResolutionActor(
                subject=SESSION_WAKE_ACTOR_SUBJECT,
                source=ResolutionActorSource.SYSTEM,
            ),
            task_worker_id=task_worker_id,
            task_handoff_id=task_handoff_id,
        )
        async for _ in app._resolve_user_input_private(response, wake_delivery=True):
            pass
    except SessionRuntimePublicationConflict:
        if await _delivered(app, session_id, wake_id):
            return SessionWakeOutcome.ALREADY_DELIVERED
        refreshed = await app.session_store.load(session_id)
        if refreshed is None or (await _open_wake(app, refreshed))[0] is None:
            return SessionWakeOutcome.CLOSED
        raise
    if not await _delivered(app, session_id, wake_id):
        if await _needs_manual_recovery(app, session_id, wake_id):
            return SessionWakeOutcome.MANUAL_RECOVERY_REQUIRED
        # The continuation stopped before the call received its result, for
        # example when its environment could not reconnect; the wake stays open.
        raise SessionWakeNotContinued(wake_id)
    return SessionWakeOutcome.CONTINUED


def _wake_task_identity(task: Task) -> tuple[str, str, datetime, int, datetime | None]:
    payload = task.input
    session_id = payload.get("session_id")
    wake_id = payload.get("wake_id")
    deadline = _aware(payload.get("deadline"))
    attempt = payload.get("attempt")
    raw_retry_until = payload.get("retry_until")
    retry_until = _aware(raw_retry_until)
    if (
        set(payload) != {"session_id", "wake_id", "deadline", "attempt", "retry_until"}
        or (raw_retry_until is None) != (attempt == 1)
        or (raw_retry_until is not None and retry_until is None)
        or type(session_id) is not str
        or type(wake_id) is not str
        or not session_id
        or not wake_id
        or deadline is None
        or type(attempt) is not int
        or not 1 <= attempt <= 2 * _EARLY
        or task.id != _attempt_task_id(wake_id, attempt)
    ):
        raise ValueError("Session wake task is malformed.")
    return session_id, wake_id, deadline, attempt, retry_until


def _aware(value: object) -> datetime | None:
    if type(value) is not str:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


async def _deliver_when_due(
    app: CayuApp, *, session_id: str, wake_id: str, worker_id: str, early: bool = False
) -> SessionWakeOutcome:
    owner = await _wake_owner(app, session_id)
    if owner is not None:
        return await _deliver_to_owning_task(
            app, owner, session_id=session_id, wake_id=wake_id, worker_id=worker_id, early=early
        )
    if await _stop_ended_chain(app, session_id):
        return SessionWakeOutcome.CLOSED
    try:
        return await _deliver(app, session_id=session_id, wake_id=wake_id, early=early)
    except SessionWakeNotDue as not_due:
        await _wait_out_clock_skew(app, not_due)
        return await _deliver(app, session_id=session_id, wake_id=wake_id)


async def _wait_out_clock_skew(app: CayuApp, early: SessionWakeNotDue) -> None:
    remaining = early.deadline - app._clock()
    if remaining > MAX_WAKE_CLOCK_SKEW:
        raise early
    await asyncio.sleep(max(remaining.total_seconds(), 0.0))


async def _deliver_to_owning_task(
    app: CayuApp,
    owner: Task,
    *,
    session_id: str,
    wake_id: str,
    worker_id: str | None,
    early: bool = False,
) -> SessionWakeOutcome:
    """Continue a task-owned session through the task's handoff parked on this wake.

    When the sleeping session is a subagent the task's session waits on, the attempt
    continues the subagent and then, under the same claim, each parent up the chain.
    It does so again after a crash between the two, while the task stays parked.
    """

    from cayu.tasks.worker import TaskHandlerOutcome

    subagent = owner.session_id != session_id
    session = await app.session_store.load(session_id)
    delivered = session is not None and await _delivered(app, session_id, wake_id)
    if delivered and not subagent:
        return SessionWakeOutcome.ALREADY_DELIVERED
    pending, sleeping = (None, False) if session is None else await _open_wake(app, session)
    asleep = pending is not None and pending.input_id == wake_id
    if asleep:
        assert pending is not None and pending.wake is not None
        early = early and await _wakes_early(app, pending, asleep=sleeping)
        if app._clock() < pending.wake.deadline and not early:
            await _wait_out_clock_skew(app, SessionWakeNotDue(pending.wake.deadline))
    parked = TaskParkedWait(
        kind="session_wake", wait_id=wake_id, session_id=session_id if subagent else None
    )
    handed_off = await handed_off_owner(
        app, owner, parked=parked, still_waiting=asleep, busy=SessionWakeOwnerBusy
    )
    if handed_off is None:
        # A competing delivery may have held the task and continued the call meanwhile.
        if await _delivered(app, session_id, wake_id):
            return SessionWakeOutcome.ALREADY_DELIVERED
        return SessionWakeOutcome.CLOSED
    owner, parked = handed_off
    assert owner.session_id is not None and owner.session_instance_id is not None
    assert owner.interrupted_handoff_id is not None
    outcomes: list[SessionWakeOutcome] = []
    failures: list[Exception] = []

    async def continue_owned(owned_app: CayuApp, claimed: Task, claimed_by: str):
        try:
            if subagent:
                with _holding_task_claim(claimed):
                    outcome = await _deliver(
                        owned_app, session_id=session_id, wake_id=wake_id, early=early, asked=asleep
                    )
                    if (
                        await _continue_waiting_parents(
                            owned_app, session_id, root=claimed.session_id or session_id
                        )
                        and outcome is SessionWakeOutcome.ALREADY_DELIVERED
                    ):
                        # The subagent had woken; this attempt continued its parents.
                        outcome = SessionWakeOutcome.CONTINUED
                    outcomes.append(outcome)
            else:
                outcomes.append(
                    await _deliver(
                        owned_app,
                        session_id=session_id,
                        wake_id=wake_id,
                        task_worker_id=claimed_by,
                        task_handoff_id=claimed.interrupted_handoff_id,
                        early=early,
                        asked=asleep,
                    )
                )
        except Exception as error:
            failures.append(error)
        current = await owned_app.session_store.load(claimed.session_id or session_id)
        if current is not None and current.status is SessionStatus.INTERRUPTED:
            # Asleep again, still handed over, or stopped: the worker hands the
            # task off, parked when the session still sleeps.
            return TaskHandlerOutcome.SESSION_INTERRUPTED
        if failures:
            raise failures[0]
        return None

    claimed = await run_under_parked_claim(
        app,
        task_id=owner.id,
        session_id=owner.session_id,
        session_instance_id=owner.session_instance_id,
        handoff_id=owner.interrupted_handoff_id,
        parked=parked,
        operation=f"cayu.session-wake-continuation.v1:{wake_id}",
        worker_id=f"{worker_id or 'session-wake'}{continuation_suffix(wake_id)}",
        lease_seconds=_CONTINUATION_LEASE_SECONDS,
        step=continue_owned,
    )
    if not claimed:
        # Another delivery of this wake holds or finished the continuation.
        if await _delivered(app, session_id, wake_id):
            return SessionWakeOutcome.ALREADY_DELIVERED
        raise SessionWakeOwnerBusy(owner.id)
    if failures:
        raise failures[0]
    if not outcomes:
        raise SessionWakeNotContinued(wake_id)
    return outcomes[0]


async def _continue_waiting_parents(app: CayuApp, session_id: str, *, root: str) -> bool:
    """Bring each parent up the chain up to date with the subagent its call waits on.

    This attempt holds the task's claim, so it does so itself: a delivery holding no
    claim left the parent to the wake. An ended subagent's parent continues; a
    subagent asleep again refreshes its parent's reference before the task is handed
    back. Returns whether it continued any parent.
    """

    from cayu.runtime._foreground_child_continuation import continue_foreground_parent

    continued = False
    for _ in range(MAX_FOREGROUND_CHAIN_DEPTH):
        session = await app.session_store.load(session_id)
        if session is None or session_id == root or session.parent_session_id is None:
            break
        terminal = (await app.session_store.summarize_outcome(session_id)).terminal_event
        if (
            terminal is not None
            and (
                await _ended(app, session)
                or await _outstanding_wake_id(app, session_id) is not None
            )
            and await _waiting_parent(app, session) is not None
        ):
            # An ended subagent continues its parent; one asleep again refreshes its
            # parent's reference, so the task parks on its new wake.
            await continue_foreground_parent(app, terminal.event, run=_run_directly)
            # A delivery can be put off while the subagent still settles.
            continued = continued or await _waiting_parent(app, session) is None
        session_id = session.parent_session_id
    return continued


async def _run_directly(operation) -> None:
    """Run a continuation step under the task claim this attempt already holds."""

    async def no_further_guard() -> None:
        return None

    await operation(no_further_guard)


async def _stop_sleep(app: CayuApp, session_id: str) -> None:
    async for _ in app.interrupt_session(
        InterruptSessionRequest(
            session_id=session_id,
            reason="The task that owned this sleeping session ended before it woke.",
            requested_by=ResolutionActor(
                subject=SESSION_WAKE_ACTOR_SUBJECT, source=ResolutionActorSource.SYSTEM
            ),
        )
    ):
        pass


async def _handle_session_wake_task(app: CayuApp, task: Task, worker_id: str) -> None:
    """Run one wake attempt; ``run_task_worker`` routes every wake task here."""

    from cayu.tasks.worker import complete_managed_task

    task_store = app.task_store
    if task_store is None:
        raise RuntimeError("Session wakes require a task store.")
    session_id, wake_id, _, attempt, _ = _wake_task_identity(task)
    try:
        outcome = await _deliver_when_due(
            app, session_id=session_id, wake_id=wake_id, worker_id=worker_id, early=attempt > _EARLY
        )
    except Exception as error:
        # The failed attempt is the inspectable evidence; its successor keeps the
        # still-open wake from sleeping forever within the retry window. An early
        # attempt refused as not due has none: reconciliation makes the next.
        early_refused = attempt > _EARLY and isinstance(error, SessionWakeNotDue)
        successor = None if early_refused else _successor(task)
        if successor is not None:
            await app.create_task(successor)
        raise
    await complete_managed_task(task_store, task, worker_id, {"outcome": outcome.value})


async def _load_attempts(
    task_store: TaskStore, wake_id: str, first: int, last: int
) -> tuple[Task, ...]:
    attempts: list[Task] = []
    for attempt in range(first, last + 1):
        task = await task_store.load_task(_attempt_task_id(wake_id, attempt))
        if task is None:
            break
        attempts.append(task)
    return tuple(attempts)


async def session_wake_attempts(app: CayuApp, wake_id: str) -> tuple[Task, ...]:
    """Return one wake's attempt tasks in order, including failed ones and their errors."""

    task_store = app.task_store
    if task_store is None:
        return ()
    return await _load_attempts(task_store, wake_id, 1, _MAX_ATTEMPT_SCAN)


async def _ensure_wake_attempt(app: CayuApp, pending: PendingUserInput) -> bool | None:
    """Create the next attempt when no live one exists.

    Returns whether one was created, or ``None`` when the retry window is spent.
    """

    timer = pending.wake
    assert timer is not None
    attempts = await session_wake_attempts(app, pending.input_id)
    if not attempts:
        request: TaskCreate | None = _attempt_task(
            pending.session_id, pending.input_id, timer.deadline, 1, timer.deadline
        )
    elif attempt_is_live(attempts[-1], now=app._clock()):
        return False
    else:
        request = _successor(attempts[-1])
    if request is None:
        return None
    await app.create_task(request)
    return True


async def wake_retries_spent(task_store: TaskStore, wake_id: str, *, now: datetime) -> bool:
    """Whether a wake has no live attempt and its retry window is spent.

    Nothing continues it on its own any more: ``deliver_session_wake`` does.
    """

    attempts = await _load_attempts(task_store, wake_id, 1, _MAX_ATTEMPT_SCAN)
    last = attempts[-1] if attempts else None
    return last is not None and not attempt_is_live(last, now=now) and _successor(last) is None


def _early_waker(app: CayuApp, agent_name: str, tool_name: str | None):
    """The call's tool's ``may_wake_early``, from the registry alone."""

    return early_waker(app._get_registered_agent, agent_name, tool_name)


async def _wakes_early(app: CayuApp, pending: PendingUserInput, *, asleep: bool) -> bool:
    """Whether an early attempt may deliver now: its tool has the hook and, while the call
    still sleeps, says so again. The attempt's number alone never wakes a call."""

    waker = _early_waker(app, pending.agent_name, pending.tool_name)
    return waker is not None and (not asleep or await waker(dict(pending.arguments), app=app))


async def _early_attempts(app: CayuApp, wake_id: str) -> tuple[Task, ...]:
    """One wake's early attempts in order."""

    assert app.task_store is not None
    return await _load_attempts(app.task_store, wake_id, _EARLY + 1, 2 * _EARLY)


async def _ensure_early_attempt(app: CayuApp, pending: PendingUserInput, *, asleep: bool) -> bool:
    """Give a wake that may wake now, before its deadline, a live early attempt; return
    whether one was created. A sleeping call's tool is asked with the call's own stored
    arguments; a wake already closed was found due then and is not asked again."""

    timer = pending.wake
    assert timer is not None
    waker = _early_waker(app, pending.agent_name, pending.tool_name)
    if waker is None or app._clock() >= timer.deadline:
        return False
    # A live early attempt asks again when it runs; nothing more is read for it here.
    early = await _early_attempts(app, pending.input_id)
    if early and attempt_is_live(early[-1], now=app._clock()):
        return False
    if asleep:
        if not await waker(dict(pending.arguments), app=app):
            return False
    elif await _delivered(app, pending.session_id, pending.input_id):
        return False
    # The first is due since the call slept, so every reconciler builds the same one.
    first = (pending.session_id, pending.input_id, timer.deadline, _EARLY + 1, timer.resolved_at)
    request = _successor(early[-1]) if early else _attempt_task(*first, timer.deadline)
    if request is None:
        return False
    await app.create_task(request)
    return True


class _EarlyWakes:
    """The notices that may let a call wake early, and this app's one sweep for them.

    The app reports each notice it acknowledges or resolves. One some hook's tool waits
    on (``wakes_early_on``; any notice for a tool without it) starts a background sweep,
    or has the running one go again, and shutdown waits for it. A sweep is the early part
    of :func:`reconcile_session_wakes`, reading only calls of a tool with the hook.
    """

    def __init__(self) -> None:
        self.matches: list = []
        self.sweep: asyncio.Task[None] | None = None
        self.again = False

    def notice_changed(self, app: CayuApp, key: str) -> None:
        if not any(match(key) for match in self.matches):
            return
        if self.sweep is not None and not self.sweep.done():
            self.again = True
            return
        self.sweep = asyncio.get_running_loop().create_task(self._sweeps(app))

    def pending(self) -> set[asyncio.Future]:
        return set() if self.sweep is None or self.sweep.done() else {self.sweep}

    async def _sweeps(self, app: CayuApp) -> None:
        self.again = True
        while self.again:
            self.again = False
            try:
                await _wake_early_sleepers(app)
            except Exception as exc:
                # Reconciliation on the worker's cadence does it later.
                _logger.warning("Waking sessions early failed (%s).", type(exc).__name__)


async def _wake_early_sleepers(app: CayuApp, *, limit: int = 200) -> None:
    cursor: str | None = None
    while app.task_store is not None:
        query = PendingActionQuery(
            kind=PendingActionKind.WAKE,
            statuses=frozenset({SessionStatus.INTERRUPTED}),
            cursor=cursor,
            limit=min(limit, 200),
        )
        page = await app.session_store.query_pending_actions(query)
        for action in page.actions:
            if _early_waker(app, action.session.agent_name, action.tool_name) is None:
                continue
            try:
                session = await app.session_store.load(action.session.id)
                opened = (None, False) if session is None else await _open_wake(app, session)
                if opened[0] is not None:
                    await _ensure_early_attempt(app, opened[0], asleep=opened[1])
            except Exception as exc:
                _logger.warning(
                    "Could not wake %s early (%s).", action.session.id, type(exc).__name__
                )
        if not page.has_more or page.next_cursor is None:
            return
        cursor = page.next_cursor


async def reconcile_session_wakes(app: CayuApp, *, limit: int = 200) -> int:
    """Give every open wake a live attempt; return how many attempts were created.

    It covers a crash before the first attempt existed and an attempt that ended
    (failed, cancelled, or completed) while the session still sleeps, and gives a wake
    whose tool says it may wake before its deadline an early attempt. It reads
    bounded pages of sleeping sessions and is safe to repeat; a session it cannot
    reconcile is logged and skipped. It also stops a chain of subagent calls whose
    task ended after its subagent woke, when no attempt is left to stop it.
    ``run_task_worker`` calls it when it starts and on its expired-lease reclaim
    cadence.
    """

    if app.task_store is None:
        return 0
    created = 0
    spent: list[str] = []
    cursor: str | None = None
    while True:
        page = await app.session_store.query_pending_actions(
            PendingActionQuery(
                kind=PendingActionKind.WAKE,
                statuses=frozenset({SessionStatus.INTERRUPTED}),
                cursor=cursor,
                limit=min(limit, 200),
            )
        )
        for action in page.actions:
            try:
                session = await app.session_store.load(action.session.id)
                if session is None:
                    continue
                pending, asleep = await _open_wake(app, session)
                if pending is None:
                    continue
                ensured = await _ensure_wake_attempt(app, pending)
                if ensured is None:
                    spent.append(pending.input_id)
                elif ensured:
                    created += 1
                if await _ensure_early_attempt(app, pending, asleep=asleep):
                    created += 1
            except Exception as exc:
                # One damaged sleeping session must not stop the others or a worker.
                _logger.warning(
                    "Could not reconcile the wake of session %s (%s).",
                    action.session.id,
                    type(exc).__name__,
                )
        if not page.has_more or page.next_cursor is None:
            break
        cursor = page.next_cursor
    await _stop_chains_whose_task_ended(app, limit=limit)
    if spent:
        # One line per pass, naming the wakes to continue with deliver_session_wake.
        _logger.warning(
            "%d session wake(s) spent their retry window; continue them with "
            "deliver_session_wake: %s",
            len(spent),
            ", ".join(spent[:20]) + (" …" if len(spent) > 20 else ""),
        )
    return created


async def _stop_chains_whose_task_ended(app: CayuApp, *, limit: int) -> None:
    """Stop the calls of a chain whose task ended after its sleeping subagent woke.

    The wake's attempt stops such a chain when it runs. One that died after the
    subagent woke leaves no attempt behind, since the wake is no longer open, so the
    task's own call would wait on its ended subagents forever.
    """

    cursor: str | None = None
    while True:
        page = await app.session_store.query_pending_actions(
            PendingActionQuery(
                kind=PendingActionKind.DELEGATED_ACTION,
                statuses=frozenset({SessionStatus.INTERRUPTED}),
                cursor=cursor,
                limit=min(limit, 200),
            )
        )
        for action in page.actions:
            try:
                await _stop_chain_if_its_task_ended(app, action.session.id)
            except Exception as exc:
                _logger.warning(
                    "Could not stop the chain of session %s (%s).",
                    action.session.id,
                    type(exc).__name__,
                )
        if not page.has_more or page.next_cursor is None:
            return
        cursor = page.next_cursor


async def _stop_chain_if_its_task_ended(app: CayuApp, root_id: str) -> None:
    root = await app.session_store.load(root_id)
    if root is None or await _waiting_parent(app, root) is not None:
        return
    sleeping = await _sleeping_wait(app, root_id)
    if sleeping is None or sleeping[0] == root_id:
        return
    leaf, wake_id = sleeping
    attempts = await session_wake_attempts(app, wake_id)
    if await _outstanding_wake_id(app, leaf) is not None or (
        attempts and attempt_is_live(attempts[-1], now=app._clock())
    ):
        # Its due attempt stops it.
        return
    # Stops only a chain whose task ended.
    await _stop_ended_chain(app, leaf)


# Recorded on a wake attempt settled after the task it would continue ended.
WAKE_ATTEMPT_OF_ENDED_TASK_VALIDATOR_ID = "cayu.task-worker.wake-attempt-of-ended-task"
_WAKE_ATTEMPT_OF_ENDED_TASK_VALIDATOR_VERSION = "1"
# Tasks or subagents of a session read at a time.
_OWNER_PAGE_SIZE = 100
_LIVE_SESSION_STATUSES = frozenset(
    {SessionStatus.PENDING, SessionStatus.RUNNING, SessionStatus.INTERRUPTING}
)


async def settle_wake_attempts_of_ended_tasks(app: CayuApp, *, actor: ResolutionActor) -> int:
    """Cancel fenced wake attempts whose task ended; return how many this settled.

    A wake attempt whose worker was lost stays fenced like any started task. When the
    task that owns its session has ended (for example, it was cancelled after its
    worker died), the attempt could continue nothing: it acts only through a claim on
    that task, and the session is no longer running. So it is settled as cancelled,
    with the task's end and the session's run epoch as evidence. Only attempts whose
    fence is recorded and whose lease expired by the store's clock are read, and the
    store refuses a live one. A run on the reclaim cadence after expired-claim
    reclamation finds them, however long the attempt outlived its task.
    """

    from cayu.tasks import worker
    from cayu.tasks.abandoned import _list_fenced, has_cancellation_fence
    from cayu.tasks.queries import TaskOrder, TaskQuery
    from cayu.tasks.records import TaskClaimLost
    from cayu.tasks.terminalization import TaskTerminalizationConflict

    task_store = app.task_store
    if task_store is None:
        return 0
    fenced, _ = await _list_fenced(
        task_store,
        TaskQuery(
            type=SESSION_WAKE_TASK_TYPE,
            fenced_after_worker_loss=True,
            limit=100,
            order_by=TaskOrder.UPDATED_AT_ASC,
        ),
    )
    settled = 0
    for attempt in fenced:
        if not has_cancellation_fence(attempt):
            continue
        try:
            evidence_id = await _ended_owner_evidence(app, task_store, attempt)
            if evidence_id is None:
                continue
            await worker._reconcile_observed_abandoned_task_cancellation(
                task_store,
                attempt,
                validator_id=WAKE_ATTEMPT_OF_ENDED_TASK_VALIDATOR_ID,
                validator_version=_WAKE_ATTEMPT_OF_ENDED_TASK_VALIDATOR_VERSION,
                evidence_id=evidence_id,
                reconciled_by=actor,
            )
        except (TaskTerminalizationConflict, TaskClaimLost):
            continue
        except Exception as exc:
            # The next pass reads it again.
            _logger.warning(
                "Settling wake attempt %s of an ended task failed (%s); retrying later.",
                app.redact_json(attempt.id),
                type(exc).__name__,
            )
            continue
        settled += 1
        _logger.warning(
            "Settled wake attempt %s as cancelled: its worker stopped renewing its lease and "
            "the task it would continue has ended.",
            app.redact_json(attempt.id),
        )
    return settled


async def _ended_owner_evidence(app: CayuApp, task_store: TaskStore, attempt: Task) -> str | None:
    """Evidence that the task owning an attempt's session ended, or ``None``.

    Every task the attempt's session has must be terminal, and the session may be
    neither running nor part of a chain of foreground subagent calls.
    """

    from cayu.tasks.queries import TaskOrder, TaskQuery

    session_id = attempt.input.get("session_id")
    if type(session_id) is not str:
        return None
    session = await app.session_store.load(session_id)
    if (
        session is None
        or session.status in _LIVE_SESSION_STATUSES
        or await in_subagent_chain(app, session)
    ):
        return None
    offset = 0
    while True:
        owners = await task_store.list_tasks(
            TaskQuery(
                session_id=session.id,
                limit=_OWNER_PAGE_SIZE,
                offset=offset,
                order_by=TaskOrder.CREATED_AT_ASC,
            )
        )
        if any(owner.status not in TERMINAL_TASK_STATUSES for owner in owners):
            return None
        offset += len(owners)
        if len(owners) < _OWNER_PAGE_SIZE:
            break
    if offset == 0:
        return None
    return f"task-ended:{session.instance_id}:{session.run_epoch}"


async def in_subagent_chain(app: CayuApp, session: Session) -> bool:
    """Whether a session takes part in a live chain of foreground subagent calls.

    That is a foreground subagent that hasn't finished, a session whose foreground
    subagent call is still open, or one with a foreground subagent that hasn't
    finished. A subagent is finished as its parent's call judges it: it ended
    (completed, failed or interrupted) with nothing pending. Settling such a
    session's task after worker loss needs the whole chain to be quiescent, which is
    not established yet, so those tasks are left alone.
    """

    from cayu.runtime._foreground_child_wait import foreground_child_finished
    from cayu.sessions.queries import SessionOrder, SessionQuery

    store = app.session_store
    if _foreground_subagent(session) and not await foreground_child_finished(store, session):
        return True
    wait, _ = foreground_child_state_from_checkpoint(await store.load_checkpoint(session.id))
    if wait is not None and not await _call_closed(app, wait):
        return True
    offset = 0
    while True:
        children = (
            await store.list_sessions(
                SessionQuery(
                    parent_session_id=session.id,
                    limit=_OWNER_PAGE_SIZE,
                    offset=offset,
                    order_by=SessionOrder.CREATED_AT_ASC,
                )
            )
        ).sessions
        for child in children:
            if _foreground_subagent(child) and not await foreground_child_finished(store, child):
                return True
        offset += len(children)
        if len(children) < _OWNER_PAGE_SIZE:
            return False


def _foreground_subagent(session: Session) -> bool:
    subagent = session.metadata.get("subagent")
    return (
        session.parent_session_id is not None
        and type(subagent) is dict
        and subagent.get("mode") == "foreground"
    )


def _require_servable_pause(app: CayuApp, tool: Tool) -> None:
    """Refuse a pausing tool this application cannot serve, at registration."""

    if not tool_pauses_session(tool):
        return
    kind = getattr(tool, "pause_kind", "user_input")
    if kind == "user_input":
        return
    if kind != "wake" or not callable(getattr(tool, "plan_wake", None)):
        raise ValueError(
            f"Tool {tool.spec.name!r} declares an unsupported pause: a pausing tool "
            "is user input, or a wake with plan_wake(arguments, now=...)."
        )
    task_store = app.task_store
    if task_store is None or task_store.supports_task_scheduling is not True:
        raise ValueError(
            f"Tool {tool.spec.name!r} schedules a wake task; give the application a "
            "task store that supports task scheduling."
        )
    if not declares_parked_handoffs(task_store):
        raise ValueError(
            f"Tool {tool.spec.name!r} parks the task that owns a sleeping session; give "
            "the application a task store that declares bound and parked "
            "interrupted-task handoffs (supports_bound_interrupted_task_handoffs and "
            "supports_parked_interrupted_task_handoffs), as the built-in stores do."
        )
    app._uses_session_wakes = True
    if callable(getattr(tool, "may_wake_early", None)):
        app._early_wakes = app._early_wakes or _EarlyWakes()
        app._early_wakes.matches.append(getattr(tool, "wakes_early_on", lambda key: True))


async def _require_deletable(app: CayuApp, session_id: str) -> None:
    """Refuse to delete a sleeping session while the task that owns it still runs.

    That task owns the session itself, or the chain of subagent calls waiting on it.
    Deletion refuses any session whose task is still active; this only names the way
    out. A parked task has no worker, so cancelling it settles it at once.
    """

    if await _outstanding_wake_id(app, session_id) is None:
        return
    owner = await _wake_owner(app, session_id)
    if owner is not None:
        held_by = "" if owner.session_id == session_id else f" through session {owner.session_id}"
        raise ValueError(
            f"Session {session_id} is asleep in sleep_until inside task {owner.id}{held_by}, "
            "which is still running. Cancel the task first (a parked task is cancelled at "
            "once), then delete the session."
        )


async def _cancel_session_wake(app: CayuApp, session_id: str) -> None:
    """Cancel the pending attempts of a sleep an admitted interruption stops.

    It covers a wake asleep, still opening, or handed over after a failed
    attempt. A wake attempt that runs anyway finds the pause closed. A task that
    owns the session stays parked on the closed wake until
    :func:`reconcile_parked_handoffs` releases it.
    """

    wake_id = await _open_wake_id(app, session_id)
    if wake_id is not None:
        await _cancel_session_wake_attempts(app, wake_id)


async def _cancel_session_wake_attempts(app: CayuApp, wake_id: str) -> None:
    """Cancel one wake's unstarted attempts; the closed pause stays the authority."""

    early = await _early_attempts(app, wake_id) if app._early_wakes is not None else ()
    for task in (*await session_wake_attempts(app, wake_id), *early):
        if task.status is not TaskStatus.PENDING or task.schedule is None:
            continue
        try:
            await app.cancel_scheduled_task(
                TaskScheduleCancelRequest(
                    task_id=task.id,
                    operation_id=f"cancel-{task.id}",
                    expected_revision=task.schedule.revision,
                )
            )
        except Exception:
            # A late attempt finds the pause closed and does nothing, so a failed
            # cancellation only leaves a no-op task behind.
            _logger.warning("Could not cancel wake task %s.", task.id, exc_info=True)


async def reconcile_parked_handoffs(app: CayuApp, *, limit: int = 100) -> int:
    """Release parked tasks whose session no longer waits on that wait; return how many.

    A task stays parked on a wake that an interruption closed, including one that
    closed while its worker was still handing the task off, or that a woken round
    left for manual recovery. Each such handoff is claimed with the wait it names
    and handed off again for what the session waits on now, usually nothing, so the
    generic continuation can take it. A task parked on a subagent's wake whose
    subagent woke and ended gets a wake attempt again if none is live, which
    continues its parents. Bounded pages; safe to repeat. A task it cannot release
    is logged and skipped. ``run_task_worker`` calls it with
    :func:`reconcile_session_wakes`.
    """

    from cayu.tasks.worker import _session_parked_wait

    task_store = app.task_store
    if task_store is None:
        return 0
    released = 0
    after: str | None = None
    page_size = min(limit, 100)
    while True:
        page = await task_store.list_parked_interrupted_task_handoffs(after=after, limit=page_size)
        for receipt in page:
            request = receipt.request
            if request.parked is not None and not _evaluates(app, request.parked):
                # This process can't tell whether the session still waits on it.
                continue
            try:
                if await _session_parked_wait(app, request.session_id) == request.parked:
                    if request.parked is not None and request.parked.session_id is not None:
                        await _ensure_parent_attempt(app, request.parked)
                    continue
                if await release_parked_handoff(
                    app, receipt, lease_seconds=_CONTINUATION_LEASE_SECONDS
                ):
                    released += 1
            except Exception as exc:
                _logger.warning(
                    "Could not release the parked task %s (%s).",
                    request.task_id,
                    type(exc).__name__,
                )
        if len(page) < page_size:
            return released
        after = page[-1].request.task_id


def _evaluates(app: CayuApp, parked: TaskParkedWait) -> bool:
    """Whether this process can tell if a session still waits on a parked wait.

    A wake is followed only by an application that registered ``sleep_until``; an
    external wait is read from the session's own continuation index.
    """

    if parked.kind == "kept_run":
        return False  # Its session runs. Only who holds the run's files can tell more.
    return parked.kind == "external_wait" or app._uses_session_wakes


async def _ensure_parent_attempt(app: CayuApp, parked: TaskParkedWait) -> None:
    """Give a task parked on a subagent's wake an attempt once that subagent woke and ended.

    The attempt that continued the subagent can die before a call waiting above it
    continued. Once its claim expired and the task was parked again, and no attempt is
    live, a later attempt continues those calls under the task's claim.
    """

    assert parked.session_id is not None
    # The handoff is still parked on this wake, so a call above the subagent waits.
    subagent = await app.session_store.load(parked.session_id)
    if (
        subagent is None
        or not await _ended(app, subagent)
        or not await _delivered(app, parked.session_id, parked.wait_id)
    ):
        return
    attempts = await session_wake_attempts(app, parked.wait_id)
    if not attempts or attempt_is_live(attempts[-1], now=app._clock()):
        return
    successor = _successor(attempts[-1])
    if successor is None:
        _logger.warning(
            "The wake %s that continues a parked task spent its retry window; continue it "
            "with deliver_session_wake.",
            parked.wait_id,
        )
        return
    await app.create_task(successor)


async def _call_closed(app: CayuApp, wait: ForegroundChildWait) -> bool:
    """Whether the parent's call that waits on a subagent was stopped, closing its interaction."""

    closed = await app.session_store.query_events(
        EventQuery(
            session_id=wait.parent_effect.session_id,
            interaction_id=wait.parent_effect.interaction_id,
            event_types=(
                EventType.INTERACTION_COMPLETED,
                EventType.INTERACTION_FAILED,
                EventType.INTERACTION_INTERRUPTED,
            ),
            limit=1,
        )
    )
    return bool(closed)


async def _waiting_parent(
    app: CayuApp, session: Session
) -> tuple[Session, ForegroundChildWait] | None:
    """The parent whose call still waits on this foreground subagent, with that wait."""

    if session.parent_session_id is None:
        return None
    parent = await app.session_store.load(session.parent_session_id)
    if parent is None:
        return None
    wait, _ = foreground_child_state_from_checkpoint(
        await app.session_store.load_checkpoint(parent.id)
    )
    if wait is None or wait.child_session_id != session.id or await _call_closed(app, wait):
        return None
    return parent, wait


def _chain_too_deep() -> NoReturn:
    """Fail a wake closed: past the depth no sleep is admitted at, ownership is unknown."""

    raise RuntimeError(
        f"A chain of subagent calls deeper than {MAX_FOREGROUND_CHAIN_DEPTH} waits on a "
        "sleeping session; no wake continues it without its task's claim."
    )


async def _chain_above(app: CayuApp, session_id: str) -> list[Session] | None:
    """The sessions above this one whose foreground subagent calls hold it, bottom up.

    A crash between two hops can leave an ended subagent whose parent ended too while
    the call above that one still waits; the chain is followed across it. Every walk
    that decides who owns or stops a chain follows this one. ``None`` means the chain
    is deeper than the runtime follows: no sleep is admitted there, so only a wake's
    own paths treat that as an error.
    """

    above: list[Session] = []
    current = await app.session_store.load(session_id)
    for _ in range(MAX_FOREGROUND_CHAIN_DEPTH):
        if current is None or current.parent_session_id is None:
            break
        waiting = await _waiting_parent(app, current)
        if waiting is not None:
            current = waiting[0]
            above.append(current)
            continue
        parent = await app.session_store.load(current.parent_session_id)
        subagent = current.metadata.get("subagent")
        if (
            parent is None
            or type(subagent) is not dict
            or subagent.get("mode") != "foreground"
            or not await _ended(app, current)
            or not await _ended(app, parent)
        ):
            break
        current = parent
        above.append(current)
    else:
        return None
    return above


async def _chain_root(app: CayuApp, session_id: str) -> str | None:
    """The session at the top of the foreground subagent calls that wait on this one.

    ``None`` when the chain is deeper than the runtime follows.
    """

    above = await _chain_above(app, session_id)
    if above is None:
        return None
    return above[-1].id if above else session_id


async def _wake_owner(app: CayuApp, session_id: str) -> Task | None:
    """The running task that owns a sleeping session, or the chain of subagent calls it ends.

    A subagent belongs to its parent's task while that parent's call waits on it. A
    wake fails closed on a chain deeper than the runtime follows.
    """

    root = await _chain_root(app, session_id)
    if root is None:
        _chain_too_deep()
    return await owning_task(app, root)


async def _stop_ended_chain(app: CayuApp, session_id: str) -> bool:
    """Stop a subagent's sleep whose chain's task ended; return whether it did.

    As for a session the task owns itself, a wake never continues work without its
    task: every call still open in the chain, the top one included, and the sleep are
    stopped.
    """

    above = await _chain_above(app, session_id)
    if above is None:
        _chain_too_deep()
    if not above or app.task_store is None:
        return False
    root = above[-1]
    pending = pending_tool_round_from_checkpoint(await app.session_store.load_checkpoint(root.id))
    task = (
        None
        if pending is None or pending.task_id is None
        else await app.task_store.load_task(pending.task_id)
    )
    if task is None or task.status not in TERMINAL_TASK_STATUSES:
        return False
    # Every call still open in the chain stops, from the top down, before the sleep
    # does: a middle subagent has no task of its own to fence it from continuing, and
    # one that already ended has nothing left to stop.
    for session in reversed(above):
        if session.status not in {SessionStatus.COMPLETED, SessionStatus.FAILED}:
            await _stop_sleep(app, session.id)
    if await _open_wake_id(app, session_id) is not None:
        # A subagent that already woke and ended has no sleep left to stop.
        await _stop_sleep(app, session_id)
    return True


@contextmanager
def _holding_task_claim(task: Task) -> Iterator[None]:
    assert task.session_id is not None and task.worker_id is not None
    held = {
        **(_HELD_TASK_CLAIMS.get() or {}),
        task.session_id: (task.id, task.worker_id, task.interrupted_handoff_id),
    }
    token = _HELD_TASK_CLAIMS.set(held)
    try:
        yield
    finally:
        _HELD_TASK_CLAIMS.reset(token)


def _held_task_claim(session_id: str) -> tuple[str, str, str | None] | None:
    """The task, worker and handoff of a claim a wake holds for this session, if any."""

    return (_HELD_TASK_CLAIMS.get() or {}).get(session_id)


async def _leaves_parent_to_its_wake(app: CayuApp, child_session_id: str) -> bool:
    """Whether a subagent's ended run leaves its parent to the wake that owns their task.

    While the task that owns the chain is parked on a sleeping subagent's wake, or
    claimed by that wake's attempt, only an attempt holding that exact claim
    continues the chain; any other delivery leaves the parent to it. A task handed
    off for anything else, such as a person, continues as an ordinary delivery.
    """

    if not app._uses_session_wakes or app.task_store is None:
        return False
    child = await app.session_store.load(child_session_id)
    if child is None or child.parent_session_id is None:
        return False
    root = await _chain_root(app, child.parent_session_id)
    if root is None:
        # Deeper than any sleep is admitted: an ordinary delivery.
        return False
    owner = await owning_task(app, root)
    if owner is None:
        return False
    if _held_task_claim(root) == (owner.id, owner.worker_id, owner.interrupted_handoff_id):
        return False
    sleeping = await _sleeping_wait(app, root)
    if sleeping is None or sleeping[0] == root:
        return False
    leaf, wake_id = sleeping
    if owner.worker_id is not None:
        # Claimed: the wake's attempt holds it, alive or not, or someone else does.
        return owner.worker_id.endswith(continuation_suffix(wake_id))
    receipt = (
        None
        if owner.interrupted_handoff_id is None
        else await app.task_store.load_interrupted_task_handoff_receipt(
            owner.id, owner.interrupted_handoff_id
        )
    )
    return receipt is not None and receipt.request.parked == TaskParkedWait(
        kind="session_wake", wait_id=wake_id, session_id=leaf
    )


async def _ended(app: CayuApp, session: Session) -> bool:
    """Whether a subagent's run ended rather than paused on something of its own."""

    if session.status in {SessionStatus.COMPLETED, SessionStatus.FAILED}:
        return True
    if session.status is not SessionStatus.INTERRUPTED:
        return False
    page = await app.session_store.query_pending_actions(
        PendingActionQuery(session_id=session.id, limit=1)
    )
    return not page.actions


async def _ended_chain_wake(app: CayuApp, session: Session) -> tuple[str, str] | None:
    """The woken subagent wake an ended subagent last waited on, down its own chain.

    A parent still waiting on an ended subagent waits for that wake's attempt chain to
    continue it, after a crash between the hops.
    """

    for _ in range(MAX_FOREGROUND_CHAIN_DEPTH):
        records = await app.session_store.query_events(
            EventQuery(
                session_id=session.id,
                event_types=(
                    EventType.SESSION_INTERRUPTED,
                    EventType.SESSION_DELEGATED_ACTION_UPDATED,
                ),
                order_by=EventOrder.SEQUENCE_DESC,
                limit=1,
            )
        )
        payload = records[0].event.payload if records else {}
        child_id, kind, action_id = (
            payload.get("child_session_id"),
            payload.get("action_kind"),
            payload.get("action_id"),
        )
        if (
            payload.get("interruption_type") != "waiting_on_child_action"
            or type(child_id) is not str
            or type(action_id) is not str
        ):
            return None
        if kind == "wake":
            return (child_id, action_id) if await _delivered(app, child_id, action_id) else None
        child = await app.session_store.load(child_id)
        if kind != "delegated_action" or child is None or not await _ended(app, child):
            return None
        session = child
    return None


async def _sleeping_wait(app: CayuApp, session_id: str) -> tuple[str, str] | None:
    """The session and wake a session waits on, or ``None`` when it waits on no timer.

    That is its own open wake, or the wake of the foreground subagent its call waits
    on, followed down a chain of subagents. The parent's own wait names the wake, so it
    keeps waiting on it until its call continues, even after the subagent woke, and
    a parent still waiting on a subagent that already ended keeps waiting on the wake
    that subagent's chain woke from. It waits on no timer once its call was stopped or
    the subagent's sleep was stopped before it woke. A wake whose woken round stopped
    on a tool a person must settle waits on that person.
    """

    for _ in range(MAX_FOREGROUND_CHAIN_DEPTH):
        wake_id = await _outstanding_wake_id(app, session_id)
        if wake_id is None:
            wait, _ = foreground_child_state_from_checkpoint(
                await app.session_store.load_checkpoint(session_id)
            )
            if wait is None or await _call_closed(app, wait):
                return None
            if wait.child_action_kind == "delegated_action":
                child = await app.session_store.load(wait.child_session_id)
                if child is not None and await _ended(app, child):
                    return await _ended_chain_wake(app, child)
                session_id = wait.child_session_id
                continue
            if wait.child_action_kind != "wake":
                return None
            session_id, wake_id = wait.child_session_id, wait.child_action_id
            current = await _outstanding_wake_id(app, session_id)
            if current is not None:
                # The subagent sleeps again under a newer wake than the one its parent
                # recorded, when its parent's reference was not refreshed yet.
                wake_id = current
            elif not await _delivered(app, session_id, wake_id):
                # The subagent's sleep was stopped before it woke.
                return None
            else:
                child = await app.session_store.load(session_id)
                if child is not None and not await _ended(app, child):
                    # It woke and now waits on something else: follow what it waits on.
                    continue
        if await _needs_manual_recovery(app, session_id, wake_id):
            return None
        return session_id, wake_id
    # Deeper than any sleep is admitted, so nothing below waits on a timer.
    return None


async def _subagent_may_sleep(app: CayuApp, session: Session) -> bool:
    """Whether a subagent's sleep could be continued with the authority above it.

    The calls that wait on a foreground subagent hold its sleep. When a task owns
    the top of that chain, only a worker's claim can be handed off parked and
    continued by the wake, and only outside an approval or answer still being
    carried out, whose own continuation keeps the authority it was resolved with.
    """

    from cayu.runtime._foreground_child_continuation import has_unsettled_parent_spawn

    top: Session = session
    gated = False
    for _ in range(MAX_FOREGROUND_CHAIN_DEPTH):
        subagent = top.metadata.get("subagent")
        if (
            top.parent_session_id is None
            or type(subagent) is not dict
            or subagent.get("mode") != "foreground"
        ):
            break
        parent = await app.session_store.load(top.parent_session_id)
        if parent is None or not await has_unsettled_parent_spawn(
            top, parent, store=app.session_store
        ):
            # A stopped parent took nothing more from this subagent. What it does since
            # then, and the task it does it under, hold nothing here.
            break
        checkpoint = await app.session_store.load_checkpoint(parent.id) or {}
        gated = gated or any(
            checkpoint.get(key) is not None
            for key in ("pending_tool_approval", PENDING_USER_INPUT_CHECKPOINT_KEY)
        )
        top = parent
    else:
        # Deeper than the runtime follows a chain: nothing could vouch for its sleep.
        return False
    owner = None if top is session else await owning_task(app, top.id)
    return owner is None or (owner.worker_id is not None and not gated)


async def _outstanding_wake_id(app: CayuApp, session_id: str) -> str | None:
    """A session's open wake that has not delivered its timer result yet.

    A woken round keeps its accepted wake until the round closes, also while a
    subagent it ran waits on something else; that wake is no longer a timer.
    """

    wake_id = await _open_wake_id(app, session_id)
    if wake_id is None or await _delivered(app, session_id, wake_id):
        return None
    return wake_id


async def _open_wake_id(app: CayuApp, session_id: str) -> str | None:
    """Name the wake a session's checkpoint holds, asleep or handed over."""

    checkpoint = await app.session_store.load_checkpoint(session_id)
    if checkpoint is None:
        return None
    wake = checkpoint.get("pending_wake")
    pending = (
        wake.get("continuation") if type(wake) is dict else checkpoint.get("pending_user_input")
    )
    if type(pending) is not dict or type(pending.get("wake")) is not dict:
        return None
    wake_id = pending.get("input_id")
    return wake_id if type(wake_id) is str else None
