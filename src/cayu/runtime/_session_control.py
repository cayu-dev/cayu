from __future__ import annotations

import asyncio
import contextlib
import time
import weakref
from collections import Counter, deque
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from cayu._owner_cancellation import (
    _StopCancel,
    clear_run_stop_cancels,
    note_run_stop_cancel,
)
from cayu._task_wait import note_consumed_cancellation
from cayu._validation import copy_json_value, require_clean_nonblank
from cayu.events import Event, EventType, copy_event
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime._session_drives import note_driven_run
from cayu.runtime._session_execution_presence import SessionExecutionPresence
from cayu.sessions._terminal_evidence import (
    INTERRUPTION_REASON_PRODUCER_COMPLETED,
    INTERRUPTION_REASON_TASK_CANCELLED,
    interruption_request_id_from_payload,
)
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.execution import SessionExecutionConfig
from cayu.sessions.records import SessionStatus
from cayu.sessions.store import SessionStore
from cayu.tasks.handler_cancellation import (
    TaskCancellationRequested,
    _enclosing_task_cancelled,
    refuse_model_call_after_task_cancellation,
)

INTERRUPT_REQUESTED_SESSION_STATUSES = {
    SessionStatus.INTERRUPTING,
    SessionStatus.INTERRUPTED,
}
INTERRUPTED_EVENT_WAIT_ATTEMPTS = 10
INTERRUPTED_EVENT_WAIT_INTERVAL_S = 0.01
ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS = 600
ACTIVE_INTERRUPTED_EVENT_WAIT_INTERVAL_S = 0.01
STREAM_INTERRUPT_POLL_INTERVAL_S = 0.05

UsageTrackerT = TypeVar("UsageTrackerT")


class SessionInterruptedByRequest(Exception):
    """Cooperative control-flow signal for a durable session interruption."""

    #: Published when no recorded interruption request gives a cause of its own.
    reason: str | None = None

    def __init__(self, session_id: str) -> None:
        self.session_id = require_clean_nonblank(session_id, "session_id")
        super().__init__(f"Session interrupted: {self.session_id}")


class ProducerCompletedWithQueuedMessages(SessionInterruptedByRequest):
    """A producer's completed turn cannot consume the messages still queued behind it."""

    reason = INTERRUPTION_REASON_PRODUCER_COMPLETED


class TaskStoppedBeforeModelCall(SessionInterruptedByRequest):
    """The task whose handler owns this run was asked to stop before its next model call."""

    def __init__(self, session_id: str) -> None:
        super().__init__(session_id)
        if _enclosing_task_cancelled():
            self.reason = INTERRUPTION_REASON_TASK_CANCELLED


async def interrupt_run_of_stopped_task(session_id: str) -> None:
    """End the run before a model call that its task's cancellation refuses."""

    try:
        await refuse_model_call_after_task_cancellation()
    except TaskCancellationRequested:
        raise TaskStoppedBeforeModelCall(session_id) from None


@dataclass(eq=False)
class ForwardedStream:
    """A session's open event stream, between its run and its consumer."""

    # The session's run, or an approved call, runs in this stream and in none nested in it.
    carries_run: bool = False
    # The run that registered inside this stream.
    run: ActiveSessionRun[Any] | None = None
    # The task that is running the stream now; none while its consumer has an event.
    advanced_by: asyncio.Task[Any] | None = None
    # The incarnation and epoch of the run it was admitted for, once that is known.
    run_identity: tuple[str, int] | None = None
    # The runs whose stop was found stored; None for one that its reader did not name.
    stopped_runs: set[tuple[str, int] | None] = field(default_factory=set)
    # The run has published its stop, or has ended.
    released: bool = False
    # What the consumer gets next: each of the run's events with those queued behind it, and
    # whether a run was registered to take what the consumer emits.
    waiting: deque[tuple[deque[Event], bool]] = field(default_factory=deque)
    taken_ids: set[str] = field(default_factory=set)
    # What the consumer emits on receiving a held event, when its run may have ended.
    emitted: deque[Event] | None = None

    @property
    def stopping(self) -> bool:
        """A stop of its run is stored: the run must end by publishing it."""

        return bool(self.stopped_runs)

    def note_stop(self, run_identity: tuple[str, int] | None) -> None:
        if run_identity is None or self.run_identity in (None, run_identity):
            self.stopped_runs.add(run_identity)

    def name_run(self, run_identity: tuple[str, int]) -> None:
        """Say which run this is, and forget what was noted of another run's stop."""

        self.run_identity = run_identity
        self.stopped_runs &= {None, run_identity}


@dataclass(eq=False)
class RequestedStop:
    """A stop that this application was asked for, until its caller has the answer."""

    session_id: str
    stored: bool = False
    # Its publication has begun, so there is nothing left to cancel for it.
    taken_up: bool = False


@dataclass(eq=False)
class SavingFiles:
    """A continuation that saves the files of the session's last turn before it begins."""

    task: asyncio.Task[Any]
    stopped: bool = False


@dataclass
class ActiveSessionRun(Generic[UsageTrackerT]):
    """The process-local owner and turn state for one active session run."""

    runtime_task: asyncio.Task[Any]
    task_id: str | None
    task_started: bool
    task_finished: bool
    structured_output_pending: bool = False
    turn_registered_agent: runtime_records.RegisteredAgentState | None = None
    turn_environment_name: str | None = None
    turn_started_at: float | None = None
    turn_usage_tracker: UsageTrackerT | None = None
    # The incarnation and run epoch this run executes, once admitted.
    run_identity: tuple[str, int] | None = None
    turn_completed_event: Event | None = None
    turn_completed_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    out_of_band_events: asyncio.Queue[Event] = field(default_factory=asyncio.Queue)


@dataclass
class TerminalFinalizationClaimHandoff:
    """Process-local authority joining one interrupt owner to its live run."""

    session_instance_id: str
    run_epoch: int
    interruption_request_id: str
    expected_interrupt_payload: dict[str, Any]
    claim_id: str
    eligible_tasks: frozenset[asyncio.Task[Any]]
    heartbeat_stop: asyncio.Event
    heartbeat_task: asyncio.Task[None]
    claimed_by: asyncio.Task[Any] | None = None
    heartbeat_failure: BaseException | None = None


def clear_current_task_cancellation() -> None:
    """Consume in-process stop cancellation after durable interruption ownership is proven."""

    current_task = asyncio.current_task()
    if current_task is None:
        return
    clear_run_stop_cancels(current_task)
    note_consumed_cancellation()


async def _close_async_iterator(iterator: AsyncIterator[Any]) -> None:
    close = getattr(iterator, "aclose", None)
    if close is not None:
        await close()


class StreamInterruptPoll:
    """Bound durable status reads while a provider response streams deltas."""

    def __init__(
        self,
        control: SessionControl[Any],
        *,
        session_id: str,
    ) -> None:
        self._control = control
        self._session_id = session_id
        self._last_poll = time.monotonic()

    async def raise_if_interrupted(self) -> None:
        now = time.monotonic()
        if (
            not self._control.interrupt_signalled(self._session_id)
            and now - self._last_poll < STREAM_INTERRUPT_POLL_INTERVAL_S
        ):
            return
        self._last_poll = now
        await self._control.raise_if_interrupted(self._session_id)


# Every application's session control in this process, so recovery in one
# application can tell whether another one here is still running a session.
_PROCESS_SESSION_CONTROLS: weakref.WeakSet[SessionControl[Any]] = weakref.WeakSet()


def process_has_active_session(
    session_id: str, *, exclude_current_control_task: bool = False
) -> bool:
    """Whether any application in this process is still running ``session_id``."""

    return any(
        control.has_active_tasks(
            session_id, exclude_current_control_task=exclude_current_control_task
        )
        for control in tuple(_PROCESS_SESSION_CONTROLS)
    )


class SessionControl(Generic[UsageTrackerT]):
    """Own process-local session runs and durable interruption observation.

    Durable lifecycle state remains in ``SessionStore``. This component owns
    only the process-local coordination needed to cancel a live owner, bound
    provider-stream polling, route out-of-band events, and observe the durable
    terminal interruption event.
    """

    def __init__(
        self, *, session_store: SessionStore, execution_config: SessionExecutionConfig | None = None
    ) -> None:
        self._session_store = session_store
        _PROCESS_SESSION_CONTROLS.add(self)
        self.execution_presence = SessionExecutionPresence(
            session_store, execution_config or SessionExecutionConfig()
        )
        self._active_runs: dict[str, dict[asyncio.Task[Any], ActiveSessionRun[UsageTrackerT]]] = {}
        self._active_control_tasks: dict[str, set[asyncio.Task[Any]]] = {}
        self._saving_files: dict[str, list[SavingFiles]] = {}
        # Outermost first: a resolver's stream carries the one of the run it continues.
        self._forwarded_streams: dict[str, list[ForwardedStream]] = {}
        # Per task, how many: it may start one with the stream of an earlier one still open.
        self._sessions_emitting_interrupted: dict[str, Counter[asyncio.Task[Any] | None]] = {}
        self._sessions_requesting_interruption: set[str] = set()
        # By request id, from before the stop's store write.
        self._requested_stops: dict[str, RequestedStop] = {}
        self._cancelling_for: RequestedStop | None = None
        self._stop_cancel_tokens: dict[tuple[str, asyncio.Task[Any]], list[_StopCancel]] = {}
        self._interrupt_signals: dict[str, asyncio.Event] = {}
        self._terminal_finalization_claim_handoffs: dict[str, TerminalFinalizationClaimHandoff] = {}
        # Heartbeats of handoffs no task accepted, stopped but possibly still
        # renewing: no interrupter reclaims them, so shutdown waits for them.
        self._stopped_handoff_heartbeats: set[asyncio.Task[None]] = set()

    def stream_interrupt_poll(self, session_id: str) -> StreamInterruptPoll:
        return StreamInterruptPoll(self, session_id=session_id)

    async def _durable_status(self, session_id: str) -> SessionStatus:
        # The runtime checks this several times per model step and tool call,
        # so it reads the bounded state row rather than the whole session.
        state = await self._session_store.load_state(session_id)
        if state is None:
            raise KeyError(f"Session not found: {session_id}")
        self.note_stored_status(session_id, state.status)
        return state.status

    def note_stored_status(
        self,
        session_id: str,
        status: SessionStatus,
        *,
        run_identity: tuple[str, int] | None = None,
    ) -> None:
        """Hold the run's events if ``status``, as just read from the store, is a stop's.

        Another process may have made the stop, so nothing here marked the stream yet.
        Whoever reads the status itself, and then cancels the run or waits for it, reports
        it here first: the run can still emit an event before its own next check. It names
        the run it read, because a slow read can return once that run is over and the
        session's next one is under way. A run's own check cannot outlive the run.
        """

        if status is SessionStatus.INTERRUPTING:
            self.hold_events_until_stopped(session_id, run_identity=run_identity)

    async def raise_if_interrupted(self, session_id: str) -> None:
        if await self._durable_status(session_id) in INTERRUPT_REQUESTED_SESSION_STATUSES:
            raise SessionInterruptedByRequest(session_id)

    async def interrupt_requested(self, session_id: str) -> bool:
        return await self._durable_status(session_id) in INTERRUPT_REQUESTED_SESSION_STATUSES

    async def is_interrupting(self, session_id: str) -> bool:
        return await self._durable_status(session_id) == SessionStatus.INTERRUPTING

    def signal_interrupt(self, session_id: str) -> None:
        """Wake throttled polling after the durable interrupt is persisted."""

        self._interrupt_signals.setdefault(session_id, asyncio.Event()).set()

    def interrupt_signalled(self, session_id: str) -> bool:
        signal = self._interrupt_signals.get(session_id)
        return signal is not None and signal.is_set()

    def discard_interrupt_signal(self, session_id: str) -> None:
        self._interrupt_signals.pop(session_id, None)

    async def latest_interrupted_event(
        self,
        session_id: str,
        *,
        interruption_request_id: str | None = None,
    ) -> Event | None:
        records = await self._session_store.query_events(
            EventQuery(
                session_id=session_id,
                event_type=EventType.SESSION_INTERRUPTED,
                order_by=EventOrder.SEQUENCE_DESC,
                limit=1,
            )
        )
        if records:
            event = records[0].event
            if (
                interruption_request_id is None
                or interruption_request_id_from_payload(event.payload) == interruption_request_id
            ):
                return event.model_copy(deep=True)
        if await self._session_store.load(session_id) is None:
            raise KeyError(f"Session not found: {session_id}")
        return None

    async def wait_for_interrupted_event(
        self,
        session_id: str,
        *,
        interruption_request_id: str | None = None,
        only_writer: Callable[[], Awaitable[bool]] | None = None,
    ) -> Event | None:
        """Look for the event until whoever set the status can be expected to have written it.

        ``only_writer`` is asked once, after the first look: when nobody else can be writing
        the event, there is nothing to wait for.
        """

        for attempt in range(INTERRUPTED_EVENT_WAIT_ATTEMPTS):
            existing_event = await self.latest_interrupted_event(
                session_id,
                interruption_request_id=interruption_request_id,
            )
            if existing_event is not None:
                return existing_event

            session = await self._session_store.load(session_id)
            if session is None:
                raise KeyError(f"Session not found: {session_id}")
            if session.status != SessionStatus.INTERRUPTED:
                return None
            if attempt == 0 and only_writer is not None and await only_writer():
                return None
            if attempt < INTERRUPTED_EVENT_WAIT_ATTEMPTS - 1:
                await asyncio.sleep(INTERRUPTED_EVENT_WAIT_INTERVAL_S)
        return None

    async def wait_for_active_interrupted_event(
        self,
        session_id: str,
        *,
        interruption_request_id: str | None = None,
    ) -> Event | None:
        for attempt in range(ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS):
            existing_event = await self.latest_interrupted_event(
                session_id,
                interruption_request_id=interruption_request_id,
            )
            if existing_event is not None:
                return existing_event
            if (
                not self.has_active_tasks(session_id)
                and not self.is_emitting_interrupted(session_id)
                and not self.is_interruption_request_active(session_id)
            ):
                return None
            if attempt < ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS - 1:
                await asyncio.sleep(ACTIVE_INTERRUPTED_EVENT_WAIT_INTERVAL_S)
        return None

    def register_active_task(
        self,
        session_id: str,
        task: asyncio.Task[Any],
        *,
        task_id: str | None,
        task_started: bool,
        task_finished: bool,
        turn_registered_agent: runtime_records.RegisteredAgentState | None = None,
        turn_environment_name: str | None = None,
        turn_started_at: float | None = None,
        turn_usage_tracker: UsageTrackerT | None = None,
        run_identity: tuple[str, int] | None = None,
    ) -> ActiveSessionRun[UsageTrackerT]:
        session_id = require_clean_nonblank(session_id, "session_id")
        active_run = ActiveSessionRun(
            runtime_task=task,
            task_id=task_id,
            task_started=task_started,
            task_finished=task_finished,
            turn_registered_agent=turn_registered_agent,
            turn_environment_name=turn_environment_name,
            turn_started_at=turn_started_at,
            turn_usage_tracker=turn_usage_tracker,
            run_identity=run_identity,
        )
        self._active_runs.setdefault(session_id, {})[task] = active_run
        streams = self._forwarded_streams.get(session_id, ())
        advanced = [forwarded for forwarded in streams if forwarded.advanced_by is task]
        for forwarded in advanced:
            forwarded.carries_run = forwarded is advanced[-1]
            forwarded.run = active_run if forwarded.carries_run else None
            if run_identity is not None:
                forwarded.name_run(run_identity)
        if run_identity is not None:
            note_driven_run(session_id, run_identity, task)
        if self._session_store.supports_session_execution:
            self.execution_presence.bind(session_id)
        return active_run

    def note_admitted_run(self, session_id: str, run_identity: tuple[str, int]) -> None:
        """Name the run that the current task was just admitted to continue the session with.

        An approved call works in its stream before any run registers there. Until this,
        a late read of the session's previous run can mark the stream as stopping.
        """

        task = asyncio.current_task()
        for forwarded in self._forwarded_streams.get(session_id, ()):
            if forwarded.advanced_by is task:
                forwarded.name_run(run_identity)
        note_driven_run(session_id, run_identity, task)

    def unregister_active_task(
        self,
        session_id: str,
        task: asyncio.Task[Any],
        *,
        only: ActiveSessionRun[Any] | None = None,
    ) -> None:
        """Remove what ``task`` runs; with ``only``, unless it has begun another run since."""

        active_runs = self._active_runs.get(session_id)
        if active_runs is None or (only is not None and active_runs.get(task) is not only):
            return
        active_runs.pop(task, None)
        if not active_runs:
            self._active_runs.pop(session_id, None)
            self.execution_presence.discard_unused_progress(session_id)
        if task not in self._active_control_tasks.get(session_id, ()):
            for token in self._stop_cancel_tokens.pop((session_id, task), ()):
                clear_run_stop_cancels(task, token=token)

    def active_session_count(self) -> int:
        """How many sessions have a run in progress in this process."""

        return len(self._active_runs)

    def active_session_ids(self) -> tuple[str, ...]:
        """The sessions that have a run in progress in this process."""

        return tuple(self._active_runs)

    def active_runs(self, session_id: str) -> tuple[ActiveSessionRun[UsageTrackerT], ...]:
        return tuple(self._active_runs.get(session_id, {}).values())

    def register_active_control_task(self, session_id: str, task: asyncio.Task[Any]) -> None:
        """Register cancellable ownership that carries no run or event-delivery state."""
        session_id = require_clean_nonblank(session_id, "session_id")
        self._active_control_tasks.setdefault(session_id, set()).add(task)

    @contextlib.contextmanager
    def active_control_ownership(self, session_id: str) -> Iterator[None]:
        """Retain a control stream's task through its finalizers, including nesting."""
        session_id = require_clean_nonblank(session_id, "session_id")
        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("Control ownership requires a current task.")
        already_owned = task in self._active_control_tasks.get(session_id, ())
        if not already_owned:
            self.register_active_control_task(session_id, task)
        try:
            yield
        finally:
            if not already_owned:
                self.unregister_active_control_task(session_id, task)

    @contextlib.contextmanager
    def saving_files(self, session_id: str) -> Iterator[SavingFiles]:
        """Let a stop of the session reach a continuation that isn't a run of it yet."""

        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("Saving a session's files requires a current task.")
        saving = SavingFiles(task)
        self._saving_files.setdefault(session_id, []).append(saving)
        try:
            yield saving
        finally:
            others = self._saving_files[session_id]
            others.remove(saving)
            if not others:
                del self._saving_files[session_id]

    async def stop_saving_files(self, session_id: str) -> None:
        """End the continuations that still save files, so that none of them begins its turn."""

        current = asyncio.current_task()
        saving = [one for one in self._saving_files.get(session_id, ()) if one.task is not current]
        for one in saving:
            if not one.stopped:
                one.stopped = True
                one.task.cancel()
        for _ in range(ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS):
            if not any(one in self._saving_files.get(session_id, ()) for one in saving):
                return
            await asyncio.sleep(ACTIVE_INTERRUPTED_EVENT_WAIT_INTERVAL_S)

    def stopped_handoff_heartbeats(self) -> set[asyncio.Future[Any]]:
        """Heartbeats of unaccepted terminal-finalization handoffs still renewing."""

        return set(self._stopped_handoff_heartbeats)

    def unregister_active_control_task(self, session_id: str, task: asyncio.Task[Any]) -> None:
        control_tasks = self._active_control_tasks.get(session_id)
        if control_tasks is None:
            return
        control_tasks.discard(task)
        if not control_tasks:
            self._active_control_tasks.pop(session_id, None)
        if task not in self._active_runs.get(session_id, ()):
            for token in self._stop_cancel_tokens.pop((session_id, task), ()):
                clear_run_stop_cancels(task, token=token)

    def has_active_run(self, session_id: str) -> bool:
        """Whether a run of ``session_id`` is in progress in this process."""

        return any(
            not active_run.runtime_task.done() for active_run in self.active_runs(session_id)
        )

    def active_run_identity(self, session_id: str) -> tuple[str, int] | None:
        """The incarnation and run epoch of ``session_id``'s run in progress here, if known.

        None when no admitted run is in progress, or when its runs here disagree.
        A run not admitted yet (a recovery claim, say) names none.
        """

        identities = {
            active_run.run_identity
            for active_run in self.active_runs(session_id)
            if not active_run.runtime_task.done() and active_run.run_identity is not None
        }
        if len(identities) != 1:
            return None
        return identities.pop()

    def has_active_tasks(
        self, session_id: str, *, exclude_current_control_task: bool = False
    ) -> bool:
        current = asyncio.current_task() if exclude_current_control_task else None
        return self.has_active_run(session_id) or any(
            task is not current and not task.done()
            for task in self._active_control_tasks.get(session_id, ())
        )

    def _interrupt_targets(self, session_id: str) -> frozenset[asyncio.Task[Any]]:
        current_task = asyncio.current_task()
        run_tasks = {
            active_run.runtime_task
            for active_run in self.active_runs(session_id)
            if active_run.runtime_task is not current_task and not active_run.runtime_task.done()
        }
        if run_tasks:
            return frozenset(run_tasks)
        return frozenset(
            task
            for task in self._active_control_tasks.get(session_id, ())
            if task is not current_task and not task.done()
        )

    def register_terminal_finalization_claim_handoff(
        self,
        session_id: str,
        *,
        session_instance_id: str,
        run_epoch: int,
        interruption_request_id: str,
        expected_interrupt_payload: dict[str, Any],
        claim_id: str,
        heartbeat_stop: asyncio.Event,
        heartbeat_task: asyncio.Task[None],
    ) -> bool:
        """Bind an exact durable claim to the tasks about to receive interruption."""

        session_id = require_clean_nonblank(session_id, "session_id")
        targets = self._interrupt_targets(session_id)
        if not targets:
            return False
        existing = self._terminal_finalization_claim_handoffs.get(session_id)
        if existing is not None and existing.claim_id != claim_id:
            raise RuntimeError("A different terminal finalization handoff is already active.")
        handoff = TerminalFinalizationClaimHandoff(
            session_instance_id=require_clean_nonblank(
                session_instance_id,
                "session_instance_id",
            ),
            run_epoch=run_epoch,
            interruption_request_id=require_clean_nonblank(
                interruption_request_id,
                "interruption_request_id",
            ),
            expected_interrupt_payload=copy_json_value(
                expected_interrupt_payload,
                "expected_interrupt_payload",
            ),
            claim_id=require_clean_nonblank(claim_id, "claim_id"),
            eligible_tasks=targets,
            heartbeat_stop=heartbeat_stop,
            heartbeat_task=heartbeat_task,
        )
        self._terminal_finalization_claim_handoffs[session_id] = handoff

        def observe_heartbeat(completed: asyncio.Task[None]) -> None:
            try:
                completed.result()
            except asyncio.CancelledError:
                return
            except BaseException as failure:
                handoff.heartbeat_failure = failure

        heartbeat_task.add_done_callback(observe_heartbeat)

        def stop_unaccepted_handoff(_completed: asyncio.Task[Any]) -> None:
            current = self._terminal_finalization_claim_handoffs.get(session_id)
            if (
                current is handoff
                and current.claimed_by is None
                and all(target.done() for target in current.eligible_tasks)
            ):
                # The durable claim remains available for expiry-based recovery,
                # but a process-local handoff with no receiving task must never
                # renew it forever.
                self._terminal_finalization_claim_handoffs.pop(session_id, None)
                current.heartbeat_stop.set()
                heartbeat = current.heartbeat_task
                if not heartbeat.done():
                    self._stopped_handoff_heartbeats.add(heartbeat)
                    heartbeat.add_done_callback(self._stopped_handoff_heartbeats.discard)

        for target in targets:
            target.add_done_callback(stop_unaccepted_handoff)
        return True

    def take_terminal_finalization_claim_handoff(
        self,
        session_id: str,
        *,
        task: asyncio.Task[Any],
        session_instance_id: str,
        run_epoch: int,
        transferred_from: asyncio.Task[Any] | None = None,
    ) -> TerminalFinalizationClaimHandoff | None:
        """Return only the exact claim handed to this interrupted live task."""

        handoff = self._terminal_finalization_claim_handoffs.get(session_id)
        if handoff is None:
            return None
        if (
            (task not in handoff.eligible_tasks and transferred_from not in handoff.eligible_tasks)
            or (transferred_from is not None and transferred_from.done())
            or handoff.session_instance_id != session_instance_id
            or handoff.run_epoch != run_epoch
            or handoff.claimed_by not in {None, task}
        ):
            return None
        # Even a failed keeper must transfer its cleanup owner. The receiving
        # task observes the completed heartbeat before its first store access,
        # then releases only this exact claim in its finalizer.
        handoff.claimed_by = task
        return handoff

    def reclaim_unaccepted_terminal_finalization_claim_handoff(
        self,
        session_id: str,
        *,
        claim_id: str,
    ) -> asyncio.Task[None] | None:
        """Stop one handoff after every eligible receiver has exited."""

        handoff = self._terminal_finalization_claim_handoffs.get(session_id)
        if handoff is None or handoff.claim_id != claim_id or handoff.claimed_by is not None:
            return None
        self._terminal_finalization_claim_handoffs.pop(session_id, None)
        handoff.heartbeat_stop.set()
        return handoff.heartbeat_task

    def end_terminal_finalization_claim_handoff(
        self,
        session_id: str,
        *,
        claim_id: str,
        task: asyncio.Task[Any] | None = None,
    ) -> asyncio.Task[None] | None:
        """Stop and detach one exact process-local claim heartbeat owner."""

        handoff = self._terminal_finalization_claim_handoffs.get(session_id)
        if (
            handoff is None
            or handoff.claim_id != claim_id
            or (task is not None and handoff.claimed_by not in {None, task})
        ):
            return None
        self._terminal_finalization_claim_handoffs.pop(session_id, None)
        handoff.heartbeat_stop.set()
        return handoff.heartbeat_task

    def hold_events_until_stopped(
        self, session_id: str, *, run_identity: tuple[str, int] | None = None
    ) -> None:
        """Deliver the run's next events only after its stored stop is published.

        Another caller's stream may be open too, while its request is checked. It
        carries no run, so it is not held. Nor is one whose run is known not to be
        ``run_identity``, if that is given.
        """

        for forwarded in self._forwarded_streams.get(session_id, ()):
            if forwarded.carries_run:
                forwarded.note_stop(run_identity)
        for stop in self._requested_stops.values():
            stop.stored = stop.stored or stop.session_id == session_id

    def has_only_events_left(self, session_id: str, run_identity: tuple[str, int] | None) -> bool:
        """Whether that run was stopped and its open stream only hands over what is left."""

        return run_identity is not None and any(
            forwarded.stopping
            and forwarded.released
            and forwarded.run is not None
            and forwarded.run.run_identity == run_identity
            for forwarded in self._forwarded_streams.get(session_id, ())
        )

    def record_stop(self, session_id: str, request_id: str) -> None:
        self._requested_stops[request_id] = RequestedStop(session_id)

    def forget_stop(self, request_id: str) -> None:
        self._requested_stops.pop(request_id, None)

    def take_up_stop(self, request_id: str) -> None:
        """Note that this stop is being published, also when no status check has found it."""

        if (stop := self._requested_stops.get(request_id)) is not None:
            stop.taken_up = True

    def cancel_for_stop(self, session_id: str, request_id: str) -> bool:
        """Cancel the session's runs for a recorded stop; none once it is being published.

        From then on, whichever task the run is registered under may be doing only its
        consumer's work, or waiting for the task that publishes.
        """

        self._cancelling_for = self._requested_stops.get(request_id)
        try:
            return self.cancel_active_runs(session_id)
        finally:
            self._cancelling_for = None

    def cancel_active_runs(self, session_id: str) -> bool:
        signalled = False
        taken_up = self._cancelling_for is not None and self._cancelling_for.taken_up
        for task in self._interrupt_targets(session_id):
            # Cancellation or cooperative status observation may already own
            # interruption publication. Keep that run as a finalization target,
            # but do not cancel it again while its shielded child publishes.
            if (
                not taken_up
                and not task.cancelling()
                and not self.is_emitting_interrupted(session_id, task=task)
            ):
                token = note_run_stop_cancel(task)
                if token is not None:
                    self._stop_cancel_tokens.setdefault((session_id, task), []).append(token)
            signalled = True
        return signalled

    def begin_emitting_interrupted(self, session_id: str) -> None:
        owners = self._sessions_emitting_interrupted.setdefault(session_id, Counter())
        owners[asyncio.current_task()] += 1
        for stop in self._requested_stops.values():
            if stop.stored and stop.session_id == session_id:
                stop.taken_up = True

    def end_emitting_interrupted(
        self, session_id: str, *, task: asyncio.Task[Any] | None = None
    ) -> None:
        """End one that ``task`` began, or the current task if none is given."""
        owners = self._sessions_emitting_interrupted.get(session_id)
        if owners is not None:
            owners -= Counter((task or asyncio.current_task(),))
            if not owners:
                self._sessions_emitting_interrupted.pop(session_id, None)

    def is_emitting_interrupted(
        self, session_id: str, *, task: asyncio.Task[Any] | None = None
    ) -> bool:
        return session_id in self._sessions_emitting_interrupted and (
            task is None or task in self._sessions_emitting_interrupted[session_id]
        )

    def begin_interruption_request(self, session_id: str) -> None:
        self._sessions_requesting_interruption.add(session_id)

    def end_interruption_request(self, session_id: str) -> None:
        self._sessions_requesting_interruption.discard(session_id)

    def is_interruption_request_active(self, session_id: str) -> bool:
        return session_id in self._sessions_requesting_interruption

    async def stream_with_out_of_band_events(
        self,
        session_id: str,
        stream: AsyncIterator[Event],
        *,
        carries_run: bool = False,
    ) -> AsyncGenerator[Event, None]:
        """Forward a run's events, but none of a stopping run's until its stop is published.

        A run suspended at a yield cannot publish the stop, and its consumer may be
        waiting for that stop. So a stopping run is advanced past its events until it
        has published, ended or failed. They then follow in order, each one once: a
        round that stays open delivers its uncertain effects again when it is closed.

        A run that registers inside the stream is found by itself. ``carries_run``
        declares work that can be stopped and is registered outside the stream.
        """
        forwarded = ForwardedStream(carries_run=carries_run)
        self._forwarded_streams.setdefault(session_id, []).append(forwarded)
        try:
            while (event := await self._advance(forwarded, stream)) is not None:
                self._take(session_id, forwarded, event)
                for delivered in self._deliver(session_id, forwarded):
                    yield delivered
            forwarded.waiting.append((self._take_out_of_band_events(session_id, forwarded), False))
            forwarded.released = True
            for delivered in self._deliver(session_id, forwarded):
                yield delivered
        except GeneratorExit:
            await _close_async_iterator(stream)
            raise
        except BaseException as failure:
            if isinstance(failure, asyncio.CancelledError):
                with contextlib.suppress(BaseException):
                    await _close_async_iterator(stream)
            forwarded.released = True
            for delivered in self._deliver(session_id, forwarded):
                yield delivered
            raise
        finally:
            streams = self._forwarded_streams[session_id]
            streams.remove(forwarded)
            if not streams:
                del self._forwarded_streams[session_id]

    @staticmethod
    async def _advance(forwarded: ForwardedStream, stream: AsyncIterator[Event]) -> Event | None:
        forwarded.advanced_by = asyncio.current_task()
        try:
            return await anext(stream)
        except StopAsyncIteration:
            return None
        finally:
            forwarded.advanced_by = None

    def _take(self, session_id: str, forwarded: ForwardedStream, event: Event) -> None:
        """Queue a run's event for its consumer; of a stopping run, each one once."""

        registered = bool(self.active_runs(session_id))
        if not forwarded.stopping:
            forwarded.waiting.append((deque((event,)), registered))
            return
        repeated = event.id in forwarded.taken_ids
        forwarded.taken_ids.add(event.id)
        waiting = self._take_out_of_band_events(session_id, forwarded)
        if not repeated:
            waiting.appendleft(event)
        forwarded.waiting.append((waiting, registered))
        if event.type is EventType.SESSION_INTERRUPTED:
            forwarded.released = True

    def _deliver(self, session_id: str, forwarded: ForwardedStream) -> Iterator[Event]:
        """Give the consumer what waits for it, and nothing while a stop is owed.

        Every event reaches the consumer through here, whoever published it, and each
        is checked: the stop can be stored while the consumer has the one before.
        """

        while forwarded.waiting:
            events, registered = forwarded.waiting[0]
            if not forwarded.released:
                # What the consumer emitted on receiving the last event.
                events.extend(self._take_out_of_band_events(session_id, forwarded))
                if forwarded.stopping:
                    return
            if events:
                event = events.popleft()
                # The run may have ended, so its queue no longer takes them.
                forwarded.emitted = events if forwarded.stopping and registered else None
                yield event
            else:
                forwarded.waiting.popleft()
        forwarded.emitted = None

    def _take_out_of_band_events(self, session_id: str, forwarded: ForwardedStream) -> deque[Event]:
        """Empty the queue of a run unless it registered inside another open stream.

        Only that stream has the run's earlier events and knows of its stop, so one
        around it, or one beside it, would deliver what is queued too early.
        """

        elsewhere = [
            other.run for other in self._forwarded_streams[session_id] if other is not forwarded
        ]
        taken: deque[Event] = deque()
        for active_run in self.active_runs(session_id):
            if any(run is active_run for run in elsewhere):
                continue
            while not active_run.out_of_band_events.empty():
                taken.append(active_run.out_of_band_events.get_nowait())
        return taken

    async def drain_out_of_band_events(self, session_id: str) -> AsyncIterator[Event]:
        for active_run in self.active_runs(session_id):
            while not active_run.out_of_band_events.empty():
                yield active_run.out_of_band_events.get_nowait()

    def queue_out_of_band_event(self, event: Event) -> None:
        delivered: list[ActiveSessionRun[Any] | None] = []
        for forwarded in self._forwarded_streams.get(event.session_id, ()):
            if forwarded.emitted is not None:
                forwarded.emitted.append(copy_event(event))
                delivered.append(forwarded.run)
        for active_run in self.active_runs(event.session_id):
            # A stopped stream that is still open does not take a later run's events.
            if active_run.runtime_task.done() or any(run is active_run for run in delivered):
                continue
            active_run.out_of_band_events.put_nowait(copy_event(event))

    def active_turn_completed_event(self, session_id: str) -> Event | None:
        for active_run in self.active_runs(session_id):
            if active_run.turn_completed_event is not None:
                return active_run.turn_completed_event
        return None
