"""Queued dispatches this process put back, and doesn't ask for again before they may start.

A dispatch that can't start stays ``pending`` in the store, so another worker can take it
and nothing is lost with this process. The store gives out only the earliest unfinished
dispatch of a session, so the later ones wait with it. Nothing here decides on an order.

===================  ========================================================================
Why it was put back  Not asked for until
===================  ========================================================================
Its session is busy  The session's status or run epoch changes, or its run may be lost.
Its session owes     The files are saved or given up, or the time has passed after which this
files                dispatcher recovers a silent session. That tries to save them again.
                     Where that time is zero, it waits like "anything else".
Another session has  That session has no workspace any more, or the time has passed after
its workspace        which this dispatcher recovers a silent session, as for files.
Only another worker  The session's status or run epoch changes, or it is deleted, or this
can start it         application registers something or gets other settings.
Its session's alias  The key of that public alias is accepted. A store's keys are set when it
can't be read here   is opened, so that is a new process, or a store that was opened again.
Anything else        This process claimed what was queued before it put the dispatch back, or
                     finds nothing else to claim in the same queue.
===================  ========================================================================

All of it is true for the application that was refused, and for its session store. Each
application that one dispatcher serves has its own, as if it ran in a process of its own.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

from cayu.sessions._completion_finalization import owed_marker
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
    active_invocation_execution_profile_is_released,
)
from cayu.sessions._page_reads import MAX_PAGE_READ_SESSIONS
from cayu.sessions._paired_writes import OWED_OUTCOME_STATUSES
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.records import SessionStatus
from cayu.tasks.index import MAX_TASK_BATCH
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import _TERMINAL_TASK_STATUSES

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.sessions.records import Session
    from cayu.tasks.records import Task
    from cayu.tasks.store import TaskStore

logger = logging.getLogger(__name__)

_LIVE = (SessionStatus.PENDING, SessionStatus.RUNNING, SessionStatus.INTERRUPTING)


@dataclass(frozen=True, slots=True)
class RefusingSession:
    """The session as it was just after it refused a dispatch."""

    id: str
    status: SessionStatus
    run_epoch: int
    # When recovery may take the session from a run that was lost. ``None``: no run has it,
    # or it doesn't matter.
    busy_until: datetime | None
    # Whether files of its last turn have to be saved first. ``busy_until`` is the next try.
    owes_files: bool = False
    # The other session that has its workspace. ``busy_until`` is the next try then too.
    workspace_holder: str | None = None

    def moved(self, session: Session) -> bool:
        # Releasing an ended run's hooks and cleanup raises the epoch too.
        return (session.status, session.run_epoch) != (self.status, self.run_epoch)


@dataclass(frozen=True, slots=True)
class _Held:
    task_type: str
    claimed_at: datetime
    busy: RefusingSession | None = None
    # The session of a dispatch that this process can't start as it was sent.
    unfit: RefusingSession | None = None
    # What this application was made of when it tried.
    made_of: tuple[Any, ...] = ()
    # The key of the public alias that names its session, which isn't accepted here.
    alias_key: str | None = None

    @property
    def announced(self) -> bool:
        """Whether something says when it can start."""

        return self.busy is not None or self.for_others

    @property
    def for_others(self) -> bool:
        return self.unfit is not None or self.alias_key is not None


@dataclass(frozen=True, slots=True)
class UnfitSession:
    """The session of a dispatch only another worker can start, and the newest event then."""

    session: RefusingSession
    newest: int


class HeldByApplication:
    """What one dispatcher passes over; ``stalled_after_seconds`` is its recovery window."""

    def __init__(self, stalled_after_seconds: int) -> None:
        self._stalled_after = timedelta(seconds=stalled_after_seconds)
        # Each goes with its application.
        self._applications: WeakKeyDictionary[CayuApp, HeldDispatches] = WeakKeyDictionary()
        # For a runtime that isn't one, only what depends on the queue alone is held.
        self._others = HeldDispatches(self, self._stalled_after)
        # A custom store may not know the claim filter. Then nothing is held.
        self._store_passes_over = True

    @property
    def can_hold(self) -> bool:
        return self._store_passes_over

    def of(self, runtime: object) -> HeldDispatches:
        app = application_of(runtime)
        if app is None:
            return self._others
        held = self._applications.get(app)
        if held is None:
            held = self._applications[app] = HeldDispatches(self, self._stalled_after)
        return held


class HeldDispatches:
    """What one application passes over."""

    def __init__(self, dispatcher: HeldByApplication, stalled_after: timedelta) -> None:
        self._dispatcher = dispatcher
        self._stalled_after = stalled_after
        self._held: dict[str, _Held] = {}
        # Its task type, and the free session that refused it once.
        self._refused_while_free: dict[str, tuple[str, RefusingSession]] = {}
        # The newest event when the sessions of the unfit ones were last read.
        self._events_seen: int | None = None
        self._unfit_after_read = 0
        # Which queue a direct claim reads first. Applications that take turns must not
        # share it: each could then find the same queue every time.
        self.next_queue = 0

    # Putting a dispatch back.

    async def read_unfit(self, runtime: object, session: Session) -> UnfitSession | None:
        """Read before the claim is released: a lost claim then can't cut it short.

        ``session`` is as it was before the refusal. ``None``: it changed since, or can't
        be read.
        """

        app = application_of(runtime)
        if app is None:
            return None
        refused = RefusingSession(session.id, session.status, session.run_epoch, None)
        try:
            # In this order, a later change moves the sequence and an earlier one is seen here.
            newest = await _newest_event(app, self._events_seen or 0)
            now = (await _load(app, (session.id,))).get(session.id)
        except Exception as exc:
            _warn_unread(exc)
            return None
        return None if now is None or refused.moved(now) else UnfitSession(refused, newest)

    def leave_to_others(
        self,
        task: Task,
        unfit: UnfitSession | None,
        *,
        made_of: tuple[Any, ...] | None,
        alias_key: str | None = None,
    ) -> None:
        """``task`` is in the queue again. This process can't start it, another one may.

        ``made_of`` was read before the attempt, so what is registered during it counts too.
        """

        self.put_back(task)
        if made_of is None:
            # Not a ``CayuApp``: nothing would tell when it can start.
            return
        held = self._held.get(task.id)
        if held is not None and alias_key is not None:
            self._held[task.id] = replace(held, alias_key=alias_key)
        if held is not None and unfit is not None:
            self._held[task.id] = replace(held, unfit=unfit.session, made_of=made_of)
            # Another worker of this process may have read a newer one meanwhile.
            seen = self._events_seen
            self._events_seen = unfit.newest if seen is None else min(seen, unfit.newest)

    async def _forget_settled(self, tasks: TaskStore) -> None:
        """Forget those that another worker ran or a person cancelled.

        One that another worker has claimed may come back unchanged, so it stays.

        Only once their number has doubled, so each is read a constant number of times.
        """

        unfit = [task_id for task_id, held in self._held.items() if held.for_others]
        if len(unfit) <= 2 * self._unfit_after_read:
            return
        try:
            for start in range(0, len(unfit), MAX_TASK_BATCH):
                page = unfit[start : start + MAX_TASK_BATCH]
                loaded = await tasks.load_tasks(page)
                waiting = {task.id for task in loaded if task.status not in _TERMINAL_TASK_STATUSES}
                for task_id in page:
                    if task_id not in waiting:
                        self._held.pop(task_id, None)
        except Exception as exc:
            _warn_unread(exc)
            return
        self._unfit_after_read = sum(held.for_others for held in self._held.values())

    def put_back(self, task: Task) -> None:
        """``task`` is in the queue again, and nothing says when it can start."""

        if self._dispatcher.can_hold:
            self._held[task.id] = _Held(task.type, task.updated_at)

    def refused(self, task: Task, session: RefusingSession | None) -> None:
        """``task`` is in the queue again, because ``session`` refused it."""

        self.put_back(task)
        held = self._held.get(task.id)
        if held is None or session is None:
            return
        if session.busy_until is not None:
            self._held[task.id] = replace(held, busy=session)
        elif self._refused_while_free.pop(task.id, None) != (task.type, session):
            # The run ended between the refusal and the read: claim the dispatch again at
            # once. If the same free session refuses it twice, that wasn't the reason.
            self._refused_while_free[task.id] = (task.type, session)
            del self._held[task.id]

    def lets_others_pass(self, task_id: object) -> bool:
        """Whether the next claim needs no delay, because it can't return this dispatch."""

        held = self._held.get(task_id) if isinstance(task_id, str) else None
        return held is not None and held.announced

    # Claiming the next one.

    def claim_query(self, query: TaskQuery) -> TaskQuery:
        query._pass_over_ids = frozenset(self._held)
        return query

    def claimed(self, task: Task, query: TaskQuery) -> None:
        """The store gave out ``task``: the queue has come to what was sent before it."""

        if task.id in query._pass_over_ids:
            self._dispatcher._store_passes_over = False
            self._held.clear()
            return
        for task_id, held in tuple(self._held.items()):
            if not held.announced and held.claimed_at < task.created_at:
                del self._held[task_id]

    def retry_put_back(self, task_type: str) -> bool:
        """Nothing else was found: claim again what no signal announces, if there is any."""

        for task_id, (refused_type, _) in tuple(self._refused_while_free.items()):
            if refused_type == task_type:
                del self._refused_while_free[task_id]
        again = [
            task_id
            for task_id, held in self._held.items()
            if not held.announced and held.task_type == task_type
        ]
        for task_id in again:
            del self._held[task_id]
        return bool(again)

    # Reading the sessions.

    async def read_refusing(self, runtime: object, session_id: str) -> RefusingSession | None:
        app = application_of(runtime)
        if app is None or not self._dispatcher.can_hold:
            return None
        try:
            private_id, _ = await app._resolve_public_session_authority(session_id)
            session, checkpoint = await app._queued_dispatch_coordinator._load_session_snapshot(
                private_id
            )
            profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
            has_run = session.status in _LIVE or (
                profile is not None
                and not active_invocation_execution_profile_is_released(
                    profile, session_id=session.id, run_epoch=session.run_epoch
                )
            )
            until = await self._may_be_lost_at(app, session) if has_run else None
            if until is not None and until <= app._clock():
                # Recovery was just refused, so no signal is left to wait for.
                return None
            return RefusingSession(session.id, session.status, session.run_epoch, until)
        except Exception as exc:
            _warn_unread(exc)
            return None

    async def read_owing(self, runtime: object, session_id: str) -> RefusingSession | None:
        """The session that refused a dispatch because its files couldn't be saved."""

        app = application_of(runtime)
        if app is None or not self._dispatcher.can_hold:
            return None
        if not self._stalled_after:
            # The time would have passed at once, and this dispatch would come first again.
            return None
        try:
            private_id, _ = await app._resolve_public_session_authority(session_id)
            session = (await _load(app, (private_id,))).get(private_id)
        except Exception as exc:
            _warn_unread(exc)
            return None
        if session is None:
            return None
        until = app._clock() + self._stalled_after
        return RefusingSession(
            session.id, session.status, session.run_epoch, until, owes_files=True
        )

    async def read_waiting_for_workspace(
        self, runtime: object, session_id: str, holder: str | None
    ) -> RefusingSession | None:
        """The session that refused a dispatch because ``holder`` has its workspace."""

        waiting = None if holder is None else await self.read_owing(runtime, session_id)
        if waiting is None:
            return None
        return replace(waiting, owes_files=False, workspace_holder=holder)

    async def look_again(self, runtime: object, tasks: TaskStore) -> None:
        """Read the sessions that are waited for, and stop passing over what may start.

        Reads nothing while no dispatch waits for a session or for another worker. For
        those that wait for another worker it reads the newest event, and their sessions
        only when there is one since: whatever closes or changes a session writes one.
        What the application is made of is compared in memory.
        """

        self._ask_again_as_made_now(runtime)
        await self._forget_settled(tasks)
        waiting = {
            task_id: held.busy for task_id, held in self._held.items() if held.busy is not None
        }
        unfit = {
            task_id: held.unfit for task_id, held in self._held.items() if held.unfit is not None
        }
        if not unfit:
            self._events_seen = None
        app = application_of(runtime)
        if app is None:
            return
        self._ask_again_for_accepted_keys(app)
        if not (waiting or unfit):
            return
        newest = seen = self._events_seen
        try:
            if unfit:
                newest = await _newest_event(app, seen or 0)
                if newest != seen:
                    waiting |= unfit
            if not waiting:
                return
            sessions = await _load(app, (busy.id for busy in waiting.values()))
            still_busy = {
                busy: await self._still_busy(app, busy, sessions.get(busy.id))
                for busy in set(waiting.values())
            }
        except Exception as exc:
            # They stay held. The dispatches of other sessions don't depend on this read.
            _warn_unread(exc)
            return
        # One left to others during the read may have changed before ``newest``.
        if all(held.unfit is None or task_id in unfit for task_id, held in self._held.items()):
            self._events_seen = newest
        for task_id, seen in waiting.items():
            held = self._held.get(task_id)
            if held is None or seen not in (held.busy, held.unfit):
                continue
            busy = still_busy[seen]
            if busy is None:
                del self._held[task_id]
            elif held.unfit is None:
                self._held[task_id] = replace(held, busy=busy)

    def _ask_again_as_made_now(self, runtime: object) -> None:
        """What didn't fit an application of other parts may fit it now."""

        unfit = [task_id for task_id, held in self._held.items() if held.unfit is not None]
        now = made_of(runtime) if unfit else None
        for task_id in unfit:
            if self._held[task_id].made_of != now:
                del self._held[task_id]

    def _ask_again_for_accepted_keys(self, app: CayuApp) -> None:
        """Compares two values in memory: the keys of an open store don't change."""

        codec = app.session_store.public_authority_alias_codec
        if codec is None:
            return
        for task_id, held in tuple(self._held.items()):
            if held.alias_key is not None and held.alias_key in codec.keyring.key_ids:
                del self._held[task_id]

    async def _still_busy(
        self, app: CayuApp, busy: RefusingSession, session: Session | None
    ) -> RefusingSession | None:
        if session is None:
            return None
        now = app._clock()
        if busy.workspace_holder is not None:
            assert busy.busy_until is not None
            if now >= busy.busy_until or busy.moved(session):
                return None
            store = app._runtime_session_store
            return busy if await store._load_workspace_claims(busy.workspace_holder) else None
        if busy.owes_files:
            assert busy.busy_until is not None
            if now >= busy.busy_until:
                return None
            if not busy.moved(session):
                return busy
            # Each attempt to save the files is a run too, whoever makes it.
            if session.status not in OWED_OUTCOME_STATUSES or (
                await owed_marker(app._runtime_session_store, session.id) is None
            ):
                return None
            return replace(busy, status=session.status, run_epoch=session.run_epoch)
        if busy.moved(session):
            return None
        if busy.busy_until is None or now < busy.busy_until:
            return busy
        until = await self._may_be_lost_at(app, session)
        return replace(busy, busy_until=until) if now < until else None

    async def _may_be_lost_at(self, app: CayuApp, session: Session) -> datetime:
        """The earliest time at which recovery takes the session over, by its own rule."""

        store = app.session_store
        if store.supports_session_execution:
            execution = await store.inspect_session_execution(session.id)
            # Once its lease has ended, recovery needs no quiet time.
            if (
                execution.state in {"executing", "owner_lost"}
                and execution.lease_expires_at is not None
            ):
                return execution.lease_expires_at
        return session.updated_at + self._stalled_after


def application_of(runtime: object) -> CayuApp | None:
    from cayu.applications import CayuApp

    return runtime if isinstance(runtime, CayuApp) else None


def made_of(runtime: object) -> tuple[Any, ...] | None:
    """What decides whether ``runtime`` fits, and can change while it runs.

    ``None`` if it isn't a ``CayuApp``.
    """

    app = application_of(runtime)
    if app is None:
        return None
    return (
        app._agent_registry.revision,
        app._provider_registry.revision,
        app._environment_registry.revision,
        app._config,
        app._budget_policy,
    )


async def _newest_event(app: CayuApp, after: int) -> int:
    """The newest event, or ``after`` if there is none since.

    With ``after_sequence`` a store leaves out events that an open write could still
    precede, so none is passed by.
    """

    newest = await app.session_store.query_events(
        EventQuery(after_sequence=after, limit=1, order_by=EventOrder.SEQUENCE_DESC)
    )
    return newest[0].sequence if newest else after


async def _load(app: CayuApp, session_ids: Iterable[str]) -> dict[str, Session]:
    ids = list(dict.fromkeys(session_ids))
    sessions: dict[str, Session] = {}
    for start in range(0, len(ids), MAX_PAGE_READ_SESSIONS):
        page = ids[start : start + MAX_PAGE_READ_SESSIONS]
        sessions.update(await app.session_store.load_sessions(page))
    return sessions


def _warn_unread(exc: Exception) -> None:
    logger.warning(
        "dispatch worker could not read a session that refused a dispatch: error_type=%s",
        type(exc).__name__,
    )
