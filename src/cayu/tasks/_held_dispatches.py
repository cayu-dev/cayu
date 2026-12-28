"""Queued dispatches this process put back, and doesn't ask for again before they may start.

A dispatch that can't start stays ``pending`` in the store, so another worker can take it
and nothing is lost with this process. The store gives out only the earliest unfinished
dispatch of a session, so the later ones wait with it. Nothing here decides on an order.

===================  ========================================================================
Why it was put back  Not asked for until
===================  ========================================================================
Its session is busy  The session's status or run epoch changes, or its run may be lost.
Anything else        This process claimed what was queued before it put the dispatch back, or
                     finds nothing else to claim in the same queue.
===================  ========================================================================
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
    active_invocation_execution_profile_is_released,
)
from cayu.sessions._page_reads import MAX_PAGE_READ_SESSIONS
from cayu.sessions.records import SessionStatus
from cayu.tasks.queries import TaskQuery

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.sessions.records import Session
    from cayu.tasks.records import Task

logger = logging.getLogger(__name__)

_LIVE = (SessionStatus.PENDING, SessionStatus.RUNNING, SessionStatus.INTERRUPTING)


@dataclass(frozen=True, slots=True)
class RefusingSession:
    """The session as it was just after it refused a dispatch."""

    id: str
    status: SessionStatus
    run_epoch: int
    # When recovery may take the session from a run that was lost. ``None``: no run has it.
    busy_until: datetime | None

    def moved(self, session: Session) -> bool:
        # Releasing an ended run's hooks and cleanup raises the epoch too.
        return (session.status, session.run_epoch) != (self.status, self.run_epoch)


@dataclass(frozen=True, slots=True)
class _Held:
    task_type: str
    claimed_at: datetime
    busy: RefusingSession | None = None


class HeldDispatches:
    """What one dispatcher passes over; ``stalled_after_seconds`` is its recovery window."""

    def __init__(self, stalled_after_seconds: int) -> None:
        self._stalled_after = timedelta(seconds=stalled_after_seconds)
        self._held: dict[str, _Held] = {}
        # Its task type, and the free session that refused it once.
        self._refused_while_free: dict[str, tuple[str, RefusingSession]] = {}
        # A custom store may not know the claim filter. Then nothing is held.
        self._store_passes_over = True

    # Putting a dispatch back.

    def put_back(self, task: Task) -> None:
        """``task`` is in the queue again, and nothing says when it can start."""

        if self._store_passes_over:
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
        return held is not None and held.busy is not None

    # Claiming the next one.

    def claim_query(self, query: TaskQuery) -> TaskQuery:
        query._pass_over_ids = frozenset(self._held)
        return query

    def claimed(self, task: Task, query: TaskQuery) -> None:
        """The store gave out ``task``: the queue has come to what was sent before it."""

        if task.id in query._pass_over_ids:
            self._store_passes_over = False
            self._held.clear()
            return
        for task_id, held in tuple(self._held.items()):
            if held.busy is None and held.claimed_at < task.created_at:
                del self._held[task_id]

    def retry_put_back(self, task_type: str) -> bool:
        """Nothing else was found: claim again what no signal announces, if there is any."""

        for task_id, (refused_type, _) in tuple(self._refused_while_free.items()):
            if refused_type == task_type:
                del self._refused_while_free[task_id]
        again = [
            task_id
            for task_id, held in self._held.items()
            if held.busy is None and held.task_type == task_type
        ]
        for task_id in again:
            del self._held[task_id]
        return bool(again)

    # Reading the sessions.

    async def read_refusing(self, runtime: object, session_id: str) -> RefusingSession | None:
        app = _application(runtime)
        if app is None or not self._store_passes_over:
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

    async def look_again(self, runtime: object) -> None:
        """Read the busy sessions, and stop passing over those that may be free.

        Reads nothing while no dispatch waits for a busy session.
        """

        waiting = {
            task_id: held.busy for task_id, held in self._held.items() if held.busy is not None
        }
        app = _application(runtime)
        if not waiting or app is None:
            return
        try:
            sessions = await _load(app, (busy.id for busy in waiting.values()))
            still_busy = {
                busy: await self._still_busy(app, busy, sessions.get(busy.id))
                for busy in set(waiting.values())
            }
        except Exception as exc:
            # They stay held. The dispatches of other sessions don't depend on this read.
            _warn_unread(exc)
            return
        for task_id, seen in waiting.items():
            held = self._held.get(task_id)
            if held is None or held.busy != seen:
                continue
            busy = still_busy[seen]
            if busy is None:
                del self._held[task_id]
            else:
                self._held[task_id] = replace(held, busy=busy)

    async def _still_busy(
        self, app: CayuApp, busy: RefusingSession, session: Session | None
    ) -> RefusingSession | None:
        if session is None or busy.moved(session):
            return None
        now = app._clock()
        if busy.busy_until is not None and now < busy.busy_until:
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


def _application(runtime: object) -> CayuApp | None:
    from cayu.applications import CayuApp

    return runtime if isinstance(runtime, CayuApp) else None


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
