"""Reconcile, on a schedule, the sessions a lost worker left ``running``.

:func:`run_orphaned_session_reconciliation` runs
``CayuApp.reconcile_orphaned_sessions`` at once and then on an interval. ``cayu
serve`` (``create_server``) and ``cayu worker`` run it; a host that runs Cayu
another way runs it beside its own work. Nothing here starts on import.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable, Collection, Iterable, Sequence
from math import isfinite
from typing import TYPE_CHECKING

from cayu.runtime.application_lifecycle import ApplicationAdmissionsSealed, ReleaseDraining
from cayu.sessions import _page_reads as page_reads
from cayu.sessions.records import SessionStatus
from cayu.sessions.recovery import IncompleteSessionRecoveryAction

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.runtime._stored_approval_finisher import StoredApprovalFinisher
    from cayu.sessions._decided_approvals import DecidedApproval

logger = logging.getLogger(__name__)

DEFAULT_ORPHANED_SESSION_RECONCILE_INTERVAL_SECONDS = 60.0
DEFAULT_ORPHANED_SESSION_INACTIVE_AFTER_SECONDS = 3600


async def run_orphaned_session_reconciliation(
    app: CayuApp,
    stop: asyncio.Event,
    *,
    interval_seconds: float = DEFAULT_ORPHANED_SESSION_RECONCILE_INTERVAL_SECONDS,
    inactive_for_seconds: int = DEFAULT_ORPHANED_SESSION_INACTIVE_AFTER_SECONDS,
    finish_stored_approvals: bool = True,
) -> None:
    """Reconcile orphaned sessions now, then every ``interval_seconds``, until ``stop`` is set.

    Each pass is ``app.reconcile_orphaned_sessions(inactive_for_seconds=...)``. The
    first runs at once, so a process that starts after a deploy, or wakes from sleep,
    ends what a lost worker left ``running`` without waiting an interval first. A
    pass that is running when ``stop`` is set finishes; cancel the call to stop it
    sooner. A failed pass is logged and retried at the next interval, and the loop
    returns once the application stops admitting work. Run it beside a worker's
    entrypoint, as ``cayu worker`` does.

    It also finishes the decisions that lost processes left, as
    ``app.finish_stored_approvals()`` does: those the store has after the first pass, and
    then those a later pass meets. Their runs don't hold up the passes. Once ``stop`` is
    set the call returns when they have ended; cancelled, it leaves them to
    ``app.aclose()``, which waits for them. ``finish_stored_approvals=False`` turns it off.
    """

    if not isinstance(stop, asyncio.Event):
        raise TypeError("stop must be an asyncio.Event.")
    if isinstance(interval_seconds, bool) or not isinstance(interval_seconds, int | float):
        raise TypeError("interval_seconds must be a number.")
    if not isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError("interval_seconds must be finite and positive.")
    if type(inactive_for_seconds) is not int:
        raise TypeError("inactive_for_seconds must be an integer.")
    if inactive_for_seconds < 0:
        raise ValueError("inactive_for_seconds must not be negative.")
    if finish_stored_approvals:
        from cayu.runtime._stored_approval_finisher import StoredApprovalFinisher

        finisher = StoredApprovalFinisher(app)
        await _reconcile_until(app, stop, interval_seconds, inactive_for_seconds, finisher)
        await finisher.settle()
    else:
        await _reconcile_until(app, stop, interval_seconds, inactive_for_seconds, None)


def _is_immediately_finishable(decided: DecidedApproval) -> bool:
    return decided.session_status is SessionStatus.INTERRUPTED and not decided.has_pending_interrupt


class _OrderedApprovalStream:
    """Stream recovered decisions to ``finisher`` while keeping oldest-first start order."""

    def __init__(
        self,
        finisher: StoredApprovalFinisher,
        registered_agents: Collection[str],
    ) -> None:
        self._finisher = finisher
        self._registered_agents = registered_agents
        self._offered_in_pass: set[tuple[str, int, str]] = set()
        self._snapshot_sessions: set[str] = set()
        self._pending: dict[str, DecidedApproval] = {}
        self._ready: list[DecidedApproval] = []
        self._deferred_for_flush: list[DecidedApproval] = []
        self._streaming_enabled = False
        self.priority_session_ids: tuple[str, ...] = ()

    def load_snapshot(self, decisions: Sequence[DecidedApproval]) -> tuple[str, ...]:
        """Establish global oldest-first order for this pass and release the ready prefix."""

        self._snapshot_sessions.clear()
        self._pending.clear()
        self._ready.clear()
        for decided in sorted(decisions):
            if decided.agent_name not in self._registered_agents:
                continue
            self._snapshot_sessions.add(decided.session_id)
            if _is_immediately_finishable(decided):
                self._ready.append(decided)
            else:
                self._pending.setdefault(decided.session_id, decided)
        self._streaming_enabled = True
        self.priority_session_ids = tuple(self._pending)
        self._release_ready()
        return self.priority_session_ids

    def defer_snapshot(self, decisions: Sequence[DecidedApproval]) -> None:
        """Hold startup decisions until end-of-pass sorting when streaming is disabled."""

        for decided in decisions:
            if (
                decided.agent_name in self._registered_agents
                and decided.session_status in (None, SessionStatus.INTERRUPTED)
                and not decided.has_pending_interrupt
            ):
                self._deferred_for_flush.append(decided)

    def _offer_once(self, decisions: Iterable[DecidedApproval]) -> None:
        fresh: list[DecidedApproval] = []
        for decided in sorted(decisions):
            key = (decided.session_id, decided.run_epoch, decided.approval_id)
            if key in self._offered_in_pass:
                continue
            self._offered_in_pass.add(key)
            fresh.append(decided)
        if not fresh:
            return
        try:
            self._finisher.offer(fresh)
        except Exception:
            logger.exception("Offering stored decisions failed.")

    def _release_ready(self) -> None:
        blocker = next(iter(self._pending.values()), None)
        if blocker is None:
            ready_now = self._ready
            self._ready = []
        else:
            ready_now = [decided for decided in self._ready if decided < blocker]
            if not ready_now:
                return
            self._ready = [decided for decided in self._ready if not (decided < blocker)]
        self._offer_once(ready_now)

    def on_decided(self, decided: DecidedApproval) -> None:
        key = (decided.session_id, decided.run_epoch, decided.approval_id)
        if key in self._offered_in_pass:
            if decided.session_id in self._pending:
                self._pending.pop(decided.session_id)
                self._release_ready()
            return
        if not self._streaming_enabled or decided.session_id not in self._snapshot_sessions:
            self._deferred_for_flush.append(decided)
            return
        self._pending.pop(decided.session_id, None)
        self._ready.append(decided)
        self._ready.sort()
        self._release_ready()

    def on_priority_done(self, session_id: str) -> None:
        if session_id in self._pending:
            self._pending.pop(session_id)
            self._release_ready()

    def flush_remaining(self, fallback_decisions: Iterable[DecidedApproval]) -> None:
        self._pending.clear()
        for decided in (*self._deferred_for_flush, *fallback_decisions):
            key = (decided.session_id, decided.run_epoch, decided.approval_id)
            if key not in self._offered_in_pass:
                self._ready.append(decided)
        self._deferred_for_flush.clear()
        self._ready.sort()
        self._release_ready()


async def _reconcile_until(
    app: CayuApp,
    stop: asyncio.Event,
    interval_seconds: float,
    inactive_for_seconds: int,
    finisher: StoredApprovalFinisher | None,
) -> None:
    store_read = False
    while not stop.is_set():
        if app._admission.sealed:
            return
        ordered_stream: _OrderedApprovalStream | None = None
        prepare_startup: Callable[[], Awaitable[tuple[str, ...]]] | None = None
        startup_attempted = False
        if finisher is not None and not store_read:
            ordered_stream = _OrderedApprovalStream(
                finisher,
                app._agent_registry.registrations,
            )

            async def _read_startup_decisions(
                stream: _OrderedApprovalStream = ordered_stream,
            ) -> tuple[str, ...]:
                nonlocal store_read, startup_attempted
                startup_attempted = True
                try:
                    bounded = await page_reads.page_reads_are_bounded()
                    startup_decisions = await finisher.list_for_startup()
                    store_read = True
                    if finisher._listed:
                        if bounded:
                            stream.defer_snapshot(startup_decisions)
                        else:
                            return stream.load_snapshot(startup_decisions)
                except Exception:
                    logger.exception(
                        "Reading the stored decisions failed; it retries next interval."
                    )
                return ()

            if app._admission.release_admission is None:
                await _read_startup_decisions()
            else:
                # Wait until reconcile_orphaned_sessions passes release admission before
                # consuming the startup scan of stored decisions.
                prepare_startup = _read_startup_decisions

        stream_scope = (
            app._session_abandonment._streaming_decided_approvals(
                ordered_stream.on_decided,
                priority_session_ids=ordered_stream.priority_session_ids,
                on_priority_done=ordered_stream.on_priority_done,
                prepare_startup=prepare_startup,
            )
            if ordered_stream is not None
            else contextlib.nullcontext()
        )
        try:
            with stream_scope:
                results = await app.reconcile_orphaned_sessions(
                    inactive_for_seconds=inactive_for_seconds
                )
        except ReleaseDraining:
            # A replacement can start before selection. Do not consume the
            # first scan of stored decisions while this release is paused.
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=interval_seconds)
            continue
        except ApplicationAdmissionsSealed:
            return
        except Exception:
            logger.exception("Orphaned-session reconciliation failed; it retries next interval.")
        else:
            if results:
                logger.info(
                    "Reconciled %d orphaned running session(s); %d could not be reconciled.",
                    sum(IncompleteSessionRecoveryAction.FAILED not in r.actions for r in results),
                    sum(IncompleteSessionRecoveryAction.FAILED in r.actions for r in results),
                )
            if prepare_startup is not None and not startup_attempted:
                await prepare_startup()
        if ordered_stream is not None:
            try:
                ordered_stream.flush_remaining(app._session_abandonment.decided_approvals)
            except Exception:
                logger.exception("Finishing stored decisions failed; it retries next interval.")
        elif finisher is not None and store_read:
            try:
                finisher.offer(app._session_abandonment.decided_approvals)
            except Exception:
                logger.exception("Finishing stored decisions failed; it retries next interval.")
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=interval_seconds)
