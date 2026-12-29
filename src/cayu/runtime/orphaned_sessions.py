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
from math import isfinite
from typing import TYPE_CHECKING

from cayu.runtime.application_lifecycle import ApplicationAdmissionsSealed, ReleaseDraining
from cayu.sessions.recovery import IncompleteSessionRecoveryAction

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.runtime._stored_approval_finisher import StoredApprovalFinisher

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


async def _reconcile_until(
    app: CayuApp,
    stop: asyncio.Event,
    interval_seconds: float,
    inactive_for_seconds: int,
    finisher: StoredApprovalFinisher | None,
) -> None:
    store_read = False
    while not stop.is_set():
        try:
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
        if finisher is not None:
            try:
                if store_read:
                    finisher.offer(app._session_abandonment.decided_approvals)
                else:
                    await finisher.read_store()
                    store_read = True
            except Exception:
                logger.exception("Reading the stored decisions failed; it retries next interval.")
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=interval_seconds)
