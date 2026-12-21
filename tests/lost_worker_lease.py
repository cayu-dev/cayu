"""The lease of a worker that a test kills: long while it lives, and really expired after."""

from __future__ import annotations

import asyncio
from datetime import timedelta

# Longer than any start, however busy the machine: the worker must reach its crash.
LOST_WORKER_LEASE_SECONDS = 3600


async def end_recovery_claim_soon(app, session_id: str) -> None:
    """Renew the recovery claim this process holds for one last second, just before it dies.

    The claim keeps its normal lease while the recovery works, and nothing renews it
    after the process is gone.
    """

    import cayu.runtime._recovery_ownership as recovery_ownership
    from cayu.sessions.recovery import _incomplete_recovery_claim_from_checkpoint

    claim = _incomplete_recovery_claim_from_checkpoint(
        await app.session_store.load_checkpoint(session_id)
    )
    if claim is None:
        return
    recovery_ownership._INCOMPLETE_RECOVERY_CLAIM_LEASE = timedelta(seconds=1)
    renewed_until = await app._recovery_ownership.renew_claim(session_id, claim[0])
    assert renewed_until is not None


async def expire_lost_worker_lease(task_store, task_id: str) -> None:
    """Let the dead worker's lease run out on the store's own clock.

    Its last renewal becomes one that ends a second from now. Nothing renews it
    again, so it expires as it would have, without the test waiting for all of it.
    """

    task = await task_store.load_task(task_id)
    renewed = await task_store.heartbeat(
        task.id, task.worker_id, claim_generation=task.claim_generation, extend_seconds=1
    )
    while await task_store.lease_clock() <= renewed.lease_expires_at:
        await asyncio.sleep(0.02)
