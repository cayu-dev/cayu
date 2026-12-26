"""Leases that a slow machine can't use up, and that end when the test says so."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta

import pytest

# Longer than any start, however busy the machine: the worker must reach its crash.
LOST_WORKER_LEASE_SECONDS = 3600


def run_until_it_dies(code: str, *arguments: str, awaiting: str, **environment: str) -> None:
    """Run ``code`` in a process that must kill itself (exit 137) once ``awaiting`` happened."""

    limit = 60
    try:
        worker = subprocess.run(
            [sys.executable, "-c", code, *arguments],
            env={
                **os.environ,
                # The worker imports what this process does.
                "PYTHONPATH": os.pathsep.join(item for item in sys.path if item),
                **environment,
            },
            capture_output=True,
            text=True,
            timeout=limit,
        )
    except subprocess.TimeoutExpired as expired:
        pytest.fail(
            f"The worker did not die within {limit} seconds; it was to die once {awaiting}. "
            f"Its output: {(expired.stdout, expired.stderr)}"
        )
    assert worker.returncode == 137, (worker.stdout, worker.stderr)


async def recovery_claim_expired(store, session_id: str) -> None:
    """Wait until the claim a dead process left through ``end_recovery_claim_soon`` lapsed."""

    from cayu.sessions.recovery import _incomplete_recovery_claim_from_checkpoint

    limit = 10
    claim = None
    try:
        async with asyncio.timeout(limit):
            while True:
                claim = _incomplete_recovery_claim_from_checkpoint(
                    await store.load_checkpoint(session_id)
                )
                if claim is None or claim[1] <= datetime.now(UTC):
                    return
                await asyncio.sleep(0.05)
    except TimeoutError:
        pytest.fail(
            f"The dead process's recovery claim on {session_id} did not expire within "
            f"{limit} seconds: {claim}"
        )


async def end_recovery_claim_soon(app, session_id: str) -> None:
    """Leave the recovery claim this process holds one last second, just before it dies.

    The claim keeps its normal lease while the recovery works, and nothing renews it
    after the process is gone. The lease gets short in the same write that shortens the
    claim: a heartbeat that lands before it renews for the normal lease, so the claim
    cannot expire under this write, and one that lands after it keeps the claim short.
    """

    import cayu.runtime._recovery_ownership as recovery_ownership
    from cayu.sessions.recovery import (
        _INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY,
        _incomplete_recovery_claim_from_checkpoint,
    )

    held = _incomplete_recovery_claim_from_checkpoint(
        await app.session_store.load_checkpoint(session_id)
    )
    if held is None:
        return
    last_lease = timedelta(seconds=1)

    def shorten(_session, checkpoint, now):
        claim = _incomplete_recovery_claim_from_checkpoint(checkpoint)
        assert claim is not None and claim[0] == held[0] and claim[1] > now, (
            f"The recovery claim on {session_id} was lost before its process died: {claim}"
        )
        recovery_ownership._INCOMPLETE_RECOVERY_CLAIM_LEASE = last_lease
        marker = {
            **checkpoint[_INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY],
            "claim_expires_at": (now + last_lease).isoformat(),
            "renewed_at": now.isoformat(),
        }
        return {**checkpoint, _INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY: marker}

    await app.session_store.transform_checkpoint_with_store_time(session_id, shorten)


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


async def outlive_its_lease(task_store, clock, task_id: str) -> None:
    """Move the store's clock past the lease that a live worker holds now.

    The worker must keep renewing, or its claim is lost here. ``clock.value`` is the
    time the store decides leases by, so a slow machine can't use the lease up.
    """

    # One renewal can already be under way when the caller stops the handler, so
    # only a second one shows that the worker still renews.
    for _ in range(2):
        held = (await task_store.load_task(task_id)).lease_expires_at
        clock.value += (held - clock.value) / 2
        async with asyncio.timeout(30):
            while (await task_store.load_task(task_id)).lease_expires_at <= held:
                await asyncio.sleep(0.02)
        clock.value = held + timedelta(seconds=1)
