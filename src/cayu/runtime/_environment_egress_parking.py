"""Which session environments still have a sandbox to park, and settling them.

The adoption handler's registry knows only sandboxes that are parked or in an attempt.
This reads the environments that the process owns, so that a drain, a discard and a
session deletion get the same answer between two attempts too.
"""

from __future__ import annotations

import asyncio
from math import isfinite
from typing import TYPE_CHECKING

from cayu._workspace_mutation import WorkspaceMutationSettlementError
from cayu.runtime._workspace_save_retries import WorkspaceSaveRetries

if TYPE_CHECKING:
    from cayu.runtime import _runtime_records as runtime_records
    from cayu.runtime._environment_lifecycle import EnvironmentLifecycle, _ActiveEnvironmentSetup
    from cayu.runtime.execution_profiles import ExecutionProfileIdentity


def parks_for_egress_adoption(
    lifecycle: EnvironmentLifecycle,
    registered_environment: runtime_records.RegisteredEnvironment | None,
    execution_profile: ExecutionProfileIdentity | None,
) -> bool:
    """Whether finalizing this environment parks its sandbox for the adoption handler."""

    return (
        lifecycle._egress_authority_adoption_handler is not None
        and registered_environment is not None
        and registered_environment.retained_factory_result is not None
        and registered_environment.live_allocation_fingerprint is not None
        and execution_profile is not None
        and execution_profile.egress_authority is not None
    )


def egress_parking_owners(
    lifecycle: EnvironmentLifecycle, session_id: str | None = None
) -> dict[str, _ActiveEnvironmentSetup]:
    """The environments whose sandbox is being parked or waits for a retry of that.

    The handler's registry knows a sandbox only while an attempt runs and once it is
    parked, so between two attempts only this shows that one is left. For one session
    this includes a turn that still runs and will park its sandbox when it ends.
    """

    return {
        owned_session_id: owner
        for owned_session_id, owner in lifecycle._active_environment_setups.items()
        if session_id in (None, owned_session_id)
        and (
            owner.egress_parking is not None
            or (
                owner.cleanup_retry_outcome is None
                and (session_id is not None or owner.cleanup_started)
                and parks_for_egress_adoption(
                    lifecycle, owner.registered_environment, owner.execution_profile
                )
            )
        )
    }


async def settle_egress_parking(
    lifecycle: EnvironmentLifecycle, session_id: str | None = None, *, timeout_s: float
) -> bool:
    """Wait for ``egress_parking_owners``, retrying each retained one once.

    Returns whether none is left. A save that fails again keeps its environment and
    returns False without waiting for the deadline; another call tries it again. So
    does a turn that still runs, which may take any time.
    """

    if type(timeout_s) not in {int, float} or not isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be a finite positive number.")
    loop = asyncio.get_running_loop()
    deadline = loop.time() + float(timeout_s)
    saves = WorkspaceSaveRetries(lifecycle._active_environment_setups.values())
    seen: set[str] = set()
    while True:
        owners = egress_parking_owners(lifecycle, session_id)
        seen.update(owners)
        if not owners and not any(map(lifecycle._retained_environment_ends.attempting, seen)):
            break
        if any(not owner.cleanup_started for owner in owners.values()):
            return False
        if owners and saves.only_failed_remain(owners.values()):
            return False
        fence_unavailable = False
        ready = {name: owner for name, owner in owners.items() if owner.cleanup_ready_for_retry}
        try:
            async with asyncio.timeout_at(deadline):
                for owner in ready.values():
                    fence = owner.registered_environment.workspace_mutation_fence
                    try:
                        await fence.wait_until_available()
                    except WorkspaceMutationSettlementError:
                        fence_unavailable = True
                if ready:
                    await lifecycle._settle_retained_environment_cleanups(saves, only=ready)
                if fence_unavailable:
                    return False
                await asyncio.sleep(0.05)
        except TimeoutError:
            return False
    # A retired environment's run fence is released right after it. Whoever deletes
    # the session next needs that done.
    releases = {
        task
        for (owned_session_id, _), task in lifecycle._deferred_run_fence_release_tasks.items()
        if owned_session_id in seen
        and not task.done()
        and not lifecycle._has_retained_environment_cleanup(owned_session_id)
    }
    if releases:
        _, pending = await asyncio.wait(releases, timeout=max(0.0, deadline - loop.time()))
        return not pending
    return True
