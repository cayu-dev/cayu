"""Draining an application's environments and the egress sandboxes that they park.

Kept apart from ``CayuApp``, whose ``drain_environment_cleanups`` and
``discard_parked_egress_allocations`` document the results.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from cayu._application_environment_maintenance import release_idle_environment_resources
from cayu._validation import require_durable_clean_nonblank
from cayu.egress.transitions import (
    EgressAuthorityAdoptionHandler,
    _drain_parked_egress_authority_allocations,
)
from cayu.runtime._environment_egress_parking import egress_parking_owners, settle_egress_parking
from cayu.runtime._environment_lifecycle import _PROCESS_ENVIRONMENT_LIFECYCLES
from cayu.runtime._isolated_tool_process import (
    retry_retained_isolated_tool_cleanups,
    wait_for_retained_isolated_tool_cleanups,
)

if TYPE_CHECKING:
    from cayu.applications import CayuApp


def process_may_park_egress_sandbox(
    handler: EgressAuthorityAdoptionHandler, session_id: str
) -> bool:
    """Whether any application that shares ``handler`` still has an environment of
    ``session_id`` whose sandbox it may park: see ``egress_parking_owners``."""

    return any(
        lifecycle._egress_authority_adoption_handler is handler
        and egress_parking_owners(lifecycle, session_id)
        for lifecycle in tuple(_PROCESS_ENVIRONMENT_LIFECYCLES)
    )


async def drain_application_environments(
    app: CayuApp, *, timeout_s: float, deadline: float
) -> bool:
    """Settle retained environments, parked sandboxes, idle resources and isolated tools."""

    loop = asyncio.get_running_loop()
    # Retry failed isolated tool cleanups first, so a slow cleanup below
    # cannot use up the budget before this attempt retried them.
    retry_retained_isolated_tool_cleanups(app._admission)
    handler = app._egress_authority_adoption_handler
    parked_drained = True
    if handler is not None:
        # The others wait until the retained cleanups below had their retry.
        parked_drained = await _drain_parked_egress_authority_allocations(
            handler, timeout_s=timeout_s, ready_only=True
        )
    remaining = deadline - loop.time()
    if remaining <= 0:
        return False
    retained_drained = await app._environment_lifecycle.drain_retained_cleanups(
        timeout_s=remaining,
    )
    if handler is not None:
        if retained_drained:
            # That doesn't count an environment whose first finalization still runs.
            retained_drained = await settle_egress_parking(
                app._environment_lifecycle, timeout_s=max(0.001, deadline - loop.time())
            )
        # A retained cleanup may just have parked its sandbox, even at the deadline.
        parked_drained = await _drain_parked_egress_authority_allocations(
            handler, timeout_s=max(0.001, deadline - loop.time())
        )
    idle_released = await release_idle_environment_resources(
        app._environment_registry,
        app._idle_resource_releases,
        close=False,
        deadline=deadline,
    )
    # Isolated tool processes whose cleanup outlived their call. An
    # exhausted budget still reports settled when none is pending.
    isolated_drained = await wait_for_retained_isolated_tool_cleanups(
        app._admission, timeout_s=max(0.0, deadline - loop.time())
    )
    return retained_drained and parked_drained and idle_released and isolated_drained


async def discard_session_parked_egress(app: CayuApp, session_id: str, *, timeout_s: float) -> bool:
    """Settle one session's parking environments, then discard what is parked."""

    handler = app._egress_authority_adoption_handler
    if handler is None:
        return True
    session_id = require_durable_clean_nonblank(session_id, "session_id")
    loop = asyncio.get_running_loop()
    started = loop.time()
    settled = await settle_egress_parking(
        app._environment_lifecycle, session_id, timeout_s=timeout_s
    )
    drained = await _drain_parked_egress_authority_allocations(
        handler,
        timeout_s=max(0.001, started + timeout_s - loop.time()),
        session_id=session_id,
    )
    # A failed handoff restore holding this session's run fence settles
    # once its allocation is no longer parked.
    app._environment_lifecycle.retire_settled_environment_handoff_restores()
    return settled and drained and not process_may_park_egress_sandbox(handler, session_id)
