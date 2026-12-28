"""Hand a parked egress sandbox to the application's adoption handler.

The registry of parked allocations is a sandbox's only owner once its session's
environment is released. So every finalization that parks has to go through here: the
first attempt, and each retry of a failed one.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from cayu.egress.transitions import (
    EgressAuthorityAdoptionHandler,
    _complete_egress_authority_allocation_parking,
    _discard_egress_authority_allocation_parking_reservation,
    _ParkedEgressAllocation,
    _reserve_egress_authority_allocation_parking,
)
from cayu.environments.bindings import WorkspaceSnapshot
from cayu.environments.factory import EnvironmentFactoryResult
from cayu.runners.base import Runner

#: The snapshot, and a caller cancellation that the runner held back while it parked,
#: with the number of requests it consumed.
FinalizedAllocation = tuple[WorkspaceSnapshot | None, asyncio.CancelledError | None, int]


class EgressAllocationParking:
    """One session environment's handoff, kept until the handler owns its sandbox."""

    def __init__(
        self,
        handler: EgressAuthorityAdoptionHandler,
        *,
        session_id: str,
        environment_name: str | None,
        fingerprint: str,
        factory_result: EnvironmentFactoryResult,
        max_parked_allocations: int,
    ) -> None:
        if environment_name is None:
            raise AssertionError("Egress parking lost its environment name.")
        runner = factory_result.environment.runner
        if not isinstance(runner, Runner):
            raise TypeError("Parked egress allocation lost its managed runner.")
        take_cancellation = getattr(runner, "_take_authority_parking_cancellation", None)
        if not callable(take_cancellation):
            raise TypeError("Parked egress allocation lost its cancellation owner.")
        self._handler = handler
        self._session_id = session_id
        self._environment_name = environment_name
        self._fingerprint = fingerprint
        self._factory_result = factory_result
        self._max_parked_allocations = max_parked_allocations
        self._runner = runner
        self._take_cancellation: Callable[[], tuple[asyncio.CancelledError | None, int]] = (
            take_cancellation
        )
        self._finalized = False
        self._reservation: _ParkedEgressAllocation | None = None

    async def finalize(
        self, finalize_binding: Callable[[], Awaitable[WorkspaceSnapshot | None]]
    ) -> FinalizedAllocation:
        """Finalize with a reservation, so that a sandbox is never parked without an owner."""
        if self._finalized:
            # A binding can't be finalized twice, and a later turn may be using the
            # sandbox by now.
            return None, None, 0
        if self._closed:
            # The application discarded the sandbox after an attempt that failed. There
            # is nothing left to register.
            return await finalize_binding(), None, 0
        # An earlier attempt that failed after parking left its reservation, which this
        # returns. It refuses before the sandbox changes if there is no capacity.
        reservation = _reserve_egress_authority_allocation_parking(
            self._handler,
            session_id=self._session_id,
            environment_name=self._environment_name,
            fingerprint=self._fingerprint,
            factory_result=self._factory_result,
            max_parked_allocations=self._max_parked_allocations,
        )
        self._reservation = reservation
        with reservation.parking_attempt():
            # One held back by an earlier attempt belonged to that attempt's caller.
            self._take_cancellation()
            try:
                if (discard := reservation.release_task) is not None and not discard.done():
                    # A discard got here first. Let it finish with the runner, which waits
                    # for nothing that this attempt holds.
                    await asyncio.wait({discard})
                snapshot = await finalize_binding()
            except BaseException:
                if not self._parked:
                    self._discard(reservation)
                raise
            self._finalized = True
            if self._closed:
                # A discard ended the sandbox. If one is still settling, it removes the entry.
                self._discard(reservation)
            else:
                _complete_egress_authority_allocation_parking(
                    self._handler, reservation=reservation
                )
            return snapshot, *self._take_cancellation()

    def binding_released(self) -> None:
        """Hand over a sandbox whose binding failed after parking and won't be retried.

        The sandbox itself reached its verified boundary, and a binding that is released
        after a failure doesn't need its finalization to succeed. No later attempt will
        complete the reservation, so without this no adoption could ever use it.
        """
        reservation = self._reservation
        if (
            self._finalized
            or reservation is None
            or reservation.draining
            or self._closed
            or not self._parked
        ):
            return
        # It belonged to the caller of the failed attempt, not to the adopting one.
        self._take_cancellation()
        self._finalized = True
        _complete_egress_authority_allocation_parking(self._handler, reservation=reservation)

    @property
    def _closed(self) -> bool:
        return getattr(self._runner, "is_closed", False) is True

    @property
    def _parked(self) -> bool:
        return getattr(self._runner, "is_parked_for_authority_adoption", False) is True

    def _discard(self, reservation: _ParkedEgressAllocation) -> None:
        # A discard that is under way owns its entry until it has settled.
        if not reservation.draining:
            _discard_egress_authority_allocation_parking_reservation(
                self._handler, reservation=reservation
            )


async def finalize_allocation(
    parking: EgressAllocationParking | None,
    finalize_binding: Callable[[], Awaitable[WorkspaceSnapshot | None]],
) -> FinalizedAllocation:
    """Finalize a binding, handing its sandbox over if the session parks it."""
    if parking is None:
        return await finalize_binding(), None, 0
    return await parking.finalize(finalize_binding)
