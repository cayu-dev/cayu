"""Give back an event side-effect claim that was committed but never reached its caller."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import partial

from cayu.sessions.event_delivery import (
    PersistedEventSideEffectClaim,
    PersistedEventSideEffectClaimLost,
)

logger = logging.getLogger(__name__)

_Claims = list[PersistedEventSideEffectClaim]


@asynccontextmanager
async def give_back_unreturned_claims(
    give_back: Callable[[PersistedEventSideEffectClaim], Awaitable[object]],
) -> AsyncIterator[_Claims]:
    """Yield a list for the claims a transaction is about to commit.

    A caller that stops waiting while the commit runs (recovery waits a limited time
    for each claim) never learns its claim, but the commit can still succeed. The
    delivery would then stay leased to nobody until the lease expires. So when the
    block fails, each listed claim is deferred, which spends no attempt. Deferring
    names the exact claim: one that was rolled back is refused and nothing changes.

    Best effort: if this fails too, recovery takes the delivery when its lease expires.
    """

    claims: _Claims = []
    try:
        yield claims
    except BaseException:
        for claim in claims:
            await _best_effort(partial(give_back, claim))
        raise


class LateGiveBacks:
    """Claims whose own commit has not ended yet, given back when it does.

    The caller has already stopped waiting, so nobody waits for these but the store that
    made the claims. Closing it leaves what remains to the lease.
    """

    def __init__(self) -> None:
        self._tasks: set[asyncio.Task[None]] = set()

    def start(self, give_back: Callable[[], Awaitable[object]]) -> None:
        task = asyncio.create_task(_best_effort(give_back), name="cayu-give-back-event-claim")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def close(self) -> None:
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _best_effort(give_back: Callable[[], Awaitable[object]]) -> None:
    try:
        await give_back()
    except PersistedEventSideEffectClaimLost:
        pass
    except Exception as exc:
        logger.warning(
            "Could not give back an unreturned event side-effect claim; recovery "
            "takes it when its lease expires: error_type=%s",
            type(exc).__name__,
        )
