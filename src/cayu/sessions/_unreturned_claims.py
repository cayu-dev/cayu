"""Give back a claim that was committed but never reached its caller."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable
from functools import partial
from typing import Any, Generic, Protocol, TypeVar

logger = logging.getLogger(__name__)

_Claim = TypeVar("_Claim")


class UnreturnedClaims(Generic[_Claim]):
    """A list for the claims that the block's transaction is about to commit.

    A caller that stops waiting while the commit runs (recovery and event watchers wait a
    limited time for each claim) never learns its claim, but the commit can still succeed.
    The work would then stay leased to nobody until the lease expires. So when the block
    fails, each listed claim is given back, which spends no attempt. A claim that left the
    block was returned, and is its caller's.

    ``give_back`` names the exact claim. It changes nothing, and raises nothing, when that
    claim was rolled back or isn't the current one any more.

    Best effort: if this fails too, the claim ends with its lease.
    """

    def __init__(
        self,
        give_back: Callable[[_Claim], Awaitable[object]],
        running: set[UnreturnedClaims[Any]],
    ) -> None:
        self._give_back = give_back
        self._claims: list[_Claim] = []
        self._running = running
        self._task: asyncio.Task[Any] | None = None
        self._failed = False
        self.ended = asyncio.Event()

    @property
    def caller_left(self) -> bool:
        return self._failed or (self._task is not None and self._task.cancelling() > 0)

    async def __aenter__(self) -> list[_Claim]:
        self._task = asyncio.current_task()
        self._running.add(self)
        return self._claims

    async def __aexit__(self, _type: object, error: BaseException | None, _tb: object) -> None:
        try:
            if error is not None:
                self._failed = True
                for claim in self._claims:
                    await _best_effort(partial(self._give_back, claim))
        finally:
            self._running.discard(self)
            self.ended.set()


class _GiveBack(Protocol):
    def __call__(self, *, wait: bool) -> Awaitable[bool]: ...


class GiveBacks:
    """What a store still has to give back, also after the caller has stopped waiting."""

    def __init__(self) -> None:
        self._running: set[UnreturnedClaims[Any]] = set()
        self._tasks: set[asyncio.Task[None]] = set()

    def claims(self, give_back: Callable[[_Claim], Awaitable[object]]) -> UnreturnedClaims[_Claim]:
        return UnreturnedClaims(give_back, self._running)

    async def give_back(self, attempt: _GiveBack) -> None:
        """Run ``attempt`` now, and once more in the background if it found the row locked."""

        if await attempt(wait=False):
            return
        # The claim's own transaction still holds the row, and only the server knows
        # for how long. The caller has given up, so it must not wait for that.
        waiting: Callable[[], Awaitable[Any]] = partial(attempt, wait=True)
        task = asyncio.create_task(_best_effort(waiting), name="cayu-give-back-claim")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def close(self, *, limit_s: float | None = None) -> None:
        """Finish what can be finished now. Call this while the store still has its connection.

        A caller that was cancelled can leave its claim to commit after the store began to
        close, so wait for those. A commit the server still holds is left to the lease.

        ``limit_s`` ends the whole wait, for a database that doesn't answer: what remains
        is left to the lease too.
        """

        loop = asyncio.get_running_loop()
        deadline = None if limit_s is None else loop.time() + limit_s

        async def finish(tasks: Iterable[asyncio.Task[Any]]) -> bool:
            limit = None if deadline is None else max(0, deadline - loop.time())
            _, pending = await asyncio.wait(tasks, timeout=limit)
            return not pending

        while unreturned := [claims for claims in self._running if claims.caller_left]:
            ended = [asyncio.create_task(claims.ended.wait()) for claims in unreturned]
            try:
                if not await finish(ended):
                    break
            finally:
                for waiting in ended:
                    waiting.cancel()
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await finish(tasks)


async def _best_effort(give_back: Callable[[], Awaitable[object]]) -> None:
    try:
        await give_back()
    except Exception as exc:
        logger.warning(
            "Could not give back an unreturned claim; it ends with its lease: error_type=%s",
            type(exc).__name__,
        )
