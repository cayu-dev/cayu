"""A process-wide bound on the knowledge checks one registry runs at once.

Checks are async and run on whatever event loop shows knowledge, so the bound can't be
an ``asyncio.Semaphore``, which belongs to one loop. :class:`CheckSlots` is a counting
semaphore shared by every loop and thread of the process: a check runs only while it
holds a slot, and a caller waits for one at most until its own deadline.

A waiter holds nothing while it waits: a change only wakes waiters, which then try
again, so a waiter whose loop never runs again leaks nothing.

Invariant: every change to what a waiter depends on (the slots held, and ``closed``) that
could let it go on is followed by ``_wake()``, outside the lock. Taking a slot only makes
one harder to get and needs no wake; a release and ``close`` wake. A waiter registers
under the same lock it checked the slots under, so no wake can fall between the two.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading


class CheckSlots:
    def __init__(self, limit: int) -> None:
        self._lock = threading.Lock()
        self._limit = limit
        self._held = 0
        self._closed = False
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = []

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def held(self) -> int:
        with self._lock:
            return self._held

    @property
    def waiting(self) -> int:
        with self._lock:
            return len(self._waiters)

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def close(self) -> None:
        """Take no more checks; waiting callers wake and are refused. Checks running now
        keep their slots until they end."""

        with self._lock:
            self._closed = True
        self._wake()

    def try_acquire(self, count: int = 1) -> bool:
        """Take ``count`` slots if that many are free now, without waiting; ``False`` (and
        none taken) when closed or fewer are free."""

        with self._lock:
            if self._closed or self._held + count > self._limit:
                return False
            self._held += count
            return True

    async def acquire(self, timeout: float, count: int = 1) -> bool:
        """Take ``count`` slots together, waiting at most ``timeout`` seconds; ``False``
        (and none taken) when closed or not that many came free in time."""

        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, timeout)
        while True:
            with self._lock:
                if self._closed:
                    return False
                if self._held + count <= self._limit:
                    self._held += count
                    return True
                if loop.time() >= deadline:
                    return False
                waiter: asyncio.Future[None] = loop.create_future()
                self._waiters.append((loop, waiter))
            try:
                await asyncio.wait({waiter}, timeout=max(0.0, deadline - loop.time()))
            finally:
                with self._lock, contextlib.suppress(ValueError):
                    self._waiters.remove((loop, waiter))
                if not waiter.done():
                    waiter.cancel()

    def release(self, count: int = 1) -> None:
        with self._lock:
            if self._held < count:
                raise RuntimeError("A check slot was released more often than taken.")
            self._held -= count
        self._wake()

    def _wake(self) -> None:
        with self._lock:
            waiters, self._waiters = self._waiters, []
        for loop, waiter in waiters:
            # A closed loop's waiter is gone with it; it held nothing.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_notify, waiter)


def _notify(waiter: asyncio.Future[None]) -> None:
    if not waiter.done():
        waiter.set_result(None)
