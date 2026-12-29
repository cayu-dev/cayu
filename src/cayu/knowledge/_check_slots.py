"""A process-wide bound on the knowledge checks one registry runs at once.

Checks are async and run on whatever event loop shows knowledge, so the bound can't be
an ``asyncio.Semaphore``, which belongs to one loop. :class:`CheckSlots` is a counting
semaphore shared by every loop and thread of the process: a check runs only while it
holds a slot, and a caller waits for one at most until its own deadline.

A waiter holds nothing while it waits: a change only wakes eligible waiters up to the
free slots on each waiting event loop, which then try again, so a waiter whose loop
stalls or never runs again leaks nothing and never strands waiters on other loops.

Invariant: every change to what a waiter depends on (the slots held, and ``closed``) that
could let it go on is followed by ``_wake()``, outside the lock. Taking a slot only makes
one harder to get and needs no wake; a release and ``close`` wake. A waiter registers
under the same lock it checked the slots under, so no wake can fall between the two.
When a popped waiter cannot take its slots (cancellation, timeout, or fewer slots free by
the time it wakes), it cascades ``_wake(only_loop=loop)`` so no eligible waiter on its
loop is stranded; a closed loop's remaining waiters are dropped on ``RuntimeError``.
"""

from __future__ import annotations

import asyncio
import threading


class CheckSlots:
    def __init__(self, limit: int) -> None:
        self._lock = threading.Lock()
        self._limit = limit
        self._held = 0
        self._closed = False
        # Bucketed by event loop, then requested slot count (1..limit), each bucket
        # preserving FIFO order with strictly increasing arrival sequence numbers.
        self._waiters: dict[
            asyncio.AbstractEventLoop,
            dict[int, dict[asyncio.Future[None], int]],
        ] = {}
        self._waiting_count = 0
        self._seq = 0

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
            return self._waiting_count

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

    def _remove_waiter(
        self, loop: asyncio.AbstractEventLoop, count: int, waiter: asyncio.Future[None]
    ) -> bool:
        """Remove ``waiter`` from ``loop``'s bucket ``count`` if still queued; return
        whether it was."""

        with self._lock:
            buckets = self._waiters.get(loop)
            if buckets is None:
                return False
            bucket = buckets.get(count)
            if bucket is None or waiter not in bucket:
                return False
            del bucket[waiter]
            if not bucket:
                del buckets[count]
                if not buckets:
                    del self._waiters[loop]
            self._waiting_count -= 1
            return True

    async def acquire(self, timeout: float, count: int = 1) -> bool:
        """Take ``count`` slots together, waiting at most ``timeout`` seconds; ``False``
        (and none taken) when closed or not that many came free in time."""

        if count < 1:
            raise ValueError("count must be at least 1.")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, timeout)
        woken = False
        while True:
            cascade = False
            waiter: asyncio.Future[None] | None = None
            with self._lock:
                if self._closed or count > self._limit:
                    return False
                if self._held + count <= self._limit:
                    self._held += count
                    return True
                if woken:
                    # Popped by _wake() but couldn't acquire count slots; another waiter
                    # on this loop needing fewer slots may fit in what is free now.
                    cascade = True
                    woken = False
                if loop.time() < deadline:
                    waiter = loop.create_future()
                    self._seq += 1
                    buckets = self._waiters.setdefault(loop, {})
                    bucket = buckets.setdefault(count, {})
                    bucket[waiter] = self._seq
                    self._waiting_count += 1
            if cascade:
                self._wake(only_loop=loop)
            if waiter is None:
                return False
            try:
                await asyncio.wait({waiter}, timeout=max(0.0, deadline - loop.time()))
            except BaseException:
                was_queued = self._remove_waiter(loop, count, waiter)
                if not waiter.done():
                    waiter.cancel()
                if not was_queued:
                    self._wake(only_loop=loop)
                raise
            was_queued = self._remove_waiter(loop, count, waiter)
            if not waiter.done():
                waiter.cancel()
            woken = not was_queued

    def release(self, count: int = 1) -> None:
        with self._lock:
            if self._held < count:
                raise RuntimeError("A check slot was released more often than taken.")
            self._held -= count
        self._wake()

    def _wake(self, *, only_loop: asyncio.AbstractEventLoop | None = None) -> None:
        to_wake: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = []
        with self._lock:
            if self._closed:
                for loop, buckets in self._waiters.items():
                    for bucket in buckets.values():
                        for waiter in bucket:
                            to_wake.append((loop, waiter))
                self._waiters.clear()
                self._waiting_count = 0
            else:
                free = self._limit - self._held
                if free <= 0:
                    return
                loops = (
                    [only_loop]
                    if only_loop is not None and only_loop in self._waiters
                    else list(self._waiters)
                    if only_loop is None
                    else []
                )
                for loop in loops:
                    buckets = self._waiters.get(loop)
                    if not buckets:
                        continue
                    remaining = free
                    while remaining > 0 and buckets:
                        best_count: int | None = None
                        best_waiter: asyncio.Future[None] | None = None
                        best_seq = -1
                        for needed, bucket in buckets.items():
                            if needed > remaining:
                                continue
                            waiter, seq = next(iter(bucket.items()))
                            if best_count is None or seq < best_seq:
                                best_count = needed
                                best_waiter = waiter
                                best_seq = seq
                        if best_count is None:
                            break
                        assert best_waiter is not None
                        bucket = buckets[best_count]
                        del bucket[best_waiter]
                        if not bucket:
                            del buckets[best_count]
                        self._waiting_count -= 1
                        to_wake.append((loop, best_waiter))
                        remaining -= best_count
                    if not buckets:
                        del self._waiters[loop]
        if not to_wake:
            return
        closed_loops: set[asyncio.AbstractEventLoop] = set()
        for loop, waiter in to_wake:
            if loop in closed_loops:
                continue
            try:
                loop.call_soon_threadsafe(_notify, waiter)
            except RuntimeError:
                # A closed loop's waiters are gone with it; drop any left for it.
                closed_loops.add(loop)
        if closed_loops:
            with self._lock:
                for loop in closed_loops:
                    dropped = self._waiters.pop(loop, None)
                    if dropped is not None:
                        self._waiting_count -= sum(len(bucket) for bucket in dropped.values())


def _notify(waiter: asyncio.Future[None]) -> None:
    if not waiter.done():
        waiter.set_result(None)
