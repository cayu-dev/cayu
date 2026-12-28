"""Wait, from a test's event loop, for something a worker thread does.

``asyncio.wait_for(asyncio.to_thread(event.wait), timeout=2)`` stops the caller after two
seconds, not the thread: ``asyncio.run`` then waits for that thread, and when nothing sets the
event any more the test hangs instead of failing. These helpers keep no thread of their own.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Coroutine
from typing import Any, TypeVar

T = TypeVar("T")

# A worker that starts late on a busy machine is no fault, so this only has to end a wait for
# one that never comes. The shortest CI job with these tests stops after 5 minutes and runs 10
# of them in one pytest call, which reports its failures at the end: with 30 seconds each, all
# of them can fail and still be reported.
WORKER_WAIT_LIMIT_S = 5 * 60 / 10

# How often the loop looks at the event. It only decides how soon the test goes on.
_LOOK_EVERY_S = 0.005


async def worker_reaches(
    event: threading.Event, operation: asyncio.Future[Any] | None = None
) -> None:
    """Return once a worker thread has set ``event``.

    Fails at once when ``operation``, the call the worker runs for, ends without setting it,
    with the operation's own error as the cause.
    """
    try:
        async with asyncio.timeout(WORKER_WAIT_LIMIT_S):
            while not event.is_set():
                # Look again: the worker may have set it, and the operation ended, just now.
                if operation is not None and operation.done() and not event.is_set():
                    cause = None if operation.cancelled() else operation.exception()
                    raise AssertionError(
                        "the operation ended before its worker got there"
                    ) from cause
                await asyncio.sleep(_LOOK_EVERY_S)
    except TimeoutError:
        raise AssertionError(
            f"the worker did not get there within {WORKER_WAIT_LIMIT_S:g} seconds"
        ) from None


async def releasing(release: threading.Event, scenario: Coroutine[Any, Any, T]) -> T:
    """Run ``scenario`` and set ``release`` when it ends, so a failure leaves no worker blocked."""
    try:
        return await scenario
    finally:
        release.set()
