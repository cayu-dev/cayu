"""The worker process was asked to stop, as its task workers see it.

``cayu worker`` sets this on SIGTERM or SIGINT. It is more than the ``stop`` event an
entrypoint gets: a drain sets that one too, and then handlers finish in their own time. When
the process itself is going, a restartable task's handler is cancelled at once and its task
handed back to the queue, since a handler still running at the end of the grace is killed with
the process and its task then waits out the lease.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_PROCESS_STOP: ContextVar[asyncio.Event | None] = ContextVar("cayu_process_stop", default=None)


@contextmanager
def process_stop(event: asyncio.Event) -> Iterator[None]:
    """Task workers started inside see the process as stopping once ``event`` is set."""

    token = _PROCESS_STOP.set(event)
    try:
        yield
    finally:
        _PROCESS_STOP.reset(token)


def process_stop_event() -> asyncio.Event | None:
    return _PROCESS_STOP.get()


def process_stopping() -> bool:
    event = _PROCESS_STOP.get()
    return event is not None and event.is_set()
