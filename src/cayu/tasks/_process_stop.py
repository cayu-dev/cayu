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
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from cayu._owner_cancellation import cancel_owned_task

if TYPE_CHECKING:
    from cayu.tasks.handoff import TaskParkedWait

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


@dataclass
class HandlerCut:
    """One handler call, and whether it is cancelled only because its worker's process ends.

    Whoever calls the handler cancels it through this, so work that can outlive the process
    needn't guess who stopped it. A cancellation from anywhere else, earlier or later, is a stop
    like any other.
    """

    task_id: str
    handler: asyncio.Task[Any] | None = None
    # Set while a run in the handler can be left to the next process.
    can_leave: asyncio.Event = field(default_factory=asyncio.Event)
    # What such a run left the task to wait for, and the run epoch of its session.
    left: tuple[TaskParkedWait, int] | None = None
    _requests: int | None = None

    @contextmanager
    def bind(self) -> Iterator[None]:
        """Tasks created inside see this as their handler's."""

        token = _HANDLER_CUT.set(self)
        try:
            yield
        finally:
            _HANDLER_CUT.reset(token)

    def cancel(self) -> bool:
        """Cancel the handler as its owner, because the process ends."""

        handler = self.handler
        assert handler is not None
        alone = handler.cancelling() == 0
        cancelled = cancel_owned_task(handler)
        if cancelled and alone:
            self._requests = handler.cancelling()
        return cancelled

    @property
    def only_the_process_ends(self) -> bool:
        handler, requests = self.handler, self._requests
        return handler is not None and requests is not None and handler.cancelling() == requests


_HANDLER_CUT: ContextVar[HandlerCut | None] = ContextVar("cayu_handler_cut", default=None)


def handler_cut() -> HandlerCut | None:
    return _HANDLER_CUT.get()
