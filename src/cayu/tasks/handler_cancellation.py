"""Tell a running task handler that its task was asked to stop."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from enum import StrEnum


class TaskCancellationRequested(RuntimeError):
    """A new ``app.run`` or model call was refused because its task was asked to stop."""


class TaskStopRequest(StrEnum):
    """Why a task's handler is told to stop."""

    #: Someone asked to cancel the task, or it is already cancelled.
    CANCELLED = "cancelled"
    #: The task was only fenced because its worker lost it. Nobody cancelled it.
    WORKER_LOST = "worker_lost"
    #: The worker's time limit cancelled the handler. Nobody cancelled the task, and
    #: no store answers this: the worker that holds the claim says it.
    TIME_LIMIT = "time_limit"


class TaskCancellationSignal:
    """Whether the task a handler is running has been asked to stop.

    ``run_task_worker`` binds one around every handler call and requests it as
    soon as its heartbeat sees a cancellation request for the task (for
    example from ``cayu task cancel``). Handler code reads it with
    :func:`current_task_cancellation`: ``requested`` is true from then on and
    ``wait()`` returns, so work that is not an ``app.run`` (a subprocess, a
    thread, an external call) can stop cooperatively. While a requested signal
    is bound, a new top-level ``app.run`` is refused with
    :class:`TaskCancellationRequested`.

    The worker also sets it when it loses the task and when its time limit cancels
    the handler, so work that the handler shields from its own cancellation and
    joins stops too. ``reason`` tells these apart from a cancellation. No model call
    starts after either; a new top-level ``app.run`` after the time limit raises
    ``ExecutionDeadlineExceeded``, as it does from the start of the grace period.

    ``ask`` answers whether the task was asked to stop, from its store. Every
    model call that starts inside the handler awaits it once, unless the
    signal is already requested, so no call starts after the request was
    stored; an answer other than ``None`` also requests the signal. If it
    raises, the model call is not made and the error surfaces.

    A hand-written worker can create one, ``bind()`` it around its own handler
    and call ``request()`` when it learns the task should stop. Without
    ``ask``, a model call can still start between the request and that call::

        TaskCancellationSignal(ask=lambda: store.load_task_stop_request(task.id))
    """

    def __init__(self, *, ask: Callable[[], Awaitable[TaskStopRequest | None]] | None = None):
        self._requested = asyncio.Event()
        self._reason: TaskStopRequest | None = None
        # Whether the handler was cancelled in the same event-loop turn.
        self._with_cancellation = False
        self._ask = ask

    @property
    def requested(self) -> bool:
        return self._reason is not None

    @property
    def reason(self) -> TaskStopRequest | None:
        """Why the handler was told to stop, or ``None`` while it wasn't."""
        return self._reason

    def request(self) -> None:
        """Mark the task as cancelled, which also replaces any other reason to stop."""
        self._reason = TaskStopRequest.CANCELLED
        self._requested.set()

    def _request_without_cancellation(
        self, reason: TaskStopRequest, *, handler_cancelled: bool = False
    ) -> None:
        """Stop the handler for a ``reason`` that is nobody's cancellation."""

        if not self.requested:
            self._reason = reason
            self._with_cancellation = handler_cancelled
            self._requested.set()

    def _request_for_time_limit(self) -> None:
        """Stop the handler as its time limit cancels it, in the same event-loop turn.

        The reason can be read at once. Waiters wake a turn later, after the cancellation:
        one woken first can finish an enclosing ``wait_for`` that then swallows the
        cancellation (Python 3.11).
        """

        if not self.requested:
            self._reason = TaskStopRequest.TIME_LIMIT
            self._with_cancellation = True
            asyncio.get_running_loop().call_soon(self._requested.set)

    async def _asked_to_stop(self) -> bool:
        """Whether the task was asked to stop by the time this was called."""

        if not self.requested and self._ask is not None:
            # One read per caller: joining a read that is already under way could
            # return an answer from before a request that this caller must see.
            answer = await self._ask()
            if answer is TaskStopRequest.CANCELLED:
                self.request()
            elif answer is not None:
                self._request_without_cancellation(answer)
        return self.requested

    async def wait(self) -> None:
        """Return once the task has been asked to stop."""
        await self._requested.wait()

    @contextmanager
    def bind(self) -> Iterator[TaskCancellationSignal]:
        """Make this the signal :func:`current_task_cancellation` returns inside the block."""
        token = _CURRENT.set((self, _CURRENT.get()))
        try:
            yield self
        finally:
            _CURRENT.reset(token)


_Binding = tuple[TaskCancellationSignal, "_Binding | None"]
_CURRENT: ContextVar[_Binding | None] = ContextVar("cayu_task_cancellation", default=None)


def current_task_cancellation() -> TaskCancellationSignal | None:
    """The cancellation signal of the task handler running this code, if any."""
    binding = _CURRENT.get()
    return None if binding is None else binding[0]


def _enclosing_task_cancellation_requested() -> bool:
    """Whether any enclosing handler has been asked to stop, including outer bindings."""
    binding = _CURRENT.get()
    while binding is not None:
        signal, binding = binding
        if signal.requested:
            return True
    return False


def _enclosing_handler_cancelled_with_signal() -> bool:
    """Whether a cancellation of an enclosing handler is on its way, sent with its signal.

    A task that was asked to stop is signalled first and cancelled only after its grace.
    """

    binding = _CURRENT.get()
    while binding is not None:
        signal, binding = binding
        if signal._with_cancellation:
            return True
    return False


def _enclosing_task_cancelled() -> bool:
    """Whether any enclosing handler's task was cancelled, not lost or out of time."""

    binding = _CURRENT.get()
    while binding is not None:
        signal, binding = binding
        if signal.reason is TaskStopRequest.CANCELLED:
            return True
    return False


def _captured_task_cancellation() -> Callable[[], AbstractContextManager[None]]:
    """Take this code's enclosing signals along to work that another context runs.

    An external agent's model and tool requests arrive in the gateway's own
    context. Entering what this returns puts them inside the handler again.
    """

    captured = _CURRENT.get()

    @contextmanager
    def bound() -> Iterator[None]:
        token = _CURRENT.set(captured)
        try:
            yield
        finally:
            _CURRENT.reset(token)

    return bound


def refuse_run_after_task_cancellation() -> None:
    """Refuse a new top-level run once any enclosing task was asked to stop.

    A time limit refuses it by itself, with its own error (``admit_handler_run``).
    """
    binding = _CURRENT.get()
    while binding is not None:
        signal, binding = binding
        if signal.reason not in {None, TaskStopRequest.TIME_LIMIT}:
            raise TaskCancellationRequested(
                "The task running this handler was asked to stop; new runs are refused."
            )


async def refuse_model_call_after_task_cancellation() -> None:
    """Refuse a model call that would start after any enclosing task was asked to stop.

    Every place that starts a provider call awaits this right before it records
    the call as started. A request that is stored later finds a call that has
    already started. Outside a task handler it does nothing.
    """

    # A signal that is already set answers for every task without a read.
    stopped = _enclosing_task_cancellation_requested()
    binding = _CURRENT.get()
    while not stopped and binding is not None:
        signal, binding = binding
        stopped = await signal._asked_to_stop()
    if stopped:
        raise TaskCancellationRequested(
            "The task running this handler was asked to stop or passed its time limit; "
            "no further model call is made."
        )
