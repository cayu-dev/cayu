from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Iterable, Iterator, Sequence
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from typing import Any, Generic, TypeVar, cast

from cayu._owner_cancellation import internal_cancel, internal_uncancel

_ResultT = TypeVar("_ResultT")

# The task that consumed its own cancellation to finish cleanup and has not
# redelivered it yet. Compared by identity, so a task created from this context
# does not inherit the state.
_CONSUMED_CANCELLATION_OWNER: ContextVar[asyncio.Task[Any] | None] = ContextVar(
    "cayu_consumed_cancellation_owner", default=None
)


class ConsumedCancellationScope:
    """Keep consumed-cancellation state inside one unit of work, such as a run.

    A run that handles its interruption consumes the cancellation and then
    returns normally, without redelivering it. Entering ``step()`` around each
    advance of that run gives the run its own state, starting from none, and
    restores the caller's state afterwards, so a later run in the same task
    does not inherit the finished interruption.
    """

    def __init__(self) -> None:
        self._owner: asyncio.Task[Any] | None = None

    @contextlib.contextmanager
    def step(self) -> Iterator[None]:
        token = _CONSUMED_CANCELLATION_OWNER.set(self._owner)
        try:
            yield
        finally:
            self._owner = _CONSUMED_CANCELLATION_OWNER.get()
            _CONSUMED_CANCELLATION_OWNER.reset(token)


def note_consumed_cancellation() -> None:
    """Record that the current task consumed its cancellation to finish cleanup."""

    current_task = asyncio.current_task()
    if current_task is not None:
        _CONSUMED_CANCELLATION_OWNER.set(current_task)


def cancellation_in_progress() -> bool:
    """Whether the current task is still handling a cancellation it was sent.

    True while asyncio still counts a delivered request (``Task.cancelling()``),
    or after Cayu consumed it to finish cleanup and before it redelivered it.
    A runtime stream keeps the consumed state to itself
    (``ConsumedCancellationScope``), so it ends with the interrupted run.
    """

    current_task = asyncio.current_task()
    if current_task is None:
        return False
    return current_task.cancelling() > 0 or _CONSUMED_CANCELLATION_OWNER.get() is current_task


def bound_once_cancelled(timeout_s: float) -> float | None:
    """Return ``timeout_s`` while a cancellation is in progress, else no deadline.

    A wait with no deadline of its own uses this with its post-cancellation
    bound, so cleanup that runs after its caller consumed a cancellation stays
    bounded without every caller having to say so.
    """

    return timeout_s if cancellation_in_progress() else None


@dataclass(frozen=True)
class ShieldedTaskOutcome(Generic[_ResultT]):
    """One child outcome observed without discarding caller cancellation."""

    result: _ResultT | None = None
    error: BaseException | None = None
    cancellation: asyncio.CancelledError | None = None
    subsequent_cancellation: asyncio.CancelledError | None = None
    cancellation_requests_consumed: int = 0
    timed_out: bool = False


@dataclass(frozen=True)
class CapturedAwaitableOutcome(Generic[_ResultT]):
    """One extension outcome captured before it can escape through task machinery."""

    result: _ResultT | None = None
    error: BaseException | None = None


async def capture_awaitable_outcome(
    operation_factory: Callable[[], Awaitable[_ResultT]],
) -> CapturedAwaitableOutcome[_ResultT]:
    """Return every extension outcome as data, including process-control signals."""

    if not callable(operation_factory):
        raise TypeError("operation_factory must be callable.")
    try:
        return CapturedAwaitableOutcome(result=await operation_factory())
    except BaseException as error:
        return CapturedAwaitableOutcome(error=error)


def unexpected_child_cancellation_error(
    cancellation: asyncio.CancelledError,
    *,
    operation: str,
) -> RuntimeError:
    """Classify child-only cancellation as an operational failure."""

    error = RuntimeError(f"{operation} was cancelled without caller cancellation.")
    error.__cause__ = cancellation
    return error


def consume_pending_task_cancellation(
    cancellation: asyncio.CancelledError | None = None,
    *,
    preserve_requests: int = 0,
) -> asyncio.CancelledError | None:
    """Normalize task state for an explicitly owned cancellation signal."""

    current_task = asyncio.current_task()
    if current_task is None or current_task.cancelling() <= preserve_requests:
        return cancellation
    if cancellation is not None:
        captured = cancellation
    else:
        # asyncio exposes no public cancellation-message accessor. CPython's
        # Task retains the most recent message here even after delivery, which
        # lets cleanup preserve the ordinary CancelledError shape instead of
        # replacing ``CancelledError("reason")`` with an empty instance.
        cancel_message = getattr(current_task, "_cancel_message", None)
        captured = (
            asyncio.CancelledError()
            if cancel_message is None
            else asyncio.CancelledError(cancel_message)
        )
    while current_task.cancelling() > preserve_requests:
        if internal_uncancel(current_task, cancellation=captured) <= 0:
            break
    note_consumed_cancellation()
    return captured


async def absorb_consumed_cancellation_delivery() -> None:
    """Take the pending delivery of a cancellation request this task already consumed.

    Since Python 3.13, ``Task.uncancel()`` rescinds a pending request once the count
    reaches zero. On 3.11 and 3.12 a request made while the task was running, such as one
    ``restore_task_cancellation_requests`` reissued, stays pending after
    ``consume_pending_task_cancellation`` consumed it. The task's next await then raises a
    new ``CancelledError``, and a task that returns its outcome right away ends cancelled
    instead. Either way the new error has none of the consumed signal's cause.

    Call this after consuming, before the task's next await or its return. It does nothing
    on 3.13 and later, or while a request is still outstanding. Otherwise it yields once and
    takes that delivery. A request a caller makes during that yield arrives with it and is
    consumed too, as it would have found the task already settled on 3.13.
    """

    current_task = asyncio.current_task()
    if (
        current_task is None
        or current_task.cancelling()
        # asyncio exposes no public accessor for a pending request; CPython's Task keeps it
        # here on every supported version.
        or getattr(current_task, "_must_cancel", False) is not True
    ):
        return
    try:
        await asyncio.sleep(0)
    except asyncio.CancelledError:
        consume_pending_task_cancellation()


async def capture_owned_task_outcome(
    factory: Callable[[], Awaitable[_ResultT]],
) -> CapturedAwaitableOutcome[_ResultT]:
    """Retain directly captured cancellation evidence through task completion."""
    outcome = await capture_awaitable_outcome(factory)
    if isinstance(outcome.error, asyncio.CancelledError):
        consume_pending_task_cancellation(outcome.error)
        # Before Python 3.13 a consumed request restored while this task ran stays pending
        # and would end the task cancelled, replacing this outcome and its cause.
        await absorb_consumed_cancellation_delivery()
    return outcome


def restore_task_cancellation_requests(
    count: int,
    *,
    cancellation: asyncio.CancelledError | None = None,
) -> None:
    """Restore shield-consumed requests immediately before control escapes.

    When the boundary retained the delivered cancellation, preserve its single
    task-owned message on every restored request.  Reissuing a bare request can
    otherwise replace the authoritative ``CancelledError`` at the next await.
    """

    if type(count) is not int or count < 0:
        raise ValueError("Consumed cancellation request count must be a non-negative int.")
    if cancellation is not None and not isinstance(cancellation, asyncio.CancelledError):
        raise TypeError("Restored cancellation must be a CancelledError.")
    cancellation_message = None
    has_cancellation_message = False
    if cancellation is not None:
        cancellation_args = BaseException.__dict__["args"].__get__(cancellation, BaseException)
        if type(cancellation_args) is tuple and len(cancellation_args) == 1:
            cancellation_message = cancellation_args[0]
            has_cancellation_message = True
    current_task = asyncio.current_task()
    if current_task is not None:
        if count and _CONSUMED_CANCELLATION_OWNER.get() is current_task:
            # Redelivered: asyncio counts it again until it is handled.
            _CONSUMED_CANCELLATION_OWNER.set(None)
        for _request in range(count):
            if has_cancellation_message:
                internal_cancel(current_task, cancellation_message)
            else:
                internal_cancel(current_task)


async def redeliver_task_cancellation(count: int, *, cancellation: asyncio.CancelledError) -> None:
    """Restore consumed requests just before raising the ``cancellation`` they belong to.

    Restoring a request schedules another delivery. Left pending, it would cancel the next
    await of whoever handles the raised cancellation, as if a new one had arrived. Before
    Python 3.13 that holds even after an owner such as ``asyncio.timeout`` or a task group
    calls ``Task.uncancel()``. Receive that delivery here: the raised ``cancellation``
    carries the signal, and ``Task.cancelling()`` keeps its count.

    Use this only when the cancellation is raised next. A caller that returns or raises
    something else must leave the request pending with ``restore_task_cancellation_requests``.
    """

    restore_task_cancellation_requests(count, cancellation=cancellation)
    if count:
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.sleep(0)


async def await_process_launch(
    launch: asyncio.Future[Any], *, cancelled_timeout_s: float
) -> asyncio.CancelledError | None:
    """Let a process launch finish, and return a cancellation that arrives meanwhile.

    asyncio starts the process first and connects its pipes after that. Cancelled in
    between, it kills only the process it started and returns no handle, so whatever
    that process started keeps running and nobody can stop it. With the handle, the
    caller stops all of it as at any later moment, and then raises the cancellation.

    A launch doesn't wait for the program, so it ends soon. After a cancellation it
    still gets no more than ``cancelled_timeout_s``: then it is cancelled and left
    pending, and the caller can't say what still runs.
    """
    loop = asyncio.get_running_loop()
    cancellation: asyncio.CancelledError | None = None
    deadline: float | None = None
    while not launch.done():
        remaining = None if deadline is None else deadline - loop.time()
        if remaining is not None and remaining <= 0:
            launch.add_done_callback(lambda ended: ended.cancelled() or ended.exception())
            launch.cancel()
            break
        try:
            await asyncio.wait((launch,), timeout=remaining)
        except asyncio.CancelledError as exc:
            if cancellation is None:
                cancellation = exc
                deadline = loop.time() + cancelled_timeout_s
    return cancellation


async def await_task_resisting_cancellation(
    task: asyncio.Future[_ResultT],
) -> tuple[CapturedAwaitableOutcome[_ResultT], asyncio.CancelledError | None]:
    """Wait for ``task`` to finish without uncancelling or re-cancelling the caller.

    Unlike ``await_shielded_task_outcome``, this leaves ``Task.cancelling()``
    intact and consumes any pending cancellation delivery so returning normally
    never leaves an undelivered ``_must_cancel`` request on the caller.
    """

    cancellation: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait((task,))
        except asyncio.CancelledError as exc:
            if cancellation is None:
                cancellation = exc
    current_task = asyncio.current_task()
    while current_task is not None and getattr(current_task, "_must_cancel", False) is True:
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError as exc:
            if cancellation is None:
                cancellation = exc
    if task.cancelled():
        try:
            task.result()
        except asyncio.CancelledError as cancelled:
            return CapturedAwaitableOutcome(error=cancelled), cancellation
    exc = task.exception()
    if exc is not None:
        return CapturedAwaitableOutcome(error=exc), cancellation
    return CapturedAwaitableOutcome(result=task.result()), cancellation


async def await_shielded_task_outcome(
    task: asyncio.Future[_ResultT],
    *,
    cancellation: asyncio.CancelledError | None = None,
    timeout_s: float | None = None,
    timeout_after_cancellation_s: float | None = None,
) -> ShieldedTaskOutcome[_ResultT]:
    """Await a child while retaining caller cancellation and fatal signals."""

    current_task = asyncio.current_task()
    historical_requests = 0 if current_task is None else current_task.cancelling()
    cancellation_requests_consumed = 0
    subsequent_cancellation: asyncio.CancelledError | None = None
    loop = asyncio.get_running_loop()
    deadline = None if timeout_s is None else loop.time() + timeout_s
    if cancellation is not None and timeout_after_cancellation_s is not None:
        cancellation_deadline = loop.time() + timeout_after_cancellation_s
        deadline = (
            cancellation_deadline if deadline is None else min(deadline, cancellation_deadline)
        )

    def completed_task_outcome() -> ShieldedTaskOutcome[_ResultT]:
        try:
            return ShieldedTaskOutcome(
                result=task.result(),
                cancellation=cancellation,
                subsequent_cancellation=subsequent_cancellation,
                cancellation_requests_consumed=cancellation_requests_consumed,
            )
        except BaseException as child_error:
            return ShieldedTaskOutcome(
                error=child_error,
                cancellation=cancellation,
                subsequent_cancellation=subsequent_cancellation,
                cancellation_requests_consumed=cancellation_requests_consumed,
            )

    def capture_pending_cancellation(
        observed: asyncio.CancelledError | None = None,
        *,
        preserve_requests: int,
    ) -> bool:
        nonlocal cancellation, subsequent_cancellation
        nonlocal cancellation_requests_consumed, deadline
        if current_task is None or current_task.cancelling() <= preserve_requests:
            return False
        # This helper deliberately suppresses cancellation only long enough to
        # classify the child outcome. Normalize every request now so nested
        # cleanup phases do not rediscover and duplicate the same cancellation;
        # the returned outcome makes its wrapper responsible for redelivery.
        requests_before_consumption = current_task.cancelling()
        # The first delivered caller signal stays authoritative across repeated
        # cancellation. Retain one later delivery separately so a boundary with
        # its own structurally identified cancellation (for example a tool
        # deadline) can exclude that internal request without replacing the
        # first caller signal globally.
        if cancellation is None:
            cancellation = observed
        elif observed is not None and subsequent_cancellation is None:
            subsequent_cancellation = observed
        cancellation = consume_pending_task_cancellation(
            cancellation,
            preserve_requests=preserve_requests,
        )
        cancellation_requests_consumed += max(
            requests_before_consumption - current_task.cancelling(),
            0,
        )
        if timeout_after_cancellation_s is not None:
            cancellation_deadline = loop.time() + timeout_after_cancellation_s
            deadline = (
                cancellation_deadline if deadline is None else min(deadline, cancellation_deadline)
            )
        return True

    if cancellation is not None:
        # The caller has already observed and taken ownership of this signal.
        # One request belongs to the delivered signal; older handled requests
        # remain historical state and must not be claimed by this cleanup.
        preserve_requests = max(historical_requests - 1, 0)
        requests_before_consumption = historical_requests
        cancellation = consume_pending_task_cancellation(
            cancellation,
            preserve_requests=preserve_requests,
        )
        if current_task is not None:
            cancellation_requests_consumed += max(
                requests_before_consumption - current_task.cancelling(),
                0,
            )
        historical_requests = preserve_requests

    # Use a real cancellation checkpoint to distinguish a request that has not
    # yet been delivered from Task.cancelling()'s historical absolute count.
    # A previously handled cancellation does not raise here and must not be
    # fabricated into the outcome of an unrelated later operation.
    try:
        await asyncio.sleep(0)
    except asyncio.CancelledError as exc:
        requests_after_delivery = 0 if current_task is None else current_task.cancelling()
        # A higher count proves the delivered request arrived after entry, so
        # the whole entry count is historical. Otherwise the checkpoint
        # delivered one request already present at entry; claim only that one.
        preserve_requests = (
            historical_requests
            if requests_after_delivery > historical_requests
            else max(historical_requests - 1, 0)
        )
        capture_pending_cancellation(exc, preserve_requests=preserve_requests)
        historical_requests = preserve_requests

    # Completion and timeout can race at this checkpoint. Once the child is
    # terminal, observe its result (especially an exception) instead of losing
    # it behind a timeout or emitting "Task exception was never retrieved".
    if task.done():
        return completed_task_outcome()
    if deadline is not None and loop.time() >= deadline:
        return ShieldedTaskOutcome(
            cancellation=cancellation,
            subsequent_cancellation=subsequent_cancellation,
            cancellation_requests_consumed=cancellation_requests_consumed,
            timed_out=True,
        )
    while not task.done():
        try:
            if deadline is None:
                await asyncio.shield(task)
            else:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    return ShieldedTaskOutcome(
                        cancellation=cancellation,
                        subsequent_cancellation=subsequent_cancellation,
                        cancellation_requests_consumed=cancellation_requests_consumed,
                        timed_out=True,
                    )
                # ``wait`` never cancels this task or the child, so a caller's cancellation
                # arrives as it was sent. ``wait_for`` and ``timeout`` cancel this task at
                # the deadline, which can replace the message of a cancellation made in the
                # same turn, and ``wait_for`` on Python 3.11 can drop a cancellation.
                await asyncio.wait((task,), timeout=remaining)
        except asyncio.CancelledError as exc:
            if capture_pending_cancellation(
                exc,
                preserve_requests=historical_requests,
            ):
                continue
            if task.done():
                break
            raise
        except BaseException:
            if not task.done():
                raise
            break
    return completed_task_outcome()


def _consume_detached_task_outcome(task: asyncio.Task[Any]) -> None:
    """Retrieve a timed-out task's eventual result after requesting cancellation."""

    with contextlib.suppress(asyncio.CancelledError):
        task.exception()


async def run_thread_to_completion(
    func: Callable[..., _ResultT], /, *args: Any, **kwargs: Any
) -> _ResultT:
    """Run ``func`` in a thread; if cancelled, wait for the thread before re-raising.

    A thread cannot be stopped, so the awaiting task stays alive until the work
    it dispatched has finished: owners that wait for that task, such as
    application shutdown, then also wait for the thread. The result of a
    cancelled call is discarded and the caller's cancellation is re-raised.

    This also holds while the event loop shuts down, which cancels every task. So
    nothing here is a task that would end before its thread does.
    """

    def run() -> tuple[_ResultT | None, BaseException | None]:
        # Returned, because a future can't carry StopIteration: on Python 3.11 it would
        # stay pending, and the caller with it.
        try:
            return func(*args, **kwargs), None
        except BaseException as error:
            return None, error

    future = asyncio.get_running_loop().run_in_executor(None, copy_context().run, run)
    outcome = await await_shielded_task_outcome(future)
    result, failure = outcome.result or (None, outcome.error)
    if outcome.cancellation is not None:
        await redeliver_task_cancellation(
            outcome.cancellation_requests_consumed,
            cancellation=outcome.cancellation,
        )
        raise outcome.cancellation
    if failure is not None:
        raise failure
    return cast("_ResultT", result)


async def cancel_and_join(
    task: asyncio.Future[Any],
    *,
    leaving: BaseException | None = None,
) -> BaseException | None:
    """Cancel a child, wait until it has finished, and keep the caller's cancellation.

    ``task.cancel()`` followed by ``with suppress(CancelledError): await task``
    also swallows a cancellation of the calling task that arrives during the wait.
    Here the child's own cancellation is its expected end, while a cancellation
    of the caller is forwarded to the child (as ``await task`` does) and raised
    once the child has finished. The caller's cancellation keeps its request
    count and message. Returns the child's own failure, or ``None`` when it
    returned or ended cancelled; when the caller's cancellation is raised, the
    child's failure is not returned and is named in a note on it.

    ``leaving`` is a cancellation or process-control exit the caller is already
    propagating, as in a ``finally`` on its way out: it stays the one that
    propagates, so a cancellation delivered during the wait is absorbed (and
    still forwarded to the child) and the child's failure is returned.
    """

    task.cancel()
    cancellation: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait((task,))
        except asyncio.CancelledError as delivered:
            if cancellation is None:
                cancellation = delivered
            task.cancel()
    failure = None if task.cancelled() else task.exception()
    if leaving is None and cancellation is not None:
        if failure is not None:
            cancellation.add_note(f"The stopped task also failed: {type(failure).__name__}.")
        raise cancellation
    return failure


async def join_tasks(
    tasks: Iterable[asyncio.Future[Any]],
    *,
    leaving: BaseException | None = None,
) -> None:
    """Wait for ``tasks`` to finish without cancelling them, and keep caller cancellation.

    Unlike consuming cancellation with ``await_shielded_task_outcome`` and
    reissuing it with ``restore_task_cancellation_requests``, each delivered
    request is retained without uncancelling and calling ``Task.cancel()`` again.
    ``Task.cancelling()`` keeps its exact count, and the caller's own cleanup
    (for example a ``finally`` block closing stores) is not cancelled a second
    time after this call raises. Child task exceptions are retrieved and
    discarded so background cleanup failures do not trigger unhandled-exception
    warnings.

    ``leaving`` is an exit the caller is already propagating. A non-``Exception``
    exit (such as an already-propagating cancellation or process-control signal)
    stays the one that propagates, so a cancellation delivered during the wait
    is not raised here. An ``Exception`` exit is chained explicitly as the
    raised cancellation's ``__cause__`` so callers inspecting failure chains
    retain it.
    """

    watched = tuple(tasks)
    pending = {task for task in watched if not task.done()}
    cancellation: asyncio.CancelledError | None = None
    while pending:
        try:
            _done, pending = await asyncio.wait(pending)
        except asyncio.CancelledError as delivered:
            if cancellation is None:
                cancellation = delivered
            pending = {task for task in pending if not task.done()}
    for task in watched:
        if not task.cancelled():
            task.exception()
    if cancellation is not None:
        if leaving is None:
            raise cancellation
        if isinstance(leaving, Exception):
            raise cancellation from leaving


async def wait_until_idle(
    running: Callable[[], set[asyncio.Future[Any]]], *, timeout_s: float
) -> bool:
    """Wait up to ``timeout_s`` until ``running()`` is empty, without cancelling.

    ``running()`` is re-read after each completion, so work started meanwhile is
    also waited for. Returns False if work is still running at the deadline.
    """

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while pending := {future for future in running() if not future.done()}:
        remaining = deadline - loop.time()
        if remaining <= 0:
            return False
        await asyncio.wait(pending, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
    return True


class RetainedWorkFailed(RuntimeError):
    """Work kept past its caller failed; only the failures' types are reported."""


def retained_task_failure(task: asyncio.Task[Any]) -> BaseException | None:
    """Return how a retained task failed after its caller stopped waiting.

    A cancellation, including the one that detached the task, is not a failure.
    """

    if task.cancelled():
        return None
    error = task.exception()
    if error is None or isinstance(error, asyncio.CancelledError):
        return None
    return error


class LateFailures:
    """Failures of retained work that no caller observed, each reported once."""

    def __init__(self, work: str) -> None:
        self._work = work
        self._failures: dict[str, int] = {}

    @property
    def pending(self) -> bool:
        return bool(self._failures)

    def record(self, failure: str) -> None:
        """Record a failure by its type or status name, never its content."""

        self._failures[failure] = self._failures.get(failure, 0) + 1

    def raise_once(self) -> None:
        if not self._failures:
            return
        failures, self._failures = self._failures, {}
        summary = ", ".join(
            name if count == 1 else f"{name} x{count}" for name, count in failures.items()
        )
        raise RetainedWorkFailed(f"{self._work} failed after its caller left ({summary}).")


def combine_drain_results(results: Sequence[bool | BaseException]) -> bool:
    """Report every failure of concurrent drains; otherwise whether all settled."""

    failures = [result for result in results if isinstance(result, BaseException)]
    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise BaseExceptionGroup("Retained work drains failed.", failures)
    return all(results)


def collect_failures(raisers: Iterable[Callable[[], None]]) -> list[BaseException]:
    """Run each owner's synchronous failure report and return what it raised.

    Combined drains call this only after every wait finished, with no await in
    between, so a cancelled drain consumes no owner's failures.
    """

    failures: list[BaseException] = []
    for raise_failures in raisers:
        try:
            raise_failures()
        except BaseException as failure:
            failures.append(failure)
    return failures
