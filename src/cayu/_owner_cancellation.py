"""Keep the cancellations that a handler's owners send from getting lost in a run.

An owner (a task worker, a handler time limit) cancels a handler's task once. Its request
stays open until one of these settles it:

- the run it arrived in raises it, into the handler;
- the time limit that sent it takes it back, as its block ends.

A run that ends without raising it gives it back: the task is cancelled again. That is a
new delivery of the same request, so the runs that saw the earlier one leave it alone, and
a run around the one that ended can lose it, and give it back, in turn.

Each open request also counts once in ``Task.cancelling()``. An enclosing
``asyncio.timeout`` takes its own away and decides by the rest whether someone else asked
too. Several requests given back together still raise only one ``CancelledError``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from typing import Any
from weakref import WeakKeyDictionary

from cayu._exception_groups import exception_tree_contains


class OwnerRequest:
    """One owner's cancellation of a task."""

    __slots__ = ("taken_back",)

    def __init__(self) -> None:
        self.taken_back = False


class _Delivery:
    """One arrival of a request in its task."""

    __slots__ = ("given_back", "request")

    def __init__(self, request: OwnerRequest) -> None:
        self.request = request
        self.given_back = False

    @property
    def open(self) -> bool:
        return not self.given_back and not self.request.taken_back


_DELIVERIES: WeakKeyDictionary[asyncio.Future[Any], tuple[_Delivery, ...]] = WeakKeyDictionary()


def _deliveries(task: asyncio.Future[Any] | None) -> tuple[_Delivery, ...]:
    return () if task is None else _DELIVERIES.get(task, ())


def _deliver(task: asyncio.Future[Any], *requests: OwnerRequest) -> None:
    earlier = (delivery for delivery in _deliveries(task) if delivery.open)
    _DELIVERIES[task] = (*earlier, *map(_Delivery, requests))


def note_owner_cancellation(task: asyncio.Future[Any]) -> OwnerRequest:
    """Note that its owner cancels ``task``, in the same turn as the cancellation."""

    request = OwnerRequest()
    _deliver(task, request)
    return request


def cancel_owned_task(task: asyncio.Future[Any]) -> bool:
    """Cancel a handler's ``task`` as its owner, which does so only once."""

    if not task.cancel():
        return False
    note_owner_cancellation(task)
    return True


class OwnerCancellation:
    """Give back the requests that arrived in a run which then ends without raising them.

    A run that is cancelled while it commits its ending takes the cancellation, publishes
    its events and raises it afterwards. If its deadline passes or its consumer closes it
    first, the run ends with that instead, and a handler that goes on after a failed run
    would never stop: its owner can't tell this from a slow cleanup, so it doesn't ask
    again. The run can: it was being awaited when the owner cancelled its task. A
    cancellation that reached the handler's own code is never given back.
    """

    def __init__(self) -> None:
        # Per task, what arrived and how many requests it counted before the first.
        self._arrived: dict[asyncio.Task[Any], tuple[int, list[_Delivery]]] = {}

    @contextmanager
    def step(self) -> Iterator[None]:
        """Watch one advance of the run. Each may happen in another task."""

        task = asyncio.current_task()
        before = _deliveries(task)
        counted = 0 if task is None else task.cancelling()
        try:
            yield
        finally:
            now = _deliveries(task)
            if task is not None and now is not before:
                _, arrived = self._arrived.setdefault(task, (counted, []))
                arrived += [delivery for delivery in now if delivery not in before]

    async def settle(self, failure: BaseException | None) -> None:
        """End the run, which leaves with ``failure`` or, without one, normally."""

        arrived, self._arrived = self._arrived, {}
        current = asyncio.current_task()
        raised = failure is not None and exception_tree_contains(failure, asyncio.CancelledError)
        for task, (counted, deliveries) in arrived.items():
            lost = [delivery for delivery in deliveries if delivery.open]
            if not lost or task.done():
                continue
            # Closed from another task, nothing that the run raises reaches this one.
            raises = raised and task is current
            uncounted = counted + len(lost) - task.cancelling()
            if uncounted <= 0 and not raises:
                # Every request is still counted. Replace one, to be cancelled again.
                task.uncancel()
                uncounted = 1
            for _ in range(uncounted):
                task.cancel()
            if not raises:
                for delivery in lost:
                    delivery.given_back = True
                _deliver(task, *(delivery.request for delivery in lost))
            if task is current and uncounted > 0:
                try:
                    await asyncio.sleep(0)
                except asyncio.CancelledError:
                    # The run ends with it, as if it had raised it itself, unless it did.
                    if not raises:
                        raise


def keeps_owner_cancellation(operation: Callable[..., Any]) -> Callable[..., Any]:
    """Watch every run of a streaming ``operation`` with an :class:`OwnerCancellation`."""

    @wraps(operation)
    async def stream(*args: Any, **kwargs: Any) -> Any:
        iterator = operation(*args, **kwargs)
        cancellation = OwnerCancellation()
        failure: BaseException | None = None
        try:
            while True:
                try:
                    with cancellation.step():
                        event = await anext(iterator)
                except StopAsyncIteration:
                    return
                yield event
        except BaseException as error:
            failure = error
            raise
        finally:
            try:
                with cancellation.step():
                    await iterator.aclose()
            except BaseException as error:
                failure = error
                raise
            finally:
                try:
                    await cancellation.settle(failure)
                finally:
                    failure = None

    return stream
