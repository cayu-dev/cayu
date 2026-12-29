"""Bound a model step in flight by the run's ``max_elapsed_seconds``."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from typing import TypeVar

from cayu._owner_cancellation import (
    absorb_stale_must_cancel,
    active_signed_count,
    cancellation_delta,
    effective_cancelling,
    has_pending_external_cancel,
    signed_timeout,
)

_T = TypeVar("_T")


class ElapsedLimitExpired(Exception):
    """The run reached ``max_elapsed_seconds`` while the bounded work was in flight.

    The work saw an ordinary cancellation and settled it before this was raised.
    """


async def elapsed_limit_stream(
    stream: AsyncIterator[_T],
    seconds_left: Callable[[], float | None],
    *,
    settled: Callable[[_T], bool],
) -> AsyncGenerator[_T, None]:
    """Cancel the producer when the run's time runs out while it is being driven.

    The timer covers only advancing the producer, never a yield to the caller,
    so it can't cancel the consumer's own work. ``seconds_left`` is read before
    each advance; ``None`` means no elapsed-time limit. Once ``settled`` accepts
    an item, the remaining items are local bookkeeping and run without a timer.

    A producer may catch the cut, yield its settlement (budget settlement, for
    example) and only then re-raise it. Those items pass through untimed, and
    the re-raised cancellation still ends as ``ElapsedLimitExpired``. A
    cancellation someone else also requested keeps its identity.
    """

    iterator = aiter(stream)
    task = asyncio.current_task()
    if task is None:
        raise RuntimeError("An elapsed-time limit requires an asyncio task.")
    armed = True
    cut = False
    external_seen = False
    stale_at: int | None = None
    try:
        while True:
            remaining = seconds_left() if armed and not cut and not external_seen else None
            timer = None if remaining is None else signed_timeout(max(remaining, 0.0))
            eff_in = effective_cancelling(task)
            delta_in = cancellation_delta(task)
            balance_in = delta_in - active_signed_count(task)
            if stale_at is not None and (
                getattr(task, "_must_cancel", False) is not True or task.cancelling() != stale_at
            ):
                stale_at = None
            pending_in = has_pending_external_cancel(task, stale_at=stale_at)
            try:
                if timer is None:
                    item = await anext(iterator)
                else:
                    async with timer:
                        item = await anext(iterator)
            except StopAsyncIteration:
                return
            except (TimeoutError, asyncio.CancelledError) as stopped:
                if timer is not None:
                    if timer.raised_timeout and not external_seen:
                        raise ElapsedLimitExpired() from stopped
                    raise
                if cut and not external_seen and isinstance(stopped, asyncio.CancelledError):
                    delta_out = cancellation_delta(task)
                    active_out = active_signed_count(task)
                    restored_pre_entry = max(
                        min(delta_out - active_out, 0) - min(balance_in, 0),
                        0,
                    )
                    external = (
                        (effective_cancelling(task) - eff_in)
                        - ((delta_out - delta_in) - restored_pre_entry)
                        + int(pending_in)
                    )
                    if external <= 0 and active_out <= 0:
                        await absorb_stale_must_cancel(task)
                        raise ElapsedLimitExpired() from stopped
                raise
            delta_out = cancellation_delta(task)
            active_out = active_signed_count(task)
            restored_pre_entry = max(
                min(delta_out - active_out, 0) - min(balance_in, 0),
                0,
            )
            step_external = (effective_cancelling(task) - eff_in) - (
                (delta_out - delta_in) - restored_pre_entry
            )
            has_pending_out = getattr(task, "_must_cancel", False) is True
            delivered_pending = pending_in and not has_pending_out
            if (
                step_external > 0
                or delivered_pending
                or (timer is not None and timer.expired() and not timer.owns_cancellation)
            ):
                external_seen = True
            if not pending_in and has_pending_out and step_external <= 0 and active_out == 0:
                stale_at = task.cancelling()
            elif not has_pending_out or step_external > 0 or active_out > 0:
                stale_at = None
            if (
                not external_seen
                and timer is not None
                and timer.expired()
                and timer.owns_cancellation
            ):
                # The producer caught the cut and is settling it.
                cut = True
            if armed and settled(item):
                armed = False
            yield item
    finally:
        close = getattr(iterator, "aclose", None)
        if close is not None:
            await close()


async def elapsed_limit_call(work: Awaitable[_T], seconds_left: Callable[[], float | None]) -> _T:
    """Await ``work``, cut off when the run's time runs out, as ``elapsed_limit_stream``
    cuts a stream.

    ``seconds_left`` is read once, before the work starts; ``None`` means no elapsed-time
    limit. A run already past its limit is cut at the work's first wait. A cancellation
    someone else also requested keeps its identity.
    """

    task = asyncio.current_task()
    if task is None:
        raise RuntimeError("An elapsed-time limit requires an asyncio task.")
    remaining = seconds_left()
    if remaining is None:
        return await work
    timer = signed_timeout(max(remaining, 0.0))
    try:
        async with timer:
            return await work
    except TimeoutError as stopped:
        if timer.raised_timeout:
            raise ElapsedLimitExpired() from stopped
        raise
