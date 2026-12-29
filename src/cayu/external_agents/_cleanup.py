"""Keep cleanup failures distinct from a quiesced harness failure."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Awaitable, Callable
from contextlib import suppress

from cayu._task_wait import (
    absorb_consumed_cancellation_delivery,
    await_shielded_task_outcome,
    consume_pending_task_cancellation,
    restore_task_cancellation_requests,
)
from cayu.external_agents._authority import (
    closing_loop_noted,
    despite_a_closing_loop,
    note_closing_loop,
)
from cayu.external_agents.base import ExternalAgentError


class ExternalCleanupIncomplete(ExternalAgentError):
    def __init__(self, retry: Callable[[], Awaitable[None]], *, interrupted: bool = False) -> None:
        super().__init__("External guest cleanup is not yet confirmed.")
        self.retry = retry
        self.interrupted = interrupted


def _cleanup_was_interrupted(exc: BaseException | None) -> bool:
    seen: set[int] = set()
    stack = [] if exc is None else [exc]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, ExternalCleanupIncomplete) and current.interrupted:
            return True
        if isinstance(current, BaseExceptionGroup):
            stack.extend(current.exceptions)
        if current.__cause__ is not None:
            stack.append(current.__cause__)
        if current.__context__ is not None:
            stack.append(current.__context__)
    return False


async def close_external_guest(close: Callable[[], Awaitable[None]]) -> None:
    active_interrupted = _cleanup_was_interrupted(sys.exc_info()[1])
    outcome = await await_shielded_task_outcome(asyncio.ensure_future(close()))
    restore_task_cancellation_requests(
        outcome.cancellation_requests_consumed, cancellation=outcome.cancellation
    )
    if outcome.error is not None:
        if isinstance(outcome.error, (Exception, asyncio.CancelledError)):
            # Cancelled itself, as an event loop that ends does to every task, it isn't
            # confirmed either: what it had to stop may still run.
            interrupted = (
                isinstance(outcome.error, asyncio.CancelledError)
                or active_interrupted
                or _cleanup_was_interrupted(outcome.error)
                or closing_loop_noted()
            )
            if interrupted:
                note_closing_loop()
            raise ExternalCleanupIncomplete(close, interrupted=interrupted) from None
        raise outcome.error
    if outcome.cancellation is not None:
        raise outcome.cancellation


async def settle_external_cleanup(
    failure: ExternalCleanupIncomplete,
    quiesced: asyncio.Event,
    *,
    closing_loop: bool = False,
) -> None:
    async def retry_once() -> None:
        await failure.retry()

    async def final_attempt() -> None:
        if quiesced.is_set():
            return
        consume_pending_task_cancellation()
        await absorb_consumed_cancellation_delivery()
        try:
            await despite_a_closing_loop(retry_once)
        except Exception:
            raise asyncio.CancelledError from None

    if closing_loop or failure.interrupted or closing_loop_noted():
        await final_attempt()
        return
    try:
        while not quiesced.is_set():
            try:
                await failure.retry()
                return
            except Exception:
                with suppress(TimeoutError):
                    await asyncio.wait_for(quiesced.wait(), 1.0)
    except asyncio.CancelledError:
        await final_attempt()
