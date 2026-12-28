"""Keep cleanup failures distinct from a quiesced harness failure."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress

from cayu._task_wait import await_shielded_task_outcome, restore_task_cancellation_requests
from cayu.external_agents.base import ExternalAgentError


class ExternalCleanupIncomplete(ExternalAgentError):
    def __init__(self, retry: Callable[[], Awaitable[None]]) -> None:
        super().__init__("External guest cleanup is not yet confirmed.")
        self.retry = retry


async def close_external_guest(close: Callable[[], Awaitable[None]]) -> None:
    outcome = await await_shielded_task_outcome(asyncio.ensure_future(close()))
    restore_task_cancellation_requests(
        outcome.cancellation_requests_consumed, cancellation=outcome.cancellation
    )
    if outcome.error is not None:
        if isinstance(outcome.error, (Exception, asyncio.CancelledError)):
            # Cancelled itself, as an event loop that ends does to every task, it isn't
            # confirmed either: what it had to stop may still run.
            raise ExternalCleanupIncomplete(close) from None
        raise outcome.error
    if outcome.cancellation is not None:
        raise outcome.cancellation


async def settle_external_cleanup(
    failure: ExternalCleanupIncomplete, quiesced: asyncio.Event
) -> None:
    while not quiesced.is_set():
        try:
            await failure.retry()
            return
        except Exception:
            with suppress(TimeoutError):
                await asyncio.wait_for(quiesced.wait(), 1.0)
