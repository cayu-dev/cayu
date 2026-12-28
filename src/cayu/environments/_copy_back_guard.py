"""Private check that a copy-back is still this worker's to make.

A worker that lost its session can still hold the bound copy, and its files may be older
than what the source has by now. The runtime sets the check around a finalization, and a
binding runs it right before it changes the source.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextvars import ContextVar


class CopyBackSettled(RuntimeError):
    """The copy-back was made or given up already, so nothing is to be written."""


class CopyBackGuard:
    """One finalization's check, and whether it found the copy-back settled."""

    def __init__(self, check: Callable[[], Awaitable[None]]) -> None:
        self._check = check
        self.settled = False

    async def require_owed(self) -> None:
        try:
            await self._check()
        except CopyBackSettled:
            self.settled = True
            raise


copy_back_guard: ContextVar[CopyBackGuard | None] = ContextVar("copy_back_guard", default=None)


async def require_copy_back_owed() -> None:
    """Raise unless this worker still owes the copy-back that it is about to make."""

    guard = copy_back_guard.get()
    if guard is not None:
        await guard.require_owed()


async def copy_back_found_settled() -> bool:
    """Ask before anything that needs the sandbox, which whoever settled it may have removed."""

    try:
        await require_copy_back_owed()
    except CopyBackSettled:
        return True
    return False


def copy_back_settled() -> bool:
    """Whether the check said that nothing is to be written.

    The binding then ends its copy-back as if it had made it, so that a binding around it
    still closes what it holds.
    """

    guard = copy_back_guard.get()
    return guard is not None and guard.settled
