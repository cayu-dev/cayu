"""Whether a recovery's try to copy files back failed because of the environment itself.

Only that lets a person's request to try once more end in giving the files up. A failure of the
session store says nothing about the files, also when it surfaces through the environment's code.
"""

from __future__ import annotations

import contextlib
from collections.abc import Awaitable, Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from types import TracebackType
from typing import ParamSpec, TypeVar

_ResultT = TypeVar("_ResultT")
_Asked = ParamSpec("_Asked")


class CopyBackSettled(RuntimeError):
    """The copy-back was made or given up already, so nothing is to be written."""


@dataclass
class CopyBackAttempt:
    """What a recovery's try to copy files back ran into."""

    # A call to the environment itself, made to copy the files, failed: its factory, or the binding.
    failed: bool = False
    # Such a call failed because of the session's own record, which says nothing of the files.
    refused: bool = False

    @property
    def environment_failed(self) -> bool:
        return self.failed and not self.refused


copy_back_attempt: ContextVar[CopyBackAttempt | None] = ContextVar(
    "copy_back_attempt", default=None
)


@contextlib.contextmanager
def watching_copy_back() -> Iterator[CopyBackAttempt]:
    """Learn whether a recovery inside reached the environment that has the files."""

    attempt = CopyBackAttempt()
    token = copy_back_attempt.set(attempt)
    try:
        yield attempt
    finally:
        copy_back_attempt.reset(token)


async def asked_of_environment(call: Awaitable[_ResultT], copy_back: object) -> _ResultT:
    """Await a call to an environment's factory or binding that a copy-back depends on.

    ``copy_back`` is what the caller copies files back by. Without it the call is made for
    something else, such as the result of a tool, and is no try to save them.
    """

    try:
        return await call
    except Exception as error:
        if copy_back is not None and (attempt := copy_back_attempt.get()) is not None:
            attempt.failed = True
            if _came_from_a_session_store(error):
                attempt.refused = True
        raise


def _came_from_a_session_store(error: BaseException) -> bool:
    """Whether ``error``, or one it was made from, was raised inside a session store.

    An environment can hold a session store of its own, such as for what its network access may
    use, so the callbacks that the runtime hands it are not the only way there.
    """

    from cayu.sessions.store import SessionStore  # Imports the environments itself.

    seen: set[int] = set()
    left: list[BaseException | None] = [error]
    while left:
        current = left.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        step: TracebackType | None = current.__traceback__
        while step is not None:
            if isinstance(step.tb_frame.f_locals.get("self"), SessionStore):
                return True
            step = step.tb_next
        left += [current.__cause__, current.__context__]
        if isinstance(current, BaseExceptionGroup):
            left += current.exceptions
    return False


def asked_of_session(
    call: Callable[_Asked, Awaitable[_ResultT]],
) -> Callable[_Asked, Awaitable[_ResultT]]:
    """``call``, by which the environment's code asks the runtime something in between.

    Every callback that the runtime hands to a factory or a binding needs this, since it can
    also refuse without a failure of the store, such as when the session went on.
    """

    async def ask(*args: _Asked.args, **kwargs: _Asked.kwargs) -> _ResultT:
        try:
            return await call(*args, **kwargs)
        except CopyBackSettled:
            raise
        except Exception:
            if (attempt := copy_back_attempt.get()) is not None:
                attempt.refused = True
            raise

    return ask
