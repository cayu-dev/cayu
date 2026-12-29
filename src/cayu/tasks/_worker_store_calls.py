"""Report a store failure to the polling slot that owns the operation."""

from collections.abc import Awaitable
from contextvars import ContextVar
from typing import Protocol, TypeVar

_T = TypeVar("_T")


class _Outage(Protocol):
    def marked(self, error: BaseException) -> BaseException: ...
    def raised(self, error: BaseException) -> bool: ...


_store_failure: ContextVar[tuple[object, _Outage] | None] = ContextVar(
    "worker_store_failure", default=None
)


def mark_store_failure(store: object, failure: BaseException) -> BaseException:
    scope = _store_failure.get()
    if scope is not None and store is scope[0]:
        return scope[1].marked(failure)
    return failure


async def worker_store_call(store: object, operation: Awaitable[_T]) -> _T:
    """Mark at the store boundary, never around a handler or its callbacks."""
    try:
        return await operation
    except Exception as exc:
        mark_store_failure(store, exc)
        raise
