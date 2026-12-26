"""Private per-attempt evidence, never inferred from missing durable receipts."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from contextlib import AbstractAsyncContextManager

    from cayu.collaboration.base import _Repository


@dataclass(frozen=True)
class PreparationReadFailure:
    error: Exception


class PreparationProgress:
    """Native owner records entry before any potentially mutating dispatch.

    One instance belongs to one retained task. It cannot settle earlier attempts
    or certify that a dispatched write aborted, even if no receipt is visible.
    """

    def __init__(self):
        self._dispatched = False

    def enter_mutation(self):
        self._dispatched = True

    @asynccontextmanager
    async def refusable(
        self, transaction: AbstractAsyncContextManager[_Repository]
    ) -> AsyncIterator[_Repository]:
        """Enter a mutation whose own refusal proves that it stored nothing.

        An error raised in the body rolls the transaction back before any commit is
        sent. If that same error leaves the transaction, this attempt is again where it
        was. A failed commit or rollback, or a cancellation, proves nothing.
        """
        before, refusal = self._dispatched, None
        self.enter_mutation()
        try:
            async with transaction as tx:
                try:
                    yield tx
                except Exception as error:
                    refusal = error
                    raise
        except Exception as error:
            if error is refusal:
                self._dispatched = before
            raise

    def read_failure(self, error: Exception):
        return None if self._dispatched else PreparationReadFailure(error)
