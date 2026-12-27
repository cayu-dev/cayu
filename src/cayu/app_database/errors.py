"""What an application database raises beside its driver's own errors."""

from __future__ import annotations


class AppDatabaseError(RuntimeError):
    """An application database was used in a way it refuses, or its history is damaged."""


class CommitOutcomeUnknown(AppDatabaseError):
    """The answer to COMMIT was lost: the transaction was kept whole, or not at all.

    Don't run the work again on this alone. Read what it would have written first, or make
    the work safe to repeat. The driver's error is the ``__cause__``.
    """


class TransactionBroken(AppDatabaseError):
    """The transaction was no longer usable at the end of its block.

    The block ended it itself (``COMMIT``, ``executescript``), so what ran before that was
    kept or undone there; or a statement failed, or the connection was lost, and the block
    caught the error, so nothing was kept. The message says which, and ``ended_itself`` is
    true for the first.
    """

    ended_itself = False
