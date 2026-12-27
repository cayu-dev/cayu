"""How a transaction is told from another one that took its place."""

from __future__ import annotations

import sqlite3
from typing import Any

from cayu.app_database.errors import TransactionBroken

# A savepoint ends with its transaction. So it is missing when a block committed or rolled
# back, even when the block then began another transaction.
MARK = "SAVEPOINT cayu_app_transaction"
UNMARK = "RELEASE SAVEPOINT cayu_app_transaction"

# PostgreSQL's codes for: no such savepoint, no transaction, and a transaction that failed.
_ENDED = {"3B001", "25P01"}
_FAILED = "25P02"


def broken(error: Exception, what: str = "The block") -> TransactionBroken | None:
    """What a failed ``UNMARK`` says about the transaction, or ``None`` for another failure."""

    code = getattr(error, "sqlstate", None)
    if code == _FAILED:
        return TransactionBroken(
            f"{what} caught the error of a failed statement. Nothing was kept: PostgreSQL discards "
            "such a transaction. Run a statement that may fail inside "
            "`with connection.transaction():`, or a session's `begin_nested()`."
        )
    if code in _ENDED or (
        isinstance(error, sqlite3.OperationalError) and "no such savepoint" in str(error)
    ):
        reason = TransactionBroken(
            f"{what} ended its own transaction (COMMIT, ROLLBACK or executescript), or SQLite undid "
            "it after an error that was caught. What it committed is still there; the rest is "
            "undone."
        )
        reason.ended_itself = True
        return reason
    return None


def check_still_marked(connection: Any, what: str) -> None:
    """Raise ``TransactionBroken`` unless ``connection`` is in the transaction it began in."""

    try:
        connection.execute(UNMARK)
    except Exception as error:
        if reason := broken(error, what):
            raise reason from error
        raise
    connection.execute(MARK)
