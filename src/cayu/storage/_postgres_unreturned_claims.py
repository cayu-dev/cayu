"""Wait for a claim's own transaction, which can still be committing on the server."""

from __future__ import annotations

from datetime import datetime
from typing import Any


async def limit_row_lock_wait(conn: Any, lease_expires_at: datetime, *, wait: bool) -> None:
    """Begin the transaction that gives a claim back.

    A connection can drop after the server got its COMMIT. Until that ends, other
    connections see the row as it was before the claim, so a plain give-back finds nothing
    and the lease appears afterwards. The claiming transaction holds the row's lock: take
    that lock next, and what is read after it shows how the claim ended. This needs read
    committed, whatever the server's default.

    A row that stays locked raises ``LockNotAvailable``: with ``wait``, when the lease has
    ended, and without it almost at once, after the shortest time PostgreSQL can wait.
    """

    await conn.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
    if wait:
        await conn.execute(
            "SELECT set_config('lock_timeout', GREATEST(1, CEIL(1000 * "
            "EXTRACT(EPOCH FROM %s::timestamptz - clock_timestamp())))::bigint::text, true)",
            (lease_expires_at,),
        )
    else:
        await conn.execute("SELECT set_config('lock_timeout', '1', true)")
