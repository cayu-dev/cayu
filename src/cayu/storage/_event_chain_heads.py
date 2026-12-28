"""Read sessions' latest chain hashes, one session or every one changed since a cursor.

Something outside the store keeps these so a rewrite of the database can't go
unnoticed (``docs/event-chain.md``). A listing pages ``cayu_event_chains`` by
``head_sequence``, the sequence of each session's latest chained event, on its
own index: a session whose chain grew since the cursor appears once, with its
latest hash. The cursor is opaque; it encodes the last ``head_sequence`` read.

On PostgreSQL an event's sequence is drawn when it is inserted and becomes
visible when its transaction commits, so a reader could pass a sequence a
still-open transaction will commit below. A listing reads only up to
``cayu_event_visible_sequence``, the bound event readers already use, and a
session past it appears on a later page.
"""

from __future__ import annotations

import base64
import binascii
import sqlite3
from dataclasses import dataclass
from typing import Any

from cayu._validation import MAX_SESSION_ID_BYTES
from cayu.cli._cloud_agent_api import MAX_RESPONSE_BYTES
from cayu.storage._event_chain import CHAIN_GENESIS, pruned_through

#: The most bytes one listed head takes as JSON: a session id of at most
#: MAX_SESSION_ID_BYTES, each byte escaped to at most two (ids hold no control
#: characters), a 64-digit hash, a 20-character sequence, and the item's keys
#: and punctuation (``{"session_id":"","sequence":,"chain_hash":""},``).
EVENT_CHAIN_HEAD_MAX_BYTES = 2 * MAX_SESSION_ID_BYTES + 64 + 20 + 46
#: The most heads one page may hold: as many as fit in the largest answer the
#: Cayu client reads from an Agent. A caller that relays answers under a smaller
#: cap asks for ``cap // EVENT_CHAIN_HEAD_MAX_BYTES``.
MAX_EVENT_CHAIN_HEADS_PAGE = MAX_RESPONSE_BYTES // EVENT_CHAIN_HEAD_MAX_BYTES

_CURSOR_PREFIX = b"cayu-event-chain:"


@dataclass(frozen=True, slots=True)
class EventChainHead:
    """A session's chain: where it starts and its latest event and hash.

    ``sequence`` and ``chain_hash`` are None until the session has a chained event.
    """

    session_id: str
    sequence: int | None
    chain_hash: str | None
    start_hash: str
    starts_after_sequence: int | None
    fork_parent_session_id: str | None
    fork_parent_sequence: int | None

    @property
    def pruned_through(self) -> int | None:
        """The sequence of the last chained event that pruning took, or None if it took none."""

        return pruned_through(self.start_hash, self.starts_after_sequence)


@dataclass(frozen=True, slots=True)
class EventChainHeadChange:
    """One listed session and its latest chained event and hash."""

    session_id: str
    sequence: int
    chain_hash: str


@dataclass(frozen=True, slots=True)
class EventChainHeadPage:
    """Sessions whose latest hash changed after the cursor, oldest change first.

    ``next_cursor`` is where the next listing continues, also when the page is
    empty; ``has_more`` says whether more changes were already readable.
    """

    heads: tuple[EventChainHeadChange, ...]
    next_cursor: str
    has_more: bool


def encode_cursor(sequence: int) -> str:
    return base64.urlsafe_b64encode(_CURSOR_PREFIX + str(sequence).encode()).decode().rstrip("=")


def decode_cursor(cursor: str | None) -> int:
    """The ``head_sequence`` a cursor encodes; 0 for no cursor."""

    if cursor is None:
        return 0
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
    except (binascii.Error, ValueError):
        raw = b""
    text = raw.removeprefix(_CURSOR_PREFIX)
    if raw == text or not text.isdigit() or len(text) > 19:
        raise ValueError("Invalid event chain cursor.")
    return int(text)


def _limit(limit: int) -> int:
    if type(limit) is not int or not 1 <= limit <= MAX_EVENT_CHAIN_HEADS_PAGE:
        raise ValueError(f"limit must be between 1 and {MAX_EVENT_CHAIN_HEADS_PAGE}.")
    return limit


_HEAD_COLUMNS = (
    "head_sequence, head_hash, start_hash, start_after_sequence, "
    "fork_parent_session_id, fork_parent_sequence"
)


def _head(session_id: str, row: Any) -> EventChainHead:
    if row is None:
        return EventChainHead(session_id, None, None, CHAIN_GENESIS, None, None, None)
    return EventChainHead(session_id, row[0], row[1], row[2], row[3], row[4], row[5])


def _page(rows: list[Any], after: int, limit: int) -> EventChainHeadPage:
    heads = tuple(EventChainHeadChange(row[0], int(row[1]), row[2]) for row in rows[:limit])
    return EventChainHeadPage(
        heads=heads,
        next_cursor=encode_cursor(heads[-1].sequence if heads else after),
        has_more=len(rows) > limit,
    )


def read_sqlite_head(connection: sqlite3.Connection, session_id: str) -> EventChainHead | None:
    from cayu.storage import _sqlite_connection as sqlite_connection
    from cayu.storage import _sqlite_records as sqlite_records

    with sqlite_connection._transaction(connection, begin_immediate=False):
        if not sqlite_records.session_exists(connection, session_id):
            return None
        row = connection.execute(
            f"SELECT {_HEAD_COLUMNS} FROM cayu_event_chains WHERE session_id = ?", (session_id,)
        ).fetchone()
        return _head(session_id, row)


def list_sqlite_heads(
    connection: sqlite3.Connection, *, after: str | None, limit: int
) -> EventChainHeadPage:
    # One writer commits events in sequence order, so no later commit lands at
    # or below a sequence a reader has seen.
    start, limit = decode_cursor(after), _limit(limit)
    rows = connection.execute(
        "SELECT session_id, head_sequence, head_hash FROM cayu_event_chains "
        "WHERE head_sequence > ? ORDER BY head_sequence LIMIT ?",
        (start, limit + 1),
    ).fetchall()
    return _page(rows, start, limit)


async def read_postgres_head(cur: Any, session_id: str) -> EventChainHead | None:
    await cur.execute(
        "SELECT s.id, "
        + ", ".join(f"c.{column.strip()}" for column in _HEAD_COLUMNS.split(","))
        + " FROM cayu_sessions AS s LEFT JOIN cayu_event_chains AS c ON c.session_id = s.id "
        "WHERE s.id = %s",
        (session_id,),
    )
    row = await cur.fetchone()
    if row is None:
        return None
    # start_hash is never NULL in a chain row, so NULL means the session has none.
    return _head(session_id, None if row[3] is None else row[1:])


async def list_postgres_heads(cur: Any, *, after: str | None, limit: int) -> EventChainHeadPage:
    from cayu.storage._postgres_session_queries import _read_visible_sequence

    start, limit = decode_cursor(after), _limit(limit)
    # The bound first, then the heads under a later READ COMMITTED snapshot.
    visible = await _read_visible_sequence(cur)
    await cur.execute(
        "SELECT session_id, head_sequence, head_hash FROM cayu_event_chains "
        "WHERE head_sequence > %s AND head_sequence <= %s ORDER BY head_sequence LIMIT %s",
        (start, visible, limit + 1),
    )
    return _page(await cur.fetchall(), start, limit)
