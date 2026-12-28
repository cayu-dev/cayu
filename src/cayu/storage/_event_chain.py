"""Chain-hash each session's stored events, and walk the chain to check it.

Every event a session store writes for a session carries ``chain_hash``: the
SHA-256 of one canonical JSON text holding the previous chain hash and the
event, so changing, removing or reordering a stored event changes every hash
after it. The canonical text is ``json.dumps`` with sorted keys, no spaces,
UTF-8 without ASCII escaping and no NaN, of::

    {"v": 1, "prev": <previous chain hash>, "event": {
        "id", "type", "session_id", "interaction_id",
        "timestamp" (UTC, ISO 8601 with microseconds),
        "agent_name", "environment_name", "workflow_name", "tool_name",
        "payload", "input_contract_runtime_owned",
        "file_attachment_attestations_runtime_owned"}}

Two kinds of stored event change after they are written, on purpose, and the
chain is defined so that neither breaks it:

- Retention compaction deletes ``model.text.delta`` and
  ``model.thinking.delta`` events. Streaming deltas are not chained: they carry
  no chain hash, and the ``model.completed`` event that ends the step is chained.
- Compaction replaces a large ``result.content`` of a ``tool.call.completed`` or
  ``tool.call.failed`` event with a marker naming its size and SHA-256. The
  canonical text always holds that marker in place of the content, so the
  content is chained through its SHA-256 and the hash is the same before and
  after compaction.

A session's row in ``cayu_event_chains`` records the hash its chain starts
from (64 zeros, the parent's latest hash for a fork, or the last pruned
event's hash) and, kept by a trigger on every chained insert, its latest
event's sequence and hash.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC
from typing import Any

from cayu.events import Event, EventType

#: The hash a session's chain starts from when nothing came before it.
CHAIN_GENESIS = "0" * 64
#: Streaming fragments retention may delete; the completed step is chained instead.
UNCHAINED_EVENT_TYPES = frozenset({EventType.MODEL_TEXT_DELTA, EventType.MODEL_THINKING_DELTA})
_TOOL_OUTPUT_EVENT_TYPES = frozenset({EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED})
_MARKER = re.compile(
    r"\[cayu storage retention removed [0-9]+ bytes of tool output; sha256 [0-9a-f]{64}\]"
)
#: Events one verification query reads at a time; the walk keeps only the running hash.
CHAIN_PAGE_ROWS = 1000

#: Why a chain does not hold at a sequence.
BREAK_CHANGED = "changed"  # the event, its order or an earlier event differs from what was chained
BREAK_UNCHAINED = "unchained"  # an event after the chain start has no chain hash
BREAK_UNREADABLE = "unreadable"  # the stored event cannot be decoded
BREAK_MISSING = "missing"  # the chain's latest recorded event is gone
BREAK_HEAD = "head"  # the recorded latest hash does not match the events


def _tool_output_marker(content: str) -> str:
    from cayu.storage._session_retention import compacted_tool_output_marker

    return content if _MARKER.fullmatch(content) else compacted_tool_output_marker(content)


def _payload(event: Event) -> Any:
    payload = event.payload
    if event.type not in _TOOL_OUTPUT_EVENT_TYPES:
        return payload
    result = payload.get("result")
    if type(result) is not dict or type(result.get("content")) is not str:
        return payload
    return {**payload, "result": {**result, "content": _tool_output_marker(result["content"])}}


def event_chain_hash(
    prev: str,
    event: Event,
    *,
    input_contract_runtime_owned: bool,
    file_attachment_attestations_runtime_owned: bool,
) -> str:
    """The chain hash of ``event`` after ``prev``; see the module docstring."""

    entry = {
        "id": event.id,
        "type": str(event.type),
        "session_id": event.session_id,
        "interaction_id": event.interaction_id,
        # A naive timestamp is UTC, as the stores write it.
        "timestamp": (
            event.timestamp.replace(tzinfo=UTC)
            if event.timestamp.tzinfo is None
            else event.timestamp.astimezone(UTC)
        ).isoformat(timespec="microseconds"),
        "agent_name": event.agent_name,
        "environment_name": event.environment_name,
        "workflow_name": event.workflow_name,
        "tool_name": event.tool_name,
        "payload": _payload(event),
        "input_contract_runtime_owned": input_contract_runtime_owned,
        "file_attachment_attestations_runtime_owned": file_attachment_attestations_runtime_owned,
    }
    text = json.dumps(
        {"v": 1, "prev": prev, "event": entry},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chain_hashes(prev: str, events: Sequence[Event], *, authority: bool = True) -> list[str | None]:
    """Chain hashes for events about to be written after ``prev``; None for deltas.

    The two authority bits are the ones the store's ingestion sets on the row in
    the same transaction (``enqueue_persisted_event_side_effects``); a writer
    that sets none passes ``authority=False``.
    """

    from cayu.sessions.event_delivery import (
        _event_file_attachment_attestations_are_runtime_owned,
        _event_input_contract_is_runtime_owned,
    )

    hashes: list[str | None] = []
    for event in events:
        if event.type in UNCHAINED_EVENT_TYPES:
            hashes.append(None)
            continue
        prev = event_chain_hash(
            prev,
            event,
            input_contract_runtime_owned=authority
            and _event_input_contract_is_runtime_owned(event),
            file_attachment_attestations_runtime_owned=authority
            and _event_file_attachment_attestations_are_runtime_owned(event),
        )
        hashes.append(prev)
    return hashes


def _prev(row: Any) -> str:
    """The hash the next event chains from, given the session's chain row (or None)."""

    if row is None:
        return CHAIN_GENESIS
    return row[0] if row[0] is not None else row[1]


@dataclass(frozen=True, slots=True)
class EventChainBreak:
    """The first sequence where a session's chain does not hold, and why."""

    sequence: int
    reason: str


@dataclass(frozen=True, slots=True)
class EventChainVerification:
    """What walking one session's event chain found.

    ``holds`` is true when every covered event matches its chain hash and the
    recorded latest hash. Events at or before ``starts_after_sequence`` (written
    before chaining began, or kept when earlier events were pruned) are not
    covered; ``uncovered`` counts them. ``sequence`` and ``chain_hash`` are the
    last verified event and the hash recomputed there, which equals the stored
    latest hash when the whole chain holds.
    """

    session_id: str
    holds: bool
    checked: int
    uncovered: int
    start_hash: str | None
    starts_after_sequence: int | None
    sequence: int | None
    chain_hash: str | None
    fork_parent_session_id: str | None = None
    fork_parent_sequence: int | None = None
    broken: EventChainBreak | None = None


def event_chain_document(
    result: EventChainVerification, *, project: Callable[[str], str] = str
) -> dict[str, Any]:
    """The JSON a verification answers with; ``project`` maps stored session ids to public ones."""

    document = asdict(result)
    document["session_id"] = project(result.session_id)
    if result.fork_parent_session_id is not None:
        document["fork_parent_session_id"] = project(result.fork_parent_session_id)
    return document


@dataclass(frozen=True, slots=True)
class _ChainRow:
    head_hash: str | None
    start_hash: str
    starts_after_sequence: int | None
    head_sequence: int | None
    fork_parent_session_id: str | None
    fork_parent_sequence: int | None


_CHAIN_COLUMNS = (
    "head_hash, start_hash, start_after_sequence, head_sequence, "
    "fork_parent_session_id, fork_parent_sequence"
)


#: A stored row as the walk sees it: sequence, event type, chain hash, and a
#: decoder returning the event and its two stored authority bits.
_Row = tuple[int, str, str | None, Any]


class _ChainWalker:
    """Recompute a session's chain over its rows in sequence order, page by page."""

    def __init__(self, session_id: str, chain: _ChainRow | None, uncovered: int) -> None:
        self._session_id = session_id
        self._chain = chain
        self._uncovered = uncovered
        self._running = CHAIN_GENESIS if chain is None else chain.start_hash
        self._checked = 0
        self._last: int | None = None
        self.broken: EventChainBreak | None = None

    def feed(self, rows: Iterable[_Row]) -> None:
        for sequence, event_type, stored, decode in rows:
            if self.broken is not None:
                return
            if event_type in UNCHAINED_EVENT_TYPES:
                if stored is not None:
                    self.broken = EventChainBreak(sequence, BREAK_CHANGED)
                continue
            if stored is None:
                self.broken = EventChainBreak(sequence, BREAK_UNCHAINED)
                continue
            if self._chain is None:
                # Chained events but no chain record: the record was removed.
                self.broken = EventChainBreak(sequence, BREAK_HEAD)
                continue
            try:
                event, input_owned, file_owned = decode()
                expected = event_chain_hash(
                    self._running,
                    event,
                    input_contract_runtime_owned=input_owned,
                    file_attachment_attestations_runtime_owned=file_owned,
                )
            except (TypeError, ValueError, RecursionError):
                self.broken = EventChainBreak(sequence, BREAK_UNREADABLE)
                continue
            if expected != stored:
                self.broken = EventChainBreak(sequence, BREAK_CHANGED)
                continue
            self._running, self._last = expected, sequence
            self._checked += 1

    def finish(self, *, through_sequence: int | None) -> EventChainVerification:
        chain, last = self._chain, self._last
        if self.broken is None and chain is not None and through_sequence is None:
            head = chain.head_sequence
            # Where the walk ended: its last event, or the start when pruning
            # removed every chained event after it.
            reached = last if last is not None else chain.starts_after_sequence
            if head is not None and (reached is None or head > reached):
                self.broken = EventChainBreak(head, BREAK_MISSING)
            elif reached is not None and (head != reached or chain.head_hash != self._running):
                self.broken = EventChainBreak(reached, BREAK_HEAD)
        return EventChainVerification(
            session_id=self._session_id,
            holds=self.broken is None,
            checked=self._checked,
            uncovered=self._uncovered,
            start_hash=None if chain is None else chain.start_hash,
            starts_after_sequence=None if chain is None else chain.starts_after_sequence,
            sequence=last,
            chain_hash=None if last is None else self._running,
            fork_parent_session_id=None if chain is None else chain.fork_parent_session_id,
            fork_parent_sequence=None if chain is None else chain.fork_parent_sequence,
            broken=self.broken,
        )


# SQLite ---------------------------------------------------------------------


def sqlite_chain_hashes(
    connection: sqlite3.Connection,
    session_id: str,
    events: Sequence[Event],
    *,
    authority: bool = True,
) -> list[str | None]:
    """Chain hashes for ``events``, written next for ``session_id`` in this transaction."""

    row = connection.execute(
        "SELECT head_hash, start_hash FROM cayu_event_chains WHERE session_id = ?", (session_id,)
    ).fetchone()
    return chain_hashes(_prev(row), events, authority=authority)


def sqlite_start_fork_chain(
    connection: sqlite3.Connection, fork_session_id: str, parent_session_id: str
) -> None:
    """Start a fork's chain from its parent's latest chain hash."""

    parent = connection.execute(
        "SELECT head_hash, start_hash, head_sequence FROM cayu_event_chains WHERE session_id = ?",
        (parent_session_id,),
    ).fetchone()
    connection.execute(
        "INSERT INTO cayu_event_chains (session_id, start_hash, fork_parent_session_id, "
        "fork_parent_sequence) VALUES (?, ?, ?, ?)",
        (
            fork_session_id,
            _prev(parent),
            parent_session_id,
            None if parent is None else parent[2],
        ),
    )


def sqlite_restart_pruned_chains(
    connection: sqlite3.Connection, pruned: Iterable[tuple[str, int, str | None]]
) -> None:
    """Move each session's chain start past its last pruned chained event.

    ``pruned`` holds ``(session_id, sequence, chain_hash)`` of deleted rows. The
    chain then starts from the last pruned event's hash, and kept events at or
    before it are no longer covered.
    """

    last: dict[str, tuple[int, str]] = {}
    for session_id, sequence, chain_hash in pruned:
        if chain_hash is not None and sequence > last.get(session_id, (0, ""))[0]:
            last[session_id] = (sequence, chain_hash)
    connection.executemany(
        "UPDATE cayu_event_chains SET start_after_sequence = ?, start_hash = ? "
        "WHERE session_id = ? AND (start_after_sequence IS NULL OR start_after_sequence < ?)",
        [
            (sequence, chain_hash, session_id, sequence)
            for session_id, (sequence, chain_hash) in last.items()
        ],
    )


def sqlite_pruned_through(connection: sqlite3.Connection, session_id: str) -> int | None:
    """``pruned_through`` of a stored session, for a caller inside its own transaction."""

    row = connection.execute(
        "SELECT start_hash, start_after_sequence FROM cayu_event_chains WHERE session_id = ?",
        (session_id,),
    ).fetchone()
    return None if row is None else pruned_through(row[0], row[1])


def pruned_through(start_hash: str, starts_after_sequence: int | None) -> int | None:
    """The sequence of the last chained event that pruning took, or None if it took none.

    Only pruning moves a chain's start to an event's hash. A chain whose session has events
    from before chaining also starts after a sequence, but from ``CHAIN_GENESIS``, and a fork's
    starts from its parent's hash, but after no sequence. An event without a chain hash leaves
    no trace when it is pruned: a streamed delta, or one written before chaining.
    """

    return None if start_hash == CHAIN_GENESIS else starts_after_sequence


def _chain_row(row: Any) -> _ChainRow | None:
    if row is None:
        return None
    return _ChainRow(
        head_hash=row[0],
        start_hash=row[1],
        starts_after_sequence=row[2],
        head_sequence=row[3],
        fork_parent_session_id=row[4],
        fork_parent_sequence=row[5],
    )


_MAX_SEQUENCE = (1 << 63) - 1


def verify_sqlite_chain(
    connection: sqlite3.Connection, session_id: str, *, through_sequence: int | None = None
) -> EventChainVerification | None:
    """Walk one session's chain in one read snapshot; None when the session is unknown."""

    from cayu.storage import _sqlite_connection as sqlite_connection
    from cayu.storage import _sqlite_records as sqlite_records

    through = _MAX_SEQUENCE if through_sequence is None else through_sequence
    columns = ", ".join(sqlite_records.EVENT_COLUMN_NAMES)

    def decode(row: sqlite3.Row) -> Any:
        return lambda: (
            sqlite_records.event_from_row(row),
            *sqlite_records._stored_authority_flags(row),
        )

    with sqlite_connection._transaction(connection, begin_immediate=False):
        if not sqlite_records.session_exists(connection, session_id):
            return None
        chain = _chain_row(
            connection.execute(
                f"SELECT {_CHAIN_COLUMNS} FROM cayu_event_chains WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        )
        # Without a chain record nothing was chained: every event predates chaining.
        after = through if chain is None else (chain.starts_after_sequence or 0)
        uncovered = connection.execute(
            "SELECT COUNT(*) FROM cayu_events WHERE session_id = ? AND sequence <= ? "
            "AND event_type NOT IN (?, ?)",
            (session_id, min(after, through), *sorted(UNCHAINED_EVENT_TYPES)),
        ).fetchone()[0]
        walker = _ChainWalker(session_id, chain, uncovered)
        cursor = 0 if chain is None else after
        while walker.broken is None:
            page = connection.execute(
                f"SELECT sequence, chain_hash, {columns} FROM cayu_events "
                "WHERE session_id = ? AND sequence > ? AND sequence <= ? "
                + ("AND chain_hash IS NOT NULL " if chain is None else "")
                + "ORDER BY sequence LIMIT ?",
                (session_id, cursor, through, CHAIN_PAGE_ROWS),
            ).fetchall()
            walker.feed(
                (row["sequence"], row["event_type"], row["chain_hash"], decode(row)) for row in page
            )
            if len(page) < CHAIN_PAGE_ROWS:
                break
            cursor = page[-1]["sequence"]
        return walker.finish(through_sequence=through_sequence)


# PostgreSQL -----------------------------------------------------------------


async def postgres_chain_hashes(
    cur: Any, session_id: str, events: Sequence[Event], *, authority: bool = True
) -> list[str | None]:
    """Chain hashes for ``events``, written next for ``session_id`` in this transaction.

    Call it after the session row is locked (the ``event_seq`` update), so no
    other writer can chain onto the same head first.
    """

    await cur.execute(
        "SELECT head_hash, start_hash FROM cayu_event_chains WHERE session_id = %s",
        (session_id,),
    )
    return chain_hashes(_prev(await cur.fetchone()), events, authority=authority)


async def postgres_start_fork_chain(cur: Any, fork_session_id: str, parent_session_id: str) -> None:
    """Start a fork's chain from its parent's latest chain hash."""

    await cur.execute(
        "SELECT head_hash, start_hash, head_sequence FROM cayu_event_chains WHERE session_id = %s",
        (parent_session_id,),
    )
    parent = await cur.fetchone()
    await cur.execute(
        "INSERT INTO cayu_event_chains (session_id, start_hash, fork_parent_session_id, "
        "fork_parent_sequence) VALUES (%s, %s, %s, %s)",
        (
            fork_session_id,
            _prev(parent),
            parent_session_id,
            None if parent is None else parent[2],
        ),
    )


async def verify_postgres_chain(
    conn: Any, session_id: str, *, through_sequence: int | None = None
) -> EventChainVerification | None:
    """Walk one session's chain in one REPEATABLE READ snapshot; None when unknown."""

    from cayu.storage import _postgres_stored_events as pg_stored_events

    through = _MAX_SEQUENCE if through_sequence is None else through_sequence

    def decode(document: Any, input_owned: bool, file_owned: bool) -> Any:
        return lambda: (pg_stored_events.event_from_document(document), input_owned, file_owned)

    async with conn.cursor() as cur:
        await cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        try:
            await cur.execute("SELECT 1 FROM cayu_sessions WHERE id = %s", (session_id,))
            if await cur.fetchone() is None:
                return None
            await cur.execute(
                f"SELECT {_CHAIN_COLUMNS} FROM cayu_event_chains WHERE session_id = %s",
                (session_id,),
            )
            chain = _chain_row(await cur.fetchone())
            after = through if chain is None else (chain.starts_after_sequence or 0)
            await cur.execute(
                "SELECT COUNT(*) FROM cayu_events WHERE session_id = %s AND sequence <= %s "
                "AND event_type <> ALL(%s)",
                (session_id, min(after, through), sorted(UNCHAINED_EVENT_TYPES)),
            )
            walker = _ChainWalker(session_id, chain, (await cur.fetchone())[0])
            cursor = 0 if chain is None else after
            while walker.broken is None:
                await cur.execute(
                    "SELECT sequence, event_type, chain_hash, event, input_contract_runtime_owned, "
                    "file_attachment_attestations_runtime_owned FROM cayu_events "
                    "WHERE session_id = %s AND sequence > %s AND sequence <= %s "
                    + ("AND chain_hash IS NOT NULL " if chain is None else "")
                    + "ORDER BY sequence LIMIT %s",
                    (session_id, cursor, through, CHAIN_PAGE_ROWS),
                )
                page = await cur.fetchall()
                walker.feed(
                    (row[0], row[1], row[2], decode(row[3], row[4], row[5])) for row in page
                )
                if len(page) < CHAIN_PAGE_ROWS:
                    break
                cursor = page[-1][0]
            return walker.finish(through_sequence=through_sequence)
        finally:
            await conn.rollback()
