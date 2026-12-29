"""Exact retained lookup totals inside one native event-read snapshot."""

from __future__ import annotations

from collections.abc import Callable, Collection
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, NamedTuple

from cayu.events import EventType
from cayu.knowledge._recheck_caps import KNOWLEDGE_RECHECK_METADATA_KEY
from cayu.knowledge.usage import KnowledgeLookupTotal, knowledge_usage_contribution
from cayu.session_metadata import KNOWLEDGE_MAINTENANCE_RUN_METADATA_KEY
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.queries import SessionOrder, SessionQuery
from cayu.sessions.records import EventRecord
from cayu.sessions.store import SessionStore

if TYPE_CHECKING:
    from cayu.knowledge.records import KnowledgeRevisionRef


async def retained_knowledge_usage(
    store: SessionStore, identities: set[tuple[str, str]]
) -> tuple[dict[tuple[str, str], tuple[int, datetime | None]], int]:
    """Lookup totals for these ``(namespace, entry_id)`` pairs from one stable snapshot.

    Each lookup event counts once per distinct pair it returned. The returned
    sequence describes the snapshot's maximum, not a complete globally committed
    insertion prefix. The store chooses how to count: natively for the requested
    pairs, or by folding every retained lookup (``fold_knowledge_lookup_totals``).
    """
    return await store.knowledge_lookup_totals(identities)


async def fold_knowledge_lookup_totals(
    store: SessionStore, identities: Collection[tuple[str, str]]
) -> tuple[dict[tuple[str, str], tuple[int, datetime | None]], int]:
    """Fold bounded pages from one stable retained visibility snapshot.

    Accumulated values are published only after the native owner has completed
    successfully and released its snapshot.
    """
    totals: dict[tuple[str, str], tuple[int, datetime | None]] = {
        identity: (0, None) for identity in identities
    }

    def add(identity: tuple[str, str], _session_id: str, at: datetime) -> None:
        if identity not in totals:
            return
        count, last = totals[identity]
        totals[identity] = count + 1, at if last is None else max(last, at)

    return totals, await _walk_knowledge_lookups(store, add)


def merge_source_groups(
    entry_id: str, merged_from: Collection[Collection[KnowledgeRevisionRef]]
) -> list[list[dict[str, Any]]]:
    """What a merge session's recorded sources must hold, all of one group, for the session
    to have been shown the entry: the entry itself, or every source of a merge into it."""

    return [
        [{"entry_id": entry_id}],
        *(
            [{"entry_id": source.entry_id, "revision": source.revision} for source in sources]
            for sources in merged_from
            if sources
        ),
    ]


def _was_asked_about(
    metadata: dict[str, Any], entry_id: str, groups: list[list[dict[str, Any]]]
) -> bool:
    recheck = metadata.get(KNOWLEDGE_RECHECK_METADATA_KEY)
    if isinstance(recheck, dict) and recheck.get("entry_id") == entry_id:
        return True
    merge = metadata.get(KNOWLEDGE_MAINTENANCE_RUN_METADATA_KEY)
    sources = merge.get("sources", []) if isinstance(merge, dict) else []
    return any(
        all(any(wanted.items() <= source.items() for source in sources) for wanted in group)
        for group in groups
    )


async def fold_knowledge_reader_sessions(
    store: SessionStore,
    entry_id: str,
    *,
    store_id: str | None = None,
    merged_from: Collection[Collection[KnowledgeRevisionRef]] = (),
    written_by: Collection[str] = (),
    limit: int,
    after: str | None,
) -> list[str]:
    """``SessionStore.knowledge_reader_sessions``, from every retained lookup event and
    every session."""

    shown: set[str] = set()

    def look(record: EventRecord) -> None:
        payload = record.event.payload
        ids = payload.get("shown_ids" if "shown_ids" in payload else "entry_ids")
        if (
            isinstance(ids, list)
            and entry_id in ids
            and (store_id is None or payload.get("store_id") in (None, store_id))
        ):
            shown.add(record.event.session_id)

    await _walk_lookup_events(store, look)
    groups = merge_source_groups(entry_id, merged_from)
    children: dict[str, list[str]] = {}
    query = SessionQuery(order_by=SessionOrder.CREATED_AT_ASC)
    while True:
        page = await store.list_sessions(query)
        for session in page.sessions:
            if _was_asked_about(session.metadata, entry_id, groups):
                shown.add(session.id)
            if session.parent_session_id is not None:
                children.setdefault(session.parent_session_id, []).append(session.id)
        if page.next_cursor is None:
            break
        query = query.model_copy(update={"cursor": page.next_cursor})
    found, waiting = set(shown), [*shown, *written_by]
    while waiting:
        for child in children.pop(waiting.pop(), ()):
            found.add(child)
            waiting.append(child)
    return sorted(one for one in found if after is None or one > after)[:limit]


async def _walk_lookup_events(store: SessionStore, visit: Callable[[EventRecord], None]) -> int:
    """Call ``visit`` with each retained ``knowledge.lookup`` event, from one snapshot;
    returns the snapshot's sequence."""

    after = 0

    def consume(page: list[EventRecord]) -> None:
        nonlocal after
        for record in page:
            if record.sequence <= after:
                raise ValueError("Knowledge usage snapshot did not advance.")
            after = record.sequence
            visit(record)

    return await store.fold_event_snapshot(
        EventQuery(after_sequence=0, limit=100, event_type=EventType.KNOWLEDGE_LOOKUP),
        consume,
        max_bytes=16 * 1024 * 1024,
    )


async def _walk_knowledge_lookups(
    store: SessionStore, visit: Callable[[tuple[str, str], str, datetime], None]
) -> int:
    """Call ``visit`` with each returned entry, its session and UTC time, lookup by lookup,
    from one retained snapshot; returns the snapshot's sequence."""

    def look(record: EventRecord) -> None:
        contribution = knowledge_usage_contribution(record.event)
        if contribution is None:
            return
        namespace, ids = contribution
        at = record.event.timestamp
        at = at.replace(tzinfo=UTC) if at.tzinfo is None else at.astimezone(UTC)
        for entry_id in ids:
            visit((namespace, entry_id), record.event.session_id, at)

    return await _walk_lookup_events(store, look)


class KnowledgeLookupMismatch(NamedTuple):
    namespace: str
    entry_id: str
    stored: KnowledgeLookupTotal | None
    recomputed: KnowledgeLookupTotal | None


async def recompute_knowledge_lookup_totals(
    store: SessionStore,
) -> tuple[dict[tuple[str, str], KnowledgeLookupTotal], int]:
    """Every entry's lookup totals, folded from the retained ``knowledge.lookup`` events.

    The reference for a store's stored totals: each lookup event counts once per
    distinct entry ID it returned, as ``fold_knowledge_lookup_totals`` counts.
    """

    folded: dict[tuple[str, str], tuple[int, set[str], datetime]] = {}

    def add(identity: tuple[str, str], session_id: str, at: datetime) -> None:
        count, sessions, last = folded.get(identity, (0, set(), at))
        sessions.add(session_id)
        folded[identity] = count + 1, sessions, max(last, at)

    through = await _walk_knowledge_lookups(store, add)
    return {
        identity: KnowledgeLookupTotal(count, len(sessions), last)
        for identity, (count, sessions, last) in folded.items()
    }, through


class KnowledgeLookupCheck(NamedTuple):
    entries_stored: int
    mismatches: list[KnowledgeLookupMismatch]


async def check_knowledge_lookup_totals(store: SessionStore) -> KnowledgeLookupCheck:
    """Compare a store's stored lookup totals with a recompute from its events.

    No mismatches means they agree. Lookups recorded between the two reads show
    up as mismatches, so check a store that is not taking lookups, or check again.
    """

    stored = await store.stored_knowledge_lookup_totals()
    recomputed, _ = await recompute_knowledge_lookup_totals(store)
    return KnowledgeLookupCheck(
        len(stored),
        [
            KnowledgeLookupMismatch(*key, stored.get(key), recomputed.get(key))
            for key in sorted(stored.keys() | recomputed.keys())
            if stored.get(key) != recomputed.get(key)
        ],
    )
