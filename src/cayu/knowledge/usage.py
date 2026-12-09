"""Content-free observations for knowledge searches inside a runtime context."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from typing import NamedTuple

from cayu.events import Event, EventType

#: Called with the namespace, the distinct entry ids and, when the caller knows them, the
#: revision returned for each id (the same length as the ids).
KnowledgeLookupObserver = Callable[[str, tuple[str, ...], tuple[int, ...] | None], Awaitable[None]]
_LOOKUP_OBSERVER: ContextVar[KnowledgeLookupObserver | None] = ContextVar(
    "cayu_knowledge_lookup_observer", default=None
)


@contextmanager
def knowledge_lookup_scope(observer: KnowledgeLookupObserver | None) -> Iterator[None]:
    """Bind the runtime's observer; standalone store reads have no session to count."""
    token = _LOOKUP_OBSERVER.set(observer)
    try:
        yield
    finally:
        _LOOKUP_OBSERVER.reset(token)


async def record_knowledge_lookup(
    namespace: str,
    entry_ids: tuple[str, ...],
    *,
    revisions: tuple[int, ...] | None = None,
) -> None:
    """Record each returned entry once per search, never query or document text.

    ``revisions`` gives the revision returned for each id, in the same order, so the
    lookup says which exact revisions a session was shown; an id returned twice keeps the
    first revision.
    """
    observer = _LOOKUP_OBSERVER.get()
    if observer is None or not entry_ids:
        return
    if revisions is not None and len(revisions) != len(entry_ids):
        raise ValueError("revisions must give one revision for each entry id.")
    first: dict[str, int | None] = {}
    for index, entry_id in enumerate(entry_ids):
        first.setdefault(entry_id, None if revisions is None else revisions[index])
    shown = tuple(revision for revision in first.values() if revision is not None)
    await observer(namespace, tuple(first), shown if len(shown) == len(first) else None)


def knowledge_lookup_payload(
    namespace: str, entry_ids: tuple[str, ...], revisions: tuple[int, ...] | None
) -> dict[str, object]:
    """The ``knowledge.lookup`` payload: ids, and their revisions when known."""

    payload: dict[str, object] = {"namespace": namespace, "entry_ids": list(entry_ids)}
    if revisions is not None:
        payload["revisions"] = list(revisions)
    return payload


def knowledge_usage_contribution(event: Event) -> tuple[str, tuple[str, ...]] | None:
    """One lookup's namespace and distinct returned IDs, shared with Cloud.

    Registration/access eligibility and timestamp aggregation belong to readers;
    this pure projection never includes query or document content.
    """
    if event.type != EventType.KNOWLEDGE_LOOKUP:
        return None
    namespace = event.payload.get("namespace")
    ids = event.payload.get("entry_ids")
    if not isinstance(namespace, str) or not isinstance(ids, list):
        return None
    return namespace, tuple(dict.fromkeys(value for value in ids if isinstance(value, str)))


class KnowledgeLookupTotal(NamedTuple):
    """One entry's lookups, the sessions that made them and the latest lookup time."""

    lookups: int
    sessions: int
    last_lookup_at: datetime
