"""Content-free observations for knowledge searches inside a runtime context.

A ``knowledge.lookup`` event says two things. ``entry_ids`` (with ``revisions``) are what
a search returned: knowledge lookup counts, "unused" flags and Cloud usage reports count
them. ``shown_ids``, ``shown_revisions`` and ``shown_as`` are the exact revisions put in
front of the model and how: an outcome of rejected work counts against them
(``cayu.knowledge.outcomes``). A read or a listing shows knowledge without searching, so
its lookup returns nothing and shows what it shows; a search shows what it returned,
less what a check withheld; automatic recall's searches show nothing themselves, and
what it admitted into the context is a lookup of its own.

``store_id`` names the store a lookup read, by the identity the store keeps in its
database (``KnowledgeStore.read_store_identity``), so a revision can be told apart from
the same entry and revision in another store. A lookup without it read a store that has
no identity, or was recorded before lookups named their store.

``unreported`` marks a tool call, a context build or a recall source that took the
knowledge store it was handed (``knowledge_store``) rather than the one for code that
records what it shows (``reported_knowledge_store()``): from there on, the revisions a
session's lookups name may not be all it was shown.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from typing import Literal, NamedTuple, get_args

from cayu.events import Event, EventType

#: How a revision was put in front of the model: its text (``read_knowledge``, recall's
#: focused items), a preview of its text (``search_knowledge``, ``list_knowledge``,
#: recall's offers), or by title in a listing (``find_knowledge``).
KnowledgeShownAs = Literal["text", "preview", "listed"]
KNOWLEDGE_SHOWN_AS: frozenset[KnowledgeShownAs] = frozenset(get_args(KnowledgeShownAs))


class KnowledgeShown(NamedTuple):
    """One exact revision put in front of the model, and how."""

    entry_id: str
    revision: int
    shown_as: KnowledgeShownAs


#: Called with the content-free ``knowledge.lookup`` payload of one lookup.
KnowledgeLookupObserver = Callable[[dict[str, object]], Awaitable[None]]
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
    namespace: str | None,
    entry_ids: Sequence[str] = (),
    *,
    revisions: Sequence[int] | None = None,
    shown: Iterable[KnowledgeShown] | None = None,
    store: object | None = None,
) -> None:
    """Record one lookup: what it returned and what it showed, never query or text.

    ``entry_ids`` are what a search returned, each counted once; ``revisions`` gives the
    revision returned for each id, in the same order (an id returned twice keeps the
    first). ``shown`` names the exact revisions put in front of the model and how; ``()``
    says it showed none. Left out, the lookup counts what it returned as shown as
    previews, as every lookup recorded before lookups said what they showed does.
    ``namespace`` is the searched namespace; a lookup that returned nothing may have none.
    ``store`` is the store the lookup read: the lookup names it by its identity
    (``store_id``). Left out, or a store with no identity, the lookup names no store.
    """
    observer = _LOOKUP_OBSERVER.get()
    if observer is None:
        return
    payload = knowledge_lookup_payload(namespace, entry_ids, revisions, shown)
    if payload["entry_ids"] or payload.get("shown_ids"):
        store_id = await knowledge_store_identity(store)
        if store_id is not None:
            payload["store_id"] = store_id
        await observer(payload)


_STORE_IDENTITY = re.compile(r"[0-9a-f]{32}")


class UnreportedKnowledgeReads:
    """Notes whether a tool that doesn't record what it shows took the knowledge store.

    The runtime binds one to the call's ``ToolContext``. As the tool's body ends, returning
    or raising, it records one ``knowledge.lookup`` marked ``unreported`` if the store was
    taken: what the session was shown may then be missing revisions, and readers say so.
    A call that never takes the store records nothing. It is recorded once the body and
    its invocation scopes have ended, outside any error the body raised, so a failed write
    fails the call and carries nothing the tool raised.
    """

    def __init__(self) -> None:
        self.reached = False
        self.recorded = False

    def reach(self) -> None:
        self.reached = True

    async def record(self, store: object) -> None:
        """Record the mark, once per call: a child the call started before it ended may
        already have recorded it (``record_knowledge_reads_before_delegating``)."""

        observer = _LOOKUP_OBSERVER.get()
        if self.recorded or observer is None:
            return
        payload = await self.payload(store)
        if payload is not None:
            await observer(payload)
            self.recorded = True

    async def payload(self, store: object) -> dict[str, object] | None:
        """The mark's ``knowledge.lookup`` payload, or ``None`` when the store wasn't taken."""

        if not self.reached:
            return None
        store_id = await knowledge_store_identity(store)
        return knowledge_lookup_payload(None, (), None, unreported=True, store_id=store_id)


_CALL_READS: ContextVar[tuple[UnreportedKnowledgeReads, object] | None] = ContextVar(
    "cayu_knowledge_call_reads", default=None
)


@contextmanager
def knowledge_reads_scope(reads: UnreportedKnowledgeReads, store: object) -> Iterator[None]:
    """Bind the running tool call's reads, for a child session it starts."""
    token = _CALL_READS.set((reads, store))
    try:
        yield
    finally:
        _CALL_READS.reset(token)


async def record_knowledge_reads_before_delegating() -> None:
    """Record the running call's mark now, if it took the store, before a child session it
    starts begins. A child's knowledge record counts its parent's lookups numbered before
    the child's first event, so a read the call made before delegating, and maybe put into
    the child's prompt, has to be recorded by then. Nothing outside a tool call."""

    bound = _CALL_READS.get()
    if bound is not None:
        await bound[0].record(bound[1])


async def knowledge_reader_store_id(reader: object, *, strict: bool = False) -> str | None:
    """The identity of the store ``reader`` reads: a wrapper that says what it wraps
    (``knowledge_check_identity()``) names that store's; otherwise ``reader``'s own.
    ``strict`` raises when the store has an identity it can't give now, rather than
    answering ``None`` as for a store with none."""

    identify = getattr(reader, "knowledge_check_identity", None)
    store = identify()[0] if callable(identify) else reader
    if not strict:
        return await knowledge_store_identity(store)
    read = getattr(store, "read_store_identity", None)
    if not callable(read):
        return None
    try:
        identity = await read()
    except NotImplementedError:
        return None
    if type(identity) is not str or _STORE_IDENTITY.fullmatch(identity) is None:
        raise ValueError("A knowledge store's identity must be 32 lowercase hex digits.")
    return identity


async def knowledge_store_identity(store: object) -> str | None:
    """``store``'s identity (``KnowledgeStore.read_store_identity``), or ``None`` for a
    store that has none or can't give it now."""

    read = getattr(store, "read_store_identity", None)
    if not callable(read):
        return None
    try:
        identity = await read()
    except Exception:
        # No identity (NotImplementedError), or none to be had right now: the lookup is
        # still recorded, naming no store, and the work that made it goes on.
        return None
    if type(identity) is not str or _STORE_IDENTITY.fullmatch(identity) is None:
        raise ValueError("A knowledge store's identity must be 32 lowercase hex digits.")
    return identity


def knowledge_lookup_payload(
    namespace: str | None,
    entry_ids: Sequence[str],
    revisions: Sequence[int] | None,
    shown: Iterable[KnowledgeShown] | None = None,
    *,
    store_id: str | None = None,
    unreported: bool = False,
) -> dict[str, object]:
    """The ``knowledge.lookup`` payload: returned ids and revisions, and what was shown.

    ``store_id`` is the identity of the store read (``knowledge_store_identity``).
    ``unreported`` says a tool read the store without recording what it showed."""

    if revisions is not None and len(revisions) != len(entry_ids):
        raise ValueError("revisions must give one revision for each entry id.")
    if entry_ids and type(namespace) is not str:
        raise ValueError("A lookup that returned entries must name its namespace.")
    first: dict[str, int | None] = {}
    for index, entry_id in enumerate(entry_ids):
        first.setdefault(entry_id, None if revisions is None else revisions[index])
    payload: dict[str, object] = {} if namespace is None else {"namespace": namespace}
    payload["entry_ids"] = list(first)
    returned = [revision for revision in first.values() if revision is not None]
    if revisions is not None and len(returned) == len(first):
        payload["revisions"] = returned
    if shown is not None:
        items = list(dict.fromkeys(KnowledgeShown(*item) for item in shown))
        if any(item.shown_as not in KNOWLEDGE_SHOWN_AS for item in items):
            raise ValueError(f"shown_as must be one of {sorted(KNOWLEDGE_SHOWN_AS)}.")
        payload["shown_ids"] = [item.entry_id for item in items]
        payload["shown_revisions"] = [item.revision for item in items]
        payload["shown_as"] = [item.shown_as for item in items]
    if store_id is not None:
        if type(store_id) is not str or _STORE_IDENTITY.fullmatch(store_id) is None:
            raise ValueError("store_id must be 32 lowercase hex digits.")
        payload["store_id"] = store_id
    if unreported:
        payload["unreported"] = True
    return payload


def knowledge_lookup_shown_items(
    payload: Mapping[str, object],
) -> list[tuple[object, object, object]]:
    """The ``(entry_id, revision, shown_as)`` items one lookup payload names."""

    if "shown_ids" in payload:
        ids = payload.get("shown_ids")
        revisions = payload.get("shown_revisions")
        ways = payload.get("shown_as")
        if not (isinstance(ids, list) and isinstance(revisions, list) and isinstance(ways, list)):
            return []
        if not len(ids) == len(revisions) == len(ways):
            return []
        return list(zip(ids, revisions, ways, strict=True))
    # Recorded before lookups said what they showed, or by an application tool that
    # didn't say: what it returned counts as shown as previews, as it always has.
    ids = payload.get("entry_ids")
    revisions = payload.get("revisions")
    if not isinstance(ids, list) or not isinstance(revisions, list):
        return []
    if len(ids) != len(revisions):
        return []
    return [
        (entry_id, revision, "preview") for entry_id, revision in zip(ids, revisions, strict=True)
    ]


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
