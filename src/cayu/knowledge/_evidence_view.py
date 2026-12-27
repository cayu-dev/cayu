"""The evidence of one knowledge revision, as a reader may see it."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from typing import Any

from cayu.knowledge.records import (
    MAX_KNOWLEDGE_REVISION,
    KnowledgeEntry,
    KnowledgeEvidence,
    KnowledgeEvidenceResult,
)

#: Loads an entry (one exact revision, when given) as the reader may read it, or ``None``.
EvidenceEntryLoader = Callable[[str, int | None], Awaitable[KnowledgeEntry | None]]

# Asks a store for all of a revision's evidence: a result it had to cut would say that
# more exists, and what is hidden from the reader must not show in that either.
ALL_EVIDENCE = {"max_records": 2**31 - 1, "max_bytes": 2**31 - 1}

_ROLES = ("contradicting", "supporting", "origin")


async def visible_evidence(
    result: KnowledgeEvidenceResult | None,
    load: EvidenceEntryLoader,
    *,
    sessions: bool,
) -> list[dict[str, Any]] | None:
    """The evidence in ``result`` by role, what contradicts the revision first; ``None``
    when it can't be told. ``result`` is read with ``ALL_EVIDENCE``.

    Evidence that names an entry ``load`` doesn't return (deleted, or outside the reader's
    scope) is left out, and nothing says so. ``sessions=False`` keeps an item that names a
    session but not which one. An item says where it comes from and never its ``locator``
    or ``metadata``, which may quote the source.
    """

    if result is None or result.truncated:
        return None
    shown = await readable_evidence(result.evidence, load)
    shown.sort(key=lambda item: (_ROLES.index(item.role), item.created_at, item.id))
    return [_evidence_json(item, sessions=sessions) for item in shown]


async def readable_evidence(
    evidence: Iterable[KnowledgeEvidence], load: EvidenceEntryLoader
) -> list[KnowledgeEvidence]:
    """``evidence`` without what names an entry ``load`` doesn't return."""

    readable: dict[tuple[str, str | None], bool] = {}
    shown: list[KnowledgeEvidence] = []
    for item in evidence:
        if item.source_type == "knowledge_revision":
            named = (item.source_id or "", item.source_revision)
            if named not in readable:
                readable[named] = await _readable(load, *named)
            if not readable[named]:
                continue
        shown.append(item)
    return shown


def names_an_entry(entry_id: str | None, revision: str | None) -> bool:
    """Whether an entry can have this id and, when given, this revision."""

    if not entry_id or revision is None:
        return bool(entry_id)
    return revision.isascii() and revision.isdigit() and 0 < int(revision) <= MAX_KNOWLEDGE_REVISION


async def _readable(load: EvidenceEntryLoader, entry_id: str, revision: str | None) -> bool:
    # Otherwise nothing says whether the reader may see the entry.
    if not names_an_entry(entry_id, revision):
        return False
    exact = None if revision is None else int(revision)
    try:
        # The revision it names, and the entry as it is now: one that was archived or moved
        # out of the reader's scope since stays hidden.
        return await load(entry_id, None) is not None and await load(entry_id, exact) is not None
    except PermissionError:
        return False


def _evidence_json(item: KnowledgeEvidence, *, sessions: bool) -> dict[str, Any]:
    named = sessions or not (
        item.source_type in {"session", "session_event", "tool"}
        or (item.source_uri or "").startswith("cayu://sessions/")
    )
    return {
        "role": item.role.value,
        "source_type": item.source_type,
        "source_id": item.source_id if named else None,
        "source_uri": item.source_uri if named else None,
        "source_revision": item.source_revision if named else None,
        "disposition": item.disposition.value,
        "created_at": item.created_at.isoformat(),
    }
