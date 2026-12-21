"""What a call waiting for approval rests on, frozen when it starts to wait.

When a tool call stops for a person's approval, the runtime writes this record in the same
checkpoint write that makes the call wait (``KNOWLEDGE_RELIANCE_CHECKPOINT_KEY``, beside
``pending_tool_approval``). It names each kept-knowledge revision the session was shown
before the request, the store it came from (``store_id``, see ``cayu.knowledge.usage``) and
how it was shown, read from the session's ``knowledge.lookup`` events. It is written once
and never changed, so a reader later, in any process, reads what the call rested on
without inferring it from records made for something else.

``complete`` is ``False`` whenever the list may be missing something, and
``incomplete_because`` says why:

- ``unreported_read``: a tool or a context policy took the knowledge store without
  recording what it showed (see ``UnreportedKnowledgeReads``);
- ``store_unnamed``: a lookup named no store (its store has no identity, or couldn't give
  it then), so its revisions can't be checked against a store;
- ``revision_unnamed``: a lookup recorded before lookups named revisions returned entries,
  and nothing says which revision;
- ``inherited``: the session is a fork or a child, so it may rest on what its source or
  parent was shown, which this record doesn't hold.

An environment without a knowledge store gets no record and no read.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from cayu.events import EventType
from cayu.knowledge.usage import (
    KNOWLEDGE_SHOWN_AS,
    KnowledgeShownAs,
    knowledge_lookup_shown_items,
)
from cayu.sessions.event_queries import EventQuery

#: The checkpoint key the record is kept under. A key of its own, not a field of the
#: pending approval: that model refuses fields it doesn't know, and a release rolled back
#: to would refuse the waiting approval. An older release carries a key it doesn't know.
KNOWLEDGE_RELIANCE_CHECKPOINT_KEY = "pending_tool_approval_knowledge"

KnowledgeRelianceGap = Literal["unreported_read", "store_unnamed", "revision_unnamed", "inherited"]


class KnowledgeReliedOn(BaseModel):
    """One revision the waiting call rests on: where it came from and how it was shown."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entry_id: str
    revision: StrictInt = Field(ge=1)
    #: The store's identity, or ``None`` when the lookup named none.
    store_id: str | None
    shown_as: tuple[KnowledgeShownAs, ...]


class KnowledgeReliance(BaseModel):
    """What one waiting call rests on, as frozen when it started to wait."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    approval_id: str
    tool_call_id: str
    revisions: tuple[KnowledgeReliedOn, ...]
    complete: bool
    incomplete_because: tuple[KnowledgeRelianceGap, ...] = ()
    #: The newest event of the session the record read, or ``None`` when it had none.
    through_sequence: StrictInt | None = None


async def knowledge_reliance(
    sessions: Any,
    *,
    session_id: str,
    approval_id: str,
    tool_call_id: str,
    inherited: bool,
) -> KnowledgeReliance:
    """The record for a call about to wait, from the session's lookups so far."""

    by_revision: dict[tuple[str | None, str, int], dict[KnowledgeShownAs, None]] = {}
    gaps: dict[KnowledgeRelianceGap, None] = {}
    if inherited:
        gaps["inherited"] = None
    through: int | None = None
    query = EventQuery(session_id=session_id, event_type=EventType.KNOWLEDGE_LOOKUP)
    while True:
        page = await sessions.query_events(query)
        for record in page:
            through = record.sequence
            payload = record.event.payload
            if payload.get("unreported") is True:
                gaps["unreported_read"] = None
            items = knowledge_lookup_shown_items(payload)
            if not items:
                if "shown_ids" not in payload and payload.get("entry_ids"):
                    # Recorded before lookups named revisions: something was read, and
                    # nothing says which revision.
                    gaps["revision_unnamed"] = None
                continue
            store_id = payload.get("store_id")
            if type(store_id) is not str:
                store_id = None
                gaps["store_unnamed"] = None
            for entry_id, revision, shown_as in items:
                # A malformed item names no revision, as for outcomes.
                if (
                    type(entry_id) is not str
                    or type(revision) is not int
                    or revision < 1
                    or shown_as not in KNOWLEDGE_SHOWN_AS
                ):
                    continue
                way = cast("KnowledgeShownAs", shown_as)
                by_revision.setdefault((store_id, entry_id, revision), {})[way] = None
        if len(page) < query.limit:
            break
        query = query.model_copy(update={"after_sequence": page[-1].sequence})
    return KnowledgeReliance(
        approval_id=approval_id,
        tool_call_id=tool_call_id,
        revisions=tuple(
            KnowledgeReliedOn(
                entry_id=entry_id, revision=revision, store_id=store_id, shown_as=tuple(ways)
            )
            for (store_id, entry_id, revision), ways in by_revision.items()
        ),
        complete=not gaps,
        incomplete_because=tuple(gaps),
        through_sequence=through,
    )


def knowledge_reliance_from_checkpoint(
    checkpoint: Mapping[str, Any] | None, approval_id: str
) -> KnowledgeReliance | None:
    """The record frozen for ``approval_id``, or ``None`` when there is none for it.

    A record left from an earlier approval (an older release resolved that approval and
    carried the key along) names another approval, so it is not this one's.
    """

    value = None if checkpoint is None else checkpoint.get(KNOWLEDGE_RELIANCE_CHECKPOINT_KEY)
    if type(value) is not dict:
        return None
    reliance = KnowledgeReliance.model_validate(value)
    return reliance if reliance.approval_id == approval_id else None
