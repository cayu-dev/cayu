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
- ``inherited``: the session is a fork or a child whose parent is gone (deleted, or the
  links loop), so what the parent was shown can't be read.

A fork or a child rests on what its parent was shown before the child began, and on what
the parent's parent was shown before the parent began, up the line. Those revisions are
in the record too, each naming the session it was first shown in (``session_id``). A fork
made at an earlier point of its source's transcript holds what the source was shown up to
the fork's creation, which can be more than the copied transcript held.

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
    #: The session it was first shown in: this one, or a parent it rests on.
    session_id: str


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
    session: Any,
    approval_id: str,
    tool_call_id: str,
) -> KnowledgeReliance:
    """The record for a call of ``session`` about to wait: its own lookups so far and, for
    a fork or a child, its parent's up to the child's creation, and so on up the line.

    A child's creation is its first event. Events are numbered in one sequence across a
    store, so a parent's lookup numbered before it was recorded before the child existed.
    """

    collected = _Collected()
    current, before = session, None
    seen: set[str] = set()
    through: int | None = None
    while True:
        seen.add(current.id)
        last = await collected.read(sessions, current.id, before)
        if current is session:
            through = last
        parent_id = current.parent_session_id or _agent_run_parent(current)
        if parent_id is None:
            if _detached(current) or _agent_run(current):
                # It had a parent, now deleted: what the parent was shown can't be read.
                collected.gaps["inherited"] = None
            break
        first = await sessions.query_events(EventQuery(session_id=current.id, limit=1))
        parent = None if parent_id in seen else await sessions.load(parent_id)
        if parent is None or not first:
            # The parent is gone, or nothing says when the child began.
            collected.gaps["inherited"] = None
            break
        current, before = parent, first[0].sequence
    return KnowledgeReliance(
        approval_id=approval_id,
        tool_call_id=tool_call_id,
        revisions=tuple(
            KnowledgeReliedOn(
                entry_id=entry_id,
                revision=revision,
                store_id=store_id,
                shown_as=tuple(ways),
                session_id=collected.shown_in[(store_id, entry_id, revision)],
            )
            for (store_id, entry_id, revision), ways in collected.ways.items()
        ),
        complete=not collected.gaps,
        incomplete_because=tuple(collected.gaps),
        through_sequence=through,
    )


def _agent_run(session: Any) -> bool:
    """Whether ``session`` is an agent a tool ran (``ToolContext.agents``)."""

    from cayu.tools.agent_runs import AGENT_RUN_SESSION_PREFIX

    return str(getattr(session, "id", "")).startswith(AGENT_RUN_SESSION_PREFIX)


def _agent_run_parent(session: Any) -> str | None:
    """The session whose tool ran ``session`` as an agent, as the run's metadata names it.
    The run isn't a child session, but the tool that started it wrote its prompt, so it
    rests on what that session was shown before it began. ``None`` for any other session,
    or when the metadata no longer names it, which the walk counts as a lost parent."""

    if not _agent_run(session):
        return None
    run = (getattr(session, "metadata", None) or {}).get("tool_agent_run")
    parent = run.get("parent_session_id") if isinstance(run, dict) else None
    return parent if type(parent) is str and parent != session.id else None


def _detached(session: Any) -> bool:
    """Whether ``session`` was made with a parent that has since been deleted, which leaves
    its ``parent_session_id`` empty; its run lineage still says it isn't a root. A session
    made before run lineage was recorded can't be told apart from a root."""

    from cayu.sessions._run_identity import validated_run_lineage_metadata

    try:
        lineage = validated_run_lineage_metadata(getattr(session, "metadata", None) or {})
    except ValueError:
        return True
    return lineage is not None and not lineage["is_root"]


class _Collected:
    """The revisions read so far, how each was shown and where first, and the gaps."""

    def __init__(self) -> None:
        self.ways: dict[tuple[str | None, str, int], dict[KnowledgeShownAs, None]] = {}
        self.shown_in: dict[tuple[str | None, str, int], str] = {}
        self.gaps: dict[KnowledgeRelianceGap, None] = {}

    async def read(self, sessions: Any, session_id: str, before: int | None) -> int | None:
        """Add ``session_id``'s lookups numbered before ``before``; the newest read."""

        last: int | None = None
        query = EventQuery(
            session_id=session_id,
            event_type=EventType.KNOWLEDGE_LOOKUP,
            before_sequence=before,
        )
        while True:
            page = await sessions.query_events(query)
            for record in page:
                last = record.sequence
                self._add(session_id, record.event.payload)
            if len(page) < query.limit:
                return last
            query = query.model_copy(update={"after_sequence": page[-1].sequence})

    def _add(self, session_id: str, payload: Mapping[str, Any]) -> None:
        if payload.get("unreported") is True:
            self.gaps["unreported_read"] = None
        items = knowledge_lookup_shown_items(payload)
        if not items:
            if "shown_ids" not in payload and payload.get("entry_ids"):
                # Recorded before lookups named revisions: something was read, and nothing
                # says which revision.
                self.gaps["revision_unnamed"] = None
            return
        store_id = payload.get("store_id")
        if type(store_id) is not str:
            store_id = None
            self.gaps["store_unnamed"] = None
        for entry_id, revision, shown_as in items:
            # A malformed item names no revision, as for outcomes.
            if (
                type(entry_id) is not str
                or type(revision) is not int
                or revision < 1
                or shown_as not in KNOWLEDGE_SHOWN_AS
            ):
                continue
            key = (store_id, entry_id, revision)
            self.ways.setdefault(key, {})[cast("KnowledgeShownAs", shown_as)] = None
            # Read from the session up its line, each ancestor's lookups before the one
            # below it began: the last session read is the first that was shown it.
            self.shown_in[key] = session_id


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
