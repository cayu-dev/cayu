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

import logging
from collections.abc import Mapping
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from cayu.events import EventType
from cayu.knowledge.flags import KnowledgeFlag, StoreFlags
from cayu.knowledge.usage import (
    KNOWLEDGE_SHOWN_AS,
    KnowledgeShownAs,
    knowledge_lookup_shown_items,
    knowledge_store_identity,
)
from cayu.sessions.event_queries import EventQuery

_LOG = logging.getLogger(__name__)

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


# ---------------------------------------------------------------------------
# Reading a waiting call's record against the knowledge as it stands now
# ---------------------------------------------------------------------------

KnowledgeRevisionState = Literal["current", "replaced", "retired", "not_found", "store_unavailable"]


class KnowledgeReliedOnNow(BaseModel):
    """One revision a waiting call rests on, and how it stands now."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entry_id: str
    revision: StrictInt = Field(ge=1)
    store_id: str | None
    shown_as: tuple[KnowledgeShownAs, ...]
    session_id: str
    #: ``current``; ``replaced`` by a newer revision; ``retired`` (the entry is no longer
    #: active); ``not_found`` in its store, under that store's access scope here;
    #: ``store_unavailable``: its store isn't one this
    #: process has, or the record names none, so its entry couldn't be read; the flags
    #: on it still are.
    state: KnowledgeRevisionState
    current_revision: StrictInt | None = None
    #: The reasons of the open flags on this revision that name its store or none.
    flags: tuple[str, ...] = ()
    #: Those flags, with the notices that carry them, for a reader that decides who may
    #: see each one.
    open_flags: tuple[KnowledgeFlag, ...] = Field(default=(), exclude=True, repr=False)

    @property
    def in_doubt(self) -> bool:
        return self.state != "current" or bool(self.flags)


class KnowledgeRelianceNow(BaseModel):
    """A waiting call's knowledge record, read against the knowledge as it stands now."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    approval_id: str
    revisions: tuple[KnowledgeReliedOnNow, ...]
    #: ``False`` when the record may be missing revisions (``incomplete_because``), or a
    #: revision's state or flags couldn't be read in full: its store isn't here
    #: (``store_unavailable``), or a flag on it names no store (``flag_store_unnamed``).
    complete: bool
    incomplete_because: tuple[str, ...] = ()

    @property
    def in_doubt(self) -> bool:
        """Whether a revision is flagged, replaced, retired or gone, or nothing can say."""

        return any(revision.in_doubt for revision in self.revisions)


async def _reviewed_entry(store: Any, scope: Any, entry_id: str) -> Any:
    """``entry_id`` read as a reviewer of ``scope`` reads it: a scope that admits only
    active entries still finds one that was retired, so it isn't taken for a missing one."""

    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

    if scope is None and store.bound_access_scope() is None:
        # Nothing to review through: what the store itself answers without a scope.
        return await store.get_entry(entry_id)
    return await KnowledgeReviewWorkflow(store, access_scope=scope).get_review_entry(entry_id)


async def knowledge_relied_on(
    app: Any, session_id: str, approval_id: str
) -> KnowledgeRelianceNow | None:
    """How the knowledge the waiting call ``approval_id`` rests on stands now, from the
    record frozen when it started to wait; ``None`` when that call isn't waiting (its
    approval was answered or replaced) or has no record (its environment has no
    knowledge store).

    Each revision is read in the store whose identity the record names, among the stores
    the application knows (``application_knowledge_sources`` with factories: its own,
    the ones it built per scope, its environments' and its factories' configured ones),
    with that store's access scope as a reviewer reads it (retired entries included), and
    checked against the open flags in the
    application's notice store that name that store or none, whether or not the store
    itself is here. Nothing is inferred: what the record doesn't say, or a store this
    process doesn't have, makes the answer incomplete, and says so.
    """

    from cayu._knowledge_tool_supply import application_knowledge_sources
    from cayu.knowledge.records import KnowledgeEntry, KnowledgeRevisionRef, KnowledgeStatus
    from cayu.sessions._pending_approval_reader import (
        APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY,
        PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,
    )

    checkpoint = await app.session_store.load_checkpoint(session_id)
    if checkpoint is None or APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY in checkpoint:
        return None
    pending = checkpoint.get(PENDING_TOOL_APPROVAL_CHECKPOINT_KEY)
    if type(pending) is not dict or pending.get("approval_id") != approval_id:
        return None
    record = knowledge_reliance_from_checkpoint(checkpoint, approval_id)
    if record is None:
        return None
    gaps: dict[str, None] = dict.fromkeys(record.incomplete_because)
    # Stores bound to different scopes over one database share its identity, and an
    # entry may be readable through only one of them: keep every pair, in order.
    stores: dict[str, list[tuple[Any, Any]]] = {}
    for store, scope in application_knowledge_sources(app, include_factories=True):
        identity = await knowledge_store_identity(store)
        if identity is not None:
            stores.setdefault(identity, []).append((store, scope))
    by_store: dict[str | None, list[KnowledgeReliedOn]] = {}
    for relied in record.revisions:
        by_store.setdefault(relied.store_id, []).append(relied)
    read: list[KnowledgeReliedOnNow] = []
    notices = app.notice_store
    for store_id, revisions in by_store.items():
        found = None if store_id is None else stores.get(store_id)
        flags: dict[KnowledgeRevisionRef, list[Any]] = {}
        # Flags need only the notice store and the store's identity, not the store: a
        # store this process can't open still shows the doubts raised on its revisions.
        # A revision whose record names no store meets only flags that name none.
        if notices is not None:
            try:
                flags = await StoreFlags(notices, store_id).current(
                    [
                        KnowledgeRevisionRef(entry_id=r.entry_id, revision=r.revision)
                        for r in revisions
                    ]
                )
            except Exception as error:
                # A view: a notice store that fails leaves the flags unread, said as such.
                _LOG.warning("Flags on a waiting call's knowledge unread: %s", type(error).__name__)
                gaps["flags_unavailable"] = None
        for relied in revisions:
            ref = KnowledgeRevisionRef(entry_id=relied.entry_id, revision=relied.revision)
            state: KnowledgeRevisionState = "store_unavailable"
            current: int | None = None
            if found is not None:
                entry, unread = None, False
                for store, scope in found:
                    try:
                        candidate = await _reviewed_entry(store, scope, relied.entry_id)
                    except (KeyError, PermissionError):
                        # Gone, or out of this scope: another scope may still read it.
                        continue
                    except Exception as error:
                        _LOG.warning("A waiting call's knowledge unread: %s", type(error).__name__)
                        unread = True
                        continue
                    if isinstance(candidate, KnowledgeEntry):
                        entry = candidate
                        break
                if entry is None and unread:
                    gaps["store_unavailable"] = None
                elif entry is None:
                    state = "not_found"
                else:
                    current = entry.revision
                    state = (
                        "retired"
                        if entry.status is not KnowledgeStatus.ACTIVE
                        else "replaced"
                        if entry.revision != relied.revision
                        else "current"
                    )
            else:
                gaps["store_unavailable"] = None
            on_ref = flags.get(ref, [])
            if any(flag.store_id is None for flag in on_ref):
                gaps["flag_store_unnamed"] = None
            read.append(
                KnowledgeReliedOnNow(
                    entry_id=relied.entry_id,
                    revision=relied.revision,
                    store_id=relied.store_id,
                    shown_as=relied.shown_as,
                    session_id=relied.session_id,
                    state=state,
                    current_revision=current,
                    flags=tuple(dict.fromkeys(flag.reason for flag in on_ref)),
                    open_flags=tuple(on_ref),
                )
            )
    if notices is None and read:
        # No notice store: no flag can be read.
        gaps["flags_unavailable"] = None
    return KnowledgeRelianceNow(
        approval_id=approval_id,
        revisions=tuple(read),
        complete=not gaps,
        incomplete_because=tuple(gaps),
    )
