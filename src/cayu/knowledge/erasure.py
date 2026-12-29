"""Erase one knowledge entry for good: from its store and from the flags about it.

``KnowledgeStore.delete_entry`` keeps the entry's text unless it is given ``hard=True``, and
the flags about an entry are notices, which quote it and live in another store. Recall that was
staged for an agent (``AgentWorkContextStore``) repeats the text too.
:func:`erase_knowledge_entry` removes all three::

    from cayu.knowledge.erasure import erase_knowledge_entry

    result = await erase_knowledge_entry(
        store,
        "customer-note",
        expected_revision=3,
        notices=app.notice_store,
        work_contexts=app.work_context_store,
        erased_by="ana",
    )

What it can't reach: the sessions that wrote the entry or read it, a flag about another
entry that quotes this one, a proposal to change it, an entry made from it, a maintenance
proposal about another entry, the entries it replaced, exports, backups, logs and the model provider. A model that still has the text in a session may
propose it again, since what a store remembers of a rejected entry is erased too.

:func:`preview_knowledge_erasure` says first what an erasure removes and what it leaves.

The database's files can hold the old bytes after the rows are gone
(``KnowledgeErasureResult.old_copies_may_remain``).
"""

from __future__ import annotations

from collections.abc import Awaitable, Mapping
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from cayu.knowledge.changes import KnowledgeErasureFootprint, KnowledgeRemoval
from cayu.knowledge.flags import StoreFlags
from cayu.knowledge.maintenance_erasure import KnowledgeMaintenanceErasure
from cayu.knowledge.records import KnowledgeRevisionConflict, knowledge_revision_sha256
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.notices import NOTICE_STATUSES, NoticeStore

if TYPE_CHECKING:
    from cayu.knowledge.base import KnowledgeStore
    from cayu.work_context import AgentWorkContextStore


class KnowledgeErasureResult(BaseModel):
    """What one call of :func:`erase_knowledge_entry` did."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entry_id: str
    #: ``False`` when the entry was already gone, as after a call that was cut short.
    entry_erased: bool
    #: How many flags about the entry this call erased.
    flags_erased: int
    #: How many staged recall deliveries that repeat the entry this call erased; ``None``
    #: when it was given no ``work_contexts``.
    deliveries_erased: int | None = None
    #: The maintenance proposals that went with the entry, by this call or an earlier one,
    #: because it was their replacement. Their ``sources`` stay and may hold the same text;
    #: ``archived_sources`` are the ones an approval took out of use.
    proposals: tuple[KnowledgeMaintenanceErasure, ...] = ()
    #: Whether files of the stores may still hold the text (``leaves_erased_bytes``).
    old_copies_may_remain: bool


class KnowledgeErasureDeliveries(BaseModel):
    """How many staged recall deliveries go with an entry, each whole."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: Those a worker has acknowledged: only what is kept of them goes.
    acknowledged: int
    #: Those no worker has acknowledged yet. A worker that claimed one was given the text and
    #: may keep it, but can't acknowledge it any more; the others never arrive.
    waiting: int
    #: How many of ``waiting`` carry other entries too, whose recall is lost with them. The
    #: agent gets those again when its work context changes and it is processed again.
    waiting_with_other_entries: int


class KnowledgeErasurePreview(BaseModel):
    """What :func:`erase_knowledge_entry` would remove now, and what it would leave."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entry_id: str
    #: The revision to erase (``expected_revision``): the current one, or for an entry that
    #: is already gone the last one it had.
    revision: int
    #: Which entry that is a revision of (``expected_sha256``), since an ID that was erased
    #: can be used again: the revision's digest, or for an entry that is
    #: already gone, ``gone-`` and its removal's sequence in the store's change feed.
    sha256: str
    #: What the store holds. Without an ``entry``, the entry is already gone and this is
    #: what is left of it.
    footprint: KnowledgeErasureFootprint
    #: How many flags about the entry would go, settled ones too.
    flags: int
    #: The staged recall deliveries that would go; ``None`` when no ``work_contexts`` was given
    #: to look in.
    deliveries: KnowledgeErasureDeliveries | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: What would be kept of the maintenance proposals that go with the entry, because it is
    #: their replacement (``KnowledgeStore.read_proposals_to_erase``). Their ``sources`` stay
    #: and may hold the same text.
    proposals: tuple[KnowledgeMaintenanceErasure, ...] = ()
    #: The same of those that an earlier erasure of the entry took.
    erased_proposals: tuple[KnowledgeMaintenanceErasure, ...] = ()
    #: The entry's earlier removals: when, and who erased it and why.
    removals: list[KnowledgeRemoval]
    #: Whether files of the stores may still hold the text afterwards.
    old_copies_may_remain: bool


async def preview_knowledge_erasure(
    store: KnowledgeStore,
    entry_id: str,
    *,
    notices: NoticeStore | None,
    work_contexts: AgentWorkContextStore | None = None,
    access_scope: KnowledgeAccessScope | None = None,
    every_status: bool = False,
    namespace: str | None = None,
    labels: Mapping[str, str] | None = None,
) -> KnowledgeErasurePreview:
    """What :func:`erase_knowledge_entry` would do with the same arguments. Changes nothing.

    Raises ``KeyError`` for an entry the store never had or the scope can't see, or, when
    ``namespace`` or ``labels`` are given, one that isn't in them. An entry that is gone counts
    by the latest that was removed under the ID.
    """

    footprint = await store.read_erasure_footprint(
        entry_id,
        access_scope=access_scope,
        every_status=every_status,
        namespace=namespace,
        labels=labels,
    )
    removals = await store.read_removals(
        entry_id,
        access_scope=access_scope,
        every_status=every_status,
        namespace=namespace,
        labels=labels,
    )
    entry = None if footprint is None else footprint.entry
    if footprint is None or (entry is None and not removals):
        raise KeyError(f"Knowledge entry {entry_id!r} does not exist.")
    flags = None if notices is None else await StoreFlags.of(notices, store)
    return KnowledgeErasurePreview(
        entry_id=entry_id,
        revision=removals[-1].entry_revision if entry is None else entry.revision,
        sha256=f"gone-{footprint.removal_sequence}"
        if entry is None
        else knowledge_revision_sha256(entry),
        footprint=footprint,
        flags=0
        if flags is None
        else len(await flags.listed(entry_ids=[entry_id], statuses=NOTICE_STATUSES)),
        deliveries=None if work_contexts is None else await _deliveries(work_contexts, entry_id),
        proposals=await _proposals(
            store.read_proposals_to_erase(
                entry_id,
                access_scope=access_scope,
                every_status=every_status,
                namespace=namespace,
                labels=labels,
            )
        ),
        erased_proposals=await _proposals(
            store.read_maintenance_erasures(
                entry_id=entry_id,
                access_scope=access_scope,
                every_status=every_status,
                namespace=namespace,
                labels=labels,
            )
        ),
        removals=removals,
        old_copies_may_remain=_old_copies_may_remain(store, notices, work_contexts),
    )


async def erase_knowledge_entry(
    store: KnowledgeStore,
    entry_id: str,
    *,
    expected_revision: int,
    notices: NoticeStore | None,
    work_contexts: AgentWorkContextStore | None = None,
    erased_by: str | None = None,
    reason: str | None = None,
    access_scope: KnowledgeAccessScope | None = None,
    merge_index: bool = True,
    every_status: bool = False,
    expected_sha256: str | None = None,
    namespace: str | None = None,
    labels: Mapping[str, str] | None = None,
) -> KnowledgeErasureResult:
    """Erase the entry, every revision of it, every flag about it, and the recall staged for an
    agent that repeats it.

    ``expected_revision`` is the revision whoever decided this saw; if the entry changed
    since, nothing is erased and ``KnowledgeRevisionConflict`` is raised. An ID that was
    erased can be used again and its revisions start over, so pass the preview's ``sha256``
    as ``expected_sha256`` too: another entry under the ID then stays, and the conflict says
    ``recreated``. Entries with the same ID, revision and content are the same to it, since
    erasing either erases the same text. ``notices`` is
    where the flags are, or ``None`` when the application keeps none, and ``work_contexts``
    where recall is staged. A delivery goes whole, whoever it is for, and is found by the
    entry's ID alone, since it doesn't name its store: when several stores share one
    work-context store and an ID, the others' go too. ``erased_by`` and
    ``reason`` are kept with the record of the erasure (``KnowledgeStore.read_removals``),
    so a reason must not repeat what is erased.

    The entry goes first, then the flags and then the deliveries, each in a transaction of its
    own. A call that was cut short in between is finished by calling again with the same
    arguments, which also erases a flag or a delivery that something running meanwhile added
    after this one looked. An ID the
    store never had raises ``KeyError``. An entry outside the scope, or for one that is gone,
    the latest that was removed under the ID, raises ``KnowledgeAccessDenied``, as from
    ``delete_entry``.

    To erase several entries on SQLite, pass ``merge_index=False`` for all but the last
    (``KnowledgeStore.delete_entry``). ``every_status`` admits an entry the scope hides only
    because of its status or expiry, such as an archived one (``KnowledgeStore.delete_entry``).
    ``namespace`` and ``labels`` limit it to entries in them, checked where the entry is deleted.
    """

    # Before anything is erased: it raises when it can't tell which flags are this store's.
    flags = None if notices is None else await StoreFlags.of(notices, store)
    if work_contexts is not None:
        # It raises here when this store can't find deliveries.
        await work_contexts.read_recall_deliveries_with_entry(entry_id)
    erased = await store.delete_entry(
        entry_id,
        expected_revision=expected_revision,
        access_scope=access_scope,
        hard=True,
        erased_by=erased_by,
        reason=reason,
        merge_index=merge_index,
        every_status=every_status,
        namespace=namespace,
        labels=labels,
        **({} if expected_sha256 is None else {"expected_sha256": expected_sha256}),
    )
    if erased is None:
        removals = await store.read_removals(
            entry_id,
            access_scope=access_scope,
            every_status=every_status,
            namespace=namespace,
            labels=labels,
        )
        if not removals:
            raise KeyError(f"Knowledge entry {entry_id!r} does not exist.")
        # The flags of a revision the caller never saw stay, as the entry itself would.
        if removals[-1].entry_revision != expected_revision:
            raise KnowledgeRevisionConflict(
                entry_id,
                expected_revision=expected_revision,
                actual_revision=removals[-1].entry_revision,
            )
    return KnowledgeErasureResult(
        entry_id=entry_id,
        entry_erased=erased is not None,
        flags_erased=0 if flags is None else await flags.erase(entry_id),
        deliveries_erased=None
        if work_contexts is None
        else len(await work_contexts.erase_recall_deliveries_with_entry(entry_id)),
        proposals=await _proposals(
            store.read_maintenance_erasures(
                entry_id=entry_id,
                access_scope=access_scope,
                every_status=every_status,
                namespace=namespace,
                labels=labels,
            )
        ),
        old_copies_may_remain=_old_copies_may_remain(store, notices, work_contexts),
    )


async def _deliveries(
    work_contexts: AgentWorkContextStore, entry_id: str
) -> KnowledgeErasureDeliveries:
    found = await work_contexts.read_recall_deliveries_with_entry(entry_id)
    waiting = [one for one in found if one.state != "acknowledged"]
    return KnowledgeErasureDeliveries(
        acknowledged=len(found) - len(waiting),
        waiting=len(waiting),
        waiting_with_other_entries=sum(len(one.entry_ids) > 1 for one in waiting),
    )


async def _proposals(
    read: Awaitable[list[KnowledgeMaintenanceErasure]],
) -> tuple[KnowledgeMaintenanceErasure, ...]:
    try:
        return tuple(await read)
    except NotImplementedError:
        # A store without maintenance proposals has none to erase.
        return ()


def _old_copies_may_remain(
    store: KnowledgeStore,
    notices: NoticeStore | None,
    work_contexts: AgentWorkContextStore | None,
) -> bool:
    others = [one for one in (notices, work_contexts) if one is not None]
    return any(one.leaves_erased_bytes for one in (store, *others))


__all__ = [
    "KnowledgeErasureDeliveries",
    "KnowledgeErasurePreview",
    "KnowledgeErasureResult",
    "erase_knowledge_entry",
    "preview_knowledge_erasure",
]
