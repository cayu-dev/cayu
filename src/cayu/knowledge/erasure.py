"""Erase one knowledge entry for good: from its store and from the flags about it.

``KnowledgeStore.delete_entry`` keeps the entry's text unless it is given ``hard=True``, and
the flags about an entry are notices, which quote it and live in another store.
:func:`erase_knowledge_entry` removes both::

    from cayu.knowledge.erasure import erase_knowledge_entry

    result = await erase_knowledge_entry(
        store, "customer-note", expected_revision=3, notices=app.notice_store, erased_by="ana"
    )

What it can't reach: the sessions that wrote the entry or read it, a flag about another
entry that quotes this one, a maintenance proposal about another entry, exports, backups,
logs and the model provider. A model that still has the text in a session may propose it again, since
what a store remembers of a rejected entry is erased too.

The database's files can hold the old bytes after the rows are gone
(``KnowledgeErasureResult.old_copies_may_remain``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from cayu.knowledge.flags import StoreFlags
from cayu.knowledge.maintenance_erasure import KnowledgeMaintenanceErasure
from cayu.knowledge.records import KnowledgeRevisionConflict
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.notices import NoticeStore

if TYPE_CHECKING:
    from cayu.knowledge.base import KnowledgeStore


class KnowledgeErasureResult(BaseModel):
    """What one call of :func:`erase_knowledge_entry` did."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entry_id: str
    #: ``False`` when the entry was already gone, as after a call that was cut short.
    entry_erased: bool
    #: How many flags about the entry this call erased.
    flags_erased: int
    #: The maintenance proposals that went with the entry, by this call or an earlier one,
    #: because it was their replacement. Their ``sources`` stay and may hold the same text;
    #: ``archived_sources`` are the ones an approval took out of use.
    proposals: tuple[KnowledgeMaintenanceErasure, ...] = ()
    #: Whether files of the stores may still hold the text (``leaves_erased_bytes``).
    old_copies_may_remain: bool


async def erase_knowledge_entry(
    store: KnowledgeStore,
    entry_id: str,
    *,
    expected_revision: int,
    notices: NoticeStore | None,
    erased_by: str | None = None,
    reason: str | None = None,
    access_scope: KnowledgeAccessScope | None = None,
    merge_index: bool = True,
) -> KnowledgeErasureResult:
    """Erase the entry, every revision of it, and every flag about it.

    ``expected_revision`` is the revision whoever decided this saw; if the entry changed
    since, nothing is erased and ``KnowledgeRevisionConflict`` is raised. ``notices`` is
    where the flags are, or ``None`` when the application keeps none. ``erased_by`` and
    ``reason`` are kept with the record of the erasure (``KnowledgeStore.read_removals``),
    so a reason must not repeat what is erased.

    The entry goes first and the flags after it, in another transaction. A call that was
    cut short in between is finished by calling again with the same arguments, which also
    erases a flag that a check running meanwhile raised after this one looked. With no entry
    and no removal of one that ``access_scope`` can see, it raises ``KeyError``; an entry
    outside the scope raises ``KnowledgeAccessDenied``, as from ``delete_entry``.

    To erase several entries on SQLite, pass ``merge_index=False`` for all but the last
    (``KnowledgeStore.delete_entry``).
    """

    # Before anything is erased: it raises when it can't tell which flags are this store's.
    flags = None if notices is None else await StoreFlags.of(notices, store)
    erased = await store.delete_entry(
        entry_id,
        expected_revision=expected_revision,
        access_scope=access_scope,
        hard=True,
        erased_by=erased_by,
        reason=reason,
        merge_index=merge_index,
    )
    if erased is None:
        removals = await store.read_removals(entry_id, access_scope=access_scope)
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
        proposals=await _erased_proposals(store, entry_id, access_scope),
        old_copies_may_remain=store.leaves_erased_bytes
        or (notices is not None and notices.leaves_erased_bytes),
    )


async def _erased_proposals(
    store: KnowledgeStore, entry_id: str, access_scope: KnowledgeAccessScope | None
) -> tuple[KnowledgeMaintenanceErasure, ...]:
    try:
        return tuple(
            await store.read_maintenance_erasures(entry_id=entry_id, access_scope=access_scope)
        )
    except NotImplementedError:
        # A store without maintenance proposals has none to erase.
        return ()


__all__ = ["KnowledgeErasureResult", "erase_knowledge_entry"]
