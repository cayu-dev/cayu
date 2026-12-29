"""An erasure's preview as the server's route and `cayu knowledge delete` show it."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from cayu._validation import MAX_SESSION_ID_BYTES
from cayu.knowledge.erasure import preview_knowledge_erasure
from cayu.knowledge.usage import knowledge_store_identity

if TYPE_CHECKING:
    from cayu.knowledge.base import KnowledgeStore
    from cayu.knowledge.erasure import KnowledgeErasurePreview
    from cayu.knowledge.scopes import KnowledgeAccessScope
    from cayu.notices import NoticeStore
    from cayu.sessions.store import SessionStore
    from cayu.work_context import AgentWorkContextStore

#: How many sessions one page of the preview names. Every page reads all lookups again, so it
#: is as many as fit the 64 MiB that the CLI takes in one answer, were each id as long as it can
#: be and each of its bytes escaped to six.
SESSIONS_PAGE = 64 * 1024 * 1024 // (6 * MAX_SESSION_ID_BYTES)


async def knowledge_erasure_view(
    store: KnowledgeStore,
    entry_id: str,
    *,
    notices: NoticeStore | None,
    sessions: SessionStore | None,
    work_contexts: AgentWorkContextStore | None,
    access_scope: KnowledgeAccessScope,
    redact: Callable[[Any], Any],
    sessions_after: str | None = None,
    namespace: str | None = None,
    labels: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """What erasing the entry would remove and leave, as JSON, with one page of the
    sessions that were shown it. Raises what ``preview_knowledge_erasure`` does."""

    preview = await preview_knowledge_erasure(
        store,
        entry_id,
        notices=notices,
        work_contexts=work_contexts,
        access_scope=access_scope,
        every_status=True,
        namespace=namespace,
        labels=labels,
    )
    held, entry = preview.footprint, preview.footprint.entry
    readers = await _reader_sessions(store, sessions, preview, sessions_after)
    return {
        "entry_id": entry_id,
        "revision": preview.revision,
        "sha256": preview.sha256,
        "erased": entry is None,
        "entry": None
        if entry is None
        else {
            "title": redact(entry.title),
            "status": entry.status.value,
            "namespace": entry.namespace,
            "kind": entry.kind,
        },
        "removes": {
            "revisions": held.revisions,
            "chunks": held.chunks,
            "evidence": held.evidence,
            "relations": held.relations,
            "activation_receipts": held.activation_receipts,
            "flags": preview.flags,
            # `null` when there is no store to look in.
            "recall_deliveries": None
            if preview.deliveries is None
            else preview.deliveries.model_dump(),
            "maintenance_proposals": [one.proposal_id for one in preview.proposals],
        },
        "leaves": {
            # `null` when they went with the entry, so that nothing can say any more.
            "linked_entries": None if entry is None else held.linked_entry_ids,
            "source_sessions": None if entry is None else held.source_session_ids,
            "change_entries": held.change_entry_ids,
            "derived_entries": held.derived_entry_ids,
            "maintenance_proposals": held.source_of,
            # The entries it was made from, by the proposals that go or went with it.
            "replaced_entries": sorted(
                {
                    source.entry_id
                    for one in (*preview.proposals, *preview.erased_proposals)
                    for source in one.sources
                }
            ),
            # `null` when the session store can't say.
            "reader_sessions": readers,
            "next_reader_session": readers[-1]
            if readers is not None and len(readers) == SESSIONS_PAGE
            else None,
        },
        "erased_proposals": [one.model_dump(mode="json") for one in preview.erased_proposals],
        "removals": [
            {
                "revision": removal.entry_revision,
                "kind": removal.kind.value,
                "removed_at": removal.removed_at.isoformat(),
                "erased_by": redact(removal.erased_by),
                "reason": redact(removal.reason),
            }
            for removal in preview.removals
        ],
        "old_copies_may_remain": preview.old_copies_may_remain,
    }


async def _reader_sessions(
    store: KnowledgeStore,
    sessions: SessionStore | None,
    preview: KnowledgeErasurePreview,
    after: str | None,
) -> list[str] | None:
    from cayu.sessions.event_queries import EventQueryResultTooLarge

    if sessions is None:
        return None
    try:
        return await sessions.knowledge_reader_sessions(
            preview.entry_id,
            store_id=await knowledge_store_identity(store),
            merged_from=[
                proposal.sources for proposal in (*preview.proposals, *preview.erased_proposals)
            ],
            written_by=preview.footprint.source_session_ids,
            limit=SESSIONS_PAGE,
            after=after,
        )
    except (NotImplementedError, EventQueryResultTooLarge):
        return None


__all__ = ["SESSIONS_PAGE", "knowledge_erasure_view"]
