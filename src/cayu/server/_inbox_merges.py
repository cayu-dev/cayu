"""What the inbox says of a merge: a replacement that a maintenance proposal would put in place
of the notes it was made from."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cayu.knowledge._revision_rules import KNOWLEDGE_MERGE_SOURCE_TYPE

if TYPE_CHECKING:
    from cayu.storage._knowledge_merge import KnowledgeMergeNote
    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

#: One store page of waiting merges, the most a count looks at before it gives up.
_COUNT_PAGE = 200
_COUNT_PAGE_MAX_BYTES = 1_048_576


def can_be_kept(notes: tuple[KnowledgeMergeNote, ...]) -> bool:
    """Whether every note is still the one that was merged; a keep is refused otherwise."""

    return all(note.unchanged for note in notes)


def merge_detail(
    preview: str, notes: tuple[KnowledgeMergeNote, ...], *, listed: bool = False
) -> str:
    """``preview`` of the merged text, after what a decision does. A ``listed`` item has no
    notes beside it, so it says that there are some."""

    count = "1 note" if len(notes) == 1 else f"{len(notes)} notes"
    gone = sum(note.archived_by_keep for note in notes)
    if can_be_kept(notes):
        kept = (
            "Keep: the text below becomes a kept note"
            + (f", and {gone} of them {'is' if gone == 1 else 'are'} archived" if gone else "")
            + ". Drop: they all stay as they are."
        )
    else:
        kept = (
            "One of them was changed or deleted after the merge was proposed, so it can't be "
            "kept any more: drop it. The next maintenance pass can propose a merge of the notes "
            "as they are now."
        )
    more = " Open it to read them." if listed else ""
    return f"Merges {count} into one. {kept}{more}\n\n{preview}"


async def unlisted_merges(
    workflow: KnowledgeReviewWorkflow, filters: dict[str, Any] | None = None
) -> int | None:
    """How many pending merges a list leaves out, which the store's own count includes;
    ``None`` when there are more merges than one page. It reads only the merges."""

    asked: dict[str, Any] = {**(filters or {}), "source_type": KNOWLEDGE_MERGE_SOURCE_TYPE}
    if filters and filters.get("source_type") not in (None, KNOWLEDGE_MERGE_SOURCE_TYPE):
        return 0
    listed = await workflow.list_pending(
        **asked,
        limit=_COUNT_PAGE,
        max_bytes=_COUNT_PAGE_MAX_BYTES,
        count_total=False,
    )
    if listed.truncated:
        return None
    return sum([not await workflow.waits_for_review(item.entry) for item in listed.entries])


async def listed_total(
    workflow: KnowledgeReviewWorkflow,
    stored: int | None,
    filters: dict[str, Any],
    *,
    cursor: str | None,
    listed: int,
) -> int | None:
    """The store's count of the pending entries after ``cursor`` without the merges the list
    leaves out; ``listed``, how many entries the page shows, when there are too many merges
    to look at."""

    if not stored:
        return stored
    unlisted = await unlisted_merges(workflow, {**filters, "cursor": cursor})
    return listed if unlisted is None else max(0, stored - unlisted)
