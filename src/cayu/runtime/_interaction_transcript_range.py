"""Find which transcript rows one interaction covers, by absolute index."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cayu.messages import MessageRole
from cayu.sessions.transcript_queries import TranscriptQuery

if TYPE_CHECKING:
    from cayu.sessions.store import SessionStore


async def interaction_transcript_range(
    store: SessionStore,
    session_id: str,
    interaction_id: str,
    role: MessageRole,
    *,
    from_index: int = 0,
) -> tuple[int | None, int | None]:
    """Return the first and last retained index of one role, from ``from_index`` on.

    Retention can remove the oldest rows, so a number of rows to skip would be wrong.
    An index never changes.
    """

    async def index_at(offset: int) -> tuple[int | None, int]:
        page = await store.query_transcript(
            TranscriptQuery(
                session_id=session_id,
                interaction_id=interaction_id,
                role=role,
                offset=offset,
                limit=1,
            )
        )
        return (page.records[0].index if page.records else None), page.total_records

    first, total = await index_at(0)
    if first is None:
        return None, None
    last = first if total == 1 else (await index_at(total - 1))[0]
    if last is None:
        raise RuntimeError("Interaction transcript changed during summary projection.")
    if last < from_index:
        return None, None
    # Rows are in index order. Halve the offsets between one before the bound and one after.
    before, after = 0, total - 1
    if first < from_index:
        first = last
        while after - before > 1:
            middle = (before + after) // 2
            index, _ = await index_at(middle)
            if index is not None and index < from_index:
                before = middle
            else:
                after, first = middle, first if index is None else index
    return first, last
