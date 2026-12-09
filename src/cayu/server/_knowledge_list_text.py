"""Whole entry text on a knowledge list page (``text=true``), within the page's byte bound.

The kept, pending and archived lists return a preview of each entry. With ``text=true``
each row also carries the entry's whole text, redacted, and what it rests on, as the
entry's detail route returns them, so a caller reads every entry a page at a time
instead of one detail request per entry. Rows are the ones the list already admits for
the caller: the same scope, filters and inbox access rule, so no text appears that the
detail route wouldn't show the same caller.

The page ends before the row whose text would take it past ``max_bytes``, and its
cursor continues from there. A first row whose text alone exceeds the bound comes
without it (``text_omitted``), so the listing still advances; its detail route has it.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

from fastapi import HTTPException

from cayu.knowledge._list_text import fit_texts, text_fields
from cayu.knowledge.base import KnowledgeStore
from cayu.knowledge.records import KnowledgeEntry
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.server._knowledge_preview import knowledge_preview

#: What a list route's ``text`` query parameter says.
TEXT_QUERY = (
    "Add each entry's whole text, redacted, and what it rests on; the page ends before the "
    "entry whose text would pass max_bytes, and limit is at most 100."
)
#: The most rows a page with text may ask for, as the kept and archived lists allow.
MAX_TEXT_PAGE_ROWS = 100
#: The most bytes a page's rows may take without their text.
_MAX_METADATA_BYTES = 1_048_576


def text_page_limit(text: bool, limit: int) -> None:
    """Refuse a page with text that asks for more rows than a list with text reads: each
    row reads its confirmation."""

    if text and limit > MAX_TEXT_PAGE_ROWS:
        raise HTTPException(422, f"With text=true, limit is at most {MAX_TEXT_PAGE_ROWS}.")


async def read_text_fields(
    store: KnowledgeStore,
    entry: KnowledgeEntry,
    scope: KnowledgeAccessScope,
    text: str | None,
) -> dict[str, Any]:
    """A row's text, expiry and validity, as the entry's detail route gives them."""

    try:
        confirmation = await store.read_confirmation(
            entry.id, revision=entry.revision, access_scope=scope
        )
    except (NotImplementedError, PermissionError):
        confirmation = None
    return text_fields(entry, text, confirmation)


def metadata_too_large(rows: Sequence[dict[str, Any]]) -> bool:
    """Whether ``rows`` without their text, which ``max_bytes`` bounds, pass the public
    response byte bound as JSON."""

    untexted = [{key: value for key, value in row.items() if key != "text"} for row in rows]
    return len(json.dumps(untexted, ensure_ascii=False).encode("utf-8")) > _MAX_METADATA_BYTES


@dataclass(frozen=True)
class PendingRows:
    rows: list[dict[str, Any]]
    #: Whether a preview was cut short or the page ended early for text.
    truncated: bool
    #: The last entry the page kept when ``text`` ended it early; continue after it.
    cut_after: KnowledgeEntry | None


async def pending_rows(
    items: Sequence[Any],
    *,
    admit: Callable[[KnowledgeEntry], Awaitable[bool]],
    serialize: Callable[[Any], dict[str, Any]],
    redact: Callable[[Any], Any],
    max_bytes: int,
    text: bool,
    store: object,
    scope: KnowledgeAccessScope,
) -> PendingRows:
    """The pending list's rows for the proposals the caller may see.

    Previews share ``max_bytes`` as they always have; with ``text`` the rows also carry
    their whole text within its own ``max_bytes``.
    """

    from cayu.knowledge._retrieval_results import _truncate_text_to_bytes

    visible = [item for item in items if await admit(item.entry)]
    cut_after = None
    texts: list[str | None] | None = None
    if text:
        page = fit_texts([item.entry for item in visible], max_bytes, redact)
        texts = page.texts
        if page.cut:
            visible = visible[: len(texts)]
            cut_after = visible[-1].entry
    rows: list[dict[str, Any]] = []
    remaining = max_bytes
    truncated = cut_after is not None
    for index, item in enumerate(visible):
        row = serialize(item)
        full = knowledge_preview(item.entry.text, redact)
        preview = _truncate_text_to_bytes(full, remaining)
        truncated = truncated or preview != full
        remaining -= len(preview.encode("utf-8"))
        if texts is not None:
            # The review workflow's store, a full knowledge store wherever it lists.
            reader = cast("KnowledgeStore", store)
            row.update(await read_text_fields(reader, item.entry, scope, texts[index]))
        row = {key: redact(value) for key, value in row.items() if key != "text_preview"}
        row["text_preview"] = preview
        rows.append(row)
    return PendingRows(rows=rows, truncated=truncated, cut_after=cut_after)
