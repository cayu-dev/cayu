"""How much whole entry text one knowledge list page carries.

Shared by the server's list routes (``text=true``) and `cayu knowledge list --full` on a
local store, so both end a page at the same entry.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from cayu.knowledge.records import (
    KnowledgeConfirmation,
    KnowledgeEntry,
    current_knowledge_validity,
    knowledge_validity_json,
)

#: The most text bytes one page carries, whatever its ``max_bytes`` asks for.
MAX_TEXT_PAGE_BYTES = 1_048_576
#: The most rows a page with text may ask for, as the kept and archived lists allow.
MAX_TEXT_PAGE_ROWS = 100


@dataclass(frozen=True)
class TextPage:
    """The redacted text of each entry the page keeps, in order (``None`` for a first
    entry whose text alone exceeds the bound), and whether the page ends before the
    entries it was given do."""

    texts: list[str | None]
    cut: bool


def fit_texts(
    entries: Sequence[KnowledgeEntry], max_bytes: int, redact: Callable[[Any], Any]
) -> TextPage:
    """As many of ``entries``' texts, redacted whole, as fit in ``max_bytes``, in order,
    counting each text's JSON-encoded bytes.

    A first entry whose text alone exceeds the bound is kept without it, so a listing
    that pages this way always advances.
    """

    remaining = min(max_bytes, MAX_TEXT_PAGE_BYTES)
    texts: list[str | None] = []
    for entry in entries:
        text = redact(entry.text)
        # As the text travels: JSON-escaped, without its quotes.
        size = len(json.dumps(text, ensure_ascii=False).encode("utf-8")) - 2
        if size <= remaining:
            texts.append(text)
            remaining -= size
            continue
        if not texts:
            texts.append(None)
        break
    return TextPage(texts=texts, cut=len(texts) < len(entries))


def text_fields(
    entry: KnowledgeEntry, text: str | None, confirmation: KnowledgeConfirmation | None
) -> dict[str, Any]:
    """A listed row's text (``None`` when omitted), expiry and validity, counting the
    revision's latest ``confirmation``, as the entry's detail gives them."""

    return {
        "text": text,
        "text_omitted": text is None,
        "expires_at": None if entry.expires_at is None else entry.expires_at.isoformat(),
        **knowledge_validity_json(current_knowledge_validity(entry, confirmation)),
    }
