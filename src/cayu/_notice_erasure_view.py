"""Erasing the notices under a key prefix, and what that would remove, as the server's routes and
``cayu inbox delete-notices`` do and show it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cayu.notices import NOTICE_STATUSES

if TYPE_CHECKING:
    from cayu.notices import Notice, NoticeStore

#: How many notices one page names.
NOTICES_PAGE = 200


async def notice_erasure_view(
    store: NoticeStore, prefix: str, *, after: str | None = None
) -> dict[str, Any]:
    """One page of the notices ``delete_notices_with_prefix`` would erase, as JSON, by key
    and without their text. ``after`` is the page before's ``next_notice``."""

    if not prefix.strip():
        raise ValueError("The prefix must not be empty: it would erase every notice.")
    found: list[Notice] = []
    if after is None and prefix == prefix.strip():
        # The pages hold only longer keys.
        exact = await store.get_notice(prefix)
        found = [] if exact is None else [exact]
    page = await store.list_notices_with_prefixes(
        (prefix,), limit=NOTICES_PAGE, statuses=NOTICE_STATUSES, after=after
    )
    return {
        "prefix": prefix,
        "notices": [
            {"key": one.key, "status": one.status, "occurrence": one.occurrence}
            for one in (*found, *page)
        ],
        "next_notice": page[-1].key if len(page) == NOTICES_PAGE else None,
        "old_copies_may_remain": store.leaves_erased_bytes,
    }


async def erase_notices_with_prefix(store: NoticeStore, prefix: str) -> dict[str, Any]:
    return {
        "prefix": prefix,
        "notices_erased": await store.delete_notices_with_prefix(prefix),
        "old_copies_may_remain": store.leaves_erased_bytes,
    }


__all__ = ["NOTICES_PAGE", "erase_notices_with_prefix", "notice_erasure_view"]
