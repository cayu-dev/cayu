"""Knowledge flags: a person should look again at one exact knowledge revision.

Kept knowledge can go out of date without anything in the store changing: the product
it names is discontinued, its dates have passed, or people keep overriding the answers it
led to. A flag records that one revision may no longer hold, and why, until a person
answers it::

    from cayu.knowledge.flags import raise_knowledge_flag

    await raise_knowledge_flag(
        app,
        KnowledgeRevisionRef(entry_id="returns-policy", revision=3),
        "sku_discontinued",
        "Returns policy names a discontinued product",
        text="SKU 4411 is no longer in the product catalog.",
    )

A flag is an inbox notice (``cayu.notices``) whose key names the entry, its revision and
the reason, so it needs no storage of its own and shows wherever notices do: the inbox,
``cayu inbox``, and the human-attention handoff. The answers are the notice's:

- the person keeps the entry as it is by acknowledging the flag (``cayu inbox
  acknowledge``). Raising the same flag again then keeps it acknowledged, so a confirmed
  revision isn't flagged again for the same reason;
- editing the entry publishes a new revision, and retiring it archives the revision. Either
  way the flag is about a revision that is no longer current, and whoever raised it resolves
  it (``resolve_knowledge_flag``; ``KnowledgeMaintenancePass`` does this for its own
  producers).

A flag never changes the entry. Its title and text are shown to everyone who sees the
inbox, so they should say what changed without copying private content.
"""

from __future__ import annotations

import base64
import re
from typing import Protocol
from urllib.parse import quote, unquote

from pydantic import BaseModel, ConfigDict

from cayu.knowledge.records import KnowledgeRevisionRef
from cayu.notices import (
    MAX_NOTICE_KEY_PREFIXES,
    Notice,
    NoticeSeverity,
    NoticeStatus,
    NoticeStore,
)

#: Every flag's notice key starts with this.
KNOWLEDGE_FLAG_KEY_PREFIX = "knowledge-flag:"
#: Longest reason code, in characters. With the longest entry id and revision, a flag key
#: stays within the notice key limit.
KNOWLEDGE_FLAG_REASON_MAX_CHARS = 64
# Entry ids whose percent-encoded form is longer use the compact base64 form instead.
_QUOTED_MAX = 256
# Notices read per page while listing flags.
_PAGE = 200
_REASON = re.compile(r"[a-z0-9][a-z0-9_.-]*\Z")
_KEY = re.compile(r"knowledge-flag:([^@:]+)@([1-9][0-9]*):([a-z0-9][a-z0-9_.-]*)\Z")


class KnowledgeFlag(BaseModel):
    """One flag: the revision it is about, why, and the notice that carries it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ref: KnowledgeRevisionRef
    reason: str
    notice: Notice

    @property
    def status(self) -> NoticeStatus:
        """``open`` until a person answers it, ``acknowledged`` once they confirmed the
        entry is still correct, ``resolved`` once the revision is no longer current."""

        return self.notice.status

    @property
    def title(self) -> str:
        return self.notice.title

    @property
    def text(self) -> str | None:
        return self.notice.text


class NoticeWriter(Protocol):
    """Anything that raises and resolves notices: a ``NoticeStore`` or a ``CayuApp``.

    Raising through the app also tells its human-attention handoff.
    """

    async def raise_notice(
        self,
        key: str,
        title: str,
        *,
        text: str | None = None,
        severity: NoticeSeverity = "warning",
        reopen: int | None = None,
    ) -> Notice: ...

    async def resolve_notice(self, key: str) -> Notice | None: ...


def knowledge_flag_reason(value: object) -> str:
    """Validate a reason code: lowercase letters, digits, ``_``, ``.`` and ``-``."""

    if type(value) is not str:
        raise TypeError("reason must be a string.")
    if len(value) > KNOWLEDGE_FLAG_REASON_MAX_CHARS or _REASON.match(value) is None:
        raise ValueError(
            "reason must be a code of lowercase letters, digits, '_', '.' and '-', "
            f"at most {KNOWLEDGE_FLAG_REASON_MAX_CHARS} characters."
        )
    return value


def _entry_part(entry_id: str) -> str:
    # Percent-encoding keeps '@' and ':' out of the entry part, so a key splits one way,
    # and keeps ordinary ids readable. An id that would grow past _QUOTED_MAX bytes (long,
    # or mostly non-ASCII) is base64url instead, marked by '=', which percent-encoding never
    # leaves in an id; so each id has exactly one form.
    quoted = quote(entry_id, safe="")
    if len(quoted) <= _QUOTED_MAX:
        return quoted
    return "=" + base64.urlsafe_b64encode(entry_id.encode("utf-8")).decode("ascii").rstrip("=")


def _entry_id(part: str) -> str:
    if not part.startswith("="):
        return unquote(part)
    encoded = part[1:]
    return base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)).decode("utf-8")


def _entry_prefix(entry_id: str) -> str:
    return f"{KNOWLEDGE_FLAG_KEY_PREFIX}{_entry_part(entry_id)}@"


def knowledge_flag_key(ref: KnowledgeRevisionRef, reason: str) -> str:
    """The notice key of the flag on ``ref`` for ``reason``."""

    return f"{_entry_prefix(ref.entry_id)}{ref.revision}:{knowledge_flag_reason(reason)}"


def parse_knowledge_flag_key(key: str) -> tuple[KnowledgeRevisionRef, str] | None:
    """The revision and reason a notice key flags, or ``None`` for any other notice."""

    match = _KEY.match(key)
    if match is None:
        return None
    entry_id, revision, reason = match.groups()
    try:
        return KnowledgeRevisionRef(entry_id=_entry_id(entry_id), revision=int(revision)), reason
    except ValueError:
        # Not a key this module wrote, such as a malformed entry part.
        return None


def knowledge_flag(notice: Notice) -> KnowledgeFlag | None:
    """The flag a notice carries, or ``None`` when it is some other notice."""

    parsed = parse_knowledge_flag_key(notice.key)
    if parsed is None:
        return None
    ref, reason = parsed
    return KnowledgeFlag(ref=ref, reason=reason, notice=notice)


async def raise_knowledge_flag(
    notices: NoticeWriter,
    ref: KnowledgeRevisionRef,
    reason: str,
    title: str,
    *,
    text: str | None = None,
    severity: NoticeSeverity = "warning",
    reopen: int | None = None,
) -> KnowledgeFlag:
    """Flag ``ref`` for ``reason``. Idempotent: an open or acknowledged flag is updated.

    ``reopen`` names an acknowledged occurrence to ask about again: while the flag is
    still that occurrence, it opens as a new one (``NoticeStore.raise_notice``).
    """

    notice = await notices.raise_notice(
        knowledge_flag_key(ref, reason), title, text=text, severity=severity, reopen=reopen
    )
    return KnowledgeFlag(ref=ref, reason=reason, notice=notice)


async def resolve_knowledge_flag(
    notices: NoticeWriter, ref: KnowledgeRevisionRef, reason: str
) -> KnowledgeFlag | None:
    """Resolve the flag, once the revision is no longer current or the cause is gone."""

    notice = await notices.resolve_notice(knowledge_flag_key(ref, reason))
    return None if notice is None else KnowledgeFlag(ref=ref, reason=reason, notice=notice)


async def _listed(
    store: NoticeStore, prefix: str, statuses: tuple[NoticeStatus, ...]
) -> list[KnowledgeFlag]:
    found: list[KnowledgeFlag] = []
    # Notice keys sort by UTF-8 bytes in every store, and no key equals a prefix, so the
    # keys starting with it follow it in one run.
    after = prefix
    while True:
        page = await store.list_notices(statuses=statuses, after=after, limit=_PAGE)
        for notice in page:
            if not notice.key.startswith(prefix):
                return found
            flag = knowledge_flag(notice)
            if flag is not None:
                found.append(flag)
        if len(page) < _PAGE:
            return found
        after = page[-1].key


async def list_knowledge_flags(
    store: NoticeStore,
    *,
    entry_ids: list[str] | None = None,
    statuses: tuple[NoticeStatus, ...] = ("open",),
) -> list[KnowledgeFlag]:
    """Flags in ``statuses``, on any revision of ``entry_ids`` or on every entry.

    The default, ``open``, is what still needs a person; add ``acknowledged`` for the flags
    people confirmed. To read the flags on the revisions you are about to show, use
    :func:`current_knowledge_flags`.
    """

    if entry_ids is None:
        return await _listed(store, KNOWLEDGE_FLAG_KEY_PREFIX, statuses)
    found: list[KnowledgeFlag] = []
    for entry_id in dict.fromkeys(entry_ids):
        found.extend(await _listed(store, _entry_prefix(entry_id), statuses))
    return found


async def current_knowledge_flags(
    store: NoticeStore,
    refs: list[KnowledgeRevisionRef],
    *,
    statuses: tuple[NoticeStatus, ...] = ("open",),
) -> dict[KnowledgeRevisionRef, list[KnowledgeFlag]]:
    """The flags on exactly these revisions, by revision. Revisions with none are left out.

    Each revision's flags share one key prefix, so the stores Cayu ships read them for up
    to ``MAX_NOTICE_KEY_PREFIXES`` revisions in one query per page.
    """

    wanted = list(dict.fromkeys(refs))
    found: dict[KnowledgeRevisionRef, list[KnowledgeFlag]] = {}
    for start in range(0, len(wanted), MAX_NOTICE_KEY_PREFIXES):
        part = wanted[start : start + MAX_NOTICE_KEY_PREFIXES]
        asked = set(part)
        prefixes = [f"{_entry_prefix(ref.entry_id)}{ref.revision}:" for ref in part]
        after: str | None = None
        while True:
            page = await store.list_notices_with_prefixes(
                prefixes, statuses=statuses, after=after, limit=_PAGE
            )
            for notice in page:
                flag = knowledge_flag(notice)
                if flag is not None and flag.ref in asked:
                    found.setdefault(flag.ref, []).append(flag)
            if len(page) < _PAGE:
                break
            after = page[-1].key
    return found


__all__ = [
    "KNOWLEDGE_FLAG_KEY_PREFIX",
    "KNOWLEDGE_FLAG_REASON_MAX_CHARS",
    "KnowledgeFlag",
    "NoticeWriter",
    "current_knowledge_flags",
    "knowledge_flag",
    "knowledge_flag_key",
    "knowledge_flag_reason",
    "list_knowledge_flags",
    "parse_knowledge_flag_key",
    "raise_knowledge_flag",
    "resolve_knowledge_flag",
]
