"""What the model is told about knowledge revisions at the moment it is shown them.

Every path that hands kept knowledge to the model (``search_knowledge``,
``read_knowledge``, ``list_knowledge``, ``find_knowledge`` and automatic recall) calls
:func:`knowledge_use_notes` once with the exact revisions it is about to show, and renders
what comes back next to each one. Today that is the open flags on those revisions
(``cayu.knowledge.flags``): a flagged revision is marked "May be out of date" with the
flag's title and text, and the result ends with :data:`KNOWLEDGE_FLAG_NOTE`. A flag a person
acknowledged ("still correct"), or one on another revision, marks nothing.

Where flags come from: a tool or recall policy given a notice store explicitly uses it;
otherwise the runtime binds the application's notice store
(``CayuApp(notice_store=...)``) with :func:`knowledge_flags_scope` while tools run and
context is built, so flags show without the application wiring anything.
``CayuApp(show_knowledge_flags=False)`` turns that off.

The lookup is one bounded read for all the revisions shown, under
``timeout_seconds``. When the notice store fails or is too slow, the knowledge is still
shown, unmarked, and the result says once that flags couldn't be checked
(:data:`KNOWLEDGE_FLAGS_UNAVAILABLE_NOTE`); the lookup never fails the tool or the recall.

:func:`knowledge_use_notes` is the one point where notes about a revision are gathered
just before use, so checks that run at that moment belong there too.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MappingProxyType

from cayu.knowledge.flags import KnowledgeFlag, current_knowledge_flags
from cayu.knowledge.records import KnowledgeRevisionRef
from cayu.notices import NoticeStore

#: What the model reads after results that carry an open knowledge flag.
KNOWLEDGE_FLAG_NOTE = (
    "Results marked 'May be out of date' carry an open flag: newer information may contradict "
    "them. Check them against the current task before relying on them, and say when one "
    "affected your answer."
)
#: What the model reads when the flags on the results couldn't be looked up.
KNOWLEDGE_FLAGS_UNAVAILABLE_NOTE = (
    "Knowledge flags could not be checked just now, so results that may be out of date "
    "are not marked."
)
#: How long one lookup may take before the knowledge is shown without its flags.
DEFAULT_KNOWLEDGE_FLAG_LOOKUP_SECONDS = 2.0
#: Most flags shown for one revision; the rest are counted.
MAX_SHOWN_FLAGS_PER_REVISION = 3
#: Longest flag title and text shown to the model, in UTF-8 bytes each.
MAX_SHOWN_FLAG_TITLE_BYTES = 300
MAX_SHOWN_FLAG_TEXT_BYTES = 600

_LOG = logging.getLogger(__name__)
_FLAG_STORE: ContextVar[NoticeStore | None] = ContextVar("cayu_knowledge_flag_store", default=None)


@contextmanager
def knowledge_flags_scope(store: NoticeStore | None) -> Iterator[None]:
    """Make ``store`` where knowledge shown in this context looks up its flags.

    The runtime binds the application's notice store while tools run and context is
    built; ``None`` binds nothing, so tools and recall show no flags unless given a store.
    """

    if store is not None and not isinstance(store, NoticeStore):
        raise TypeError("store must be a NoticeStore or None.")
    token = _FLAG_STORE.set(store)
    try:
        yield
    finally:
        _FLAG_STORE.reset(token)


def current_knowledge_flag_store() -> NoticeStore | None:
    """The notice store bound by :func:`knowledge_flags_scope`, if any."""

    return _FLAG_STORE.get()


@dataclass(frozen=True)
class KnowledgeUseNotes:
    """What to tell the model about the revisions it is about to see.

    ``flags`` holds the open flags by revision; revisions with none are left out.
    ``flags_unavailable`` says the lookup failed or timed out, so nothing is marked.
    """

    flags: Mapping[KnowledgeRevisionRef, tuple[KnowledgeFlag, ...]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    flags_unavailable: bool = False

    def flags_for(self, ref: KnowledgeRevisionRef) -> tuple[KnowledgeFlag, ...]:
        return self.flags.get(ref, ())

    @property
    def flagged(self) -> bool:
        """Whether any revision shown carries a flag."""

        return any(self.flags.values())

    @property
    def note(self) -> str | None:
        """The one line that ends a result, or ``None`` when nothing needs saying."""

        if self.flagged:
            return KNOWLEDGE_FLAG_NOTE
        if self.flags_unavailable:
            return KNOWLEDGE_FLAGS_UNAVAILABLE_NOTE
        return None


NO_KNOWLEDGE_USE_NOTES = KnowledgeUseNotes()


async def knowledge_use_notes(
    refs: Iterable[KnowledgeRevisionRef],
    *,
    flags: NoticeStore | None,
    timeout_seconds: float = DEFAULT_KNOWLEDGE_FLAG_LOOKUP_SECONDS,
) -> KnowledgeUseNotes:
    """Notes on exactly these revisions, read once just before they are shown.

    With no ``flags`` store, or no revisions, there is nothing to read and the result is
    empty, so output is the same as without flags. A failing or slow store gives
    ``flags_unavailable=True`` instead of raising; cancellation still propagates.
    """

    wanted = list(dict.fromkeys(refs))
    if flags is None or not wanted:
        return NO_KNOWLEDGE_USE_NOTES
    try:
        async with asyncio.timeout(timeout_seconds):
            found = await current_knowledge_flags(flags, wanted)
    except Exception as error:
        _LOG.warning(
            "Knowledge flags could not be read for %d revisions; showing them unmarked: %s",
            len(wanted),
            type(error).__name__,
        )
        return KnowledgeUseNotes(flags_unavailable=True)
    return KnowledgeUseNotes(
        flags=MappingProxyType({ref: tuple(listed) for ref, listed in found.items() if listed})
    )


def _bounded(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[: max_bytes - 3].decode("utf-8", errors="ignore").rstrip() + "..."


def knowledge_flag_lines(titles_and_texts: Iterable[tuple[str, str | None]]) -> list[str]:
    """The lines that mark one revision, from its flags' (already redacted) title and text.

    At most :data:`MAX_SHOWN_FLAGS_PER_REVISION` flags are shown, each bounded; any more
    are counted on one last line.
    """

    listed = list(titles_and_texts)
    lines = []
    for title, text in listed[:MAX_SHOWN_FLAGS_PER_REVISION]:
        line = f"May be out of date: {_bounded(title, MAX_SHOWN_FLAG_TITLE_BYTES)}"
        if text:
            line += f" {_bounded(text, MAX_SHOWN_FLAG_TEXT_BYTES)}"
        lines.append(line)
    hidden = len(listed) - MAX_SHOWN_FLAGS_PER_REVISION
    if hidden > 0:
        lines.append(f"May be out of date: {hidden} more flag{'s' if hidden > 1 else ''}.")
    return lines


__all__ = [
    "DEFAULT_KNOWLEDGE_FLAG_LOOKUP_SECONDS",
    "KNOWLEDGE_FLAGS_UNAVAILABLE_NOTE",
    "KNOWLEDGE_FLAG_NOTE",
    "MAX_SHOWN_FLAGS_PER_REVISION",
    "MAX_SHOWN_FLAG_TEXT_BYTES",
    "MAX_SHOWN_FLAG_TITLE_BYTES",
    "NO_KNOWLEDGE_USE_NOTES",
    "KnowledgeUseNotes",
    "current_knowledge_flag_store",
    "knowledge_flag_lines",
    "knowledge_flags_scope",
    "knowledge_use_notes",
]
