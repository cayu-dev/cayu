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
just before use, so the application's checks (``cayu.knowledge.checks``) run there too,
when a caller passes the store it read with and checks are bound
(``knowledge_checks_scope``). A wrong verdict shows as a flag; a revision no check could
judge is marked :data:`KNOWLEDGE_UNCHECKED_LINE`, or listed without its text
(:data:`KNOWLEDGE_WITHHELD_LINE`). With no checks registered nothing more is read and the
notes are what they were. A revision shown while its check runs on in the background
(``KnowledgeChecks(while_rechecking="proceed")``) is marked
:data:`KNOWLEDGE_RECHECKING_LINE`, its text shown.

A revision a registered check found wrong (an open flag of a reason a check owns) is also
withheld when the application asks for it: with ``KnowledgeChecks(wrong="propose")``, the
default, while a correction the check proposed waits for review the model reads the
proposed text in its place, marked as unreviewed (:data:`KNOWLEDGE_WRONG_PREFIX`); with
``wrong="withhold"`` or ``show_proposed=False`` the revision is listed without its text
until the flag is settled.
A revision a check's correction replaced without review (``wrong="correct"``, or the
application's rule) is withheld the same way, with the entry's corrected text in its place
(:data:`KNOWLEDGE_CORRECTED_INFIX`), while that correction is the current revision.

With ``KnowledgeChecks(ask_wait=...)`` a revision a person is being asked about (an open
``recheck_cannot_tell`` flag, within its window) is withheld whatever ``unchecked`` says,
its line (:data:`KNOWLEDGE_REVIEW_PREFIX`) giving the review the model may pass to the wait
tool (``cayu.knowledge._review_wait``).

A reader can also mark the revisions that say nothing they rest on
(:data:`KNOWLEDGE_UNRECHECKABLE_NOTE`), off by default: the tools' and recall's
``mark_unrecheckable`` option, through :meth:`KnowledgeUseNotes.marking_unrecheckable` or
:func:`read_unrecheckable`. How the marks combine on one revision is under
:class:`KnowledgeUseNotes`.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

from cayu.knowledge._cannot_tell_flags import RECHECK_CANNOT_TELL_REASON, reviewable
from cayu.knowledge._flag_views import PERSON_CONFIRMED_REASON
from cayu.knowledge._review_wait import (
    KNOWLEDGE_REVIEW_PREFIX,
    MAX_KNOWLEDGE_REVIEW_LINE_BYTES,
    awaiting_review,
)
from cayu.knowledge.base import current_knowledge_entries
from cayu.knowledge.checks import (
    DEFAULT_KNOWLEDGE_CHECK_FLAG_TITLE,
    KnowledgeAtUseVerdicts,
    KnowledgeCheckBinding,
    KnowledgeChecks,
    check_knowledge_at_use,
    current_knowledge_checks,
)
from cayu.knowledge.corrections import (
    _check_correction_owner,
    correction_among,
    knowledge_correction_applied,
    knowledge_correction_audience,
    knowledge_correction_id,
    knowledge_correction_target,
    pending_knowledge_correction,
    recreated_correction_id,
)
from cayu.knowledge.flags import (
    KnowledgeFlag,
    StoreFlags,
    current_knowledge_flags,
    knowledge_evidence_shown,
    knowledge_flag_audience,
    knowledge_flag_for_reader,
)
from cayu.knowledge.records import (
    KnowledgeEntry,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.knowledge.scopes import KnowledgeAccessScope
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
#: What the model reads after results with a revision no check could judge just now.
KNOWLEDGE_UNCHECKED_NOTE = (
    "Results marked 'Not checked' could not be compared with what they rest on just now; "
    "rely on them with care."
)
#: The line marking a revision no check could judge just now.
KNOWLEDGE_UNCHECKED_LINE = "Not checked: whether this still holds could not be checked just now."
#: The line standing in for the text of a revision withheld because it couldn't be checked.
KNOWLEDGE_WITHHELD_LINE = (
    "Withheld: this could not be checked against what it rests on just now, so its text "
    "is not shown."
)
#: What the model reads after results with a revision a check is still running on. It
#: promises no later mark: with flags hidden, what the check finds may never be shown.
KNOWLEDGE_RECHECKING_NOTE = (
    "Results marked 'Being rechecked' are shown before their check finished; rely on "
    "them with care."
)
#: The line marking a revision shown while a check of it runs on in the background.
KNOWLEDGE_RECHECKING_LINE = (
    "Being rechecked: this is being compared with what it rests on now and may turn out "
    "to be out of date."
)
#: The line marking a revision that doesn't say what it rests on, for a reader that asks.
KNOWLEDGE_UNRECHECKABLE_NOTE = (
    "Not recheckable: it doesn't say what it rests on, so nothing notices if it stops being true."
)
#: Every line that marks a revision for a check, or for having nothing a check could use,
#: rather than a flag. A revision carries at most one of them.
KNOWLEDGE_CHECK_LINES = frozenset(
    {
        KNOWLEDGE_UNCHECKED_LINE,
        KNOWLEDGE_WITHHELD_LINE,
        KNOWLEDGE_UNRECHECKABLE_NOTE,
        KNOWLEDGE_RECHECKING_LINE,
    }
)
#: How the line starts that stands in for the text of a revision a check found wrong.
KNOWLEDGE_WRONG_PREFIX = "Withheld, found out of date: "
#: What follows the flag's title on that line when no correction waits for review.
KNOWLEDGE_WRONG_WITHHELD_SUFFIX = ". Its text is not shown until the flag is settled."
#: What comes between the flag's title and the proposed text on that line.
KNOWLEDGE_CORRECTION_INFIX = (
    ". Use this correction instead; a check proposed it and nobody has reviewed it yet: "
)
#: What comes between the flag's title and the corrected text on that line when a check
#: published its correction as the entry's next revision.
KNOWLEDGE_CORRECTED_INFIX = (
    ". A check corrected it without review; this is what the entry says now: "
)
#: How long one lookup may take before the knowledge is shown without its flags.
DEFAULT_KNOWLEDGE_FLAG_LOOKUP_SECONDS = 2.0
#: Most flags shown for one revision; the rest are counted.
MAX_SHOWN_FLAGS_PER_REVISION = 3
#: Longest flag title and text shown to the model, in UTF-8 bytes each.
MAX_SHOWN_FLAG_TITLE_BYTES = 300
MAX_SHOWN_FLAG_TEXT_BYTES = 600
#: Longest proposed correction shown, in UTF-8 bytes: it takes the place of the flag's
#: text on the revision's line, within the same bound.
MAX_SHOWN_CORRECTION_TEXT_BYTES = MAX_SHOWN_FLAG_TEXT_BYTES
#: Longest line for a revision a check found wrong: the fixed words, the bounded title and
#: the bounded correction.
MAX_KNOWLEDGE_WRONG_LINE_BYTES = (
    len(KNOWLEDGE_WRONG_PREFIX.encode("utf-8"))
    + MAX_SHOWN_FLAG_TITLE_BYTES
    + max(
        len(KNOWLEDGE_WRONG_WITHHELD_SUFFIX.encode("utf-8")),
        len(KNOWLEDGE_CORRECTION_INFIX.encode("utf-8")) + MAX_SHOWN_CORRECTION_TEXT_BYTES,
        len(KNOWLEDGE_CORRECTED_INFIX.encode("utf-8")) + MAX_SHOWN_CORRECTION_TEXT_BYTES,
    )
)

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
class KnowledgeWrongNote:
    """A revision a check found wrong, shown without its text: the title of the flag that
    says so and, while one waits for review, the correction a check proposed for it."""

    title: str
    correction: str | None = None
    #: The proposal's entry id, for a reader that wants to point at it.
    proposal_id: str | None = None
    #: The proposal's revision, so a lookup can record the exact correction it showed.
    proposal_revision: int | None = None
    #: The revision the correction became, when a check published it without review;
    #: ``correction`` is then that revision's text.
    corrected_revision: int | None = None

    def line(self, redact: Callable[[str], str] | None = None) -> str:
        """The line standing in for the revision's text, with ``redact`` applied to the
        title and the correction before they are bounded."""

        clean = redact or (lambda text: text)
        line = KNOWLEDGE_WRONG_PREFIX + _bounded(clean(self.title), MAX_SHOWN_FLAG_TITLE_BYTES)
        if self.correction is None:
            return line + KNOWLEDGE_WRONG_WITHHELD_SUFFIX
        return (
            line
            + (
                KNOWLEDGE_CORRECTION_INFIX
                if self.corrected_revision is None
                else KNOWLEDGE_CORRECTED_INFIX
            )
            + _bounded(clean(self.correction), MAX_SHOWN_CORRECTION_TEXT_BYTES)
        )


def is_knowledge_check_line(line: object) -> bool:
    """Whether ``line`` is the one line a check leaves on a revision: not checked,
    withheld, not recheckable, or found out of date."""

    if line in KNOWLEDGE_CHECK_LINES:
        return True
    if type(line) is str and line.startswith(KNOWLEDGE_REVIEW_PREFIX):
        return len(line.encode("utf-8")) <= MAX_KNOWLEDGE_REVIEW_LINE_BYTES
    return (
        type(line) is str
        and line.startswith(KNOWLEDGE_WRONG_PREFIX)
        and len(line.encode("utf-8")) <= MAX_KNOWLEDGE_WRONG_LINE_BYTES
    )


@dataclass(frozen=True)
class KnowledgeUseNotes:
    """What to tell the model about the revisions it is about to see.

    ``flags`` holds the open flags by revision; revisions with none are left out.
    ``flags_unavailable`` says the lookup failed or timed out, so nothing is marked.
    ``unchecked`` holds the revisions no check could judge just now, to be marked, and
    ``withheld`` those to be shown without their text for that reason. ``unrecheckable``
    holds the revisions that say nothing they rest on, for a reader that marks them
    (:meth:`marking_unrecheckable`). ``wrong`` holds the revisions a check found wrong
    that are withheld for it, each also in ``withheld``, with what stands in for the text;
    its line takes the place of the withheld one. ``rechecking`` holds the revisions
    shown while a check of them runs on in the background.
    ``awaiting`` holds the revisions withheld while a person is asked about them, each
    also in ``withheld``, with the review for the wait tool; its line takes the place of
    the withheld one.

    A revision shows at most one of these marks: withheld, then not checked, then being
    rechecked, then not recheckable. Both of the last two tell the model to rely on it with care; "Not
    checked" is the one that stays true, since a check that judges revisions without a
    basis (``without_basis``) may be what didn't finish, and then "Not recheckable"
    would wrongly say nothing can check it. Flags are shown beside any of them, the one
    a passed ``valid_until`` raises among them.
    """

    flags: Mapping[KnowledgeRevisionRef, tuple[KnowledgeFlag, ...]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    flags_unavailable: bool = False
    unchecked: frozenset[KnowledgeRevisionRef] = frozenset()
    withheld: frozenset[KnowledgeRevisionRef] = frozenset()
    unrecheckable: frozenset[KnowledgeRevisionRef] = frozenset()
    rechecking: frozenset[KnowledgeRevisionRef] = frozenset()
    wrong: Mapping[KnowledgeRevisionRef, KnowledgeWrongNote] = field(
        default_factory=lambda: MappingProxyType({})
    )
    awaiting: Mapping[KnowledgeRevisionRef, str] = field(
        default_factory=lambda: MappingProxyType({})
    )
    #: Withheld revisions are shown without their text but also without the line that
    #: says so: the last resort when even that line doesn't fit a budget.
    quiet: bool = False

    def flags_for(self, ref: KnowledgeRevisionRef) -> tuple[KnowledgeFlag, ...]:
        return self.flags.get(ref, ())

    def check_lines(
        self, ref: KnowledgeRevisionRef, redact: Callable[[str], str] | None = None
    ) -> list[str]:
        """The one line marking ``ref`` for a check, if any: found out of date (with
        ``redact`` applied to what it quotes), withheld, not checked, being rechecked, or
        not recheckable."""

        if self.quiet:
            return []
        if ref in self.wrong:
            return [self.wrong[ref].line(redact)]
        if ref in self.awaiting:
            return [KNOWLEDGE_REVIEW_PREFIX + self.awaiting[ref]]
        if ref in self.withheld:
            return [KNOWLEDGE_WITHHELD_LINE]
        if ref in self.unchecked:
            return [KNOWLEDGE_UNCHECKED_LINE]
        if ref in self.rechecking:
            return [KNOWLEDGE_RECHECKING_LINE]
        if ref in self.unrecheckable:
            return [KNOWLEDGE_UNRECHECKABLE_NOTE]
        return []

    def correction_shown(self, ref: KnowledgeRevisionRef) -> KnowledgeRevisionRef | None:
        """The proposed correction whose text is shown in place of ``ref``, if any: its
        line carries the text unless these notes are quiet."""

        note = self.wrong.get(ref)
        if self.quiet or note is None or note.correction is None:
            return None
        if note.corrected_revision is not None:
            # A check published it: the text shown is that revision of the same entry.
            return KnowledgeRevisionRef(entry_id=ref.entry_id, revision=note.corrected_revision)
        if note.proposal_id is None or note.proposal_revision is None:
            return None
        return KnowledgeRevisionRef(entry_id=note.proposal_id, revision=note.proposal_revision)

    def check_state(self, ref: KnowledgeRevisionRef) -> str | None:
        """``"withheld"``, ``"not_checked"``, ``"rechecking"`` or ``None``."""

        if ref in self.withheld:
            return "withheld"
        if ref in self.unchecked:
            return "not_checked"
        if ref in self.rechecking:
            return "rechecking"
        return None

    @property
    def flagged(self) -> bool:
        """Whether any revision shown carries a flag."""

        return any(self.flags.values())

    def narrowed(self, refs: Iterable[KnowledgeRevisionRef]) -> KnowledgeUseNotes:
        """These notes for only ``refs``."""

        shown = set(refs)
        return KnowledgeUseNotes(
            flags=MappingProxyType(
                {ref: flags for ref, flags in self.flags.items() if ref in shown}
            ),
            flags_unavailable=self.flags_unavailable,
            unchecked=self.unchecked & shown,
            withheld=self.withheld & shown,
            unrecheckable=self.unrecheckable & shown,
            rechecking=self.rechecking & shown,
            wrong=MappingProxyType({ref: note for ref, note in self.wrong.items() if ref in shown}),
            awaiting=MappingProxyType(
                {ref: review for ref, review in self.awaiting.items() if ref in shown}
            ),
            quiet=self.quiet,
        )

    def marking_unrecheckable(self, entries: Iterable[KnowledgeEntry]) -> KnowledgeUseNotes:
        """These notes with each of ``entries`` that says nothing it rests on marked
        not recheckable, but for one the bound checks exempt on every trigger: the
        application said checking doesn't apply to it."""

        binding = current_knowledge_checks()
        refs = frozenset(
            KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
            for entry in entries
            if not entry.basis and (binding is None or not binding.checks.is_exempt(entry))
        )
        return replace(self, unrecheckable=self.unrecheckable | refs) if refs else self

    @property
    def marked(self) -> bool:
        """Whether any revision shown carries a mark or the result ends with a note."""

        return self.note is not None or bool(self.unrecheckable - self.withheld)

    def withheld_only(self, *, quiet: bool = False) -> KnowledgeUseNotes:
        """These notes without any mark or note: what stays when marks don't fit. A
        withheld revision stays withheld, with its line unless ``quiet``."""

        if not self.withheld:
            return NO_KNOWLEDGE_USE_NOTES
        # A correction stays with its withheld revision: it is the knowledge, not a mark.
        return KnowledgeUseNotes(
            withheld=self.withheld, wrong=self.wrong, awaiting=self.awaiting, quiet=quiet
        )

    @property
    def note(self) -> str | None:
        """The one line that ends a result, or ``None`` when nothing needs saying."""

        parts = []
        if self.flagged:
            parts.append(KNOWLEDGE_FLAG_NOTE)
        elif self.flags_unavailable:
            parts.append(KNOWLEDGE_FLAGS_UNAVAILABLE_NOTE)
        if self.unchecked:
            parts.append(KNOWLEDGE_UNCHECKED_NOTE)
        if self.rechecking - self.withheld - self.unchecked:
            parts.append(KNOWLEDGE_RECHECKING_NOTE)
        return " ".join(parts) or None


NO_KNOWLEDGE_USE_NOTES = KnowledgeUseNotes()
#: Every note :attr:`KnowledgeUseNotes.note` can be.
KNOWLEDGE_USE_NOTE_TEXTS = frozenset(
    " ".join(part for part in (first, second, third) if part)
    for first in (None, KNOWLEDGE_FLAG_NOTE, KNOWLEDGE_FLAGS_UNAVAILABLE_NOTE)
    for second in (None, KNOWLEDGE_UNCHECKED_NOTE)
    for third in (None, KNOWLEDGE_RECHECKING_NOTE)
    if first or second or third
)


async def _open_flags(
    flags: NoticeStore,
    wanted: list[KnowledgeRevisionRef],
    timeout_seconds: float,
    knowledge: object | None = None,
) -> dict[KnowledgeRevisionRef, list[KnowledgeFlag]] | None:
    """The open flags on ``wanted`` that are ``knowledge``'s store's (or every store's,
    when the store read isn't known), or ``None`` when a store failed or was too slow."""

    try:
        async with asyncio.timeout(timeout_seconds):
            if knowledge is None:
                return await current_knowledge_flags(flags, wanted)
            return await (await StoreFlags.of(flags, knowledge)).current(wanted)
    except Exception as error:
        _LOG.warning(
            "Knowledge flags could not be read for %d revisions; showing them unmarked: %s",
            len(wanted),
            type(error).__name__,
        )
        return None


def _shown(found: Mapping[KnowledgeRevisionRef, Iterable[KnowledgeFlag]]) -> dict:
    # A person's confirmation mark (``_flag_settlement``) is no flag to show, even if one
    # was ever left open.
    shown = {
        ref: tuple(flag for flag in listed if flag.reason != PERSON_CONFIRMED_REASON)
        for ref, listed in found.items()
    }
    return {ref: listed for ref, listed in shown.items() if listed}


async def knowledge_use_notes(
    refs: Iterable[KnowledgeRevisionRef],
    *,
    flags: NoticeStore | None,
    timeout_seconds: float = DEFAULT_KNOWLEDGE_FLAG_LOOKUP_SECONDS,
    knowledge: object | None = None,
    session_id: str | None = None,
    checks: KnowledgeCheckBinding | None = None,
    show_flags: bool = True,
    reader_scope: KnowledgeAccessScope | None = None,
) -> KnowledgeUseNotes:
    """Notes on exactly these revisions, read once just before they are shown.

    With no ``flags`` store, or no revisions, there is nothing to read and the result is
    empty, so output is the same as without flags. A failing or slow store gives
    ``flags_unavailable=True`` instead of raising; cancellation still propagates.

    ``knowledge`` is the store the caller read the revisions with, bound to the caller's
    access scope; given one, the bound checks (``checks``, or the ones
    ``knowledge_checks_scope`` binds) run on the revisions first, within their own
    deadline, and ``session_id`` lets a verdict stand later in the session (for an
    agent's recheck on an entry whose changes nothing can see, up to a day).
    With checks off at use, none runs, and the flags they raised still decide what is
    withheld or replaced by a proposed correction. A wrong
    verdict shows as a flag unless flags are turned off (``show_flags=False`` here, or
    the binding's ``show_flags``), also when there is no ``flags`` store to read.

    A flag's text, and a proposed correction's in place of its revision, are given only
    when the reader's own knowledge scope covers the audience recorded with them
    (``knowledge_evidence_shown``); otherwise the flag shows with its title and reason
    alone. The notes themselves are worked out on each call and not stored. What lasts
    is what they are read from: the flags
    (``cayu.knowledge.flags.list_knowledge_flags``) and the confirmations the checks
    record (``KnowledgeStore.read_confirmation``), so an application showing knowledge
    itself calls this instead of keeping its own marks. The reader's scope is
    ``reader_scope``, or ``knowledge``'s, as its reads are narrowed where it reads
    (``resolve_read_scope``), worked out only when such a flag or correction is about to
    be shown, within ``timeout_seconds``.
    """

    wanted = list(dict.fromkeys(refs))
    binding = checks if checks is not None else current_knowledge_checks()
    # With checks registered but off at use, no check runs, but what they recorded (a
    # wrong verdict withheld, or replaced by its proposed correction) is still read.
    if binding is None or knowledge is None or not binding.checks.checks or not wanted:
        asking = None if binding is None or binding.checks.ask_wait is None else binding.notices
        if asking is not None and wanted:
            assert binding is not None
            return await _asked_without_checks(
                binding, asking, wanted, flags, timeout_seconds, reader_scope, knowledge
            )
        if flags is None or not wanted:
            return NO_KNOWLEDGE_USE_NOTES
        found = await _open_flags(flags, wanted, timeout_seconds, knowledge)
        if found is None:
            return KnowledgeUseNotes(flags_unavailable=True)
        reader = _ReaderScope(reader_scope, knowledge, timeout_seconds)
        agent = frozenset() if binding is None else binding.checks.agent_reasons()
        return KnowledgeUseNotes(
            flags=MappingProxyType(await _for_reader(_shown(found), reader, agent))
        )

    showing = show_flags and binding.show_flags
    if showing and flags is None:
        # Flags are shown, but nothing bound a store to read them from: the checks' own
        # notice store is read instead, so a revision a check found wrong stays marked on
        # every later use. Every open flag there on the revisions shown is shown, whoever
        # raised it, as with any flag store.
        flags = binding.notices
    # A tool's own flag store is read once, alongside the checks rather than after them,
    # so the result waits at most the binding's flag read plus the longer of the checks'
    # deadline and this read.
    own_read = (
        asyncio.ensure_future(_open_flags(flags, wanted, timeout_seconds, knowledge))
        if showing and flags is not None and flags is not binding.notices
        else None
    )
    try:
        verdicts = await check_knowledge_at_use(
            binding,
            wanted,
            knowledge=knowledge,
            session_id=session_id,
            flag_timeout_seconds=timeout_seconds,
        )
    except BaseException:
        if own_read is not None:
            own_read.cancel()
        raise
    await _last_look(binding, verdicts, knowledge, timeout_seconds, wanted)
    shown: dict[KnowledgeRevisionRef, list[KnowledgeFlag]] = {}
    unavailable = False
    if showing:
        # A question this use raised shows from the next use on.
        shown = {
            ref: [flag for flag in listed if not verdicts.seen[ref][flag.notice.key].asked_now]
            for ref, listed in verdicts.flags.items()
        }
        unavailable = verdicts.flags_unread
    if own_read is not None:
        # The display store is another one: the open flags the checks raised in theirs are
        # shown too, so a check's verdict never depends on which store a tool reads.
        found = await own_read
        unavailable = found is None
        owned = binding.checks.reasons | {RECHECK_CANNOT_TELL_REASON}
        found = found or {}
        for ref in shown.keys() | found.keys():
            theirs = found.get(ref, [])
            missing = owned - {flag.reason for flag in theirs}
            shown[ref] = [*theirs, *(f for f in shown.get(ref, ()) if f.reason in missing)]
    marked = _shown(shown)
    said = _decide(binding, verdicts, wanted, displayed=marked.keys())
    reader = _ReaderScope(reader_scope, knowledge, timeout_seconds)
    wrong = await _for_audience(said.stand_ins, reader)
    display = binding.checks.unchecked
    held = said.awaiting.keys()
    return KnowledgeUseNotes(
        flags=MappingProxyType(await _for_reader(marked, reader, binding.checks.agent_reasons())),
        flags_unavailable=unavailable,
        unchecked=said.unchecked - held if display == "mark" else frozenset(),
        # Shown while its check runs on; "silent" says nothing about what isn't judged yet.
        rechecking=(
            frozenset(verdicts.rechecking) - said.unchecked - held
            if display == "mark"
            else frozenset()
        ),
        withheld=(said.unchecked if display == "withhold" else frozenset())
        | wrong.keys()
        | said.asking,
        wrong=MappingProxyType(wrong),
        awaiting=MappingProxyType(said.awaiting),
    )


async def _asked_without_checks(
    binding: KnowledgeCheckBinding,
    asking: NoticeStore,
    wanted: list[KnowledgeRevisionRef],
    flags: NoticeStore | None,
    timeout_seconds: float,
    reader_scope: KnowledgeAccessScope | None,
    knowledge: object | None,
) -> KnowledgeUseNotes:
    """A use that runs no check, with ``ask_wait``: the checks' own store says who is
    asked, read beside the flags shown (once when they are the same store)."""

    if flags is None or flags is asking:
        asked = found = await _open_flags(asking, wanted, timeout_seconds, knowledge)
    else:
        asked, found = await asyncio.gather(
            _open_flags(asking, wanted, timeout_seconds, knowledge),
            _open_flags(flags, wanted, timeout_seconds, knowledge),
        )
    if flags is None:
        notes = NO_KNOWLEDGE_USE_NOTES
    elif found is None:
        notes = KnowledgeUseNotes(flags_unavailable=True)
    else:
        reader = _ReaderScope(reader_scope, knowledge, timeout_seconds)
        shown = await _for_reader(_shown(found), reader, binding.checks.agent_reasons())
        notes = KnowledgeUseNotes(flags=MappingProxyType(shown))
    return await _awaiting(notes, binding, [asked or {}], knowledge, timeout_seconds)


async def _awaiting(
    notes: KnowledgeUseNotes,
    binding: KnowledgeCheckBinding,
    flags: list[Mapping[KnowledgeRevisionRef, Iterable[KnowledgeFlag]]],
    knowledge: Any,
    timeout_seconds: float,
) -> KnowledgeUseNotes:
    """A flag read before the checks ran may refer to a revision since replaced."""
    if binding.checks.ask_wait is None:
        return notes
    awaiting = awaiting_review(binding.checks, flags)
    if not awaiting:
        return notes
    if knowledge is None:
        # With checks switched off the caller may supply only the notice store.
        # Its earlier list may have been settled while we prepared the display.
        assert binding.notices is not None
        latest = await _open_flags(binding.notices, list(awaiting), timeout_seconds)
        if latest is None:
            return replace(notes, withheld=notes.withheld | frozenset(awaiting))
        awaiting = awaiting_review(binding.checks, [latest])
    else:
        limit = asyncio.Semaphore(binding.checks.max_concurrency)
        until = asyncio.get_running_loop().time() + timeout_seconds

        async def verify(ref: KnowledgeRevisionRef) -> bool | None:
            """Whether ``ref`` is still the current one; ``None`` when that can't be read."""
            try:
                async with asyncio.timeout_at(until), limit:
                    return reviewable(await knowledge.get_entry(ref.entry_id), ref)
            except Exception as error:
                _LOG.warning(
                    "Could not verify current knowledge for review: %s", type(error).__name__
                )
                return None

        valid = dict(zip(awaiting, await asyncio.gather(*map(verify, awaiting)), strict=True))
        unread = frozenset(ref for ref, ok in valid.items() if ok is None)
        notes = replace(notes, withheld=notes.withheld | unread)
        awaiting = {ref: review for ref, review in awaiting.items() if valid[ref]}
    if not awaiting:
        return notes
    held = frozenset(awaiting)
    return replace(
        notes,
        unchecked=notes.unchecked - held,
        rechecking=notes.rechecking - held,
        withheld=notes.withheld | held,
        awaiting=MappingProxyType(awaiting),
    )


def _look_again(binding: KnowledgeCheckBinding, facts: KnowledgeAtUseVerdicts) -> bool:
    """Whether what is about to be said depends on a flag or an entry that may have changed
    since the checks read it: always when the use waited for a check. With ``ask_wait`` also
    when it depends on a question to a person, whose answer can come at any time: one that
    is open, or that another use may have asked about a revision left unjudged here."""

    if facts.waited:
        return True
    if binding.checks.ask_wait is None or not binding.active:
        # With checks off at use the flags were read just now.
        return False
    return bool(facts.unchecked) or any(
        flag.reason == RECHECK_CANNOT_TELL_REASON
        for listed in facts.flags.values()
        for flag in listed
    )


async def _last_look(
    binding: KnowledgeCheckBinding,
    facts: KnowledgeAtUseVerdicts,
    knowledge: Any,
    timeout_seconds: float,
    wanted: list[KnowledgeRevisionRef],
) -> None:
    """Add to ``facts``, in the reader's scope, the flags on ``wanted``, and every current
    entry with the corrections proposed for those flags, all within ``timeout_seconds``. A
    read that fails adds nothing, and the next one still runs.

    When the use waited for nothing (:func:`_look_again`), what the checks read is the last
    look: only entries they didn't read, and flagged ones with their corrections, since the
    two are compared, are read now. Otherwise all of it is read again, the flags first, so
    an entry is never older than its flag. The entries are one ``get_entries`` either way,
    with both ids a correction can have; one more only where the entry that names the
    second wasn't read before, or is another one by now.
    """

    until = asyncio.get_running_loop().time() + timeout_seconds
    again = _look_again(binding, facts)
    if again and binding.notices is not None:
        async with _on_its_own("flags", until):
            await facts.read_flags(binding.notices, knowledge, wanted)
    wrong = (
        {}
        if binding.checks.wrong == "withhold" or not binding.checks.show_proposed
        else {r: _wrong(binding, facts, r) for r in wanted}
    )
    ids = [
        ref.entry_id
        for ref in wanted
        if again or wrong.get(ref) or ref.entry_id not in facts.entries
    ]
    corrected = [(ref, reason) for ref in wrong for reason in wrong[ref]]
    ids += [knowledge_correction_id(ref, reason) for ref, reason in corrected]
    ids += [
        recreated_correction_id(entry, reason)
        for ref, reason in corrected
        if (entry := facts.entries.get(ref.entry_id)) is not None and entry.revision == ref.revision
    ]
    if ids:
        async with _on_its_own("entries", until), facts.reading(ids) as found:
            found.update(await current_knowledge_entries(knowledge, ids))
    unread = {correction_among(facts.entries, ref, reason)[1] for ref, reason in corrected}
    if more := sorted(entry_id for entry_id in unread if entry_id and entry_id not in ids):
        async with _on_its_own("corrections", until), facts.reading(more) as found:
            found.update(await current_knowledge_entries(knowledge, more))


@contextlib.asynccontextmanager
async def _on_its_own(what: str, until: float) -> AsyncIterator[None]:
    """One read of the last look: a failure is logged, and what follows still runs."""

    try:
        async with asyncio.timeout_at(until):
            yield
    except Exception as error:
        _LOG.warning(
            "Knowledge %s could not be read after the checks: %s", what, type(error).__name__
        )


def _wrong(
    binding: KnowledgeCheckBinding, facts: KnowledgeAtUseVerdicts, ref: KnowledgeRevisionRef
) -> dict[str, KnowledgeFlag]:
    """The open flags a registered check raised on ``ref``, by reason."""

    return {
        flag.reason: flag
        for flag in reversed(facts.open_flags(ref))
        if flag.reason in binding.checks.reasons
    }


@dataclass(frozen=True)
class _Decision:
    #: What stands in for a revision's text, with the proposal it is from.
    stand_ins: Mapping[KnowledgeRevisionRef, tuple[KnowledgeWrongNote, KnowledgeEntry | None]]
    #: The revisions that show as ``unchecked`` says.
    unchecked: frozenset[KnowledgeRevisionRef]
    #: The revisions withheld because a person is asked about them.
    asking: frozenset[KnowledgeRevisionRef]
    #: Those of them the model may wait for, with the review to wait on.
    awaiting: dict[KnowledgeRevisionRef, str]


def _decide(
    binding: KnowledgeCheckBinding,
    facts: KnowledgeAtUseVerdicts,
    wanted: Iterable[KnowledgeRevisionRef],
    *,
    displayed: Iterable[KnowledgeRevisionRef],
) -> _Decision:
    """What the use shows of each revision, from ``facts`` alone.

    What stands in for it, if anything does. Otherwise its own text, which counts as not
    checked unless the checks judged exactly this revision, or none applies to it, and no
    flag of theirs was open on it: a check with one didn't judge it again, so a flag closed
    since doesn't make it checked. One found wrong that is ``displayed`` with the flag
    saying so needs no other mark. Whatever else holds, a revision with an open question to a
    person (``ask_wait``) is withheld, and a wait is offered while it is the current one. A
    question answered since is no harm: the wait asks again as it starts.
    """

    checks = binding.checks
    stand_ins, unchecked = {}, set()
    for ref in wanted:
        wrong = _wrong(binding, facts, ref)
        stand_in = _stand_in(
            ref,
            wrong,
            facts.entries,
            withhold=checks.wrong == "withhold" or not checks.show_proposed,
        )
        if (
            stand_in is None
            and (hidden := _hidden_check_proposal(facts.entries.get(ref.entry_id), checks))
            is not None
        ):
            stand_in = (hidden, None)
        if stand_in is not None:
            stand_ins[ref] = stand_in
        elif (
            ref in facts.unchecked
            or (not binding.active and ref.entry_id not in facts.entries and not wrong)
            or (
                any(
                    seen.was_open and seen.flag.reason in checks.reasons
                    for seen in facts.seen.get(ref, {}).values()
                )
                and not (wrong and checks.unchecked == "mark" and ref in displayed)
            )
        ):
            unchecked.add(ref)
    asking = {} if checks.ask_wait is None else awaiting_review(checks, [facts.flags])
    return _Decision(
        stand_ins=stand_ins,
        unchecked=frozenset(unchecked),
        asking=frozenset(asking),
        awaiting={
            ref: review
            for ref, review in asking.items()
            if reviewable(facts.entries.get(ref.entry_id), ref)
        },
    )


def _hidden_check_proposal(
    entry: KnowledgeEntry | None, checks: KnowledgeChecks
) -> KnowledgeWrongNote | None:
    """With ``show_proposed=False``, a pending correction a registered check proposed is
    withheld even when read directly under its own entry id."""

    if checks.show_proposed or entry is None or entry.status is not KnowledgeStatus.PENDING:
        return None
    target = knowledge_correction_target(entry)
    if target is None or target[1] not in checks.reasons:
        return None
    owner = _check_correction_owner(entry)
    if owner is None:
        return None
    reason = target[1]
    title = next(
        (check.title for check in checks.checks if check.id == owner and check.title),
        None,
    ) or next(
        (check.title for check in checks.checks if reason in check.reasons and check.title),
        None,
    )
    return KnowledgeWrongNote(title=title or DEFAULT_KNOWLEDGE_CHECK_FLAG_TITLE)


def _withholding_hidden_check_proposals(
    notes: KnowledgeUseNotes,
    entries: Iterable[KnowledgeEntry],
    checks: KnowledgeChecks | None = None,
) -> KnowledgeUseNotes:
    """Withhold any pending check proposal already present in ``entries`` when
    ``show_proposed=False``, without relying on a follow-up entry read."""

    if checks is None:
        binding = current_knowledge_checks()
        checks = None if binding is None else binding.checks
    if checks is None or checks.show_proposed:
        return notes
    added: dict[KnowledgeRevisionRef, KnowledgeWrongNote] = {}
    for entry in entries:
        if (note := _hidden_check_proposal(entry, checks)) is not None:
            ref = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
            if ref not in notes.wrong:
                added[ref] = note
    if not added:
        return notes
    refs = frozenset(added)
    return replace(
        notes,
        unchecked=notes.unchecked - refs,
        rechecking=notes.rechecking - refs,
        withheld=notes.withheld | refs,
        wrong=MappingProxyType({**notes.wrong, **added}),
    )


def _withholding_unverified_read(
    notes: KnowledgeUseNotes, ref: KnowledgeRevisionRef
) -> KnowledgeUseNotes:
    """Fail closed on a direct read when ``show_proposed=False`` and the entry metadata
    could not be loaded to verify it is not a hidden pending check proposal."""

    return replace(
        notes,
        unchecked=notes.unchecked - {ref},
        rechecking=notes.rechecking - {ref},
        withheld=notes.withheld | {ref},
    )


def _stand_in(
    ref: KnowledgeRevisionRef,
    flags: Mapping[str, KnowledgeFlag],
    entries: Mapping[str, KnowledgeEntry | None],
    *,
    withhold: bool,
) -> tuple[KnowledgeWrongNote, KnowledgeEntry | None] | None:
    """What stands in for the text of ``ref``, with the proposal it is from; ``None`` when
    nothing does. ``flags`` are the open ones a registered check raised, by reason.

    A published revision newer than the one shown always beats a proposal. When a check's
    correction published it without review, its text stands in whatever the setting: read
    from the entry's own record (the corrected revision says which revision it corrected),
    so it holds after the old revision's flag is settled, for a read of that older revision
    or a recall frozen before the correction.

    Otherwise the flags decide, whether or not they are shown: with ``withhold``
    (``wrong="withhold"`` or ``show_proposed=False``) every such revision is withheld;
    otherwise only one with a correction waiting for review, the correction shown in its
    place. A correction of an entry that was deleted for good and created again under its ID
    says nothing of the new one, which has its own correction or shows its text.
    """

    current = entries.get(ref.entry_id)
    published = (
        current is not None
        and current.status is KnowledgeStatus.ACTIVE
        and current.revision > ref.revision
    )
    applied = knowledge_correction_applied(current) if current and published else None
    if current is not None and applied is not None and applied.corrected == ref:
        flag = flags.get(applied.reason)
        title = applied.title or (None if flag is None else flag.title)
        return KnowledgeWrongNote(
            title=title or DEFAULT_KNOWLEDGE_CHECK_FLAG_TITLE,
            correction=current.text,
            corrected_revision=current.revision,
        ), None
    if withhold and flags:
        return KnowledgeWrongNote(title=flags[min(flags)].title), None
    if published:
        return None
    for reason in sorted(flags):
        proposal = pending_knowledge_correction(
            correction_among(entries, ref, reason)[0], ref, reason
        )
        if proposal is not None:
            return KnowledgeWrongNote(
                title=flags[reason].title,
                correction=proposal.text,
                proposal_id=proposal.id,
                proposal_revision=proposal.revision,
            ), proposal
    return None


async def _for_audience(
    stand_ins: Mapping[KnowledgeRevisionRef, tuple[KnowledgeWrongNote, KnowledgeEntry | None]],
    reader: _ReaderScope,
) -> dict[KnowledgeRevisionRef, KnowledgeWrongNote]:
    """The notes as this reader is shown them: the text of a proposal for another audience
    is left out. Its own record says who it is for, not the flag's (written by later runs)."""

    notes = {}
    for ref, (note, proposal) in stand_ins.items():
        audience = None if proposal is None else knowledge_correction_audience(proposal)
        if audience is not None and not knowledge_evidence_shown(
            audience, await reader.get(), agent_owned=False
        ):
            note = KnowledgeWrongNote(title=note.title)
        notes[ref] = note
    return notes


class _ReaderScope:
    """The knowledge scope a reader reads with, narrowed as its reads are where it reads
    (``resolve_read_scope``): worked out once, only when evidence needs it, within
    ``timeout_seconds``. ``None`` when it can't be told."""

    def __init__(self, scope: Any, knowledge: Any, timeout_seconds: float) -> None:
        if scope is None:
            identify = getattr(knowledge, "knowledge_check_identity", None)
            bound = getattr(knowledge, "bound_access_scope", None)
            scope = identify()[1] if callable(identify) else bound() if callable(bound) else None
        self._scope = scope if type(scope) is KnowledgeAccessScope else None
        self._timeout_seconds = timeout_seconds
        self._resolved: tuple[KnowledgeAccessScope | None] | None = None

    async def get(self) -> KnowledgeAccessScope | None:
        if self._resolved is None:
            self._resolved = (await self._resolve(),)
        return self._resolved[0]

    async def _resolve(self) -> KnowledgeAccessScope | None:
        from cayu.knowledge.access import resolve_read_scope

        if self._scope is None:
            return None
        try:
            # A bound of its own, as long as the flag lookup's: it adds at most that, and
            # only when a flag or correction with an audience is about to be shown.
            async with asyncio.timeout(self._timeout_seconds):
                return await resolve_read_scope(self._scope)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            _LOG.warning("A knowledge reader's scope couldn't be read: %s", type(error).__name__)
            return None


async def _for_reader(
    found: Mapping[KnowledgeRevisionRef, tuple[KnowledgeFlag, ...]],
    reader: _ReaderScope,
    agent_reasons: frozenset[str],
) -> dict[KnowledgeRevisionRef, tuple[KnowledgeFlag, ...]]:
    """``found`` as this reader is shown it (``knowledge_flag_for_reader``). The reader's
    scope is worked out only for a flag whose text has an audience to check."""

    shown = {}
    for ref, listed in found.items():
        kept = []
        for flag in listed:
            if flag.notice.text is not None and (
                knowledge_flag_audience(flag) is not None or flag.reason in agent_reasons
            ):
                flag = knowledge_flag_for_reader(flag, await reader.get(), agent_reasons)
            kept.append(flag)
        shown[ref] = tuple(kept)
    return shown


async def read_unrecheckable(
    notes: KnowledgeUseNotes,
    refs: Iterable[KnowledgeRevisionRef],
    *,
    knowledge: Any,
    timeout_seconds: float = DEFAULT_KNOWLEDGE_FLAG_LOOKUP_SECONDS,
) -> KnowledgeUseNotes:
    """``notes`` with each of ``refs`` that says nothing it rests on marked not
    recheckable, for a reader that has only the revisions' ids (automatic recall).

    ``knowledge`` is the store the revisions were read with, bound to the reader's scope.
    The revisions are read under the same deadline as the flag lookup; when the store
    fails or is too slow, nothing more is marked and the caller goes on.
    """

    wanted = [ref for ref in dict.fromkeys(refs) if ref not in notes.withheld]
    if not wanted:
        return notes
    try:
        async with asyncio.timeout(timeout_seconds):
            entries = await asyncio.gather(
                *(knowledge.get_entry(ref.entry_id, revision=ref.revision) for ref in wanted)
            )
    except Exception as error:
        _LOG.warning(
            "What %d knowledge revisions rest on could not be read; not marking them: %s",
            len(wanted),
            type(error).__name__,
        )
        return notes
    return notes.marking_unrecheckable(entry for entry in entries if entry is not None)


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
    "KNOWLEDGE_CHECK_LINES",
    "KNOWLEDGE_CORRECTED_INFIX",
    "KNOWLEDGE_CORRECTION_INFIX",
    "KNOWLEDGE_FLAGS_UNAVAILABLE_NOTE",
    "KNOWLEDGE_FLAG_NOTE",
    "KNOWLEDGE_RECHECKING_LINE",
    "KNOWLEDGE_RECHECKING_NOTE",
    "KNOWLEDGE_REVIEW_PREFIX",
    "KNOWLEDGE_UNCHECKED_LINE",
    "KNOWLEDGE_UNCHECKED_NOTE",
    "KNOWLEDGE_UNRECHECKABLE_NOTE",
    "KNOWLEDGE_USE_NOTE_TEXTS",
    "KNOWLEDGE_WITHHELD_LINE",
    "KNOWLEDGE_WRONG_PREFIX",
    "KNOWLEDGE_WRONG_WITHHELD_SUFFIX",
    "MAX_KNOWLEDGE_WRONG_LINE_BYTES",
    "MAX_SHOWN_CORRECTION_TEXT_BYTES",
    "MAX_SHOWN_FLAGS_PER_REVISION",
    "MAX_SHOWN_FLAG_TEXT_BYTES",
    "MAX_SHOWN_FLAG_TITLE_BYTES",
    "NO_KNOWLEDGE_USE_NOTES",
    "KnowledgeUseNotes",
    "KnowledgeWrongNote",
    "current_knowledge_flag_store",
    "is_knowledge_check_line",
    "knowledge_flag_lines",
    "knowledge_flags_scope",
    "knowledge_use_notes",
    "read_unrecheckable",
]
