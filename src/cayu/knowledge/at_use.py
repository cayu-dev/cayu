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
``wrong="withhold"`` the revision is listed without its text until the flag is settled.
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
import logging
from collections.abc import Callable, Iterable, Iterator, Mapping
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
from cayu.knowledge.checks import (
    DEFAULT_KNOWLEDGE_CHECK_FLAG_TITLE,
    MAX_KNOWLEDGE_CHECKS_PER_USE,
    KnowledgeAtUseVerdicts,
    KnowledgeCheckBinding,
    check_knowledge_at_use,
    current_knowledge_checks,
)
from cayu.knowledge.corrections import (
    knowledge_correction_applied,
    knowledge_correction_audience,
    pending_knowledge_correction,
)
from cayu.knowledge.flags import (
    KnowledgeFlag,
    StoreFlags,
    current_knowledge_flags,
    knowledge_evidence_shown,
    knowledge_flag_audience,
    knowledge_flag_for_reader,
)
from cayu.knowledge.records import KnowledgeEntry, KnowledgeRevisionRef, KnowledgeStatus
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
    shown: dict[KnowledgeRevisionRef, list[KnowledgeFlag]] = {}
    unavailable = False
    if not showing:
        pass
    elif flags is None:
        shown = {ref: list(raised) for ref, raised in verdicts.flags.items()}
    else:
        found: dict[KnowledgeRevisionRef, list[KnowledgeFlag]] | None
        if flags is binding.notices:
            # The checks already read the flags on these revisions from this store, under
            # their deadline; a failed read is not tried twice.
            found = (
                None
                if verdicts.existing is None
                else {
                    ref: [flag for flag in listed if flag.status == "open"]
                    for ref, listed in verdicts.existing.items()
                }
            )
        else:
            assert own_read is not None
            found = await own_read
        unavailable = found is None
        shown = {ref: list(listed) for ref, listed in (found or {}).items()}
        if flags is not binding.notices and verdicts.existing is not None:
            # The display store is another one: the open flags the checks raised in
            # theirs are shown too, so a check's verdict never depends on which store a
            # tool reads.
            owned = binding.checks.reasons | {RECHECK_CANNOT_TELL_REASON}
            for ref, listed in verdicts.existing.items():
                current = shown.setdefault(ref, [])
                known = {flag.reason for flag in current}
                current += [
                    flag
                    for flag in listed
                    if flag.status == "open" and flag.reason in owned and flag.reason not in known
                ]
        for ref, raised in verdicts.flags.items():
            listed = shown.setdefault(ref, [])
            known = {flag.reason for flag in listed}
            listed += [flag for flag in raised if flag.reason not in known]
    display = binding.checks.unchecked
    unchecked = frozenset(verdicts.unchecked)
    reader = _ReaderScope(reader_scope, knowledge, timeout_seconds)
    wrong = await _wrong_notes(binding, verdicts, knowledge, timeout_seconds, wanted, reader)
    notes = KnowledgeUseNotes(
        flags=MappingProxyType(
            await _for_reader(_shown(shown), reader, binding.checks.agent_reasons())
        ),
        flags_unavailable=unavailable,
        unchecked=unchecked if display == "mark" else frozenset(),
        # Shown while its check runs on; "silent" says nothing about what isn't judged yet.
        rechecking=frozenset(verdicts.rechecking) if display == "mark" else frozenset(),
        withheld=(unchecked if display == "withhold" else frozenset()) | frozenset(wrong),
        wrong=MappingProxyType(wrong),
    )
    asked = [verdicts.existing or {}, verdicts.asked]
    return await _awaiting(
        notes,
        binding,
        [*asked, await _asked_since(binding, verdicts, asked, timeout_seconds)],
        knowledge,
        timeout_seconds,
    )


async def _asked_since(
    binding: KnowledgeCheckBinding,
    verdicts: KnowledgeAtUseVerdicts,
    asked: Iterable[Mapping[KnowledgeRevisionRef, Iterable[KnowledgeFlag]]],
    timeout_seconds: float,
) -> Mapping[KnowledgeRevisionRef, Iterable[KnowledgeFlag]]:
    """With ``ask_wait``, the flags read again, once the checks are done, on the revisions
    no check judged in this use and not known to be asked about: another use may have
    asked since this one read its flags (and held the recheck it would have run here).
    A revision this use judged is shown on its judgement."""

    if binding.checks.ask_wait is None or binding.notices is None:
        return {}
    known = {ref for source in asked for ref, listed in source.items() if _asking(listed)}
    unsure = [ref for ref in verdicts.unchecked if ref not in known]
    if not unsure:
        return {}
    return await _open_flags(binding.notices, unsure, timeout_seconds) or {}


def _asking(flags: Iterable[KnowledgeFlag]) -> bool:
    return any(f.reason == RECHECK_CANNOT_TELL_REASON and f.status == "open" for f in flags)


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

        async def verify(ref: KnowledgeRevisionRef) -> bool:
            async with limit:
                return reviewable(await knowledge.get_entry(ref.entry_id), ref)

        try:
            async with asyncio.timeout(timeout_seconds):
                valid = await asyncio.gather(*(verify(ref) for ref in awaiting))
        except Exception as error:
            _LOG.warning("Could not verify current knowledge for review: %s", type(error).__name__)
            return replace(notes, withheld=notes.withheld | frozenset(awaiting))
        awaiting = {ref: awaiting[ref] for ref, ok in zip(awaiting, valid, strict=True) if ok}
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


async def _wrong_notes(
    binding: KnowledgeCheckBinding,
    verdicts: KnowledgeAtUseVerdicts,
    knowledge: Any,
    timeout_seconds: float,
    wanted: list[KnowledgeRevisionRef],
    reader: _ReaderScope,
) -> dict[KnowledgeRevisionRef, KnowledgeWrongNote]:
    """The revisions withheld because a check found them wrong, and what stands in for
    their text.

    A revision a check's correction replaced without review is withheld whatever the
    setting, with the entry's current text in its place, while that correction is the
    entry's current revision: read from the entry's own record (the corrected revision
    says which revision it corrected), so it holds after the old revision's flag is
    settled, for a read of that older revision or a recall frozen before the correction.
    The current revision the checks read is used; the others are read again.

    Otherwise, by the open flags a registered check raised, whether or not flags are
    shown: with ``wrong="withhold"`` every such revision is withheld; otherwise only one
    with a correction waiting for review, the correction shown in its place.

    Reads are in the reader's scope, at most ``MAX_KNOWLEDGE_CHECKS_PER_USE`` of each kind,
    together within ``timeout_seconds``. A failed or slow read withholds nothing: the
    revision shows with its flag, as without a correction.
    """

    owned = binding.checks.reasons
    found: dict[KnowledgeRevisionRef, dict[str, KnowledgeFlag]] = {}
    for source in (verdicts.existing or {}, verdicts.flags):
        for ref, listed in source.items():
            for flag in listed:
                if flag.status == "open" and flag.reason in owned:
                    found.setdefault(ref, {}).setdefault(flag.reason, flag)
    pairs = (
        []
        if binding.checks.wrong == "withhold"
        else [(ref, flags[reason]) for ref, flags in found.items() for reason in sorted(flags)]
    )[:MAX_KNOWLEDGE_CHECKS_PER_USE]
    looked_at = wanted[:MAX_KNOWLEDGE_CHECKS_PER_USE]
    limit = asyncio.Semaphore(binding.checks.max_concurrency)

    async def proposed(ref: KnowledgeRevisionRef, flag: KnowledgeFlag) -> Any:
        async with limit:
            return await pending_knowledge_correction(knowledge, ref, flag.reason)

    async def now_current(ref: KnowledgeRevisionRef) -> Any:
        if ref in verdicts.current:
            return verdicts.current[ref]
        async with limit:
            return await knowledge.get_entry(ref.entry_id)

    try:
        async with asyncio.timeout(timeout_seconds):
            read = await asyncio.gather(
                *(now_current(ref) for ref in looked_at),
                *(proposed(ref, flag) for ref, flag in pairs),
                return_exceptions=True,
            )
    except TimeoutError:
        _LOG.warning("Knowledge corrections could not be read in time.")
        read = [None] * (len(looked_at) + len(pairs))
    for value in read:
        if isinstance(value, asyncio.CancelledError):
            raise value
    currents, proposals = read[: len(looked_at)], read[len(looked_at) :]
    notes: dict[KnowledgeRevisionRef, KnowledgeWrongNote] = {}
    for ref, entry in zip(looked_at, currents, strict=True):
        if not isinstance(entry, KnowledgeEntry) or entry.status is not KnowledgeStatus.ACTIVE:
            continue
        applied = knowledge_correction_applied(entry)
        if applied is None or applied.corrected != ref:
            continue
        flags = found.get(ref, {})
        title = applied.title or (flags[applied.reason].title if applied.reason in flags else None)
        notes[ref] = KnowledgeWrongNote(
            title=title or DEFAULT_KNOWLEDGE_CHECK_FLAG_TITLE,
            correction=entry.text,
            corrected_revision=entry.revision,
        )
    if binding.checks.wrong == "withhold":
        for ref, flags in found.items():
            notes.setdefault(ref, KnowledgeWrongNote(title=flags[min(flags)].title))
        return notes
    for (ref, flag), proposal in zip(pairs, proposals, strict=True):
        if isinstance(proposal, BaseException):
            _LOG.warning(
                "A proposed correction of %s@%d could not be read: %s",
                ref.entry_id,
                ref.revision,
                type(proposal).__name__,
            )
            continue
        if proposal is None or ref in notes:
            continue
        # Its own record says who its text is for, not the flag's (written by later runs).
        audience = knowledge_correction_audience(proposal)
        if audience is not None and not knowledge_evidence_shown(
            audience, await reader.get(), agent_owned=False
        ):
            notes[ref] = KnowledgeWrongNote(title=flag.title)
            continue
        notes[ref] = KnowledgeWrongNote(
            title=flag.title,
            correction=proposal.text,
            proposal_id=proposal.id,
            proposal_revision=proposal.revision,
        )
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
