"""What stands in for a revision at use, wherever it is in the result: a published correction,
else one that waits for review. Checks run on every revision in the result, and only
what a deadline or failed read missed counts as not checked."""

from __future__ import annotations

import asyncio
import collections
import inspect
from datetime import timedelta
from typing import Any, ClassVar

import pytest
from tests.core.test_knowledge_direct_corrections import (
    _EVIDENCE,
    _NEW,
    _NOW,
    _PRIVILEGED,
    CHECK,
    REASON,
    TITLE,
    Renamed,
    _fixed,
    _keep,
)

from cayu.knowledge import at_use as at_use_module
from cayu.knowledge import checks as checks_module
from cayu.knowledge._flag_settlement import revise_knowledge_entry
from cayu.knowledge.at_use import KNOWLEDGE_UNCHECKED_LINE, knowledge_use_notes
from cayu.knowledge.checks import (
    EVERY_USE,
    RECHECK_CANNOT_TELL_REASON,
    KnowledgeCheck,
    KnowledgeCheckBinding,
    KnowledgeChecks,
    KnowledgeCheckVerdict,
    scoped_knowledge_reader,
)
from cayu.knowledge.corrections import knowledge_correction_applied, knowledge_correction_id
from cayu.knowledge.flags import list_knowledge_flags, raise_knowledge_flag
from cayu.knowledge.records import KnowledgeRevisionRef, KnowledgeStatus
from cayu.notices import InMemoryNoticeStore
from cayu.storage.knowledge_review import KnowledgeReviewWorkflow
from cayu.storage.memory import InMemoryKnowledgeStore

pytestmark = pytest.mark.anyio

# An open flag without a correction; a published correction whose flag is settled; a
# correction that waits for review; nothing.
_KINDS = ("flagged", "corrected", "waiting", "plain")
# Two checks find one revision wrong in the same pass: one publishes its correction, the
# other's is proposed.
_BOTH = "both"
_OTHER_CHECK, _OTHER_REASON = "function-places", "function_moved"
_UNREVIEWED = "Refunds are computed elsewhere."
_BOUND = 100


class _ByKind(Renamed):
    """Finds an entry wrong as the kind in its id says, with a correction or without."""

    async def __call__(self, subject: Any) -> KnowledgeCheckVerdict:
        verdict = await super().__call__(subject)
        if subject.entry.id.startswith("plain"):
            return KnowledgeCheckVerdict.still_correct()
        if subject.entry.id.startswith("flagged"):
            return KnowledgeCheckVerdict.wrong(REASON, verdict.evidence, title=TITLE)
        return verdict


class _Moved(Renamed):
    """The other check: it finds only the entries of the kind ``both`` wrong."""

    async def __call__(self, subject: Any) -> KnowledgeCheckVerdict:
        if not subject.entry.id.startswith(_BOTH) or subject.entry.revision > 1:
            return KnowledgeCheckVerdict.still_correct()
        return KnowledgeCheckVerdict.wrong(
            _OTHER_REASON, _EVIDENCE, title="Moved", correction=_fixed(text=_UNREVIEWED)
        )


def _checks(*, other_first: bool = True, **options: Any) -> KnowledgeChecks:
    # Time is no reason to leave one out here.
    checks = [
        KnowledgeCheck(
            id=_OTHER_CHECK,
            reasons=frozenset({_OTHER_REASON}),
            run=_Moved(),
            timeout_seconds=60,
            review_corrections=True,
        ),
        KnowledgeCheck(id=CHECK, reasons=frozenset({REASON}), run=_ByKind(), timeout_seconds=60),
    ]
    if not other_first:
        checks.reverse()
    return KnowledgeChecks(checks, clock=lambda: _NOW, deadline_seconds=60, **options)


async def _notes(store: Any, notices: Any, refs: Any, *, show_flags: bool = True, **options: Any):
    return await knowledge_use_notes(
        refs,
        flags=notices if show_flags else None,
        knowledge=scoped_knowledge_reader(store, _PRIVILEGED),
        session_id=None,
        timeout_seconds=60,
        checks=KnowledgeCheckBinding(_checks(**options), notices=notices, show_flags=show_flags),
    )


async def _recalled(
    kinds: list[str], *, other_first: bool = True, store: Any = None
) -> tuple[Any, Any, list[KnowledgeRevisionRef]]:
    """A store with one entry per kind, in this order, and the notices that hold only the
    flags still open."""

    store, notices = store or InMemoryKnowledgeStore(), InMemoryNoticeStore()
    refs = [
        KnowledgeRevisionRef(entry_id=f"{kind}-{number}", revision=1)
        for number, kind in enumerate(kinds)
    ]
    for ref in refs:
        await _keep(store, _PRIVILEGED, entry_id=ref.entry_id)
    corrected = [ref for ref in refs if ref.entry_id.startswith("corrected")]
    others = [ref for ref in refs if ref.entry_id.startswith(("flagged", "waiting"))]
    both = [ref for ref in refs if ref.entry_id.startswith(_BOTH)]
    if both:
        await _notes(store, notices, both, wrong="correct", other_first=other_first)
    for start in range(0, len(refs), _BOUND):
        # Its flags go to a store of their own, as if settled since.
        await _notes(
            store, InMemoryNoticeStore(), corrected[start : start + _BOUND], wrong="correct"
        )
        await _notes(store, notices, others[start : start + _BOUND])
    return store, notices, refs


async def _assert_said(
    kinds: list[str], *, show_flags: bool = True, other_first: bool = True
) -> None:
    store, notices, refs = await _recalled(kinds, other_first=other_first)
    # The two that run no check, and so write nothing, first.
    for at_use in (False, True):
        for unchecked in ("mark", "withhold"):
            notes = await _notes(
                store, notices, refs, at_use=at_use, unchecked=unchecked, show_flags=show_flags
            )
            said = notes.withheld if unchecked == "withhold" else notes.unchecked
            for place, (kind, ref) in enumerate(zip(kinds, refs, strict=True)):
                where = (place, kind, at_use, unchecked)
                note = notes.wrong.get(ref)
                if kind in ("flagged", "plain"):
                    assert note is None, where
                    # One found wrong is never shown as if it were fine: its flag says so,
                    # or it counts as not checked.
                    flag_says_so = show_flags and unchecked == "mark"
                    unvouched = kind == "flagged" and not flag_says_so
                    assert (ref in said) is unvouched, where
                    assert bool(notes.flags_for(ref)) is (kind == "flagged" and show_flags), where
                else:
                    assert note is not None and ref in notes.withheld, where
                    published = None if kind == "waiting" else 2
                    assert (note.correction, note.corrected_revision) == (_NEW, published), where


@pytest.mark.parametrize("shift", range(len(_KINDS)))
@pytest.mark.parametrize("size", [_BOUND, _BOUND + 1, 2 * _BOUND])
async def test_every_kind_in_every_position(size, shift) -> None:
    await _assert_said([_KINDS[(place + shift) % len(_KINDS)] for place in range(size)])


@pytest.mark.parametrize("last", _KINDS)
@pytest.mark.parametrize("before", _KINDS)
async def test_the_two_around_the_bound(before, last) -> None:
    await _assert_said(["plain"] * (_BOUND - 1) + [before, last])


@pytest.mark.parametrize("kind", _KINDS)
async def test_more_of_one_kind_than_the_bound_with_flags_hidden(kind) -> None:
    await _assert_said([kind] * 2 * _BOUND, show_flags=False)


@pytest.mark.parametrize("other_first", [True, False])
@pytest.mark.parametrize("place", [1, _BOUND, _BOUND + 1, 2 * _BOUND])
async def test_a_published_correction_beats_a_proposal(place, other_first) -> None:
    kinds = ["plain"] * 2 * _BOUND
    kinds[place - 1] = _BOTH
    store, notices, refs = await _recalled(kinds, other_first=other_first)
    ref = refs[place - 1]
    proposal = await store.get_entry(
        knowledge_correction_id(ref, _OTHER_REASON), access_scope=_PRIVILEGED
    )
    # The checks settle in their order until one publishes.
    assert (proposal is not None) is other_first
    if proposal is not None:
        assert (proposal.status, proposal.text) == (KnowledgeStatus.PENDING, _UNREVIEWED)
    assert {flag.reason for flag in await list_knowledge_flags(notices)} == {REASON, _OTHER_REASON}
    await _assert_said(kinds, other_first=other_first)


async def test_a_later_revision_of_any_kind_beats_a_proposal() -> None:
    store, notices, [ref] = await _recalled(["waiting"])
    before = await _notes(store, notices, [ref], at_use=False)
    assert before.wrong[ref].correction == _NEW
    await revise_knowledge_entry(
        scoped_knowledge_reader(store, _PRIVILEGED),
        await store.get_entry(ref.entry_id, access_scope=_PRIVILEGED),
        text="Refunds are computed by the refunds service.",
        expected_revision=1,
        by="person-two",
    )
    after = await _notes(store, notices, [ref], at_use=False)
    # As any revision that was edited since: its text, with the flag on it.
    assert ref not in after.wrong and after.flags_for(ref)


@pytest.mark.parametrize("every", [_KINDS, ["waiting"]], ids=["of every kind", "waiting"])
async def test_all_is_read_at_once_however_many_there_are(every) -> None:
    class Counting(InMemoryKnowledgeStore):
        reads: ClassVar[list[str]] = []

        async def get_entry(self, *args: Any, **kwargs: Any) -> Any:
            self.reads.append("one")
            return await super().get_entry(*args, **kwargs)

        async def get_entries(self, *args: Any, **kwargs: Any) -> Any:
            self.reads.append("all")
            return await super().get_entries(*args, **kwargs)

    kinds = [every[place % len(every)] for place in range(2 * _BOUND)]
    store, notices, refs = await _recalled(kinds, store=Counting())
    Counting.reads.clear()
    notes = await _notes(store, notices, refs, at_use=False)
    if every is _KINDS:
        assert len(notes.wrong) == _BOUND
        # A flagged entry without a correction under the usual id can have one under the id
        # that its digest names, and no check read the entry before. One read for all of them.
        assert Counting.reads == ["all", "all"]
    else:
        assert len(notes.wrong) == len(kinds)
        assert Counting.reads == ["all"]


# What another process does to an entry after the checks looked at it, and before what is
# shown for it is decided.
_CHANGES = (
    "nothing",
    "edited",
    "rejected",
    "flag closed",
    "confirmed",
    "archived",
    "deleted",
)


# Found right by its checks, with a flag for a person from before the use: a question a
# recheck asked, and a doubt someone noted.
_FOR_A_PERSON = {"plain asked": RECHECK_CANNOT_TELL_REASON, "plain doubted": "someone_doubts_it"}


async def _change(store: Any, notices: Any, ref: KnowledgeRevisionRef, change: str) -> None:
    current = await store.get_entry(ref.entry_id, access_scope=_PRIVILEGED)
    review = KnowledgeReviewWorkflow(store, access_scope=_PRIVILEGED)
    decided = {"reviewer_identity": "person-two", "reviewer_version": "1"}
    if change == "edited":
        await revise_knowledge_entry(
            scoped_knowledge_reader(store, _PRIVILEGED),
            current,
            text="Refunds are computed by the refunds service.",
            expected_revision=current.revision,
            by="person-two",
        )
    elif change == "rejected":
        for reason in (REASON, _OTHER_REASON):
            proposal = knowledge_correction_id(ref, reason)
            if await store.get_entry(proposal, access_scope=_PRIVILEGED) is not None:
                await review.reject(
                    proposal, expected_revision=1, operation_id=f"drop-{reason}", **decided
                )
    elif change == "flag closed":
        for flag in await list_knowledge_flags(notices):
            await notices.resolve_notice(flag.notice.key)
    elif change == "confirmed":
        for flag in await list_knowledge_flags(notices):
            await notices.acknowledge_notice(
                flag.notice.key, flag.notice.occurrence, by="person-two"
            )
    elif change == "archived":
        await review.archive_reviewed(
            ref.entry_id, expected_revision=current.revision, operation_id="archive", **decided
        )
    elif change == "deleted":
        await store.delete_entry(
            ref.entry_id,
            expected_revision=current.revision,
            access_scope=_PRIVILEGED,
            hard=True,
        )


async def _valid_stand_ins(store: Any, notices: Any, ref: KnowledgeRevisionRef) -> set[str]:
    """The texts that may stand in for ``ref`` as things are now, read from the stores."""

    current = await store.get_entry(ref.entry_id, access_scope=_PRIVILEGED)
    if current is not None and current.status is KnowledgeStatus.ACTIVE and current.revision > 1:
        applied = knowledge_correction_applied(current)
        return {current.text} if applied is not None and applied.corrected == ref else set()
    proposals = [
        await store.get_entry(knowledge_correction_id(ref, flag.reason), access_scope=_PRIVILEGED)
        for flag in await list_knowledge_flags(notices)
    ]
    return {found.text for found in proposals if found and found.status is KnowledgeStatus.PENDING}


@pytest.mark.parametrize("show_flags", [True, False])
@pytest.mark.parametrize("unchecked", ["silent", "mark", "withhold"])
@pytest.mark.parametrize("change", _CHANGES)
@pytest.mark.parametrize(
    "kind", [*_KINDS, _BOTH, "found wrong now", "proposed now", "corrected now", *_FOR_A_PERSON]
)
async def test_only_how_things_are_at_the_end_decides(
    monkeypatch, kind, change, unchecked, show_flags
) -> None:
    """For each entry: the checks judged exactly this revision and found it right, or what
    stands in for it is valid now, or it counts as not checked."""

    now = {"found wrong now": "flagged", "proposed now": "waiting", "corrected now": "waiting"}
    store, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    if kind in now:
        ref = KnowledgeRevisionRef(entry_id=f"{now[kind]}-0", revision=1)
        await _keep(store, _PRIVILEGED, entry_id=ref.entry_id)
    else:
        store, notices, [ref] = await _recalled([kind.split()[0]])
    if kind in _FOR_A_PERSON:
        await raise_knowledge_flag(notices, ref, _FOR_A_PERSON[kind], "For a person")
    # The use waits for the check of another entry, whatever it has to do for this one.
    other = KnowledgeRevisionRef(entry_id="plain-other", revision=1)
    await _keep(store, _PRIVILEGED, entry_id=other.entry_id)
    look, changed = at_use_module.check_knowledge_at_use, []

    async def then_change(*args: Any, **kwargs: Any) -> Any:
        found = await look(*args, **kwargs)
        await _change(store, notices, ref, change)
        changed.append(change)
        return found

    monkeypatch.setattr(at_use_module, "check_knowledge_at_use", then_change)
    notes = await _notes(
        store,
        notices,
        [ref, other],
        show_flags=show_flags,
        unchecked=unchecked,
        wrong="correct" if kind == "corrected now" else "propose",
    )
    assert changed == [change]
    valid = await _valid_stand_ins(store, notices, ref)
    note = notes.wrong.get(ref)
    assert (note is None) is (not valid)
    # A flag closed since is never shown.
    still = {flag.reason for flag in await list_knowledge_flags(notices) if flag.ref == ref}
    assert {flag.reason for flag in notes.flags_for(ref)} == (still if show_flags else set())
    if note is not None:
        assert note.correction in valid and ref in notes.withheld
    elif kind.startswith("plain"):
        assert not notes.check_lines(ref) and ref not in notes.withheld
    elif unchecked == "withhold":
        assert ref in notes.withheld
    elif unchecked == "mark":
        assert notes.check_lines(ref) == [KNOWLEDGE_UNCHECKED_LINE] or notes.flags_for(ref)
    else:
        assert not notes.check_lines(ref) and ref not in notes.withheld


@pytest.mark.parametrize("at_use", [True, False])
@pytest.mark.parametrize("kind", [*_KINDS, _BOTH])
async def test_only_what_was_read_before_stands_in_when_the_last_look_fails(
    monkeypatch, kind, at_use
) -> None:
    store, notices, [ref] = await _recalled([kind])

    async def fails(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("not now")

    monkeypatch.setattr(store, "get_entries", fails)
    # The use waits for the check of another entry, so what its checks read is out of date.
    other = KnowledgeRevisionRef(entry_id="plain-other", revision=1)
    await _keep(store, _PRIVILEGED, entry_id=other.entry_id)
    notes = await _notes(store, notices, [ref, other], at_use=at_use, unchecked="withhold")
    # The checks read the entry, and so a correction published on it. A waiting one, and with
    # checks off at use every entry, is only read in the last look.
    published = at_use and kind in ("corrected", _BOTH)
    assert (ref in notes.wrong) is published
    # The checks judged this one just now, and nothing they found needs a second look.
    assert (ref in notes.withheld) is not (kind == "plain" and at_use)


_LOOK = {"list_notices_with_prefixes": 1, "read_store_identity": 1}
_CHECKED = {"get_entry": 1, "read_confirmation": 1, "read_check_renewals": 1}


@pytest.mark.parametrize("ask_wait", [None, timedelta(hours=1)])
@pytest.mark.parametrize("kind", ["plain", "flagged"])
async def test_only_a_use_that_waited_for_a_check_reads_all_again(kind, ask_wait) -> None:
    """What each use reads from either store, for one entry."""

    store, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    ref = KnowledgeRevisionRef(entry_id=f"{kind}-0", revision=1)
    await _keep(store, _PRIVILEGED, entry_id=ref.entry_id)
    calls: collections.Counter[str] = collections.Counter()

    def count(target: Any, name: str) -> None:
        method = getattr(target, name)

        async def counted(*args: Any, **kwargs: Any) -> Any:
            calls[name] += 1
            return await method(*args, **kwargs)

        setattr(target, name, counted)

    for target in (store, notices):
        for name, _ in inspect.getmembers(type(target), inspect.iscoroutinefunction):
            if name.startswith(("get_", "read_", "list_")):
                count(target, name)
    ran = 0

    async def judge(subject: Any) -> KnowledgeCheckVerdict:
        nonlocal ran
        ran += 1
        if kind == "plain":
            return KnowledgeCheckVerdict.still_correct()
        return KnowledgeCheckVerdict.wrong(REASON, _EVIDENCE, title=TITLE)

    def checks(applies: bool) -> KnowledgeChecks:
        check = KnowledgeCheck(
            id=CHECK, reasons=frozenset({REASON}), run=judge, applies=lambda _: applies
        )
        asks = {} if ask_wait is None else {"ask_wait": ask_wait, "ask_on_cannot_tell": True}
        return KnowledgeChecks([check], clock=lambda: _NOW, deadline_seconds=60, **asks)

    async def use(registry: KnowledgeChecks) -> dict[str, int]:
        calls.clear()
        await knowledge_use_notes(
            [ref],
            flags=notices,
            knowledge=scoped_knowledge_reader(store, _PRIVILEGED),
            session_id="one",
            timeout_seconds=60,
            checks=KnowledgeCheckBinding(registry, notices=notices),
        )
        return dict(calls)

    # Nothing to check: what the checks read is all there is.
    assert await use(checks(False)) == {**_LOOK, **_CHECKED} and not ran
    registry = checks(True)
    waited = await use(registry)
    assert ran == 1 and waited["get_entries"] == 1
    # The flags once more, and not which store they are about.
    assert waited["list_notices_with_prefixes"] == 2
    # A verdict that stands: only a flagged entry is read again, with its correction.
    held = {**_LOOK, **_CHECKED} | ({"get_entries": 1} if kind == "flagged" else {})
    assert await use(registry) == held and ran == 1


async def test_max_knowledge_checks_per_use_constant_is_removed() -> None:
    assert not hasattr(checks_module, "MAX_KNOWLEDGE_CHECKS_PER_USE")


async def test_200_revisions_unchecked_only_on_deadline_or_read_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With 200 revisions, every revision is checked when time and reads succeed; only
    a failed store read or an expired deadline marks revisions as not checked."""

    total = 2 * _BOUND
    store, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    refs = [KnowledgeRevisionRef(entry_id=f"plain-{number}", revision=1) for number in range(total)]
    for ref in refs:
        await _keep(store, _PRIVILEGED, entry_id=ref.entry_id)

    # All 200 revisions are checked within the deadline.
    checked_ids: set[str] = set()

    async def record_ok(subject: Any) -> KnowledgeCheckVerdict:
        checked_ids.add(subject.entry.id)
        return KnowledgeCheckVerdict.still_correct()

    all_ok = KnowledgeChecks(
        [KnowledgeCheck(id="all-ok", reasons=frozenset({"changed"}), run=record_ok)],
        clock=lambda: _NOW,
        deadline_seconds=60,
    )
    notes = await knowledge_use_notes(
        refs,
        flags=notices,
        knowledge=scoped_knowledge_reader(store, _PRIVILEGED),
        session_id=None,
        timeout_seconds=60,
        checks=KnowledgeCheckBinding(all_ok, notices=notices),
    )
    assert notes.unchecked == frozenset()
    assert checked_ids == {ref.entry_id for ref in refs}

    # A single failed store read marks only that revision unchecked.
    broken = refs[150]
    original_get_entry = store.get_entry

    async def fail_one(entry_id: str, *args: Any, **kwargs: Any) -> Any:
        if entry_id == broken.entry_id:
            raise RuntimeError("store read failed")
        return await original_get_entry(entry_id, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(store, "get_entry", fail_one)
        one_fail_checks = KnowledgeChecks(
            [
                KnowledgeCheck(
                    id="one-fail",
                    reasons=frozenset({"changed"}),
                    run=record_ok,
                    fresh_for=EVERY_USE,
                )
            ],
            clock=lambda: _NOW,
            deadline_seconds=60,
        )
        failed_notes = await knowledge_use_notes(
            refs,
            flags=notices,
            knowledge=scoped_knowledge_reader(store, _PRIVILEGED),
            session_id="read-failure",
            timeout_seconds=60,
            checks=KnowledgeCheckBinding(one_fail_checks, notices=notices),
        )
    assert failed_notes.unchecked == frozenset({broken})

    # Revisions that miss the deadline are marked unchecked; revisions that finished are not.
    # Only 10 of 200 block while max_concurrency=16, leaving 6 slots free for the other 190.
    hold = asyncio.Event()
    finished: set[str] = set()

    async def block_tail(subject: Any) -> KnowledgeCheckVerdict:
        if int(subject.entry.id.removeprefix("plain-")) >= 190:
            await hold.wait()
        finished.add(subject.entry.id)
        return KnowledgeCheckVerdict.still_correct()

    deadline_checks = KnowledgeChecks(
        [
            KnowledgeCheck(
                id="deadline-tail",
                reasons=frozenset({"changed"}),
                run=block_tail,
                timeout_seconds=10.0,
                fresh_for=EVERY_USE,
            )
        ],
        clock=lambda: _NOW,
        deadline_seconds=3.0,
        max_concurrency=16,
    )
    try:
        timed_notes = await knowledge_use_notes(
            refs,
            flags=notices,
            knowledge=scoped_knowledge_reader(store, _PRIVILEGED),
            session_id="deadline-cut",
            timeout_seconds=60,
            checks=KnowledgeCheckBinding(deadline_checks, notices=notices),
        )
    finally:
        hold.set()
    assert finished == {ref.entry_id for ref in refs[:190]}
    assert timed_notes.unchecked == frozenset(refs[190:])
