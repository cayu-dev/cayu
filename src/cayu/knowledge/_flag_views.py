"""Knowledge flags as a person reviews them: each flag beside where its entry stands now.

A flag (``cayu.knowledge.flags``) names one exact revision. Whether it still needs a person
depends on the entry as well as on the flag's notice: once the entry was edited or archived,
the flag is about a revision that is no longer current, and it reads as settled here at once,
even while its notice waits for whoever raised it to resolve it. Reading never writes, so
each producer still resolves only the flags of its own reason codes.

The server's flag routes (``cayu.server._knowledge_flags``) and ``cayu knowledge flags`` on a
local store both build their answers here, so they answer in one shape.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

from cayu.knowledge.corrections import (
    KNOWLEDGE_CORRECTION_APPLIED_ANNOTATION,
    find_knowledge_correction,
    knowledge_correction_applied,
    knowledge_correction_id,
    knowledge_correction_target,
)
from cayu.knowledge.flags import KnowledgeFlag, list_knowledge_flags
from cayu.knowledge.records import KnowledgeEntry, KnowledgeStatus, KnowledgeValidity
from cayu.notices import NoticeStatus, NoticeStore
from cayu.sessions._inbox_item_ids import inbox_notice_item_id

if TYPE_CHECKING:
    from cayu.knowledge.checks import KnowledgeChecks

KnowledgeFlagState = Literal["open", "confirmed", "edited", "archived", "removed", "resolved"]
#: ``open`` needs a person. ``confirmed``: a person said the revision is still correct.
#: ``edited`` and ``archived``: the entry moved past the flagged revision. ``removed``: the
#: entry is gone. ``resolved``: whoever raised the flag resolved it.
KNOWLEDGE_FLAG_STATES: tuple[KnowledgeFlagState, ...] = (
    "open",
    "confirmed",
    "edited",
    "archived",
    "removed",
    "resolved",
)
#: The reason of the acknowledged flag a person's plain confirmation leaves on a revision
#: (``cayu.knowledge._flag_settlement``). It remembers the confirmation and asks no one
#: anything, so the views here leave it out.
PERSON_CONFIRMED_REASON = "person_confirmed"
#: The reason ``valid_until_check`` flags for, unless an application gives it another.
VALID_UNTIL_PASSED_REASON = "valid_until_passed"
#: Most flags one review read takes in; past it the answer says it is incomplete.
MAX_REVIEWED_KNOWLEDGE_FLAGS = 5000
#: Most flags one listing returns.
MAX_LISTED_KNOWLEDGE_FLAGS = 500
#: Most UTF-8 bytes of one revision's text a flag's detail carries, after redaction.
FLAG_REVISION_TEXT_MAX_BYTES = 32_000

#: What a server answers (404) when the application has no notice store. Plain words: a
#: client drops a detail that looks like ``key=value``, since it may be a secret.
NO_KNOWLEDGE_FLAGS = "This application keeps no knowledge flags: it has no notice store."
#: Loads an entry's current revision (``None`` as the revision) or one exact revision.
#: Returns ``None`` when there is no such entry or revision, and raises ``PermissionError``
#: when the reader may not see it; its flags are then left out.
EntryLoader = Callable[[str, int | None], Awaitable[KnowledgeEntry | None]]
Redact = Callable[[Any], Any]


def _same(value: Any) -> Any:
    return value


def knowledge_flag_state(flag: KnowledgeFlag, entry: KnowledgeEntry | None) -> KnowledgeFlagState:
    """Where ``flag`` stands, given its entry's current revision (``None`` when gone)."""

    if flag.notice.status == "resolved":
        return "resolved"
    if entry is None:
        return "removed"
    if entry.status is KnowledgeStatus.ARCHIVED:
        return "archived"
    if entry.revision != flag.ref.revision:
        return "edited"
    if flag.notice.status == "acknowledged":
        return "confirmed"
    return "open"


def _time(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat()


# The line a contradiction's evidence adds at the end of a flag's text
# (``KnowledgeFlagFinding.flag_text``). Evidence text is one line, and its source is a name.
_EVIDENCE_LINE = "Contradicted by "


def knowledge_flag_evidence(text: str | None) -> dict[str, str] | None:
    """The outside evidence a flag's text ends with, as ``source`` and ``summary``, or
    ``None`` when the text ends with none. The source is read up to the first ``": "``."""

    if not text:
        return None
    last = text.rsplit("\n", 1)[-1]
    if not last.startswith(_EVIDENCE_LINE):
        return None
    source, _, summary = last[len(_EVIDENCE_LINE) :].partition(": ")
    if not source or not summary:
        return None
    return {"source": source, "summary": summary}


def knowledge_flag_check(checks: KnowledgeChecks | None, reason: str) -> dict[str, Any] | None:
    """The registered check that owns ``reason``, and so raises flags for it, or ``None``."""

    check = None if checks is None else checks.check_for_reason(reason)
    if check is None:
        return None
    return {"id": check.id, "title": check.title, "version": check.version}


def knowledge_check_standing(
    checks: KnowledgeChecks | None, entry: KnowledgeEntry, validity: KnowledgeValidity
) -> dict[str, Any]:
    """Which registered checks judge ``entry``'s revision, and whether the registry exempts
    it, as the registry itself decides (``is_exempt``, ``KnowledgeCheck.applies_to``).

    ``exempt`` is true when no check runs on it on any trigger; ``exempt_at_use`` when the
    registry spares it only at use. ``applying`` lists each check whose own filters take
    the revision, with the triggers they take it on: a check's ``applies`` can read the
    trigger. At use is left out where the registry never runs the check there: its
    ``at_use`` is off, or the check is an agent's recheck not turned on at use. The
    registry has no switch for the scheduled pass or the change trigger: they run where the
    application runs them.
    ``undecided`` lists those whose ``applies`` failed, which the runner treats as
    applying. Neither list reads the exemption, so they say what would apply without it.
    """

    from typing import get_args

    from cayu.knowledge.checks import KnowledgeCheckSubject, KnowledgeCheckTrigger, _runs_at_use

    if checks is None:
        return {
            "registered": 0,
            "exempt": False,
            "exempt_at_use": False,
            "applying": [],
            "undecided": [],
        }
    exempt = checks.is_exempt(entry)
    applying: list[dict[str, Any]] = []
    undecided: list[dict[str, Any]] = []
    checked_at = checks.now()
    for check in checks.checks:
        triggers: list[str] = []
        failed = False
        for trigger in get_args(KnowledgeCheckTrigger):
            if trigger == "at_use" and not (checks.at_use and _runs_at_use(check)):
                continue
            subject = KnowledgeCheckSubject(
                entry=entry, validity=validity, trigger=trigger, checked_at=checked_at
            )
            verdict = check.applies_to(subject)
            if verdict is None:
                failed = True
            elif verdict:
                triggers.append(trigger)
        named = {"id": check.id, "title": check.title, "version": check.version}
        if failed:
            undecided.append(named)
        elif triggers:
            applying.append({**named, "triggers": triggers})
    return {
        "registered": len(checks.checks),
        "exempt": exempt,
        "exempt_at_use": not exempt and checks.is_exempt(entry, "at_use"),
        "applying": applying,
        "undecided": undecided,
    }


def knowledge_flag_row(
    flag: KnowledgeFlag,
    entry: KnowledgeEntry | None,
    *,
    redact: Redact = _same,
    checks: KnowledgeChecks | None = None,
) -> dict[str, Any]:
    """One flag in the shape ``GET /api/knowledge/flags`` lists it. With ``checks``, a
    flag whose reason a registered check owns names that check."""

    notice = flag.notice
    state = knowledge_flag_state(flag, entry)
    evidence = knowledge_flag_evidence(notice.text)
    return {
        "entry_id": flag.ref.entry_id,
        "revision": flag.ref.revision,
        "reason": flag.reason,
        "check": knowledge_flag_check(checks, flag.reason),
        "title": redact(notice.title),
        "text": None if notice.text is None else redact(notice.text),
        "evidence": None if evidence is None else redact(evidence),
        "severity": notice.severity,
        "status": notice.status,
        "state": state,
        "settled": state != "open",
        "confirmed": notice.status == "acknowledged",
        "occurrence": notice.occurrence,
        "inbox_item": inbox_notice_item_id(notice.key, notice.occurrence),
        "raised_at": _time(notice.raised_at),
        "updated_at": _time(notice.updated_at),
        "confirmed_by": notice.acknowledged_by,
        "confirmed_reason": (
            None if notice.acknowledged_reason is None else redact(notice.acknowledged_reason)
        ),
        "confirmed_at": _time(notice.acknowledged_at),
        "resolved_at": _time(notice.resolved_at),
        "current_revision": None if entry is None else entry.revision,
        "entry_status": None if entry is None else entry.status.value,
        "namespace": None if entry is None else entry.namespace,
        "entry_title": None if entry is None or entry.title is None else redact(entry.title),
    }


async def _visible_flags(
    notices: NoticeStore,
    load: EntryLoader,
    *,
    entry_ids: list[str] | None,
    statuses: tuple[NoticeStatus, ...],
) -> tuple[list[tuple[KnowledgeFlag, KnowledgeEntry | None]], bool]:
    """The flags in ``statuses`` the reader may see, each with its entry's current revision,
    and whether more were left unread."""

    flags = [
        flag
        for flag in await list_knowledge_flags(notices, entry_ids=entry_ids, statuses=statuses)
        if flag.reason != PERSON_CONFIRMED_REASON
    ]
    truncated = len(flags) > MAX_REVIEWED_KNOWLEDGE_FLAGS
    entries: dict[str, tuple[bool, KnowledgeEntry | None]] = {}
    visible: list[tuple[KnowledgeFlag, KnowledgeEntry | None]] = []
    for flag in flags[:MAX_REVIEWED_KNOWLEDGE_FLAGS]:
        entry_id = flag.ref.entry_id
        if entry_id not in entries:
            try:
                entries[entry_id] = (True, await load(entry_id, None))
            except PermissionError:
                entries[entry_id] = (False, None)
        shown, entry = entries[entry_id]
        if shown:
            visible.append((flag, entry))
    return visible, truncated


def _listed_states(include_confirmed: bool, include_settled: bool) -> frozenset[KnowledgeFlagState]:
    if include_settled:
        return frozenset(KNOWLEDGE_FLAG_STATES)
    return frozenset({"open", "confirmed"} if include_confirmed else {"open"})


async def list_reviewed_knowledge_flags(
    notices: NoticeStore,
    load: EntryLoader,
    *,
    entry_ids: Collection[str] | None = None,
    reasons: Collection[str] | None = None,
    namespace: str | None = None,
    include_confirmed: bool = False,
    include_settled: bool = False,
    limit: int = 100,
    redact: Redact = _same,
    checks: KnowledgeChecks | None = None,
) -> dict[str, Any]:
    """Flags that still need a person, oldest first: ``{"flags": [...], "truncated": bool}``.

    ``include_confirmed`` adds the flags people confirmed; ``include_settled`` adds every
    settled flag (confirmed, about an edited, archived or removed entry, or resolved).
    """

    if not 1 <= limit <= MAX_LISTED_KNOWLEDGE_FLAGS:
        raise ValueError(f"limit must be between 1 and {MAX_LISTED_KNOWLEDGE_FLAGS}.")
    statuses: tuple[NoticeStatus, ...] = ("open",)
    if include_confirmed or include_settled:
        statuses += ("acknowledged",)
    if include_settled:
        statuses += ("resolved",)
    wanted = _listed_states(include_confirmed, include_settled)
    reason_set = None if not reasons else frozenset(reasons)
    pairs, truncated = await _visible_flags(
        notices,
        load,
        entry_ids=None if not entry_ids else list(dict.fromkeys(entry_ids)),
        statuses=statuses,
    )
    rows = []
    for flag, entry in pairs:
        if reason_set is not None and flag.reason not in reason_set:
            continue
        if namespace is not None and (entry is None or entry.namespace != namespace):
            continue
        if knowledge_flag_state(flag, entry) not in wanted:
            continue
        rows.append(knowledge_flag_row(flag, entry, redact=redact, checks=checks))
    rows.sort(key=lambda row: (row["raised_at"], row["entry_id"], row["revision"], row["reason"]))
    return {"flags": rows[:limit], "truncated": truncated or len(rows) > limit}


async def summarize_knowledge_flags(
    notices: NoticeStore,
    load: EntryLoader,
    *,
    namespace: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """How many flags need a person and how long the oldest has waited, in one read.

    ``settled_unresolved`` counts flags settled by an edit, an archive or a removal whose
    notice still waits for whoever raised it to resolve it.
    """

    pairs, truncated = await _visible_flags(
        notices, load, entry_ids=None, statuses=("open", "acknowledged")
    )
    counts = dict.fromkeys(("open", "confirmed", "settled_unresolved"), 0)
    oldest: datetime | None = None
    for flag, entry in pairs:
        if namespace is not None and (entry is None or entry.namespace != namespace):
            continue
        state = knowledge_flag_state(flag, entry)
        if state == "open":
            counts["open"] += 1
            raised = flag.notice.raised_at
            oldest = raised if oldest is None or raised < oldest else oldest
        elif state == "confirmed":
            counts["confirmed"] += 1
        else:
            counts["settled_unresolved"] += 1
    at = now or datetime.now(UTC)
    return {
        **counts,
        "oldest_open_raised_at": _time(oldest),
        "oldest_open_age_seconds": (
            None if oldest is None else max(0, int((at - oldest).total_seconds()))
        ),
        "complete": not truncated,
    }


def _bounded_text(text: str, redact: Redact) -> tuple[str, bool]:
    from cayu.knowledge._retrieval_results import _truncate_text_to_bytes

    # Redact the whole text before the bound can cut a secret in two.
    redacted = redact(text)
    bounded = _truncate_text_to_bytes(redacted, FLAG_REVISION_TEXT_MAX_BYTES)
    return bounded, bounded != redacted


def _revision_view(
    revision: int,
    entry: KnowledgeEntry | None,
    current: int | None,
    redact: Redact,
    *,
    withheld: bool = False,
) -> dict[str, Any]:
    view: dict[str, Any] = {
        "revision": revision,
        "current": revision == current,
        "available": entry is not None,
        "status": None if entry is None else entry.status.value,
        "title": None if entry is None or entry.title is None else redact(entry.title),
        "text": None,
        "text_truncated": False,
        "text_withheld": withheld,
    }
    # An archived revision only retires the one before it, whose text it repeats; it is
    # shown as archived without its text.
    if entry is not None and entry.status is not KnowledgeStatus.ARCHIVED:
        view["text"], view["text_truncated"] = _bounded_text(entry.text, redact)
    return view


def _correction_state(proposal: KnowledgeEntry) -> str | None:
    """``pending`` while it waits; ``kept`` once kept (applied to its entry, or kept and
    being applied); ``dropped`` when archived any other way."""

    if proposal.status is KnowledgeStatus.PENDING:
        return "pending"
    if proposal.status is KnowledgeStatus.ACTIVE:
        return "kept"
    if proposal.status is not KnowledgeStatus.ARCHIVED:
        return None
    from cayu.storage._knowledge_rejection import ARCHIVE_METADATA_KEY

    archive = proposal.metadata.get(ARCHIVE_METADATA_KEY)
    annotations = archive.get("annotations") if isinstance(archive, dict) else None
    applied = isinstance(annotations, dict) and isinstance(
        annotations.get(KNOWLEDGE_CORRECTION_APPLIED_ANNOTATION), str
    )
    return "kept" if applied else "dropped"


async def _proposed_correction(
    load: EntryLoader, flag: KnowledgeFlag, flagged: KnowledgeEntry | None
) -> dict[str, Any] | None:
    """The correction a check proposed for the flagged revision, if the reader can see one:
    its entry id, to review it by, and whether it waits (``pending``), was ``kept`` or was
    ``dropped``. A correction a check published without review is ``applied``, with the
    revision it became and the check that wrote it. ``flagged`` is the flagged revision when
    it was read: then a correction of an earlier entry with its ID isn't taken for its own.
    Without it, what the next revision says of itself comes before a proposal."""

    async def read(entry_id: str) -> KnowledgeEntry | None:
        try:
            return await load(entry_id, None)
        except PermissionError:
            # Hidden or none: a loader may say either way.
            return None

    if flagged is None:
        if (applied := await _applied_correction(load, flag)) is not None:
            return applied
        proposal = await read(knowledge_correction_id(flag.ref, flag.reason))
    else:
        _, proposal = await find_knowledge_correction(read, flagged, flag.reason)
    if proposal is None:
        return await _applied_correction(load, flag)
    if knowledge_correction_target(proposal) != (flag.ref, flag.reason):
        return None
    state = _correction_state(proposal)
    return None if state is None else {"entry_id": proposal.id, "state": state}


async def _applied_correction(load: EntryLoader, flag: KnowledgeFlag) -> dict[str, Any] | None:
    try:
        successor = await load(flag.ref.entry_id, flag.ref.revision + 1)
    except PermissionError:
        return None
    applied = None if successor is None else knowledge_correction_applied(successor)
    if applied is None or (applied.corrected, applied.reason) != (flag.ref, flag.reason):
        return None
    assert successor is not None
    return {
        "entry_id": None,
        "state": "applied",
        "revision": successor.revision,
        "check_id": applied.check_id,
    }


async def knowledge_flag_detail(
    notices: NoticeStore,
    load: EntryLoader,
    entry_id: str,
    *,
    revision: int | None = None,
    reasons: Collection[str] | None = None,
    redact: Redact = _same,
    past_text: bool = True,
    checks: KnowledgeChecks | None = None,
) -> dict[str, Any] | None:
    """Every flag on one entry, settled ones too, with the text of each flagged revision
    beside the current one's; ``None`` when the entry and its flags are both unknown. Each
    flag names the correction a check proposed for it (``correction``), when the reader
    can see one.

    With ``past_text=False`` the text of revisions other than the current one is left out
    (``text_withheld``), and those revisions aren't read: for a reader who may see only
    what search finds now. Raises ``PermissionError`` when the reader may not see the entry.
    """

    current = await load(entry_id, None)
    flags = await list_knowledge_flags(
        notices, entry_ids=[entry_id], statuses=("open", "acknowledged", "resolved")
    )
    flags = [
        flag
        for flag in flags
        if (revision is None or flag.ref.revision == revision)
        and (not reasons or flag.reason in reasons)
        and flag.reason != PERSON_CONFIRMED_REASON
    ]
    if current is None and not flags:
        return None
    current_revision = None if current is None else current.revision
    revisions = sorted(
        {flag.ref.revision for flag in flags}
        | (set() if current_revision is None else {current_revision})
    )
    views = []
    read = {} if current is None else {current.revision: current}
    for number in revisions:
        if number == current_revision:
            views.append(_revision_view(number, current, current_revision, redact))
            continue
        if not past_text:
            views.append(_revision_view(number, None, current_revision, redact, withheld=True))
            continue
        try:
            found = await load(entry_id, number)
        except PermissionError:
            found = None
        if found is not None:
            read[number] = found
        views.append(_revision_view(number, found, current_revision, redact))
    rows = [
        {
            **knowledge_flag_row(flag, current, redact=redact, checks=checks),
            "correction": await _proposed_correction(load, flag, read.get(flag.ref.revision)),
        }
        for flag in flags
    ]
    rows.sort(key=lambda row: (row["raised_at"], row["revision"], row["reason"]))
    return {
        "entry_id": entry_id,
        "current_revision": current_revision,
        "entry_status": None if current is None else current.status.value,
        "namespace": None if current is None else current.namespace,
        "entry_title": None if current is None or current.title is None else redact(current.title),
        "flags": rows,
        "revisions": views,
    }


__all__ = [
    "FLAG_REVISION_TEXT_MAX_BYTES",
    "KNOWLEDGE_FLAG_STATES",
    "MAX_LISTED_KNOWLEDGE_FLAGS",
    "MAX_REVIEWED_KNOWLEDGE_FLAGS",
    "NO_KNOWLEDGE_FLAGS",
    "PERSON_CONFIRMED_REASON",
    "VALID_UNTIL_PASSED_REASON",
    "EntryLoader",
    "KnowledgeFlagState",
    "knowledge_flag_check",
    "knowledge_flag_detail",
    "knowledge_flag_evidence",
    "knowledge_flag_row",
    "knowledge_flag_state",
    "list_reviewed_knowledge_flags",
    "summarize_knowledge_flags",
]
