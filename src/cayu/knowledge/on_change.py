"""Recheck the knowledge that rests on a source the application says changed.

Checks run at use and on a schedule (``cayu.knowledge.checks``); this is the third
trigger. The application knows when one of its sources changes (a webhook, an upload, a
watcher on a repository) and says so, naming the source as a basis item does, by kind and
reference::

    from cayu.knowledge.on_change import recheck_knowledge_on_change

    report = await recheck_knowledge_on_change(
        app.knowledge_checks,
        store,
        app,
        kind="price_list",
        reference="prices/2026-12",
        fingerprint=new_etag,
        access_scope=scope,
        deadline_seconds=30,
    )

Only current, active revisions whose basis names that kind and reference, within the
access scope (and ``namespace`` and ``labels``, when given), are looked at. Each runs
every registered check that applies to it, at once and whatever its freshness, since the
application has just said the source changed: still correct records a confirmation, wrong
raises a flag on that revision, and can't tell is counted. With ``fingerprint``, a
revision whose recorded fingerprint for that item already equals it is current and isn't
checked, and a confirmation records it. With no check registered nothing is read.

It takes the scheduled share of the registry's slots, as a scheduled pass does, so checks
at use keep theirs, and starts no entry after ``deadline_seconds``. The report says how
many entries rest on the source and what became of them; ``resume_after`` is where to
continue when it ran out of time (pass it back as ``after``).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from cayu._resource_access_errors import ResourceAccessDenied
from cayu.knowledge.checks import (
    KnowledgeBasisRefresh,
    KnowledgeChecks,
    KnowledgeCheckSubject,
    KnowledgeCheckVerdict,
    _accepted_flag,
    _checks_confirmer,
    _confirm,
    _disagree,
    _finding,
    _partition,
    _run_checks,
    _seconds,
    _settle_corrections,
    _validity,
    _verify_accepted_flag,
    scoped_knowledge_reader,
)
from cayu.knowledge.flags import KnowledgeFlag, NoticeWriter, StoreFlags, raise_knowledge_flag
from cayu.knowledge.records import (
    DEFAULT_KNOWLEDGE_LIMIT,
    DEFAULT_KNOWLEDGE_MAX_BYTES,
    KnowledgeBasisItem,
    KnowledgeEntry,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.knowledge.scopes import KnowledgeAccessDenied, KnowledgeAccessScope
from cayu.knowledge.search import KnowledgeListQuery, encode_knowledge_list_cursor
from cayu.knowledge.usage import knowledge_reader_store_id
from cayu.notices import NoticeStore

_LOG = logging.getLogger(__name__)

#: Longest deadline a caller may give, the same bound as a scheduled pass's.
MAX_KNOWLEDGE_CHANGE_DEADLINE_SECONDS = 86_400.0

_Outcome = Literal["confirmed", "flagged", "cannot_tell", "already_current", "skipped", "replaced"]


@dataclass(frozen=True)
class KnowledgeChangeRecheck:
    """What one report of a changed source did.

    ``resting`` is how many entries rest on the source within the scope, from where this
    run started (``None`` when no check is registered, so nothing was read). Each entry it
    reached is counted once: ``confirmed``, ``flagged`` or ``cannot_tell`` when its checks
    ran (together ``checked``); ``already_current`` when its recorded fingerprint already
    equals the one reported; ``skipped`` when it is exempt or no check applies; ``replaced``
    when it was edited, archived or removed after it was found. ``not_reached`` entries
    were not started before the deadline; ``resume_after`` then continues after the last
    one started.
    """

    kind: str
    reference: str
    fingerprint: str | None
    checks_registered: bool
    resting: int | None = None
    confirmed: int = 0
    flagged: int = 0
    cannot_tell: int = 0
    already_current: int = 0
    skipped: int = 0
    replaced: int = 0
    not_reached: int = 0
    resume_after: str | None = None

    @property
    def checked(self) -> int:
        return self.confirmed + self.flagged + self.cannot_tell

    @property
    def complete(self) -> bool:
        """Whether every entry resting on the source was reached."""

        return self.not_reached == 0 and self.resume_after is None

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "checked": self.checked, "complete": self.complete}


async def recheck_knowledge_on_change(
    checks: KnowledgeChecks,
    store: Any,
    notices: NoticeWriter,
    *,
    kind: str,
    reference: str,
    access_scope: KnowledgeAccessScope,
    deadline_seconds: float,
    fingerprint: str | None = None,
    namespace: str | None = None,
    labels: dict[str, str] | None = None,
    after: str | None = None,
) -> KnowledgeChangeRecheck:
    """Recheck the current revisions that rest on ``kind``/``reference``, now.

    ``notices`` raises the flags (the ``CayuApp``, so the human-attention handoff hears of
    them, or a notice store). ``deadline_seconds`` has no default: only the caller knows
    how long it may wait, for example a webhook's own timeout. No entry is started after
    it, so a run takes at most the deadline plus one check timeout, beyond store calls in
    flight. ``after`` is a ``resume_after`` from an earlier report.
    """

    if not isinstance(checks, KnowledgeChecks):
        raise TypeError("checks must be KnowledgeChecks.")
    # The same bounds as the basis item it names.
    KnowledgeBasisItem(
        kind=kind,
        reference=reference,
        fingerprint=fingerprint,
        observed_at=datetime(2000, 1, 1, tzinfo=UTC),
    )
    deadline = _seconds(
        deadline_seconds, "deadline_seconds", maximum=MAX_KNOWLEDGE_CHANGE_DEADLINE_SECONDS
    )
    if not checks.checks:
        return KnowledgeChangeRecheck(
            kind=kind, reference=reference, fingerprint=fingerprint, checks_registered=False
        )
    query = KnowledgeListQuery(
        namespace=namespace,
        labels=dict(labels or {}),
        statuses=[KnowledgeStatus.ACTIVE],
        basis_kind=kind,
        basis_reference=reference,
        cursor=after,
        # A store's default page: the entries are checked a few at a time, not held.
        limit=DEFAULT_KNOWLEDGE_LIMIT,
        max_bytes=DEFAULT_KNOWLEDGE_MAX_BYTES,
        count_total=True,
    )
    run = _ChangeRun(checks, store, notices, access_scope, kind, reference, fingerprint)
    return await run.run(query, deadline)


class _ChangeRun:
    def __init__(
        self,
        checks: KnowledgeChecks,
        store: Any,
        notices: NoticeWriter,
        access_scope: KnowledgeAccessScope,
        kind: str,
        reference: str,
        fingerprint: str | None,
    ) -> None:
        self.checks = checks
        self.store = store
        self.notices = notices
        self.scope = access_scope
        self.reader = scoped_knowledge_reader(store, access_scope)
        self.kind = kind
        self.reference = reference
        self.fingerprint = fingerprint
        self.now = checks.now()
        # At most this many of the run's checks wait for or hold a slot at once, as in a
        # scheduled pass.
        self.turns = asyncio.Semaphore(checks.max_concurrency)

    async def run(self, query: KnowledgeListQuery, deadline: float) -> KnowledgeChangeRecheck:
        loop = asyncio.get_running_loop()
        ends = loop.time() + deadline
        # As many entries at once as the scheduled share of the slots runs checks for.
        limit = asyncio.Semaphore(self.checks._scheduled_slots.limit)
        # Where this run started: a run that starts nothing gives it back to resume from.
        start = query.cursor
        tasks: list[asyncio.Task[_Outcome]] = []
        seen: set[str] = set()
        resting: int | None = None
        listed = 0
        last: KnowledgeEntry | None = None
        stopped = False
        try:
            while not stopped:
                page = await self.store.list_entries(query, access_scope=self.scope)
                if resting is None:
                    resting = page.total_entries_known
                for item in page.entries:
                    entry = item.entry
                    if entry.id in seen:
                        continue
                    seen.add(entry.id)
                    listed += 1
                    await limit.acquire()
                    if loop.time() >= ends:
                        limit.release()
                        stopped = True
                        break
                    last = entry
                    task = asyncio.ensure_future(self._one(entry, ends))
                    task.add_done_callback(lambda _done: limit.release())
                    tasks.append(task)
                if stopped or not (page.truncated and page.entries):
                    break
                query = query.model_copy(
                    update={
                        "cursor": encode_knowledge_list_cursor(page.entries[-1].entry),
                        "count_total": False,
                    }
                )
            outcomes = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            raise
        counts = {name: outcomes.count(name) for name in set(outcomes)}
        started = len(tasks)
        not_reached = max(0, (listed if resting is None else resting) - started)
        if stopped:
            _LOG.warning(
                "Rechecking knowledge resting on %s %r reached its deadline after %d entries.",
                self.kind,
                self.reference,
                started,
            )
        return KnowledgeChangeRecheck(
            kind=self.kind,
            reference=self.reference,
            fingerprint=self.fingerprint,
            checks_registered=True,
            resting=resting,
            confirmed=counts.get("confirmed", 0),
            flagged=counts.get("flagged", 0),
            cannot_tell=counts.get("cannot_tell", 0),
            already_current=counts.get("already_current", 0),
            skipped=counts.get("skipped", 0),
            replaced=counts.get("replaced", 0),
            not_reached=not_reached if stopped else 0,
            resume_after=(
                None
                if not stopped
                else start
                if last is None
                else encode_knowledge_list_cursor(last)
            ),
        )

    async def _current(self, listed: KnowledgeEntry) -> KnowledgeEntry | None:
        """The entry as it is now, while it is still the revision that was found, active."""

        try:
            entry = await self.reader.get_entry(listed.id)
        except (KnowledgeAccessDenied, ResourceAccessDenied, KeyError):
            return None
        if (
            not isinstance(entry, KnowledgeEntry)
            or entry.id != listed.id
            or entry.revision != listed.revision
            or entry.status is not KnowledgeStatus.ACTIVE
        ):
            return None
        return entry

    async def _one(self, listed: KnowledgeEntry, ends: float) -> _Outcome:
        try:
            return await self._recheck(listed, ends)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            _LOG.warning(
                "Rechecking %s@%d after a change failed: %s",
                listed.id,
                listed.revision,
                type(error).__name__,
            )
            return "cannot_tell"

    def _notice_store(self) -> NoticeStore | None:
        readable = (
            self.notices
            if isinstance(self.notices, NoticeStore)
            else getattr(self.notices, "notice_store", None)
        )
        return readable if isinstance(readable, NoticeStore) else None

    async def _acknowledged_flags(
        self, ref: KnowledgeRevisionRef, store_id: str | None
    ) -> dict[str, KnowledgeFlag]:
        """Pre-run acknowledged flags on ``ref`` when ``self.notices`` exposes a readable store."""

        readable = self._notice_store()
        if readable is None:
            return {}
        try:
            found = await StoreFlags(readable, store_id).current([ref], statuses=("acknowledged",))
        except asyncio.CancelledError:
            raise
        except Exception:
            return {}
        return {flag.reason: flag for flag in found.get(ref, ())}

    async def _recheck(self, listed: KnowledgeEntry, ends: float) -> _Outcome:
        # Read again: the page may be older than this entry's turn.
        entry = await self._current(listed)
        if entry is None:
            return "replaced"
        if self.checks.is_exempt(entry, "on_change"):
            return "skipped"
        validity = await _validity(self.reader, entry)
        if self.fingerprint is not None and any(
            item.kind == self.kind
            and item.reference == self.reference
            and item.fingerprint == self.fingerprint
            for item in validity.basis
        ):
            return "already_current"
        subject = KnowledgeCheckSubject(
            entry=entry, validity=validity, trigger="on_change", checked_at=self.now
        )
        applicable, failed = _partition(self.checks, subject)
        if not applicable:
            return "cannot_tell" if failed else "skipped"
        store_id = await knowledge_reader_store_id(self.reader, strict=True)
        pre_flags = await self._acknowledged_flags(subject.ref, store_id)
        # Every applicable check, whatever its freshness or flags: the source changed.
        verdicts = await _run_checks(
            self.checks, applicable, subject, reader=self.reader, wait_until=ends, turns=self.turns
        )
        ran = list(zip(applicable, verdicts, strict=True))
        settled = not failed and not _disagree(ran, subject.ref)
        flagged = False
        # A revision replaced meanwhile, by someone else, isn't flagged; its successor is
        # unconfirmed. Asked once, before this run writes anything: a correction it
        # publishes replaces the revision too, and the other verdicts still stand.
        if (
            any(verdict.outcome == "wrong" for verdict in verdicts)
            and await self._current(entry) is None
        ):
            return "replaced"
        wrong = []
        for check, verdict in ran:
            if verdict.outcome == "cannot_tell":
                settled = False
            elif verdict.outcome == "wrong":
                finding = _finding(check, subject.ref, verdict)
                accepted = _accepted_flag(pre_flags, finding, self.notices)
                if accepted is not None:
                    # Repeats the acknowledged finding read before this check started:
                    # verify it still stands instead of confirming or overwriting a reopen.
                    status, _ = await _verify_accepted_flag(accepted, self._notice_store())
                    if status == "reopened":
                        flagged = True
                    elif status != "still_accepted":
                        settled = False
                    continue
                # The writer may be the application, which reads through its notice store.
                flag = await raise_knowledge_flag(
                    self.notices,
                    finding.ref,
                    finding.reason,
                    finding.title,
                    text=finding.flag_text,
                    severity=finding.severity,
                    reopen_if_changed=True,
                    audience=finding.audience,
                    store_id=store_id,
                )
                # A person's "still correct" on this finding counts as the check saying so.
                if flag.status != "acknowledged":
                    flagged = True
                    wrong.append((check, verdict))
        # Every wrong verdict is flagged on the revision first; then at most one correction
        # replaces it, and the new revision is judged by its checks on its own next time.
        await _settle_corrections(self.checks, self.reader, entry, wrong, self.now)
        if flagged:
            return "flagged"
        if not settled:
            return "cannot_tell"
        # The reported fingerprint is what the checks just found still correct; a
        # fingerprint a check refreshed itself comes later and wins.
        reported = (
            []
            if self.fingerprint is None
            else [
                KnowledgeCheckVerdict.still_correct(
                    [
                        KnowledgeBasisRefresh(
                            kind=self.kind, reference=self.reference, fingerprint=self.fingerprint
                        )
                    ]
                )
            ]
        )
        confirmed = await _confirm(
            self.reader,
            validity,
            [*reported, *verdicts],
            self.now,
            confirmed_by=_checks_confirmer(ran),
        )
        if confirmed is not None:
            return "confirmed"
        return "replaced" if await self._current(entry) is None else "cannot_tell"


__all__ = [
    "MAX_KNOWLEDGE_CHANGE_DEADLINE_SECONDS",
    "KnowledgeChangeRecheck",
    "recheck_knowledge_on_change",
]
