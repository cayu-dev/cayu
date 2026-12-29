"""A maintenance pass that keeps knowledge flags in step with what producers find.

A producer is a check of the application's own, or one of Cayu's: it looks at kept
knowledge and returns findings, each naming one exact revision and why it may be out of
date. The pass confirms each finding with :class:`KnowledgeMaintenanceRouter` (the revision
must still be the current, active one in the pass's namespace and labels, and an
``expiry`` or ``low_usage`` finding must meet its threshold), raises a flag for it
(``cayu.knowledge.flags``), and resolves the producer's earlier flags that it no longer
finds, which covers entries that were edited, retired or fixed since::

    from datetime import timedelta

    from cayu.knowledge.flag_maintenance import KnowledgeFlagMaintenance, unused_knowledge

    maintenance = KnowledgeFlagMaintenance(
        knowledge_store,
        app.notice_store,
        writer=app,
        namespace="support",
        access_scope=scope,
        producers=[
            catalog_check,  # the application's own KnowledgeFlagProducer
            unused_knowledge(knowledge_store, app.session_store, namespace="support",
                             access_scope=scope, unused_for=timedelta(days=90)),
        ],
    )
    result = await maintenance.run()

Run it from a scheduled task or worker; it holds no state between runs.
``run_knowledge_flag_maintenance_worker(maintenance, stop, interval_seconds=...)`` is the
loop for a ``cayu worker`` entrypoint. Each producer
owns its reason codes: the pass resolves a flag only for a reason its producer owns, and
one on a current, active revision only after a complete check. Reason codes must therefore
be unique to one producer of one pass.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from cayu._resource_access_errors import ResourceAccessDenied
from cayu.knowledge._cannot_tell_flags import RECHECK_CANNOT_TELL_REASON, publish_question
from cayu.knowledge._list_text import MAX_TEXT_PAGE_BYTES, MAX_TEXT_PAGE_ROWS
from cayu.knowledge._recheck_charge import KnowledgeRecheckCharge, recheck_charge_scope
from cayu.knowledge.base import KnowledgeStore
from cayu.knowledge.flags import (
    KnowledgeFlag,
    NoticeWriter,
    StoreFlags,
    knowledge_flag_reason,
)
from cayu.knowledge.maintenance import (
    MAX_KNOWLEDGE_MAINTENANCE_ROUTING_BYTES,
    MAX_KNOWLEDGE_MAINTENANCE_ROUTING_SIGNALS,
    KnowledgeContradictionEvidence,
    KnowledgeMaintenanceCandidateSignal,
    KnowledgeMaintenanceRouter,
    KnowledgeMaintenanceRouterConfig,
    KnowledgeMaintenanceRoutingLimitExceeded,
    KnowledgeMaintenanceRoutingOmissionReason,
    KnowledgeMaintenanceRoutingRequest,
    KnowledgeMaintenanceRoutingTimeout,
    KnowledgeMaintenanceSignalKind,
)
from cayu.knowledge.maintenance_contracts import MAX_KNOWLEDGE_MAINTENANCE_SOURCES
from cayu.knowledge.records import (
    KnowledgeEntry,
    KnowledgeEntryReadLimitExceeded,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.knowledge.scopes import (
    KnowledgeAccessDenied,
    KnowledgeAccessScope,
    knowledge_review_scope,
)
from cayu.knowledge.search import KnowledgeListQuery, encode_knowledge_list_cursor
from cayu.notices import NoticeConflict, NoticeSeverity, NoticeStore

_LOG = logging.getLogger(__name__)
#: The active pass's notice writer while its producers scan (so a check producer can redact
#: and record through the same writer the pass uses, such as ``CayuApp``).
_PASS_WRITER: ContextVar[NoticeWriter | None] = ContextVar(
    "cayu_knowledge_flag_maintenance_writer", default=None
)


def _current_flag_maintenance_writer() -> NoticeWriter | None:
    return _PASS_WRITER.get()


#: Most entries one pass reads to settle flags its scan didn't cover; the rest wait for the
#: next pass (``KnowledgeFlagMaintenanceResult.settling_truncated``).
MAX_KNOWLEDGE_FLAG_SETTLE_READS = 500
#: Most flagged entries one pass asks the store whether they exist at all.
MAX_KNOWLEDGE_FLAG_EXISTENCE_CHECKS = 2000
_SETTLE_CONCURRENCY = 8
_SETTLE_READ_BYTES = 64 * 1024
FindingKind = Literal["exact_reference", "contradiction", "expiry", "low_usage"]
_ROUTE_CHUNK = MAX_KNOWLEDGE_MAINTENANCE_SOURCES
# Omissions that mean the finding was checked and doesn't hold (the revision changed, left
# the scope or stopped being active, or the threshold isn't met). Any other omission is a
# budget limit, which says nothing about the finding.
_REJECTED = frozenset(
    {
        KnowledgeMaintenanceRoutingOmissionReason.UNAVAILABLE,
        KnowledgeMaintenanceRoutingOmissionReason.STALE_REVISION,
        KnowledgeMaintenanceRoutingOmissionReason.SCOPE_MISMATCH,
        KnowledgeMaintenanceRoutingOmissionReason.LIFECYCLE_MISMATCH,
        KnowledgeMaintenanceRoutingOmissionReason.CONDITION_NOT_MET,
    }
)


class KnowledgeFlagFinding(BaseModel):
    """One revision a producer found may be out of date, with what the flag says.

    ``kind`` is how the router confirms it: ``exact_reference`` checks only that the
    revision is current and active; ``contradiction`` does the same for a revision that
    outside data contradicts, and requires ``evidence``, which the flag's text ends with;
    ``expiry`` also checks the entry's ``expires_at`` is at or before ``threshold_at``;
    ``low_usage`` checks the entry was created, revised and last used at or before
    ``threshold_at``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    ref: KnowledgeRevisionRef
    reason: str
    title: str
    text: str | None = None
    severity: NoticeSeverity = "warning"
    kind: FindingKind = "exact_reference"
    threshold_at: datetime | None = None
    evidence: KnowledgeContradictionEvidence | None = None
    #: Who the flag's text may be shown to (``knowledge_evidence_audience``); ``None``:
    #: anyone who sees the flag.
    audience: str | None = None
    #: The producer found nothing new: the flag already there stays as it is, while the
    #: revision is current. The pass never raises it, so one resolved meanwhile stays so.
    keeps: bool = False

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        return knowledge_flag_reason(value)

    @model_validator(mode="after")
    def validate_threshold(self) -> KnowledgeFlagFinding:
        if (self.kind in ("exact_reference", "contradiction")) != (self.threshold_at is None):
            raise ValueError("threshold_at is required for expiry and low_usage findings only.")
        if (self.kind == "contradiction") != (self.evidence is not None):
            raise ValueError("evidence is required for contradiction findings only.")
        return self

    @property
    def flag_text(self) -> str | None:
        """The flag's text: the finding's own, then the contradicting evidence."""

        if self.evidence is None:
            return self.text
        cited = f"Contradicted by {self.evidence.source}: {self.evidence.summary}"
        return cited if self.text is None else f"{self.text}\n{cited}"


class KnowledgeFlagScan(BaseModel):
    """What one producer found. ``complete=False`` says it didn't check everything it
    owns, so its earlier flags on current, active revisions stay as they are, even on
    entries it covered; its flags on entries that are gone, and on revisions that are no
    longer current or active, still settle as after a complete scan.

    ``covered`` names the entries the scan looked at. The pass resolves a flag of the
    producer's that is still on a current revision only when the scan covered that entry;
    without ``covered`` it assumes the scan covered every entry in the pass's namespace,
    labels and access scope, and nothing outside them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    findings: tuple[KnowledgeFlagFinding, ...] = ()
    complete: bool = True
    covered: frozenset[str] | None = None


@dataclass(frozen=True)
class KnowledgeFlagProducer:
    """A check that finds revisions that may be out of date, and the reasons it owns."""

    id: str
    version: str
    reasons: frozenset[str]
    scan: Callable[[], Awaitable[KnowledgeFlagScan]]
    #: Reasons among ``reasons`` whose flags the pass resolves only on a revision that is
    #: gone, no longer current or no longer active, never because a scan covered the entry
    #: without finding them. Producers may share them.
    settle_only: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.reasons:
            raise ValueError("A producer must own at least one reason code.")
        for reason in self.reasons:
            knowledge_flag_reason(reason)
        if not self.settle_only <= self.reasons:
            raise ValueError("settle_only must name reasons the producer owns.")


@dataclass(frozen=True)
class KnowledgeFlagMaintenanceResult:
    """What one run raised, resolved and couldn't confirm. Flags a producer only kept
    (``KnowledgeFlagFinding.keeps``) aren't among those raised."""

    raised: tuple[KnowledgeFlag, ...] = ()
    resolved: tuple[KnowledgeFlag, ...] = ()
    #: Findings the router rejected: the revision changed or the threshold isn't met.
    rejected: tuple[KnowledgeFlagFinding, ...] = ()
    #: Findings a routing budget left unchecked; their flags were left as they were.
    unchecked: tuple[KnowledgeFlagFinding, ...] = ()
    #: Producers whose check wasn't complete; their earlier flags on current, active
    #: revisions were left as they were.
    incomplete: tuple[str, ...] = ()
    #: Whether more entries had flags to settle than one pass reads
    #: (``MAX_KNOWLEDGE_FLAG_SETTLE_READS``); the rest wait for the next pass.
    settling_truncated: bool = False


def _signal_id(producer: KnowledgeFlagProducer, finding: KnowledgeFlagFinding) -> str:
    material = [producer.id, finding.ref.entry_id, finding.ref.revision, finding.reason]
    return "flag-" + hashlib.sha256(json.dumps(material).encode()).hexdigest()[:40]


class KnowledgeFlagMaintenance:
    """Raise and resolve knowledge flags from producers, confirmed by the router."""

    def __init__(
        self,
        store: KnowledgeStore,
        notices: NoticeStore,
        *,
        namespace: str,
        access_scope: KnowledgeAccessScope,
        producers: Sequence[KnowledgeFlagProducer],
        labels: dict[str, str] | None = None,
        writer: NoticeWriter | None = None,
        policy_id: str = "cayu.knowledge-flag-maintenance",
        router_config: KnowledgeMaintenanceRouterConfig | None = None,
    ) -> None:
        owners: dict[str, str] = {}
        # A reason may repeat only when every producer owning it settles it only.
        settled_only: set[str] = set()
        for producer in producers:
            for reason in producer.reasons:
                only = reason in producer.settle_only
                if reason in owners and not (only and reason in settled_only):
                    raise ValueError(
                        f"Reason {reason!r} belongs to both {owners[reason]!r} and {producer.id!r}."
                    )
                owners[reason] = producer.id
                if only:
                    settled_only.add(reason)
        if len({producer.id for producer in producers}) != len(producers):
            raise ValueError("Producer ids must be unique.")
        self._store = store
        self._notices = notices
        self._writer: NoticeWriter = writer or notices
        self._namespace = namespace
        self._access_scope = access_scope
        self._labels = dict(labels or {})
        self._producers = tuple(producers)
        self._policy_id = policy_id
        shared = router_config or KnowledgeMaintenanceRouterConfig(
            max_signals=MAX_KNOWLEDGE_MAINTENANCE_ROUTING_SIGNALS,
            max_candidate_reads=_ROUTE_CHUNK,
            max_candidates=_ROUTE_CHUNK,
        )
        # Shared requests keep the router's per-candidate byte budget, so it loads entries
        # concurrently. A finding that budget cut is retried alone with the largest budget,
        # where loading one large entry is the only read.
        self._router = KnowledgeMaintenanceRouter(store, config=shared)
        self._solo_router = KnowledgeMaintenanceRouter(
            store,
            config=shared.model_copy(
                update={
                    "max_candidate_reads": 1,
                    "max_candidates": 1,
                    "max_candidate_bytes": MAX_KNOWLEDGE_MAINTENANCE_ROUTING_BYTES,
                }
            ),
        )

    @property
    def producer_ids(self) -> tuple[str, ...]:
        """The ids of the producers this pass runs, in order."""

        return tuple(producer.id for producer in self._producers)

    async def run(
        self, *, now: datetime | None = None, rechecks: KnowledgeRecheckCharge | None = None
    ) -> KnowledgeFlagMaintenanceResult:
        """Scan with every producer, then raise and resolve flags. Safe to repeat.

        ``rechecks`` says who pays for the agent rechecks this pass starts
        (``cayu.knowledge.agent_checks``): the caller's causal budget and its limits,
        instead of the budget each check names. A recheck those limits refuse counts as
        can't tell, so its entry waits for a later pass.

        A flag is resolved only as the pass read it before its producers scanned, so on a
        revision they could read, and only while it is still that flag
        (``NoticeStore.resolve_notice(seen=...)``). One raised or changed meanwhile, by
        another pass, a check at use or a person, waits for the next pass.
        """

        at = now or datetime.now(UTC)
        found: list[tuple[KnowledgeFlagProducer, KnowledgeFlagFinding]] = []
        complete: list[KnowledgeFlagProducer] = []
        covered: dict[str, frozenset[str] | None] = {}
        # The pass reads and writes only its store's flags: one that names another store is
        # about an entry there, which this pass neither scans nor settles.
        store_flags = await StoreFlags.of(self._notices, self._store, writer=self._writer)
        standing = (
            await store_flags.listed(statuses=("open", "acknowledged")) if self._producers else []
        )
        incomplete: list[str] = []
        writer_token = _PASS_WRITER.set(self._writer)
        try:
            for producer in self._producers:
                with recheck_charge_scope(rechecks):
                    scan = await producer.scan()
                covered[producer.id] = scan.covered
                for finding in scan.findings:
                    if finding.reason not in producer.reasons:
                        raise ValueError(
                            f"Producer {producer.id!r} found reason {finding.reason!r} it doesn't own."
                        )
                    found.append((producer, finding))
                if scan.complete:
                    complete.append(producer)
                else:
                    incomplete.append(producer.id)
        finally:
            _PASS_WRITER.reset(writer_token)

        # Rejected because the entry moved on to another revision, which is for good.
        replaced: set[tuple[KnowledgeRevisionRef, str]] = set()
        confirmed, rejected, unchecked = await self._route(found, at, replaced)
        raised: list[KnowledgeFlag] = []
        # Flags that stay: raised now, kept by their producer, or left unchecked.
        keep = {(f.ref, f.reason) for f in unchecked}
        for f in confirmed:
            if f.keeps:
                keep.add((f.ref, f.reason))
                continue
            if f.reason == RECHECK_CANNOT_TELL_REASON:
                question = await publish_question(
                    store_flags, f, self._entry_state, self._review_entry
                )
                if question is None:
                    rejected.append(f)
                    continue
                raised.append(question)
            else:
                raised.append(
                    await store_flags.raise_flag(
                        f.ref,
                        f.reason,
                        f.title,
                        text=f.flag_text,
                        severity=f.severity,
                        reopen_if_changed=f.evidence is not None,
                        audience=f.audience,
                    )
                )
        keep.update((flag.ref, flag.reason) for flag in raised)
        # An incomplete scan vouches for no current revision, not even ones it reached, but
        # a flag on an entry that is gone, or on a revision that is no longer current or
        # active, doesn't depend on what the scan reached: those still settle.
        finished = {producer.id for producer in complete}
        coverage = {
            reason: covered[producer.id]
            if producer.id in finished and reason not in producer.settle_only
            else frozenset()
            for producer in self._producers
            for reason in producer.reasons
        }
        # A check that published a correction raised, or updated, the flag on the revision it
        # replaced during its scan. Read again, such a flag settles only because its revision
        # is replaced, never on what the scan found: someone else may have changed it too.
        refused = {(f.ref, f.reason) for f in rejected}
        flags = {(flag.ref, flag.reason): flag for flag in standing}
        changed: set[tuple[KnowledgeRevisionRef, str]] = set()
        reread = await store_flags.current(
            [ref for ref, _ in refused], statuses=("open", "acknowledged")
        )
        for flag in (flag for listed in reread.values() for flag in listed):
            identity = (flag.ref, flag.reason)
            if identity in refused and flags.get(identity) != flag:
                flags[identity] = flag
                changed.add(identity)

        def settles_in(flag: KnowledgeFlag) -> frozenset[str] | None:
            identity = (flag.ref, flag.reason)
            # The router read that this revision is replaced, so no second read is needed.
            if identity in changed and identity not in replaced:
                return frozenset()
            return coverage[flag.reason]

        resolved: list[KnowledgeFlag] = []
        truncated = False
        if coverage:
            settle: list[KnowledgeFlag] = []
            to_read: dict[str, list[KnowledgeFlag]] = {}
            for flag in flags.values():
                if flag.reason not in coverage or (flag.ref, flag.reason) in keep:
                    continue
                covered_ids = settles_in(flag)
                if covered_ids is not None and flag.ref.entry_id in covered_ids:
                    # The scan read this entry in the pass's scope and didn't find it again.
                    settle.append(flag)
                else:
                    to_read.setdefault(flag.ref.entry_id, []).append(flag)
            # No state is kept between passes, so each starts at a random point: entries
            # this pass can never settle don't take the same budget every time.
            candidates = list(to_read)
            if candidates:
                start = random.randrange(len(candidates))
                candidates = candidates[start:] + candidates[:start]
            limit = asyncio.Semaphore(_SETTLE_CONCURRENCY)

            async def exists(entry_id: str) -> bool | None:
                async with limit:
                    return await self._exists(entry_id)

            # The cheap question first: an entry that is gone settles without a read.
            asked = candidates[:MAX_KNOWLEDGE_FLAG_EXISTENCE_CHECKS]
            answers = await asyncio.gather(*(exists(entry_id) for entry_id in asked))
            gone = {
                entry_id for entry_id, answer in zip(asked, answers, strict=True) if answer is False
            }
            for entry_id in gone:
                settle += to_read[entry_id]
            remaining = [entry_id for entry_id in candidates if entry_id not in gone]
            entry_ids = remaining[:MAX_KNOWLEDGE_FLAG_SETTLE_READS]
            truncated = len(candidates) > len(asked) or len(remaining) > len(entry_ids)

            async def state(entry_id: str) -> KnowledgeEntry | None:
                async with limit:
                    return await self._entry_state(entry_id)

            states = await asyncio.gather(*(state(entry_id) for entry_id in entry_ids))
            for entry_id, entry_state in zip(entry_ids, states, strict=True):
                settle += [
                    flag
                    for flag in to_read[entry_id]
                    if self._settled(flag, entry_state, settles_in(flag))
                ]
            for flag in settle:
                try:
                    done = await store_flags.resolve(flag.ref, flag.reason, seen=flag)
                except NoticeConflict:
                    # Changed or resolved by someone else since this pass read it.
                    continue
                if done is not None:
                    resolved.append(done)
        return KnowledgeFlagMaintenanceResult(
            raised=tuple(raised),
            resolved=tuple(resolved),
            rejected=tuple(rejected),
            unchecked=tuple(unchecked),
            incomplete=tuple(incomplete),
            settling_truncated=truncated,
        )

    async def _review_entry(self, entry_id: str) -> KnowledgeEntry | None:
        return await self._store.get_entry(
            entry_id, access_scope=knowledge_review_scope(self._access_scope)
        )

    async def _entry_state(self, entry_id: str) -> KnowledgeEntry | None:
        """The entry's current revision when this pass's access scope reads it, or
        ``None`` (outside its scope, or gone, which ``_exists`` tells apart)."""

        try:
            entry = await self._store.get_entry(
                entry_id, max_bytes=_SETTLE_READ_BYTES, access_scope=self._access_scope
            )
        except KnowledgeEntryReadLimitExceeded:
            # A large entry: read it whole, which only the bounded few need.
            try:
                entry = await self._store.get_entry(entry_id, access_scope=self._access_scope)
            except (KnowledgeAccessDenied, ResourceAccessDenied, KeyError):
                return None
        except (KnowledgeAccessDenied, ResourceAccessDenied, KeyError):
            return None
        if isinstance(entry, KnowledgeEntry) and entry.id == entry_id:
            return entry
        return None

    async def _exists(self, entry_id: str) -> bool | None:
        """Whether any entry has ``entry_id`` at all, when the store can say; it says
        nothing else about the entry."""

        exists = getattr(self._store, "_entry_exists_for_maintenance", None)
        if not callable(exists):
            return None
        try:
            answer = await exists(entry_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            return None
        return answer if isinstance(answer, bool) else None

    def _settled(
        self,
        flag: KnowledgeFlag,
        entry: KnowledgeEntry | None,
        covered: frozenset[str] | None,
    ) -> bool:
        """Whether this pass may resolve ``flag``, which its producer no longer finds, on
        an entry that still exists (entries that are gone were settled before).

        Only for an entry in the pass's namespace and labels that its access scope reads;
        a flag elsewhere belongs to another pass, or to checks run at use. There, a flag on
        a revision that is no longer current or active is settled, and one on the current
        revision only when the scan covered the entry.
        """

        if not isinstance(entry, KnowledgeEntry) or entry.namespace != self._namespace:
            return False
        if any(entry.labels.get(key) != value for key, value in self._labels.items()):
            return False
        if entry.revision != flag.ref.revision or entry.status is not KnowledgeStatus.ACTIVE:
            return True
        return covered is None or entry.id in covered

    async def _route(
        self,
        found: list[tuple[KnowledgeFlagProducer, KnowledgeFlagFinding]],
        at: datetime,
        replaced: set[tuple[KnowledgeRevisionRef, str]],
    ) -> tuple[list[KnowledgeFlagFinding], list[KnowledgeFlagFinding], list[KnowledgeFlagFinding]]:
        confirmed: list[KnowledgeFlagFinding] = []
        rejected: list[KnowledgeFlagFinding] = []
        unchecked: list[KnowledgeFlagFinding] = []
        unique: dict[str, tuple[KnowledgeFlagProducer, KnowledgeFlagFinding]] = {}
        for producer, finding in found:
            unique.setdefault(_signal_id(producer, finding), (producer, finding))
        # A routing request may name only one revision of an entry, so findings about
        # several revisions of one entry go in separate rounds, newest first.
        revisions: dict[str, list[int]] = {}
        for _, finding in unique.values():
            revisions.setdefault(finding.ref.entry_id, []).append(finding.ref.revision)
        rank = {
            (entry_id, revision): index
            for entry_id, listed in revisions.items()
            for index, revision in enumerate(sorted(set(listed), reverse=True))
        }
        rounds: dict[int, dict[str, tuple[KnowledgeFlagProducer, KnowledgeFlagFinding]]] = {}
        for identity, (producer, finding) in unique.items():
            index = rank[(finding.ref.entry_id, finding.ref.revision)]
            rounds.setdefault(index, {})[identity] = (producer, finding)
        for index in sorted(rounds):
            batch = rounds[index]
            for part in self._batches(batch):
                yes, no, cut = await self._route_once(self._router, part, at, replaced)
                confirmed += yes
                rejected += no
                # A budget cut in a shared request may clear with the entry routed alone.
                for identity in cut:
                    yes, no, still = await self._route_once(
                        self._solo_router, {identity: part[identity]}, at, replaced
                    )
                    confirmed += yes
                    rejected += no
                    unchecked += [part[i][1] for i in still]
        return confirmed, rejected, unchecked

    def _batches(
        self, batch: dict[str, tuple[KnowledgeFlagProducer, KnowledgeFlagFinding]]
    ) -> list[dict[str, tuple[KnowledgeFlagProducer, KnowledgeFlagFinding]]]:
        """Split one round into requests within the shared router's entry and signal limits."""

        config = self._router.config
        max_entries = min(config.max_candidate_reads, config.max_candidates)
        by_entry: dict[str, list[str]] = {}
        for identity, (_, finding) in sorted(
            batch.items(), key=lambda item: item[1][1].ref.entry_id
        ):
            by_entry.setdefault(finding.ref.entry_id, []).append(identity)
        parts: list[dict[str, tuple[KnowledgeFlagProducer, KnowledgeFlagFinding]]] = []
        current: dict[str, tuple[KnowledgeFlagProducer, KnowledgeFlagFinding]] = {}
        entries: set[str] = set()
        for entry_id, identities in by_entry.items():
            for identity in identities:
                if current and (
                    len(current) >= config.max_signals
                    or (entry_id not in entries and len(entries) >= max_entries)
                ):
                    parts.append(current)
                    current, entries = {}, set()
                current[identity] = batch[identity]
                entries.add(entry_id)
        if current:
            parts.append(current)
        return parts

    async def _route_once(
        self,
        router: KnowledgeMaintenanceRouter,
        part: dict[str, tuple[KnowledgeFlagProducer, KnowledgeFlagFinding]],
        at: datetime,
        replaced: set[tuple[KnowledgeRevisionRef, str]],
    ) -> tuple[list[KnowledgeFlagFinding], list[KnowledgeFlagFinding], list[str]]:
        """Route ``part`` once: confirmed and rejected findings, and the signal ids a budget
        or the routing deadline left unchecked. ``replaced`` takes the rejected ones whose
        entry is at another revision."""
        signals = tuple(
            KnowledgeMaintenanceCandidateSignal(
                id=identity,
                kind=KnowledgeMaintenanceSignalKind(finding.kind),
                references=(finding.ref,),
                producer_id=producer.id,
                producer_version=producer.version,
                reason_code=finding.reason,
                observed_at=at,
                threshold_at=finding.threshold_at,
                evidence=finding.evidence,
            )
            for identity, (producer, finding) in part.items()
        )
        request = KnowledgeMaintenanceRoutingRequest(
            id="flags-" + hashlib.sha256("\n".join(sorted(part)).encode()).hexdigest()[:40],
            policy_id=self._policy_id,
            namespace=self._namespace,
            labels=self._labels,
            access_scope=self._access_scope,
            signals=signals,
            created_at=at,
        )
        try:
            result = await router.route(request)
        except (KnowledgeMaintenanceRoutingTimeout, KnowledgeMaintenanceRoutingLimitExceeded):
            # Nothing was checked; each finding is retried alone, and keeps its flag if that
            # fails too.
            return [], [], list(part)
        omitted = {o.signal_id: o.reason for o in result.omissions}
        confirmed, rejected, cut = [], [], []
        for identity, (_, finding) in part.items():
            reason = omitted.get(identity)
            if reason is None:
                confirmed.append(finding)
            elif reason in _REJECTED:
                rejected.append(finding)
                if reason is KnowledgeMaintenanceRoutingOmissionReason.STALE_REVISION:
                    replaced.add((finding.ref, finding.reason))
            else:
                cut.append(identity)
        return confirmed, rejected, cut


async def run_knowledge_flag_maintenance_worker(
    maintenance: KnowledgeFlagMaintenance,
    stop: asyncio.Event,
    *,
    interval_seconds: float,
    on_result: Callable[[KnowledgeFlagMaintenanceResult], object] | None = None,
    rechecks: KnowledgeRecheckCharge | None = None,
) -> None:
    """Run ``maintenance`` every ``interval_seconds`` until ``stop`` is set.

    The same contract as ``run_storage_retention_worker``: a worker entrypoint with the
    ``(app, stop)`` signature wraps this loop (``cayu worker``), and nothing starts it
    implicitly. A pass with no producers has nothing to check, so the loop returns at
    once. A failed pass is logged and retried on the next interval; ``on_result`` (sync
    or async) receives every result. ``rechecks`` is each pass's
    (``KnowledgeFlagMaintenance.run``); a limit in it with a calendar window renews itself.
    """

    if not isinstance(maintenance, KnowledgeFlagMaintenance):
        raise TypeError("maintenance must be a KnowledgeFlagMaintenance.")
    if isinstance(interval_seconds, bool) or not isinstance(interval_seconds, int | float):
        raise TypeError("interval_seconds must be a number.")
    if not 1 <= float(interval_seconds) <= 7 * 86_400:
        raise ValueError("interval_seconds must be between 1 second and 7 days.")
    if rechecks is not None and type(rechecks) is not KnowledgeRecheckCharge:
        raise TypeError("rechecks must be a KnowledgeRecheckCharge or None.")
    if not maintenance.producer_ids:
        _LOG.info("Knowledge flag maintenance has no producers; not running.")
        return
    while not stop.is_set():
        try:
            result = await maintenance.run(rechecks=rechecks)
        except Exception:
            _LOG.exception("Knowledge flag maintenance pass failed.")
        else:
            if on_result is not None:
                outcome = on_result(result)
                if asyncio.iscoroutine(outcome):
                    await outcome
        try:
            await asyncio.wait_for(stop.wait(), timeout=float(interval_seconds))
        except TimeoutError:
            continue


def _active_entries_query(
    namespace: str, labels: dict[str, str], cursor: str | None = None
) -> KnowledgeListQuery:
    """One page of active entries in list order: as many rows as one page with whole text
    holds on the server's kept and archived lists; the stores set no page bound of their
    own. ``max_bytes`` bounds the page's previews only: each entry comes whole."""

    return KnowledgeListQuery(
        namespace=namespace,
        labels=labels,
        statuses=[KnowledgeStatus.ACTIVE],
        cursor=cursor,
        limit=MAX_TEXT_PAGE_ROWS,
        max_bytes=MAX_TEXT_PAGE_BYTES,
        count_total=False,
    )


async def _active_entries(
    store: KnowledgeStore,
    *,
    namespace: str,
    labels: dict[str, str],
    access_scope: KnowledgeAccessScope,
    max_entries: int,
    skip: Callable[[KnowledgeEntry], bool] | None = None,
    ends: float | None = None,
) -> tuple[list[KnowledgeEntry], bool]:
    """Up to ``max_entries`` active entries, and whether that was all of them.

    Entries ``skip`` says yes to are passed over and not counted. With ``ends`` (event loop
    time) no page is read after it, and the list is then incomplete: what bounds reading
    past skipped entries is the caller's own deadline.
    """

    entries: dict[str, KnowledgeEntry] = {}
    loop = asyncio.get_running_loop()
    query = _active_entries_query(namespace, labels)
    while True:
        result = await store.list_entries(query, access_scope=access_scope)
        for item in result.entries:
            if item.entry.status == KnowledgeStatus.ACTIVE and (
                skip is None or not skip(item.entry)
            ):
                entries.setdefault(item.entry.id, item.entry)
        more = result.truncated and bool(result.entries)
        if len(entries) >= max_entries:
            return list(entries.values())[:max_entries], len(entries) == max_entries and not more
        if not more:
            # A page cut short by its byte bound with no entry on it can't advance.
            return list(entries.values()), not result.truncated
        if ends is not None and loop.time() >= ends:
            return list(entries.values()), False
        query = query.model_copy(
            update={"cursor": encode_knowledge_list_cursor(result.entries[-1].entry)}
        )


class LookupTotals(Protocol):
    """What ``unused_knowledge`` reads from a session store."""

    async def knowledge_lookup_totals(
        self, identities: Collection[tuple[str, str]]
    ) -> tuple[dict[tuple[str, str], tuple[int, datetime | None]], int]: ...


def unused_knowledge(
    store: KnowledgeStore,
    session_store: LookupTotals,
    *,
    namespace: str,
    access_scope: KnowledgeAccessScope,
    unused_for: timedelta,
    labels: dict[str, str] | None = None,
    reason: str = "unused",
    max_entries: int | None = None,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> KnowledgeFlagProducer:
    """A producer that flags active entries no search has returned for ``unused_for``.

    Lookups are the ``knowledge.lookup`` events the session store keeps, so set
    ``unused_for`` no longer than its retention: a lookup older than the retained events
    doesn't count. An entry created or revised within ``unused_for`` isn't flagged. It
    reads every active entry a list page at a time, so it holds one page (rows, each
    entry whole), its findings and the ids it covered. With ``max_entries``, when the namespace holds more active
    entries than that, the check is incomplete and the flags it raised before on current,
    active revisions stay as they are.
    """

    knowledge_flag_reason(reason)
    if max_entries is not None and (type(max_entries) is not int or max_entries < 1):
        raise ValueError("max_entries must be a positive int or None.")
    if unused_for <= timedelta(0):
        raise ValueError("unused_for must be positive.")
    scope_labels = dict(labels or {})
    days = max(1, unused_for // timedelta(days=1))

    async def pages() -> AsyncIterator[tuple[list[KnowledgeEntry], bool | None]]:
        """Each page of active entries, with whether the read is complete once it ends
        (``None`` while more follow)."""

        if max_entries is not None:
            entries, complete = await _active_entries(
                store,
                namespace=namespace,
                labels=scope_labels,
                access_scope=access_scope,
                max_entries=max_entries,
            )
            yield entries, complete
            return
        seen: set[str] = set()
        cursor: str | None = None
        while True:
            result = await store.list_entries(
                _active_entries_query(namespace, scope_labels, cursor), access_scope=access_scope
            )
            # An entry that moved in the list while the scan ran is judged once.
            page = [
                item.entry
                for item in result.entries
                if item.entry.status == KnowledgeStatus.ACTIVE and item.entry.id not in seen
            ]
            seen.update(entry.id for entry in page)
            if not (result.truncated and result.entries):
                # A page cut short by its byte bound with no entry on it can't advance.
                yield page, not result.truncated
                return
            yield page, None
            cursor = encode_knowledge_list_cursor(result.entries[-1].entry)
            # Judged by now: let the page go before the next one is read, so only one is
            # held at a time.
            page.clear()
            del result

    async def scan() -> KnowledgeFlagScan:
        threshold = clock() - unused_for
        findings: list[KnowledgeFlagFinding] = []
        covered: set[str] = set()
        complete = False
        async for entries, done in pages():
            covered.update(entry.id for entry in entries)
            findings.extend(await judge(entries, threshold))
            if done is not None:
                complete = done
        return KnowledgeFlagScan(
            findings=tuple(findings), complete=complete, covered=frozenset(covered)
        )

    async def judge(
        entries: list[KnowledgeEntry], threshold: datetime
    ) -> list[KnowledgeFlagFinding]:
        if not entries:
            return []
        totals, _ = await session_store.knowledge_lookup_totals(
            [(namespace, entry.id) for entry in entries]
        )
        findings = []
        for entry in entries:
            _, last_lookup = totals.get((namespace, entry.id), (0, None))
            activity = [entry.created_at, entry.updated_at, entry.last_used_at, last_lookup]
            if max(moment for moment in activity if moment is not None) > threshold:
                continue
            findings.append(
                KnowledgeFlagFinding(
                    ref=KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision),
                    reason=reason,
                    title=f"Knowledge not used for {days} days",
                    text=(
                        f"No search returned {entry.id} (revision {entry.revision}) since "
                        f"{threshold.date().isoformat()}. Keep it, edit it or retire it."
                    ),
                    severity="info",
                    kind="low_usage",
                    threshold_at=threshold,
                )
            )
        return findings

    return KnowledgeFlagProducer(
        id="cayu.unused-knowledge", version="1", reasons=frozenset({reason}), scan=scan
    )


__all__ = [
    "MAX_KNOWLEDGE_FLAG_EXISTENCE_CHECKS",
    "MAX_KNOWLEDGE_FLAG_SETTLE_READS",
    "KnowledgeFlagFinding",
    "KnowledgeFlagMaintenance",
    "KnowledgeFlagMaintenanceResult",
    "KnowledgeFlagProducer",
    "KnowledgeFlagScan",
    "LookupTotals",
    "run_knowledge_flag_maintenance_worker",
    "unused_knowledge",
]
