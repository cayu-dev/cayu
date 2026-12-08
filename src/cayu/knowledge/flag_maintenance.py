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
only after a complete check. Reason codes must therefore be unique to one producer of one
pass.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from cayu.knowledge.base import KnowledgeStore
from cayu.knowledge.flags import (
    KnowledgeFlag,
    NoticeWriter,
    knowledge_flag_reason,
    list_knowledge_flags,
    raise_knowledge_flag,
    resolve_knowledge_flag,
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
from cayu.knowledge.records import KnowledgeEntry, KnowledgeRevisionRef, KnowledgeStatus
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.knowledge.search import KnowledgeListQuery, encode_knowledge_list_cursor
from cayu.notices import NoticeSeverity, NoticeStore

_LOG = logging.getLogger(__name__)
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
    owns, so its earlier flags stay as they are."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    findings: tuple[KnowledgeFlagFinding, ...] = ()
    complete: bool = True


@dataclass(frozen=True)
class KnowledgeFlagProducer:
    """A check that finds revisions that may be out of date, and the reasons it owns."""

    id: str
    version: str
    reasons: frozenset[str]
    scan: Callable[[], Awaitable[KnowledgeFlagScan]]

    def __post_init__(self) -> None:
        if not self.reasons:
            raise ValueError("A producer must own at least one reason code.")
        for reason in self.reasons:
            knowledge_flag_reason(reason)


@dataclass(frozen=True)
class KnowledgeFlagMaintenanceResult:
    """What one run raised, resolved and couldn't confirm."""

    raised: tuple[KnowledgeFlag, ...] = ()
    resolved: tuple[KnowledgeFlag, ...] = ()
    #: Findings the router rejected: the revision changed or the threshold isn't met.
    rejected: tuple[KnowledgeFlagFinding, ...] = ()
    #: Findings a routing budget left unchecked; their flags were left as they were.
    unchecked: tuple[KnowledgeFlagFinding, ...] = ()
    #: Producers whose check wasn't complete; their earlier flags were left as they were.
    incomplete: tuple[str, ...] = ()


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
        for producer in producers:
            for reason in producer.reasons:
                if reason in owners:
                    raise ValueError(
                        f"Reason {reason!r} belongs to both {owners[reason]!r} and {producer.id!r}."
                    )
                owners[reason] = producer.id
        if len({producer.id for producer in producers}) != len(producers):
            raise ValueError("Producer ids must be unique.")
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

    async def run(self, *, now: datetime | None = None) -> KnowledgeFlagMaintenanceResult:
        """Scan with every producer, then raise and resolve flags. Safe to repeat."""

        at = now or datetime.now(UTC)
        found: list[tuple[KnowledgeFlagProducer, KnowledgeFlagFinding]] = []
        complete: list[KnowledgeFlagProducer] = []
        incomplete: list[str] = []
        for producer in self._producers:
            scan = await producer.scan()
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

        confirmed, rejected, unchecked = await self._route(found, at)
        raised = [
            await raise_knowledge_flag(
                self._writer, f.ref, f.reason, f.title, text=f.flag_text, severity=f.severity
            )
            for f in confirmed
        ]
        keep = {(f.ref, f.reason) for f in (*confirmed, *unchecked)}
        owned = {reason for producer in complete for reason in producer.reasons}
        resolved = []
        if owned:
            for flag in await list_knowledge_flags(
                self._notices, statuses=("open", "acknowledged")
            ):
                if flag.reason in owned and (flag.ref, flag.reason) not in keep:
                    done = await resolve_knowledge_flag(self._writer, flag.ref, flag.reason)
                    if done is not None:
                        resolved.append(done)
        return KnowledgeFlagMaintenanceResult(
            raised=tuple(raised),
            resolved=tuple(resolved),
            rejected=tuple(rejected),
            unchecked=tuple(unchecked),
            incomplete=tuple(incomplete),
        )

    async def _route(
        self, found: list[tuple[KnowledgeFlagProducer, KnowledgeFlagFinding]], at: datetime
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
                yes, no, cut = await self._route_once(self._router, part, at)
                confirmed += yes
                rejected += no
                # A budget cut in a shared request may clear with the entry routed alone.
                for identity in cut:
                    yes, no, still = await self._route_once(
                        self._solo_router, {identity: part[identity]}, at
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
    ) -> tuple[list[KnowledgeFlagFinding], list[KnowledgeFlagFinding], list[str]]:
        """Route ``part`` once: confirmed and rejected findings, and the signal ids a budget
        or the routing deadline left unchecked."""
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
            else:
                cut.append(identity)
        return confirmed, rejected, cut


async def run_knowledge_flag_maintenance_worker(
    maintenance: KnowledgeFlagMaintenance,
    stop: asyncio.Event,
    *,
    interval_seconds: float,
    on_result: Callable[[KnowledgeFlagMaintenanceResult], object] | None = None,
) -> None:
    """Run ``maintenance`` every ``interval_seconds`` until ``stop`` is set.

    The same contract as ``run_storage_retention_worker``: a worker entrypoint with the
    ``(app, stop)`` signature wraps this loop (``cayu worker``), and nothing starts it
    implicitly. A pass with no producers has nothing to check, so the loop returns at
    once. A failed pass is logged and retried on the next interval; ``on_result`` (sync
    or async) receives every result.
    """

    if not isinstance(maintenance, KnowledgeFlagMaintenance):
        raise TypeError("maintenance must be a KnowledgeFlagMaintenance.")
    if isinstance(interval_seconds, bool) or not isinstance(interval_seconds, int | float):
        raise TypeError("interval_seconds must be a number.")
    if not 1 <= float(interval_seconds) <= 7 * 86_400:
        raise ValueError("interval_seconds must be between 1 second and 7 days.")
    if not maintenance.producer_ids:
        _LOG.info("Knowledge flag maintenance has no producers; not running.")
        return
    while not stop.is_set():
        try:
            result = await maintenance.run()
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


async def _active_entries(
    store: KnowledgeStore,
    *,
    namespace: str,
    labels: dict[str, str],
    access_scope: KnowledgeAccessScope,
    max_entries: int,
) -> tuple[list[KnowledgeEntry], bool]:
    """Up to ``max_entries`` active entries, and whether that was all of them."""

    entries: dict[str, KnowledgeEntry] = {}
    query = KnowledgeListQuery(
        namespace=namespace,
        labels=labels,
        statuses=[KnowledgeStatus.ACTIVE],
        limit=100,
        max_bytes=1_000_000,
        count_total=False,
    )
    while True:
        result = await store.list_entries(query, access_scope=access_scope)
        for item in result.entries:
            if item.entry.status == KnowledgeStatus.ACTIVE:
                entries.setdefault(item.entry.id, item.entry)
        more = result.truncated and bool(result.entries)
        if len(entries) >= max_entries:
            return list(entries.values())[:max_entries], len(entries) == max_entries and not more
        if not more:
            # A page cut short by its byte bound with no entry on it can't advance.
            return list(entries.values()), not result.truncated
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
    max_entries: int = 1000,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> KnowledgeFlagProducer:
    """A producer that flags active entries no search has returned for ``unused_for``.

    Lookups are the ``knowledge.lookup`` events the session store keeps, so set
    ``unused_for`` no longer than its retention: a lookup older than the retained events
    doesn't count. An entry created or revised within ``unused_for`` isn't flagged. When
    the namespace holds more than ``max_entries`` active entries, the check is incomplete
    and the flags it raised before stay as they are.
    """

    knowledge_flag_reason(reason)
    if unused_for <= timedelta(0):
        raise ValueError("unused_for must be positive.")
    scope_labels = dict(labels or {})
    days = max(1, unused_for // timedelta(days=1))

    async def scan() -> KnowledgeFlagScan:
        threshold = clock() - unused_for
        entries, complete = await _active_entries(
            store,
            namespace=namespace,
            labels=scope_labels,
            access_scope=access_scope,
            max_entries=max_entries,
        )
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
        return KnowledgeFlagScan(findings=tuple(findings), complete=complete)

    return KnowledgeFlagProducer(
        id="cayu.unused-knowledge", version="1", reasons=frozenset({reason}), scan=scan
    )


__all__ = [
    "KnowledgeFlagFinding",
    "KnowledgeFlagMaintenance",
    "KnowledgeFlagMaintenanceResult",
    "KnowledgeFlagProducer",
    "KnowledgeFlagScan",
    "LookupTotals",
    "run_knowledge_flag_maintenance_worker",
    "unused_knowledge",
]
