"""A maintenance merge carries what its sources rest on onto the replacement, so merging
works where the application requires a basis, and the merged entry is rechecked like them."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from cayu.knowledge.checks import (
    KnowledgeBasisRefresh,
    KnowledgeCheck,
    KnowledgeChecks,
    KnowledgeCheckSubject,
    KnowledgeCheckVerdict,
)
from cayu.knowledge.maintenance import (
    KnowledgeMaintenanceCandidateSignal,
    KnowledgeMaintenanceRouter,
    KnowledgeMaintenanceRouterConfig,
    KnowledgeMaintenanceRoutingRequest,
    KnowledgeMaintenanceSignalKind,
)
from cayu.knowledge.maintenance_governance import (
    KnowledgeMaintenanceGovernanceDecision,
    KnowledgeMaintenanceGovernanceDisposition,
    KnowledgeMaintenanceGovernor,
)
from cayu.knowledge.maintenance_persistence import (
    KnowledgeMaintenanceProposalPublisher,
    KnowledgeMaintenanceProposalPublisherConfig,
)
from cayu.knowledge.maintenance_planning import (
    KnowledgeMaintenanceEvaluationVerdict,
    KnowledgeMaintenanceEvaluatorDecision,
    KnowledgeMaintenanceEvaluatorOutput,
    KnowledgeMaintenanceEvidenceMapping,
    KnowledgeMaintenanceInferenceUsage,
    KnowledgeMaintenancePlanDraft,
    KnowledgeMaintenancePlanEndpoint,
    KnowledgeMaintenancePlanEndpointKind,
    KnowledgeMaintenancePlannerOutput,
    KnowledgeMaintenancePlanningConfig,
    KnowledgeMaintenancePlanningOutcome,
    KnowledgeMaintenancePlanningWorkflow,
    KnowledgeMaintenanceRelationDraft,
    KnowledgeMaintenanceReplacementDraft,
)
from cayu.knowledge.on_change import recheck_knowledge_on_change
from cayu.knowledge.records import (
    MAX_KNOWLEDGE_BASIS_ITEMS,
    MAX_KNOWLEDGE_BASIS_JSON_BYTES,
    MAX_KNOWLEDGE_BASIS_REFERENCE_BYTES,
    KnowledgeBasisItem,
    KnowledgeBasisRequired,
    KnowledgeBasisRequirement,
    validity_for_merged_text,
)
from cayu.knowledge.search import KnowledgeListQuery
from cayu.notices import InMemoryNoticeStore
from cayu.storage import (
    InMemoryKnowledgeStore,
    KnowledgeAccessScope,
    KnowledgeActorType,
    KnowledgeEntry,
    KnowledgeGovernanceConfig,
    KnowledgeGovernanceMode,
    KnowledgeMaintenanceDecision,
    KnowledgeMaintenanceDecisionKind,
    KnowledgeRelationKind,
    KnowledgeReviewWorkflow,
    KnowledgeRevisionRef,
    KnowledgeStatus,
    KnowledgeVisibility,
    PostgresKnowledgeStore,
    SQLiteKnowledgeStore,
)
from cayu.storage import migrations as schema

_NAMESPACE = "catalog"
_LABELS = {"team": "catalog"}
_NOW = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=1)
_EARLY = _NOW - timedelta(days=20)
_LATE = _NOW - timedelta(days=2)
_PRIVILEGED = KnowledgeAccessScope.privileged()
_ROUTING_SCOPE = KnowledgeAccessScope.for_namespace(
    _NAMESPACE,
    required_labels=_LABELS,
    allowed_visibilities=[KnowledgeVisibility.PROJECT],
    allowed_statuses=[KnowledgeStatus.ACTIVE],
    include_expired=True,
)
_REVIEW_SCOPE = KnowledgeAccessScope.for_namespace(
    _NAMESPACE,
    required_labels=_LABELS,
    allowed_visibilities=[KnowledgeVisibility.PROJECT],
    allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING],
    include_expired=True,
)
_REQUIRED = KnowledgeBasisRequirement(exempt_kinds=("preference",))


def _item(kind: str, reference: str, fingerprint: str | None, observed_at: datetime):
    return KnowledgeBasisItem(
        kind=kind, reference=reference, fingerprint=fingerprint, observed_at=observed_at
    )


def _open(backend: str, tmp_path, request, requirement: KnowledgeBasisRequirement | None) -> Any:
    if backend == "memory":
        return InMemoryKnowledgeStore(basis_requirement=requirement)
    if backend == "sqlite":
        return SQLiteKnowledgeStore(tmp_path / "knowledge.db", basis_requirement=requirement)
    return PostgresKnowledgeStore(
        request.getfixturevalue("postgres_test_dsn"),
        min_size=1,
        max_size=4,
        schema_mode=schema.SchemaMode.CREATE,
        basis_requirement=requirement,
    )


async def _close(store: Any) -> None:
    close = getattr(store, "close", None)
    if close is not None:
        await close()


class _Planner:
    def __init__(self, kind: str, relations: dict[str, KnowledgeRelationKind]) -> None:
        self.kind = kind
        self.relations = relations

    async def propose_maintenance(self, request):
        sources = tuple(candidate.reference for candidate in request.snapshot.candidates)
        mappings = tuple(
            KnowledgeMaintenanceEvidenceMapping(
                id=f"claim:{index}",
                claim=f"Merged claim from source {index}.",
                source_references=(reference,),
            )
            for index, reference in enumerate(sources)
        )
        relations = tuple(
            KnowledgeMaintenanceRelationDraft(
                id=f"relation:{index}",
                subject=KnowledgeMaintenancePlanEndpoint(
                    kind=KnowledgeMaintenancePlanEndpointKind.REPLACEMENT
                ),
                object=KnowledgeMaintenancePlanEndpoint(
                    kind=KnowledgeMaintenancePlanEndpointKind.SOURCE, reference=reference
                ),
                kind=self.relations.get(reference.entry_id, KnowledgeRelationKind.SUPERSEDES),
                evidence_mapping_ids=(mappings[index].id,),
            )
            for index, reference in enumerate(sources)
        )
        return KnowledgeMaintenancePlannerOutput(
            plan=KnowledgeMaintenancePlanDraft(
                id="merge-plan",
                routing_request_fingerprint=request.snapshot.routing_request_fingerprint,
                routing_result_fingerprint=request.snapshot.routing_result_fingerprint,
                configuration_fingerprint=request.configuration_fingerprint,
                policy_id=request.snapshot.policy_id,
                source_references=sources,
                replacement=KnowledgeMaintenanceReplacementDraft(
                    text="Standard shipping is free over 50 and takes three days.",
                    title="Standard shipping",
                    kind=self.kind,
                ),
                relations=relations,
                evidence_mappings=mappings,
                rationale="The two entries say parts of one rule.",
                evidence_summary="Each claim maps to an exact source revision.",
            ),
            usage=KnowledgeMaintenanceInferenceUsage(),
        )


class _Evaluator:
    async def evaluate_maintenance_plan(self, request):
        return KnowledgeMaintenanceEvaluatorOutput(
            decision=KnowledgeMaintenanceEvaluatorDecision(
                plan_fingerprint=request.plan.fingerprint,
                routing_result_fingerprint=request.planner_input.snapshot.routing_result_fingerprint,
                configuration_fingerprint=request.planner_input.configuration_fingerprint,
                verdict=KnowledgeMaintenanceEvaluationVerdict.ACCEPTED,
            ),
            usage=KnowledgeMaintenanceInferenceUsage(),
        )


def _source(entry_id: str, *, kind: str = "fact", **validity: Any) -> KnowledgeEntry:
    return KnowledgeEntry(
        id=entry_id,
        text=f"What {entry_id} says about shipping.",
        namespace=_NAMESPACE,
        labels=_LABELS,
        kind=kind,
        visibility=KnowledgeVisibility.PROJECT,
        created_at=_EARLY,
        updated_at=_EARLY,
        **validity,
    )


async def _publish(
    store: Any,
    sources: list[KnowledgeEntry],
    *,
    kind: str = "fact",
    kept: tuple[str, ...] = (),
    relations: dict[str, KnowledgeRelationKind] | None = None,
    scope: KnowledgeAccessScope = _REVIEW_SCOPE,
    **publisher_options: Any,
):
    """Route, plan and publish a merge of ``sources`` (created here) and ``kept`` (ids
    already in the store), through the maintenance workflow's own entry points. The new note
    supersedes each, unless ``relations`` says otherwise by id."""

    for source in sources:
        await store.create_entry(source, access_scope=_PRIVILEGED)
    source_ids = [*kept, *(source.id for source in sources)]
    request = KnowledgeMaintenanceRoutingRequest(
        id="merge-routing",
        policy_id="merge-v1",
        namespace=_NAMESPACE,
        labels=_LABELS,
        access_scope=_ROUTING_SCOPE,
        signals=tuple(
            KnowledgeMaintenanceCandidateSignal(
                id=f"signal:{source_id}",
                kind=KnowledgeMaintenanceSignalKind.EXACT_REFERENCE,
                references=(KnowledgeRevisionRef(entry_id=source_id, revision=1),),
                producer_id="test-suite",
                producer_version="1",
                reason_code="explicit_review",
                observed_at=_NOW,
            )
            for source_id in source_ids
        ),
        created_at=_NOW,
    )
    count = len(source_ids)
    routing = await KnowledgeMaintenanceRouter(
        store,
        config=KnowledgeMaintenanceRouterConfig(
            max_signals=count,
            max_candidate_reads=count,
            max_candidates=count,
            max_candidate_bytes=1_048_576,
            max_concurrency=count,
        ),
    ).route(request)
    planning = await KnowledgeMaintenancePlanningWorkflow(
        store,
        planner=_Planner(kind, relations or {}),
        evaluator=_Evaluator(),
        config=KnowledgeMaintenancePlanningConfig(
            planner_id="test-planner",
            planner_version="1",
            evaluator_id="test-evaluator",
            evaluator_version="1",
            planner_model_ids=("test-model",),
            evaluator_model_ids=("test-model",),
            allowed_replacement_kinds=(kind,),
        ),
        clock=lambda: _NOW,
    ).plan(request, routing)
    assert planning.outcome is KnowledgeMaintenancePlanningOutcome.ACCEPTED
    publisher = KnowledgeMaintenanceProposalPublisher(
        store,
        access_scope=scope,
        config=KnowledgeMaintenanceProposalPublisherConfig(
            publisher_id="test-publisher", publisher_version="1"
        ),
        **publisher_options,
    )
    return await publisher.publish(request, routing, planning)


async def _approve(store: Any, publication) -> KnowledgeEntry:
    proposal = publication.proposal
    await KnowledgeReviewWorkflow(
        store, access_scope=_REVIEW_SCOPE, namespace=_NAMESPACE, labels=_LABELS
    ).decide_maintenance(
        proposal,
        KnowledgeMaintenanceDecision(
            operation_id="merge-approval",
            proposal_id=proposal.id,
            proposal_fingerprint=proposal.fingerprint,
            kind=KnowledgeMaintenanceDecisionKind.APPROVE,
            reviewer_type=KnowledgeActorType.USER,
            reviewer="catalog-owner",
            reason="The merged rule was reviewed against both entries.",
            decided_at=_NOW + timedelta(minutes=1),
        ),
    )
    merged = await store.get_entry(publication.replacement.id, access_scope=_REVIEW_SCOPE)
    assert merged is not None
    return merged


class _ShippingRows:
    """The application's check: rechecks every shipping row an entry rests on."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, list[tuple[str, str, str | None]]]] = []

    async def __call__(self, subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        self.seen.append(
            (
                subject.entry.id,
                [(i.kind, i.reference, i.fingerprint) for i in subject.validity.basis],
            )
        )
        return KnowledgeCheckVerdict.still_correct(
            refreshed=[
                KnowledgeBasisRefresh(kind="shipping_row", reference="rates/free", fingerprint="v3")
            ]
        )


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_a_merge_rests_on_its_sources_and_is_rechecked_like_them(
    backend, tmp_path, request
) -> None:
    rates_early = _item("shipping_row", "rates/free", "v1", _EARLY)
    rates_late = _item("shipping_row", "rates/free", "v2", _LATE)
    times = _item("document", "shipping/times", "etag-7", _LATE)
    zones = _item("shipping_row", "zones/domestic", None, _EARLY)
    first = _source(
        "shipping-free",
        basis=[rates_early, zones],
        confidence=0.9,
        valid_until=_NOW + timedelta(days=90),
        last_confirmed_at=_EARLY,
    )
    second = _source(
        "shipping-times", basis=[times, rates_late], valid_until=_NOW + timedelta(days=30)
    )
    third = _source("shipping-zones", basis=[zones.model_copy(update={"observed_at": _LATE})])

    async def run():
        store = _open(backend, tmp_path, request, _REQUIRED)
        try:
            publication = await _publish(store, [first, second, third])
            pending = publication.replacement
            merged = await _approve(store, publication)
            archived = [
                await store.get_entry(source.id, access_scope=_PRIVILEGED)
                for source in (first, second, third)
            ]
            unconfirmed = await store.read_confirmation(merged.id, access_scope=_PRIVILEGED)
            check = _ShippingRows()
            checks = KnowledgeChecks(
                [
                    KnowledgeCheck(
                        id="shipping-rows",
                        reasons=frozenset({"shipping_row_changed"}),
                        run=check,
                        basis_kinds=frozenset({"shipping_row"}),
                    )
                ]
            )
            notices = InMemoryNoticeStore()
            try:
                recheck = await recheck_knowledge_on_change(
                    checks,
                    store,
                    notices,
                    kind="shipping_row",
                    reference="rates/free",
                    access_scope=_PRIVILEGED,
                    deadline_seconds=30,
                )
            finally:
                await notices.close()
            confirmation = await store.read_confirmation(merged.id, access_scope=_PRIVILEGED)
            return pending, merged, archived, unconfirmed, check, recheck, confirmation
        finally:
            await _close(store)

    pending, merged, archived, unconfirmed, check, recheck, confirmation = asyncio.run(run())
    # The union, in the order first named, with every fingerprint cleared as for any new
    # text, and the earliest observation of an item several sources name.
    expected = [
        _item("shipping_row", "rates/free", None, _EARLY),
        _item("shipping_row", "zones/domestic", None, _EARLY),
        _item("document", "shipping/times", None, _LATE),
    ]
    for entry in (pending, merged):
        assert entry.basis == expected
        assert entry.valid_until == _NOW + timedelta(days=30)
        assert entry.last_confirmed_at is None
        # Two of the sources don't say how sure they are, so neither does the merged text.
        assert entry.confidence is None
    assert merged.status is KnowledgeStatus.ACTIVE and merged.revision == 2
    assert unconfirmed is None
    # The superseded sources are archived with what they rested on.
    assert [entry.basis for entry in archived] == [first.basis, second.basis, third.basis]
    assert all(entry.status is KnowledgeStatus.ARCHIVED for entry in archived)
    # Only the merged entry is current and active, and the check applies to it and sees its
    # whole basis, then confirms it with what it found.
    assert check.seen == [
        (merged.id, [(i.kind, i.reference, i.fingerprint) for i in expected]),
    ]
    assert recheck.confirmed == 1
    assert confirmation is not None and confirmation.entry_revision == merged.revision
    refreshed = {(i.kind, i.reference): i.fingerprint for i in confirmation.basis}
    assert refreshed[("shipping_row", "rates/free")] == "v3"


class _ApprovingPolicy:
    async def decide_maintenance(self, request):
        return KnowledgeMaintenanceGovernanceDecision(
            request_sha256=request.fingerprint,
            disposition=KnowledgeMaintenanceGovernanceDisposition.APPROVE,
            policy_identity="catalog-maintenance-policy",
            policy_version="1",
            code="policy_approve",
        )


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_a_policy_approved_merge_keeps_the_basis_decided_from_the_sources(
    backend, tmp_path, request
) -> None:
    rates = _item("shipping_row", "rates/free", "v1", _EARLY)
    times = _item("document", "shipping/times", "etag-7", _LATE)

    async def run():
        store = _open(backend, tmp_path, request, _REQUIRED)
        try:
            publication = await _publish(
                store,
                [_source("shipping-free", basis=[rates]), _source("shipping-times", basis=[times])],
            )
            receipt = await KnowledgeMaintenanceGovernor(
                store,
                config=KnowledgeGovernanceConfig(
                    mode=KnowledgeGovernanceMode.AUTONOMOUS,
                    policy_identity="catalog-maintenance-policy",
                    policy_version="1",
                ),
                policy=_ApprovingPolicy(),
            ).govern(
                operation_id="merge-governed",
                proposal_id=publication.proposal.id,
                access_scope=_REVIEW_SCOPE,
            )
            merged = await store.get_entry(publication.replacement.id, access_scope=_REVIEW_SCOPE)
            return receipt, merged
        finally:
            await _close(store)

    receipt, merged = asyncio.run(run())
    assert receipt is not None
    assert merged is not None and merged.status is KnowledgeStatus.ACTIVE
    assert merged.basis == [
        rates.model_copy(update={"fingerprint": None}),
        times.model_copy(update={"fingerprint": None}),
    ]


async def _replacements(store: Any) -> list[str]:
    page = await store.list_entries(
        KnowledgeListQuery(statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING], limit=100),
        access_scope=_PRIVILEGED,
    )
    return [
        item.entry.id
        for item in page.entries
        if item.entry.id.startswith("maintenance-replacement-")
    ]


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_under_the_rule_a_source_without_a_basis_refuses_the_merge(
    backend, tmp_path, request
) -> None:
    based = _source("shipping-free", basis=[_item("shipping_row", "rates/free", "v1", _EARLY)])

    async def run():
        if backend != "memory":
            # The bare source was kept before the rule was turned on.
            before = _open(backend, tmp_path, request, None)
            try:
                await before.create_entry(_source("shipping-legacy"), access_scope=_PRIVILEGED)
            finally:
                await _close(before)
            store = _open(backend, tmp_path, request, _REQUIRED)
        else:
            store = InMemoryKnowledgeStore(
                [_source("shipping-legacy")], basis_requirement=_REQUIRED
            )
        try:
            with pytest.raises(KnowledgeBasisRequired) as refused:
                await _publish(store, [based], kept=("shipping-legacy",))
            return refused.value, await _replacements(store)
        finally:
            await _close(store)

    refused, replacements = asyncio.run(run())
    assert refused.entry_id == "shipping-legacy"
    assert "says nothing it rests on" in str(refused)
    assert replacements == []


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_an_exempt_source_never_blocks_and_an_exempt_replacement_needs_nothing(
    backend, tmp_path, request
) -> None:
    rates = _item("shipping_row", "rates/free", "v1", _EARLY)

    async def run():
        store = _open(backend, tmp_path, request, _REQUIRED)
        try:
            # A preference rests on nothing a check could read again, so it doesn't block a
            # fact that rests on what the other source rests on.
            merged = await _publish(
                store,
                [
                    _source("shipping-free", basis=[rates]),
                    _source("shipping-preference", kind="preference"),
                ],
            )
            return merged.replacement
        finally:
            await _close(store)

    replacement = asyncio.run(run())
    assert replacement.basis == [rates.model_copy(update={"fingerprint": None})]


def test_an_exempt_replacement_may_merge_sources_without_a_basis() -> None:
    async def run():
        store = InMemoryKnowledgeStore(
            [_source("likes-short"), _source("likes-plain")], basis_requirement=_REQUIRED
        )
        merged = await _publish(store, [], kind="preference", kept=("likes-short", "likes-plain"))
        return merged.replacement

    replacement = asyncio.run(run())
    assert replacement.kind == "preference" and replacement.basis == []


def test_without_the_rule_bare_sources_merge_as_before() -> None:
    async def run():
        store = InMemoryKnowledgeStore([_source("a"), _source("b")])
        return (await _publish(store, [], kept=("a", "b"))).replacement

    replacement = asyncio.run(run())
    assert replacement.basis == [] and replacement.valid_until is None


def test_a_union_beyond_the_basis_bounds_refuses_the_merge_and_writes_nothing() -> None:
    half = MAX_KNOWLEDGE_BASIS_ITEMS // 2 + 1
    first = _source(
        "rows-a", basis=[_item("shipping_row", f"a/{n}", None, _EARLY) for n in range(half)]
    )
    second = _source(
        "rows-b", basis=[_item("shipping_row", f"b/{n}", None, _EARLY) for n in range(half)]
    )

    async def run():
        store = InMemoryKnowledgeStore(basis_requirement=_REQUIRED)
        with pytest.raises(ValueError, match="MAX_KNOWLEDGE_BASIS_ITEMS") as refused:
            await _publish(store, [first, second])
        return refused.value, await _replacements(store)

    refused, replacements = asyncio.run(run())
    assert f"{2 * half} distinct items" in str(refused)
    assert replacements == []


def test_the_union_is_refused_past_the_byte_bound_too() -> None:
    # Few enough items, but each reference at its own bound: the union passes the item
    # count and not the canonical size of one basis.
    long = "r" * (MAX_KNOWLEDGE_BASIS_REFERENCE_BYTES - 8)
    per_source = MAX_KNOWLEDGE_BASIS_JSON_BYTES // MAX_KNOWLEDGE_BASIS_REFERENCE_BYTES - 1
    sources = [
        _source(
            f"s{s}",
            basis=[_item("row", f"{s}/{n}/{long}", None, _EARLY) for n in range(per_source)],
        )
        for s in range(2)
    ]
    with pytest.raises(ValueError, match=str(MAX_KNOWLEDGE_BASIS_JSON_BYTES)):
        validity_for_merged_text(sources)


def test_merged_validity_takes_the_earliest_date_and_observation() -> None:
    validity = validity_for_merged_text(
        [
            _source("a", basis=[_item("row", "x", "v2", _LATE)], valid_until=_NOW),
            _source("b", basis=[_item("row", "x", "v1", _EARLY)]),
            _source("c", valid_until=_NOW - timedelta(days=1)),
        ]
    )
    assert validity == {
        "basis": [_item("row", "x", None, _EARLY)],
        "valid_until": _NOW - timedelta(days=1),
        "last_confirmed_at": None,
    }
    assert validity_for_merged_text([_source("bare")]) == {
        "basis": [],
        "valid_until": None,
        "last_confirmed_at": None,
    }
