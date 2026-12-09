"""Shared store contract for what a curated proposal rests on and until when it holds."""

from __future__ import annotations

from datetime import UTC, datetime

from cayu.knowledge.curator import (
    KnowledgeCurator,
    KnowledgeCuratorConfig,
    LearningBatch,
    LearningCandidate,
    LearningCandidateOutcome,
    LearningDecision,
    LearningSignal,
    LearningSourceReference,
    LearningVerdict,
)
from cayu.knowledge.records import KnowledgeBasisItem, KnowledgeStatus
from cayu.storage import KnowledgeReviewWorkflow

_PROCESSED = datetime(2026, 8, 24, 2, 0, tzinfo=UTC)
_OBSERVED = datetime(2026, 8, 23, 18, 30, 15, 123456, tzinfo=UTC)
CURATED_VALID_UNTIL = datetime(2027, 3, 31, tzinfo=UTC)
CURATED_BASIS = (
    KnowledgeBasisItem(
        kind="repository",
        reference="github.com/example/app.git",
        fingerprint="3f2a9c1d",
        observed_at=_OBSERVED,
    ),
    KnowledgeBasisItem(
        kind="file",
        reference="migrations/0042_orders.py",
        fingerprint="sha256:4be1",
        observed_at=_OBSERVED,
    ),
    KnowledgeBasisItem(kind="runbook", reference="deploys/order-service", observed_at=_OBSERVED),
)


def _signal() -> LearningSignal:
    return LearningSignal(
        id="signal-basis",
        deduplication_key="dedupe:signal-basis",
        kind="deployment_failure",
        scope="project:example",
        summary="A deploy failed because migrations ran after the service started.",
        source_references=(
            LearningSourceReference(
                source_type="session",
                source_id="session-basis",
                source_hash="sha256:session-basis",
            ),
        ),
        occurred_at=_PROCESSED,
    )


def curated_candidate(
    proposal_key: str = "migrations-first",
    *,
    basis: tuple[KnowledgeBasisItem, ...] = CURATED_BASIS,
    valid_until: datetime | None = CURATED_VALID_UNTIL,
) -> LearningCandidate:
    return LearningCandidate(
        proposal_key=proposal_key,
        text="Run database migrations before starting the new order-service revision.",
        signal_ids=("signal-basis",),
        kind="procedure",
        basis=basis,
        valid_until=valid_until,
    )


class _Generator:
    def __init__(self, candidates: list[LearningCandidate]) -> None:
        self.candidates = candidates

    async def generate_candidates(self, batch: LearningBatch) -> list[LearningCandidate]:
        return list(self.candidates)


class _Evaluator:
    async def evaluate_candidate(self, candidate, signals) -> LearningDecision:
        return LearningDecision(verdict=LearningVerdict.ACCEPTED, code="supported")


def _curator(store, candidates: list[LearningCandidate]) -> KnowledgeCurator:
    return KnowledgeCurator(
        store,
        candidate_generator=_Generator(candidates),
        evaluator=_Evaluator(),
        config=KnowledgeCuratorConfig(
            candidate_generator_identity="test.generator.v1",
            evaluator_identity="test.evaluator.v1",
            namespace="project:example",
        ),
        clock=lambda: _PROCESSED,
    )


async def curate(store, *candidates: LearningCandidate):
    async with _curator(store, list(candidates)) as curator:
        return await curator.curate(LearningBatch(id="batch-basis", signals=(_signal(),)))


async def assert_curated_validity_conformance(store) -> str:
    """A candidate's basis and ``valid_until`` reach the entry the curator writes.

    Returns the curated entry's id, kept pending and then approved.
    """

    plain = curated_candidate("migrations-plain", basis=(), valid_until=None)
    first = await curate(store, curated_candidate(), plain)
    assert [result.outcome for result in first.candidates] == [
        LearningCandidateOutcome.PENDING_PERSISTED,
        LearningCandidateOutcome.PENDING_PERSISTED,
    ]
    entry_id = first.candidates[0].entry_id
    assert entry_id is not None
    for revision in (None, 1):
        stored = await store.get_entry(entry_id, revision=revision)
        assert stored is not None and stored.status is KnowledgeStatus.PENDING
        assert stored.basis == list(CURATED_BASIS)
        assert stored.valid_until == CURATED_VALID_UNTIL
        assert stored.last_confirmed_at is None
    # A candidate without them writes an entry without them, as before.
    plain_entry = await store.get_entry(first.candidates[1].entry_id)
    assert plain_entry is not None
    assert plain_entry.basis == [] and plain_entry.valid_until is None

    # Replaying the same candidates finds the same revisions and writes nothing new.
    replay = await curate(store, curated_candidate(), plain)
    assert [result.outcome for result in replay.candidates] == [
        LearningCandidateOutcome.EXISTING_PENDING,
        LearningCandidateOutcome.EXISTING_PENDING,
    ]
    assert [result.entry_id for result in replay.candidates] == [
        result.entry_id for result in first.candidates
    ]
    assert [result.entry_revision for result in replay.candidates] == [1, 1]

    # The same proposal resting on something else is another proposal, not a retry.
    moved = CURATED_BASIS[1].model_copy(update={"fingerprint": "sha256:9c07"})
    changed = await curate(
        store, curated_candidate(basis=(CURATED_BASIS[0], moved, CURATED_BASIS[2]))
    )
    assert changed.candidates[0].outcome is LearningCandidateOutcome.CONFLICT
    assert changed.candidates[0].code == "published_proposal_conflict"
    later = await curate(store, curated_candidate(valid_until=datetime(2027, 6, 30, tzinfo=UTC)))
    assert later.candidates[0].outcome is LearningCandidateOutcome.CONFLICT

    # Keeping the proposal keeps what it rests on.
    approved = await KnowledgeReviewWorkflow(store, namespace="project:example").approve(
        entry_id,
        operation_id="approve-migrations-first",
        reviewer_identity="release-reviewer",
        reviewer_version="1",
    )
    assert approved.entry.status is KnowledgeStatus.ACTIVE
    assert approved.entry.basis == list(CURATED_BASIS)
    assert approved.entry.valid_until == CURATED_VALID_UNTIL
    active = await store.get_entry(entry_id)
    assert active is not None and active.status is KnowledgeStatus.ACTIVE
    assert active.basis == list(CURATED_BASIS)
    assert active.valid_until == CURATED_VALID_UNTIL
    after_approval = await curate(store, curated_candidate())
    assert after_approval.candidates[0].outcome is LearningCandidateOutcome.EXISTING_ACTIVE
    return entry_id
