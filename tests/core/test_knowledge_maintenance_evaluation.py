"""The maintenance evaluation agrees with what a reviewer's rejection leaves behind."""

from __future__ import annotations

from typing import Any

import pytest

from cayu.evals.knowledge_maintenance import (
    KNOWLEDGE_MAINTENANCE_EVALUATION_CORPUS_SCHEMA_VERSION,
    KnowledgeMaintenanceEvaluationCorpus,
    run_knowledge_maintenance_evaluation,
)
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore
from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore

pytestmark = pytest.mark.anyio

_REJECTED: dict[str, Any] = {
    "id": "reviewer-rejection",
    "scenario": "reviewer_rejection",
    "entries": [
        {"id": "reviewer-rejection:a", "text": "Atlas exports default to CSV. EXPORT_FORMAT_CSV"},
        {
            "id": "reviewer-rejection:b",
            "text": "The default Atlas export format is CSV. EXPORT_FORMAT_CSV",
        },
        {
            "id": "reviewer-rejection:distractor",
            "text": "Atlas imports accept JSON. IMPORT_FORMAT_JSON",
        },
    ],
    "source_entry_ids": ["reviewer-rejection:a", "reviewer-rejection:b"],
    "signal_kind": "duplicate_hint",
    "expected_routed_entry_ids": ["reviewer-rejection:a", "reviewer-rejection:b"],
    "replacement_title": "Atlas export format",
    "replacement_text": "Atlas exports default to CSV. EXPORT_FORMAT_CSV",
    "claims": [
        {
            "id": "export_csv",
            "text": "Atlas exports default to CSV.",
            "source_entry_ids": ["reviewer-rejection:a", "reviewer-rejection:b"],
        }
    ],
    "dispositions": [
        {"source_entry_id": "reviewer-rejection:a", "relation_kind": "supersedes"},
        {"source_entry_id": "reviewer-rejection:b", "relation_kind": "supersedes"},
    ],
    "evaluator_verdict": "accepted",
    "review_decision": "reject",
    "advance_source_before_review": None,
    "recall_query": "EXPORT_FORMAT_CSV",
}


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
async def test_a_rejected_merge_is_evaluated_as_the_store_settles_it(tmp_path, backend) -> None:
    corpus = KnowledgeMaintenanceEvaluationCorpus.model_validate(
        {
            "schema_version": KNOWLEDGE_MAINTENANCE_EVALUATION_CORPUS_SCHEMA_VERSION,
            "corpus_revision": "1",
            "origin": "hermetic_public",
            "cases": [_REJECTED],
        }
    )
    store: Any = (
        InMemoryKnowledgeStore()
        if backend == "memory"
        else SQLiteKnowledgeStore(tmp_path / "knowledge.sqlite")
    )
    try:
        result = await run_knowledge_maintenance_evaluation(corpus, store, backend=backend)
    finally:
        if backend == "sqlite":
            await store.close()
    [case] = result.cases
    assert (case.storage_outcome, case.lifecycle_correct, case.lineage_correct) == (
        "rejected",
        True,
        True,
    )
    assert case.evidence_retention == 1.0
