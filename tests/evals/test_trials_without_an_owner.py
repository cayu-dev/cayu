"""Trials belong to a run's owner, and end with its lease."""

from __future__ import annotations

import asyncio

import pytest
from tests.evals.eval_store_conformance import (
    _corpus_with_shared_trials,
    _request,
    _trial_checkpoint,
)
from tests.evals.test_corpus_execution import _corpus

from cayu.evals.store import (
    EvalRunClaimLost,
    EvalRunTrialSlot,
    InMemoryEvalStore,
)
from cayu.storage.evals_postgres import PostgresEvalStore
from cayu.storage.evals_sqlite import SQLiteEvalStore
from cayu.storage.migrations import SchemaMode
from cayu.vaults.redaction import SecretRedactor

REDACT = SecretRedactor().redact_json


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def new_store(request, tmp_path):
    if request.param == "memory":
        return InMemoryEvalStore
    if request.param == "sqlite":
        return lambda: SQLiteEvalStore(tmp_path / "evals.sqlite")
    dsn = request.getfixturevalue("postgres_test_dsn")
    return lambda: PostgresEvalStore(dsn, schema_mode=SchemaMode.CREATE)


def test_no_trial_starts_or_goes_on_after_the_owners_lease(new_store) -> None:
    async def scenario() -> None:
        store = new_store()
        try:
            corpus = _corpus_with_shared_trials(_corpus(trials=1), trials=2)
            await store.save_corpus(corpus, redact_json=REDACT)
            await store.admit_run(_request(corpus, suffix="a", concurrency=2), redact_json=REDACT)
            targets = (corpus.target_key,)
            case_id = corpus.cases[0].id
            slots = tuple(EvalRunTrialSlot(case_id=case_id, trial_number=n) for n in (1, 2))
            # The owner dies: nobody extends its lease. A helper has one trial by then.
            owner = await store.claim_run(lease_seconds=1)
            await store.open_run_trials(owner.claim, slots)
            helper = await store.claim_run_trial(targets, lease_seconds=300)
            await asyncio.sleep(1.1)
            with pytest.raises(EvalRunClaimLost):
                await store.heartbeat_run(owner.claim)

            assert await store.claim_run_trial(targets) is None
            with pytest.raises(EvalRunClaimLost, match="owner"):
                await store.heartbeat_run_trial(helper.claim)
            with pytest.raises(EvalRunClaimLost, match="owner"):
                await store.save_claimed_trial_checkpoint(
                    helper.claim, _trial_checkpoint(case_id, 1), redact_json=REDACT
                )

            # Whoever takes the run over opens its trials again.
            successor = await store.claim_run(lease_seconds=300)
            await store.open_run_trials(successor.claim, slots)
            assert (await store.claim_run_trial(targets)).claim.trial_number == 1
        finally:
            await store.close()

    asyncio.run(scenario())
