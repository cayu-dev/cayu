"""A process-local slot limit does not make a concurrent suite sequential."""

import asyncio

import pytest
from tests.server.test_eval_trial_distribution import (
    _CASE_INPUTS,
    _MAX_CONCURRENCY,
    _TRIALS,
    _admit,
    _declared,
    _runtime,
)

from cayu.evals.execution import run_corpus_suite
from cayu.evals.store import EvalRunStatus
from cayu.evals.testing import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.server.evals_worker import EvalRunCoordinator
from cayu.storage.evals_sqlite import SQLiteEvalStore


def _script():
    return ScriptedModelProvider(
        [ModelStreamEvent.text_delta(text), ModelStreamEvent.completed({"finish_reason": "stop"})]
        for text in _CASE_INPUTS.values()
        for _ in range(_TRIALS)
    )


def test_one_slot_per_worker_still_rejects_shared_positional_scripts(sqlite_resources):
    async def run():
        helping = asyncio.Event()

        class HelperStore(SQLiteEvalStore):
            async def claim_run_trial(self, *args, **kwargs):
                lease = await super().claim_run_trial(*args, **kwargs)
                if lease is not None:
                    helping.set()
                return lease

        class OwnerStore(SQLiteEvalStore):
            async def claim_run_trial(self, *args, **kwargs):
                lease = await super().claim_run_trial(*args, **kwargs)
                if lease is not None and not helping.is_set():
                    # If dispatch is allowed, give the helper the second slot
                    # before the owner starts its first, so both scripts run.
                    helper.start()
                    await helping.wait()
                return lease

        async with sqlite_resources as resources:
            store = resources.own(OwnerStore(resources.path()))
            peer = resources.own(HelperStore(resources.path()))
            first, second = _script(), _script()
            declared = _declared(first)
            runtime = _runtime(store, declared, worker_processes=_MAX_CONCURRENCY)
            corpus = await _admit(runtime, store, declared, "positional-run")
            # The same suite and target must be rejected before any dispatch.
            with pytest.raises(ValueError, match="Concurrent eval suites"):
                await run_corpus_suite(
                    declared.target, corpus, corpus.suites[0].id, max_concurrency=_MAX_CONCURRENCY
                )
            assert not first.requests
            owner = EvalRunCoordinator(runtime)
            helper = EvalRunCoordinator(
                _runtime(peer, _declared(second), worker_processes=_MAX_CONCURRENCY)
            )
            try:
                owner.start()
                record = await store.wait_for_run_terminal("positional-run", timeout_seconds=15)
                assert record is not None
                result = await store.load_result("positional-run")
                wrong = (
                    []
                    if result is None
                    else [
                        (case.case_id, trial.output.text)
                        for case in result.run.cases
                        for trial in case.trials
                        if trial.output.text != _CASE_INPUTS[case.case_id]
                    ]
                )
                calls = len(first.requests) + len(second.requests)
                assert (record.status, calls) == (EvalRunStatus.FAILED, 0), wrong
            finally:
                helping.set()
                await helper.stop()
                await owner.stop()

    asyncio.run(run())
