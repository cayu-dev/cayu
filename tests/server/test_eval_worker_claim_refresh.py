"""A busy SQLite writer is not evidence that the owner lost its claim."""

import asyncio
import sqlite3

from tests.evals.test_corpus_execution import _corpus, _provider, _target
from tests.server.test_server_evals import _bound_eval_invocation, _evals_config

from cayu.evals.store import (
    EvalRunInvocation,
    EvalRunRecoveryPolicyV1,
    EvalRunRequest,
    EvalStoreTransientContention,
)
from cayu.server.evals_worker import EvalRunCoordinator
from cayu.storage.evals_sqlite import SQLiteEvalStore, SQLiteEvalWriterContentionPolicy


def test_contended_refresh_before_dispatch_keeps_the_only_attempt(sqlite_resources):
    async def run():
        async with sqlite_resources as resources:
            busy = asyncio.Event()

            class Store(SQLiteEvalStore):
                async def heartbeat_run(self, claim, **options):
                    if busy.is_set():
                        return await super().heartbeat_run(claim, **options)
                    # Block just the first full heartbeat. Release the writer as
                    # soon as its contention budget runs out, well within the lease.
                    with writer:
                        writer.execute("BEGIN IMMEDIATE")
                        try:
                            return await super().heartbeat_run(claim, **options)
                        except EvalStoreTransientContention:
                            busy.set()
                            raise

            store = resources.own(
                Store(
                    resources.path(),
                    writer_contention_policy=SQLiteEvalWriterContentionPolicy(
                        max_wait_seconds=0.1, lock_attempt_seconds=0.02
                    ),
                )
            )
            writer = resources.own(sqlite3.connect(store.path), kind="connection")
            provider = _provider(trials=1)
            target = _target(provider)
            corpus = _corpus(trials=1)
            await store.save_corpus(corpus, redact_json=target.app.redact_json)
            request = EvalRunRequest(
                run_id="checkpoint-only",
                idempotency_key="sha256:" + "5" * 64,
                corpus_revision=corpus.revision,
                target_key=target.key,
                suite_id=corpus.suites[0].id,
                suite_revision=corpus.suites[0].revision,
                max_concurrency=1,
                invocation=await _bound_eval_invocation(
                    target, EvalRunInvocation(recovery_policy=EvalRunRecoveryPolicyV1())
                ),
            )
            await store.admit_run(request, redact_json=target.app.redact_json)
            worker = EvalRunCoordinator(_evals_config(target, store, lease_seconds=2))
            try:
                await asyncio.wait_for(worker.run_until_idle(), 10)
                assert busy.is_set()
                result = await store.load_result(request.run_id)
                assert result is not None
                trial = result.run.cases[0].trials[0]
                assert (trial.status, len(provider.requests)) == ("passed", 1), trial.code
            finally:
                await worker.stop()

    asyncio.run(run())
