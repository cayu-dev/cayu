"""An eval claim that was committed but never returned counts for nothing."""

from __future__ import annotations

import asyncio
import threading
from contextlib import suppress

import psycopg
import pytest
from tests.evals.eval_store_conformance import _corpus_with_shared_trials, _scenario
from tests.evals.test_corpus_execution import _corpus, _provider, _target
from tests.server.test_server_evals import _bound_eval_invocation, _evals_config

from cayu.evals.store import (
    EvalRunInvocation,
    EvalRunRecoveryPolicyV1,
    EvalRunRequest,
    EvalRunStatus,
    EvalRunTrialSlot,
    EvalScenarioApprovalSubmission,
    EvalScenarioRunInvocation,
    EvalScenarioRunProgress,
    EvalScenarioTrialPhase,
    EvalScenarioTrialProgress,
)
from cayu.server.evals_worker import EvalRunCoordinator
from cayu.storage.evals_postgres import PostgresEvalStore
from cayu.storage.evals_sqlite import SQLiteEvalStore
from cayu.storage.migrations import SchemaMode
from cayu.vaults.redaction import SecretRedactor

REDACT = SecretRedactor().redact_json


@pytest.fixture(params=["sqlite", "postgres"])
def run_with_stores(request, tmp_path):
    """Run a check with the eval stores of two workers on one database."""

    def new_store():
        if request.param == "sqlite":
            return SQLiteEvalStore(tmp_path / "evals.sqlite")
        return PostgresEvalStore(
            request.getfixturevalue("postgres_test_dsn"), schema_mode=SchemaMode.CREATE
        )

    def run(check) -> None:
        async def scenario() -> None:
            stores = [new_store(), new_store()]
            try:
                for store in stores:
                    await store.load_run("nothing")
                await check(*stores)
            finally:
                for store in stores:
                    await store.close()

        asyncio.run(scenario())

    return run


async def _already_closed() -> None:
    pass


async def _lose(monkeypatch, store, claiming, meanwhile=None, *, closing=False) -> None:
    """Commit a claim and cancel its caller before the store has returned it."""

    committed = asyncio.Event()
    release = threading.Event()
    with monkeypatch.context() as patch:
        if isinstance(store, SQLiteEvalStore):
            loop = asyncio.get_running_loop()
            run = store._run

            async def held_run(operation, **kwargs):
                def held(connection):
                    result = operation(connection)
                    if not committed.is_set():
                        loop.call_soon_threadsafe(committed.set)
                        release.wait(timeout=60)
                    return result

                return await run(held, **kwargs)

            patch.setattr(store, "_run", held_run)
        else:
            commit = psycopg.AsyncConnection.commit

            async def held_commit(connection):
                await commit(connection)
                if not committed.is_set():
                    committed.set()
                    await asyncio.Event().wait()

            patch.setattr(psycopg.AsyncConnection, "commit", held_commit)
        task = asyncio.create_task(claiming)
        try:
            await asyncio.wait_for(committed.wait(), timeout=30)
            if meanwhile is not None:
                await meanwhile()
            task.cancel()
            if closing:
                # Started before the claim has seen its cancellation or left its thread.
                closed = asyncio.create_task(store.close())
                await asyncio.sleep(0)
        finally:
            release.set()
            with suppress(asyncio.CancelledError):
                await task
        assert task.cancelled()
        if closing:
            await asyncio.wait_for(closed, timeout=30)
            monkeypatch.setattr(store, "close", _already_closed)


def _request(corpus, *, invocation=None) -> EvalRunRequest:
    suite = corpus.suites[0]
    return EvalRunRequest(
        run_id="run",
        idempotency_key="sha256:" + "5" * 64,
        corpus_revision=corpus.revision,
        target_key=corpus.target_key,
        suite_id=suite.id,
        suite_revision=suite.revision,
        max_concurrency=1,
        **({} if invocation is None else {"invocation": invocation}),
    )


async def _admit(store, corpus, request) -> None:
    await store.save_corpus(corpus, redact_json=REDACT)
    await store.admit_run(request, redact_json=REDACT)


def _claim(store, corpus, method="any", lease_seconds=300):
    if method == "any":
        return store.claim_run(lease_seconds=lease_seconds)
    return store.claim_run_for_targets((corpus.target_key,), lease_seconds=lease_seconds)


@pytest.mark.parametrize("method", ["any", "targets"])
def test_a_store_that_closes_first_gives_back_a_cancelled_claim(
    method, monkeypatch, run_with_stores
) -> None:
    async def check(store, peer) -> None:
        corpus = _corpus(trials=1)
        await _admit(store, corpus, _request(corpus))
        await _lose(monkeypatch, store, _claim(store, corpus, method), closing=True)
        assert (await peer.load_run("run")).attempt_count == 0

    run_with_stores(check)


@pytest.mark.parametrize("method", ["any", "targets"])
def test_a_lost_claim_leaves_a_run_its_only_execution(method, monkeypatch, run_with_stores) -> None:
    async def check(store, peer) -> None:
        provider = _provider(trials=1)
        target = _target(provider)
        corpus = _corpus(trials=1)
        invocation = await _bound_eval_invocation(
            target, EvalRunInvocation(recovery_policy=EvalRunRecoveryPolicyV1())
        )
        await _admit(store, corpus, _request(corpus, invocation=invocation))
        admitted = await store.load_run("run")
        await _lose(monkeypatch, store, _claim(store, corpus, method))
        returned = await peer.load_run("run")
        assert returned.model_copy(update={"updated_at": admitted.updated_at}) == admitted
        worker = EvalRunCoordinator(_evals_config(target, peer))
        try:
            await asyncio.wait_for(worker.run_until_idle(), timeout=60)
        finally:
            await worker.stop()
        result = await peer.load_result("run")
        assert result is not None
        trial = result.run.cases[0].trials[0]
        assert (trial.status, len(provider.requests)) == ("passed", 1), trial.code

    run_with_stores(check)


def test_a_run_cancelled_while_its_claim_was_lost_is_cancelled(
    monkeypatch, run_with_stores
) -> None:
    async def check(store, peer) -> None:
        corpus = _corpus(trials=1)
        await _admit(store, corpus, _request(corpus))

        async def cancel() -> None:
            assert (await peer.request_cancel("run")).status is EvalRunStatus.CANCELLING

        await _lose(monkeypatch, store, _claim(store, corpus), cancel)
        assert (await peer.load_run("run")).status is EvalRunStatus.CANCELLED

    run_with_stores(check)


def test_an_approval_submitted_while_a_claim_was_lost_is_kept(monkeypatch, run_with_stores) -> None:
    async def check(store, peer) -> None:
        corpus = _corpus(trials=1)
        scenario = _scenario(corpus, text="Execute a controlled checkout.")
        await store.save_scenario(scenario, redact_json=REDACT)
        binding = "sha256:" + "b" * 64
        invocation = EvalRunInvocation(
            scenario=EvalScenarioRunInvocation(
                scenario_revision=scenario.revision,
                binding_revision=binding,
                trials=1,
                timeout_seconds=30,
            )
        )
        await _admit(store, corpus, _request(corpus, invocation=invocation))
        first = await _claim(store, corpus)
        pending = EvalScenarioTrialProgress(
            trial_number=1, phase=EvalScenarioTrialPhase.PENDING, next_event_sequence=0
        )
        await store.initialize_scenario_progress(
            first.claim,
            EvalScenarioRunProgress.create(
                scenario_revision=scenario.revision,
                binding_revision=binding,
                attempt=first.claim.epoch,
                trials=(pending,),
            ),
        )
        await store.update_scenario_trial(
            first.claim,
            EvalScenarioTrialProgress(
                trial_number=1,
                phase=EvalScenarioTrialPhase.AWAITING_APPROVAL,
                session_id="scenario-session",
                next_event_sequence=2,
                pending_event_id="approve-payment",
                pending_tool_name="charge-card",
            ),
        )
        await store.release_run(first.claim)

        async def approve() -> None:
            claimed = await peer.load_run("run")
            assert claimed.attempt_count == 2
            await peer.submit_scenario_approval(
                "run",
                EvalScenarioApprovalSubmission(
                    expected_progress_revision=claimed.scenario_progress.revision,
                    trial_number=1,
                    event_id="approve-payment",
                    decision="approve",
                    actor_id="reviewer",
                ),
            )

        await _lose(monkeypatch, store, _claim(store, corpus), approve)
        returned = await peer.load_run("run")
        assert (returned.status, returned.attempt_count) == (EvalRunStatus.QUEUED, 1)
        assert returned.scenario_progress.trials[0].approval.decision == "approve"
        second = await _claim(peer, corpus)
        assert second.claim.epoch == 2
        assert second.run.scenario_progress.trials[0].approval.decision == "approve"

    run_with_stores(check)


def test_a_give_back_after_the_lease_leaves_another_workers_claim(
    monkeypatch, run_with_stores
) -> None:
    async def check(store, peer) -> None:
        corpus = _corpus(trials=1)
        await _admit(store, corpus, _request(corpus))
        newer = []

        async def take_over() -> None:
            async with asyncio.timeout(30):
                while (lease := await _claim(peer, corpus)) is None:
                    await asyncio.sleep(0.05)
            newer.append(lease)

        await _lose(monkeypatch, store, _claim(store, corpus, lease_seconds=1), take_over)
        [lease] = newer
        assert lease.claim.epoch == 2
        assert await peer.load_run("run") == lease.run
        assert (await peer.release_run(lease.claim)).attempt_count == 2

    run_with_stores(check)


async def _open_trials(store):
    corpus = _corpus_with_shared_trials(_corpus(trials=1), trials=2)
    await _admit(store, corpus, _request(corpus))
    owner = await _claim(store, corpus)
    case_id = corpus.cases[0].id
    await store.open_run_trials(
        owner.claim, tuple(EvalRunTrialSlot(case_id=case_id, trial_number=n) for n in (1, 2))
    )
    return (corpus.target_key,)


def test_a_trial_whose_claim_was_lost_is_free_at_once(monkeypatch, run_with_stores) -> None:
    async def check(store, peer) -> None:
        targets = await _open_trials(store)
        await _lose(monkeypatch, store, store.claim_run_trial(targets))
        lease = await peer.claim_run_trial(targets)
        assert (lease.claim.trial_number, lease.claim.epoch) == (1, 2)

    run_with_stores(check)


@pytest.mark.parametrize("run_with_stores", ["postgres"], indirect=True)
@pytest.mark.parametrize("kind", ["run", "trial"])
def test_a_give_back_waits_in_the_background_for_a_locked_run(
    kind, request, run_with_stores
) -> None:
    async def check(store, peer) -> None:
        if kind == "trial":
            targets = await _open_trials(store)
            claim = (await store.claim_run_trial(targets)).claim
            give_back = store._give_back_unreturned_trial
        else:
            corpus = _corpus(trials=1)
            await _admit(store, corpus, _request(corpus))
            claim = (await _claim(store, corpus)).claim
            give_back = store._give_back_unreturned_run
        expires_at = (await store.load_run("run")).ownership.lease_expires_at
        async with await psycopg.AsyncConnection.connect(
            request.getfixturevalue("postgres_test_dsn")
        ) as holder:
            await holder.execute("SELECT 1 FROM cayu_eval_runs WHERE run_id = 'run' FOR UPDATE")
            await asyncio.wait_for(give_back((claim, expires_at)), timeout=30)
            [waiting] = store._give_backs._tasks
            await holder.rollback()
            await asyncio.wait_for(waiting, timeout=30)
        if kind == "trial":
            assert (await peer.claim_run_trial(targets)).claim.trial_number == 1
        else:
            assert (await peer.load_run("run")).attempt_count == 0

    run_with_stores(check)
