"""``reconcile_abandoned_tasks(evidence_for=...)`` settles each task on its own evidence."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError
from tests.core.test_cancel_orphaned_session_task import _expire_postgres_lease
from tests.core.test_task_worker_loss import _Clock

from cayu.storage.migrations import SchemaMode
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.storage.tasks_postgres import PostgresTaskStore
from cayu.tasks import (
    AbandonedTaskEvidence,
    InMemoryTaskStore,
    TaskCancellationReconciliationOutcome,
    TaskCreate,
    TaskQuery,
    TaskStatus,
    cancelled_at_restart_limit,
    reconcile_abandoned_task_cancellation,
    reconcile_abandoned_tasks,
    restart_abandoned_task,
)
from cayu.tasks.abandoned import _EVIDENCE_ID_MAX_BYTES
from cayu.tasks.worker_stops import TaskWorkerStop

BACKENDS = ["memory", "sqlite", "postgres"]
COMPLETED = TaskCancellationReconciliationOutcome.EFFECT_COMPLETED


@asynccontextmanager
async def _fenced(backend, tmp_path, request, *task_ids, **fields):
    """A store whose ``task_ids`` lost their worker, and a function that loses one again."""

    clock = _Clock()
    if backend == "memory":
        store = InMemoryTaskStore(ownership_clock=clock)
    elif backend == "sqlite":
        store = SQLiteTaskStore(tmp_path / "tasks.db", ownership_clock=clock)
    else:
        from tests.core.test_sleep_until import _own_postgres_database

        store = PostgresTaskStore(_own_postgres_database(request), schema_mode=SchemaMode.CREATE)

    async def lose(task_id, worker_id="lost"):
        claimed = await store.claim_task(worker_id, TaskQuery(type=task_id), lease_seconds=60)
        assert claimed is not None and claimed.id == task_id
        await store.mark_claimed_task_execution_started(
            task_id, worker_id, claim_generation=claimed.claim_generation
        )
        clock.value += timedelta(minutes=5)
        if backend == "postgres":
            _expire_postgres_lease(store, task_id)
        await store.reclaim_expired(query=TaskQuery(type=task_id))
        task = await store.load_task(task_id)
        assert task.status_reason == "cancellation_requested"
        return task

    try:
        for task_id in task_ids:
            await store.create_task(TaskCreate(task_id=task_id, type=task_id, **fields))
            await lose(task_id)
        yield store, lose
    finally:
        if (close := getattr(store, "close", None)) is not None:
            await close()


async def _reconcile(store, evidence_for, **options):
    return await reconcile_abandoned_tasks(
        store,
        live_worker_ids=options.pop("live_worker_ids", ()),
        validator_id="test.registry",
        validator_version="1",
        evidence_for=evidence_for,
        **options,
    )


def _recorded(task) -> dict:
    return task.status_payload["cancellation_reconciliation"]["evidence"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_each_task_is_settled_on_its_own_evidence_or_left(
    backend, tmp_path, request, caplog
) -> None:
    async def scenario() -> None:
        ids = ("raises", "wrong", "leave", "build", "plain")
        async with _fenced(backend, tmp_path, request, *ids) as (store, _):
            asked = []

            async def evidence_for(task):
                asked.append(task.id)
                task.metadata["changed"] = "by the function"
                task.worker_id = None
                if task.id == "raises":
                    raise RuntimeError("the build service is away")
                if task.id == "wrong":
                    return "build:7"
                if task.id == "leave":
                    return None
                if task.id == "plain":
                    return AbandonedTaskEvidence(evidence_id="plain:gone")
                return AbandonedTaskEvidence(
                    evidence_id="build:7:succeeded",
                    outcome=COMPLETED,
                    validator_id="test.build",
                    validator_version="2",
                )

            before = {task_id: await store.load_task(task_id) for task_id in ids}
            # A small page, so that the scan reads several.
            settled = await _reconcile(store, evidence_for, query=TaskQuery(limit=2))
            assert sorted(task.id for task in settled) == ["build", "plain"]
            assert sorted(asked) == sorted(ids)  # Each once, the ones left alone too.
            for task_id in ("raises", "wrong", "leave"):
                assert await store.load_task(task_id) == before[task_id]
            assert caplog.text.count("it is left as it is") == 2

            build = await store.load_task("build")
            assert build.status is TaskStatus.CANCELLED and "changed" not in build.metadata
            lease = f"lease-expired-at:{before['build'].lease_expires_at.isoformat()}"
            evidence = _recorded(build)
            assert evidence["evidence_id"] == f"build:7:succeeded:{lease}"
            assert (evidence["validator_id"], evidence["validator_version"]) == ("test.build", "2")
            assert evidence["outcome"] == "effect_completed"
            plain = _recorded(await store.load_task("plain"))
            assert (plain["validator_id"], plain["outcome"]) == ("test.registry", "quiescent")

            # A later call asks again, and may settle what was left.
            settled = await _reconcile(
                store, lambda task: AbandonedTaskEvidence(evidence_id=f"{task.id}:gone")
            )
            assert sorted(task.id for task in settled) == ["leave", "raises", "wrong"]

    caplog.set_level(logging.INFO)
    asyncio.run(scenario())


@pytest.mark.parametrize("settlement", ["cancel", "restart"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_task_claimed_again_while_the_evidence_was_read_keeps_its_new_worker(
    backend, settlement, tmp_path, request
) -> None:
    async def scenario() -> None:
        async with _fenced(backend, tmp_path, request, "job", restartable=True) as (store, _):
            taken = []

            async def slow(task):
                # Another process restarts it and a new worker claims it meanwhile.
                assert await reconcile_abandoned_tasks(
                    store,
                    live_worker_ids=(),
                    validator_id="peer",
                    validator_version="1",
                    settlement="restart",
                )
                taken.append(await store.claim_task("new-worker", TaskQuery(type="job")))
                return AbandonedTaskEvidence(evidence_id="job:gone")

            assert await _reconcile(store, slow, settlement=settlement) == []
            assert taken[0].worker_id == "new-worker"
            assert await store.load_task("job") == taken[0]

    asyncio.run(scenario())


@pytest.mark.parametrize("since", ["claimed", "completed", "failed", "released", "pending"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_pass_that_a_peer_beat_with_the_same_evidence_leaves_what_came_after(
    backend, since, tmp_path, request
) -> None:
    async def scenario() -> None:
        async with _fenced(backend, tmp_path, request, "job", restartable=True) as (store, _):

            def gone(task):
                return AbandonedTaskEvidence(evidence_id="job:gone")

            async def slow(task):
                # The peer has the same validator and evidence, so the store takes the
                # second restart for a repeat of the first.
                assert await _reconcile(store, gone, settlement="restart")
                if since == "pending":
                    return gone(task)
                claimed = await store.claim_task("new-worker", TaskQuery(type="job"))
                claim = {"worker_id": "new-worker", "claim_generation": claimed.claim_generation}
                if since == "claimed":
                    await store.save_task_worker_stop(
                        TaskWorkerStop(task_id="job", requested_at=datetime.now(UTC), **claim)
                    )
                elif since == "completed":
                    await store.complete_task("job", {"done": True}, **claim)
                elif since == "failed":
                    await store.fail_task("job", {"code": "broken"}, **claim)
                else:
                    await store.release_task("job", **claim)
                return gone(task)

            # Its lost worker was asked to stop, so a pass that settles it forgets that stop.
            lost = await store.load_task("job")
            await store.save_task_worker_stop(
                TaskWorkerStop(
                    task_id="job",
                    worker_id=lost.worker_id,
                    claim_generation=lost.claim_generation,
                    requested_at=datetime.now(UTC),
                )
            )
            settled = await _reconcile(store, slow, settlement="restart")
            now = await store.load_task("job")
            # Still as that restart left it, the task may be reported by both.
            assert settled == ([now] if since == "pending" else [])
            assert len(now.restart_history) == 1
            stops = await store.load_task_worker_stops(("job",))
            assert [stop.worker_id for stop in stops] == (
                ["new-worker"] if since == "claimed" else []
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
def test_only_a_quiescent_task_restarts_and_the_same_fact_settles_a_later_loss(
    backend, tmp_path, request
) -> None:
    async def scenario() -> None:
        async with _fenced(
            backend, tmp_path, request, "again", "done", restartable=True, max_restarts=1
        ) as (store, lose):

            def evidence_for(task):
                outcome = COMPLETED if task.id == "done" else "quiescent"
                return AbandonedTaskEvidence(evidence_id="host:gone", outcome=outcome)

            settled = await _reconcile(store, evidence_for, settlement="restart")
            assert {task.id: task.status for task in settled} == {
                "again": TaskStatus.PENDING,
                "done": TaskStatus.CANCELLED,
            }
            again = await store.load_task("again")
            assert again.restart_history[0].evidence_id.startswith("host:gone:lease-expired-at:")

            await lose("again")
            [ended] = await _reconcile(store, evidence_for, settlement="restart")
            assert ended.status is TaskStatus.CANCELLED and cancelled_at_restart_limit(ended)

    asyncio.run(scenario())


def test_live_and_out_of_scope_tasks_are_never_asked_about(tmp_path, request) -> None:
    async def scenario() -> None:
        async with _fenced("memory", tmp_path, request, "one", "two") as (store, lose):
            await store.create_task(TaskCreate(task_id="live", type="live"))
            await lose("live", "still-draining")

            asked = []
            await _reconcile(
                store,
                lambda task: asked.append(task.id),
                live_worker_ids={"still-draining"},
                query=TaskQuery(types=("one", "live")),
            )
            assert asked == ["one"]

    asyncio.run(scenario())


def test_cancelling_the_caller_stops_the_pass(tmp_path, request) -> None:
    async def scenario() -> None:
        async with _fenced("memory", tmp_path, request, "one") as (store, _):

            async def cancelled(task):
                raise asyncio.CancelledError

            with pytest.raises(asyncio.CancelledError):
                await _reconcile(store, cancelled)
            assert (await store.load_task("one")).status is TaskStatus.CLAIMED

    asyncio.run(scenario())


@pytest.mark.parametrize("prefix", ["planned-stop:", "restart-limit-reached:"])
def test_an_application_cannot_use_the_evidence_ids_cayu_adds(prefix, tmp_path, request) -> None:
    evidence = {"validator_id": "app", "validator_version": "1", "evidence_id": f"{prefix}host"}
    with pytest.raises(ValidationError, match="must not begin with"):
        AbandonedTaskEvidence(evidence_id=evidence["evidence_id"])

    async def scenario() -> None:
        async with _fenced("memory", tmp_path, request, "one", restartable=True) as (store, _):
            before = await store.load_task("one")
            for settle in (restart_abandoned_task, reconcile_abandoned_task_cancellation):
                with pytest.raises(ValueError, match="must not begin with"):
                    await settle(store, "one", **evidence)
            assert await store.load_task("one") == before

    asyncio.run(scenario())


def test_evidence_is_refused_when_it_is_built(tmp_path, request) -> None:
    with pytest.raises(ValidationError, match="return None"):
        AbandonedTaskEvidence(evidence_id="x", outcome="unresolved")
    with pytest.raises(ValidationError):
        AbandonedTaskEvidence(evidence_id=" ")
    longest = "x" * _EVIDENCE_ID_MAX_BYTES
    with pytest.raises(ValidationError):
        AbandonedTaskEvidence(evidence_id=longest + "x")

    async def scenario() -> None:
        # The longest one still fits once the restart limit and the lease are added.
        async with _fenced(
            "memory", tmp_path, request, "one", restartable=True, max_restarts=0
        ) as (store, _):
            [task] = await _reconcile(
                store,
                lambda task: AbandonedTaskEvidence(evidence_id=longest),
                settlement="restart",
            )
            assert cancelled_at_restart_limit(task)

    asyncio.run(scenario())
