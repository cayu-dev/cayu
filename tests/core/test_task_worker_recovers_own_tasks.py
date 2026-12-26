"""A task worker recovers interrupted hand-offs only within its own query."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from tests.core.task_invocation_fixtures import task_backed_session_invocation
from tests.core.test_cancel_orphaned_session_task import (
    _app,
    _cancel_fenced,
    _charge_then_answer,
    _next_worker,
    _run_job,
    _session_id,
    _stores,
)
from tests.core.test_external_waits_in_tasks_edges import BACKENDS, _die, _expire
from tests.core.test_sleep_until import _Clock

from cayu.sessions.records import SessionStatus
from cayu.sessions.recovery import RecoveryPlanRequest, RecoveryPlanSelection
from cayu.storage.tasks_postgres import PostgresTaskStore
from cayu.tasks import TaskCreate, TaskQuery, TaskStatus, run_task_worker
from cayu.tasks.worker import _recover_expired_interrupted_task_handoffs


async def _died_mid_tool(app, task_type: str) -> str:
    task_id = f"{task_type}-{uuid4().hex[:8]}"
    await app.task_store.create_task(TaskCreate(task_id=task_id, type=task_type))
    await _die(app, _run_job)
    assert (await app.session_store.load(_session_id(task_id))).status is SessionStatus.RUNNING
    return task_id


@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_worker_recovers_only_its_own_tasks_and_says_nothing_of_the_others(
    backend, cancelled, tmp_path, request, caplog
) -> None:
    async def scenario() -> None:
        clock = _Clock(datetime.now(UTC))
        sessions, tasks = _stores(backend, clock, tmp_path, request)
        app, _, _ = _app(sessions, tasks, clock, _charge_then_answer)
        caplog.set_level(logging.DEBUG)
        try:
            other = await _died_mid_tool(app, "other")
            own = await _died_mid_tool(app, "own")
            if cancelled:
                await _cancel_fenced(app, other)
                await _cancel_fenced(app, own)
            await _expire(backend, clock)
            held = await tasks.load_task(other)
            caplog.clear()

            await _next_worker(app, query=TaskQuery(type="own")) if cancelled else (
                await _recover_as(app, TaskQuery(type="own"))
            )

            recovered = await tasks.load_task(own)
            assert recovered.worker_id is None
            assert recovered.status is (TaskStatus.CANCELLED if cancelled else TaskStatus.RUNNING)
            # The other job's task and its session are as its lost worker left them.
            assert await tasks.load_task(other) == held
            assert (await sessions.load(_session_id(other))).status is SessionStatus.RUNNING
            assert other not in caplog.text and _session_id(other) not in caplog.text

            # No worker covers it: an operator finds it, and an unscoped worker takes it.
            stranded = await tasks.list_expired_interrupted_task_handoff_candidates()
            assert [task.id for task in stranded] == [other]
            if not cancelled:
                plan = await app.plan_recovery(
                    RecoveryPlanRequest(
                        selection=RecoveryPlanSelection(session_ids=(_session_id(other),))
                    )
                )
                claims = plan.items[0].task_claims
                assert [claim.ownership_status for claim in claims] == ["expired"]
            await _recover_as(app, None)
            taken = await tasks.load_task(other)
            assert taken.worker_id is None
            assert (await sessions.load(_session_id(other))).status is SessionStatus.INTERRUPTED
        finally:
            await app.aclose()

    asyncio.run(scenario())


async def _recover_as(app, query: TaskQuery | None) -> None:
    """Run a real task worker with ``query`` until its recovery has scanned everything."""

    stop = asyncio.Event()

    async def refuse(_app, task, _worker_id):
        raise AssertionError(f"The application handler got {task.id}.")

    worker = asyncio.create_task(
        run_task_worker(
            app,
            app.task_store,
            refuse,
            worker_id="recoverer",
            query=query,
            poll_interval_s=0.01,
            interrupted_handoff_recovery_every_s=0.01,
            stop=stop,
        )
    )
    try:
        async with asyncio.timeout(60):
            while not worker.done() and (
                await app.task_store.list_expired_interrupted_task_handoff_candidates(query=query)
            ):
                await asyncio.sleep(0.02)
    finally:
        stop.set()
        await worker


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_store_applies_the_query_before_the_page_limit(backend, tmp_path, request) -> None:
    async def scenario() -> None:
        clock = _Clock(datetime.now(UTC))
        sessions, tasks = _stores(backend, clock, tmp_path, request)
        listing = tasks.list_expired_interrupted_task_handoff_candidates
        try:
            await tasks.create_task(TaskCreate(task_id="parent", type="parent"))
            # Every other task's lease ran out before the first of the worker's own.
            for index, (task_id, fields) in enumerate(
                [
                    ("other-1", {"type": "other"}),
                    ("other-2", {"type": "other"}),
                    ("own-1", {"type": "own", "assigned_agent_name": "agent"}),
                    ("own-2", {"type": "own", "parent_task_id": "parent"}),
                ]
            ):
                await tasks.create_task(TaskCreate(task_id=task_id, **fields))
                query = TaskQuery(type=fields["type"])
                claimed = await tasks.claim_task("lost", query, lease_seconds=60 + index)
                assert claimed is not None and claimed.id == task_id
                await tasks.attach_task(
                    task_id,
                    session_id=f"session-{task_id}",
                    session_invocation=await task_backed_session_invocation(
                        tasks, task_id, f"session-{task_id}"
                    ),
                    worker_id="lost",
                    claim_generation=claimed.claim_generation,
                )
            assert await listing() == []
            await _expire_now(tasks, clock)

            async def ids(query, **page) -> list[str]:
                return [task.id for task in await listing(query=query, **page)]

            everything = ["other-1", "other-2", "own-1", "own-2"]
            assert await ids(None) == await ids(TaskQuery()) == everything
            first = await listing(query=TaskQuery(type="own"), limit=1)
            assert [task.id for task in first] == ["own-1"]
            after = (first[0].lease_expires_at, first[0].id)
            assert await ids(TaskQuery(type="own"), limit=1, after=after) == ["own-2"]
            assert await ids(TaskQuery(types=("own", "absent")), limit=2) == ["own-1", "own-2"]
            assert await ids(TaskQuery(assigned_agent_name="agent"), limit=1) == ["own-1"]
            assert await ids(TaskQuery(parent_task_id="parent"), limit=1) == ["own-2"]
            assert await ids(TaskQuery(has_work_contract=True)) == []
            assert await ids(TaskQuery(has_work_contract=False)) == everything
            # A worker may claim with status=pending; what it lost is running by now.
            assert await ids(TaskQuery(type="own", status=TaskStatus.PENDING), limit=1) == ["own-1"]
            with pytest.raises(ValueError, match="do not support labels"):
                await listing(query=TaskQuery(labels={"team": "a"}))
        finally:
            for store in (sessions, tasks):
                if (close := getattr(store, "close", None)) is not None:
                    await close()

    asyncio.run(scenario())


async def _expire_now(tasks, clock) -> None:
    """Let every lease run out, on the clock the store reads."""

    clock.advance(3600)
    if isinstance(tasks, PostgresTaskStore):
        import psycopg

        with psycopg.connect(tasks._conninfo, autocommit=True) as connection:
            connection.execute(
                "UPDATE cayu_tasks SET lease_expires_at = lease_expires_at - interval '1 hour' "
                "WHERE lease_expires_at IS NOT NULL"
            )


def test_a_custom_store_that_ignores_the_query_recovers_nothing_for_others(
    tmp_path, request, monkeypatch
) -> None:
    async def scenario() -> None:
        clock = _Clock(datetime.now(UTC))
        sessions, tasks = _stores("memory", clock, tmp_path, request)
        listing = tasks.list_expired_interrupted_task_handoff_candidates

        async def ignores_the_query(*, query=None, **page):
            return await listing(**page)

        app, _, _ = _app(sessions, tasks, clock, _charge_then_answer)
        try:
            other = await _died_mid_tool(app, "other")
            own = await _died_mid_tool(app, "own")
            await _expire("memory", clock)
            held = await tasks.load_task(other)
            monkeypatch.setattr(
                tasks, "list_expired_interrupted_task_handoff_candidates", ignores_the_query
            )
            page = await _recover_expired_interrupted_task_handoffs(
                app,
                tasks,
                worker_id="recoverer",
                after=None,
                limit=10,
                stop=None,
                query=TaskQuery(type="own"),
            )
            assert page.recovered == 1
            assert (await tasks.load_task(own)).worker_id is None
            assert await tasks.load_task(other) == held
            assert (await sessions.load(_session_id(other))).status is SessionStatus.RUNNING
        finally:
            await app.aclose()

    asyncio.run(scenario())
