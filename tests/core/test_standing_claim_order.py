"""Standing claims rotate deferred work behind ready tasks without changing generic FIFO."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from tests.core.test_standing import _app, _Clock, _scope, _stores, _text, _tool_call

from cayu.evals import ScriptedModelProvider
from cayu.standing import StandingEventOutcome, StandingEventStatus, register_standing_agent
from cayu.storage.tasks_sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskOrder,
    TaskQuery,
    TaskStatus,
    creation,
    run_task_worker,
)
from cayu.tasks.queries import copy_task_query
from cayu.tools import UserInputTool


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()

    class ControlledDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock.now if tz is None else clock.now.astimezone(tz)

    monkeypatch.setattr(creation, "datetime", ControlledDatetime)
    return clock


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_paused_backlog_allows_ready_and_late_threads(
    backend: str, tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        sessions, tasks, steps = _stores(backend, tmp_path, clock)
        provider = ScriptedModelProvider(
            [_tool_call("ask_user", {"question": "Continue?"}, "ask"), _text("one"), _text("two")]
        )
        outcomes: list[StandingEventOutcome] = []
        async with _app(sessions, tasks, steps, provider, tools=[UserInputTool()]) as app:
            agent = register_standing_agent(
                app,
                "triage",
                scope=_scope(backend),
                task_type_name="custom.queue",
                defer_seconds=3,
                on_outcome=outcomes.append,
            )

            async def work(count: int) -> None:
                assert (
                    await run_task_worker(
                        app,
                        tasks,
                        agent.handler,
                        worker_id="single",
                        query=agent.query,
                        max_tasks=count,
                    )
                    == count
                )

            async def send(event: str, thread: str):
                clock.advance(0.1)
                return await agent.enqueue(app, thread_key=thread, event_id=event, text=event)

            paused = await send("paused", "busy")
            await work(1)
            assert outcomes[-1].status is StandingEventStatus.ADMITTED
            siblings = ["a", "b", "c", "d", "e"]
            for event in siblings:
                await send(event, "busy")
            ready = await send("ready", "other")

            # Even a single lookup of the elected sibling per handler makes this
            # pass take longer than the delay. No wall-clock sleeps are needed.
            load_step = steps.load_step

            async def slow_read(task_id: str, step: str):
                if task_id == paused.id:
                    clock.advance(1)
                return await load_step(task_id, step)

            monkeypatch.setattr(steps, "load_step", slow_read)
            await work(4)
            assert [out.event_id for out in outcomes[1:]] == siblings[:4]
            first = await tasks.load_task(agent.task_id("a"))
            assert first and first.available_at and first.available_at <= clock.now
            late = await send("late", "new")
            # One untouched sibling, the initial independent task, then only
            # the winner and first sibling were ready before the late arrival.
            await work(5)
            assert [out.event_id for out in outcomes[1:]] == [
                *siblings,
                "ready",
                "paused",
                "a",
                "late",
            ]
            for event in (ready, late):
                saved = await tasks.load_task(event.id)
                assert saved and saved.status is TaskStatus.COMPLETED
            assert all(
                out.status is StandingEventStatus.DEFERRED
                for out in outcomes
                if out.event_id in siblings
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("standing", [False, True])
def test_claim_order_and_ties(backend: str, standing: bool, tmp_path: Path, clock: _Clock) -> None:
    async def scenario() -> None:
        store = (
            InMemoryTaskStore(clock=lambda: clock.now)
            if backend == "memory"
            else SQLiteTaskStore(tmp_path / "order.db", clock=lambda: clock.now)
        )
        try:
            generic = TaskQuery(type="job")
            query = TaskQuery._standing("job") if standing else generic
            assert query.model_dump() == generic.model_dump()
            query = copy_task_query(query).model_copy(
                update={"order_by": TaskOrder.CREATED_AT_DESC}
            )
            for name in ("z", "a"):
                await store.create_task(TaskCreate(task_id=name, type="job", restartable=True))
                clock.advance(1)
            # Defer both to the same instant. Creation order breaks this tie.
            for name in ("z", "a"):
                task = await store.claim_task("worker", query)
                assert task and task.id == name
                await store.release_task(
                    task.id, "worker", claim_generation=task.claim_generation, defer_seconds=5
                )
            # These tie on both readiness and creation, leaving ID as the final key.
            for name in ("d", "c"):
                await store.create_task(TaskCreate(task_id=name, type="job", restartable=True))
            clock.advance(5)
            assert [t.id for t in await store.list_tasks(query)] == ["c", "d", "a", "z"]
            expected = ["c", "d", "z", "a"] if standing else ["z", "a", "c", "d"]
            for name in expected:
                task = await store.claim_task("worker", query)
                assert task and task.id == name
        finally:
            if isinstance(store, SQLiteTaskStore):
                await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("standing", [False, True])
def test_postgres_claim_orders_graph_selection_and_locked_candidate(
    standing: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("psycopg")
    pytest.importorskip("psycopg_pool")
    from cayu.storage.tasks_postgres import PostgresTaskStore

    async def scenario() -> None:
        # Exercise both real SQL builders without opening a connection.
        store = PostgresTaskStore.__new__(PostgresTaskStore)
        store._clock_is_injected = False
        cursor = AsyncMock()
        cursor.fetchone.side_effect = [(_Clock().now,), None]
        cursor.fetchall.return_value = []
        conn = Mock(cursor=Mock(return_value=nullcontext(cursor)), commit=AsyncMock())
        monkeypatch.setattr(store, "_owned_store_connection", lambda owner: nullcontext(conn))
        query = TaskQuery._standing("job") if standing else TaskQuery(type="job")
        await store._claim_task_unowned(
            "worker", copy_task_query(query), connection_owner=Mock(), excluded_keys=set()
        )
        statements = [" ".join(call.args[0].split()) for call in cursor.execute.await_args_list]
        selection, locked = [
            sql
            for sql in statements
            if sql.endswith("LIMIT 1") or sql.startswith("WITH candidate AS")
        ]
        order = "created_at ASC, id ASC"
        if standing:
            order = "COALESCE(available_at, created_at) ASC, " + order
        assert selection.endswith(f"ORDER BY {order} LIMIT 1")
        assert f"ORDER BY {order} FOR UPDATE SKIP LOCKED LIMIT 1" in locked

    asyncio.run(scenario())
