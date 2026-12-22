"""What a declared single worker records of itself, on every task store."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path

import pytest

from cayu.applications import CayuApp
from cayu.storage.migrations import SchemaMode
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.queries import TaskQuery
from cayu.tasks.single_worker import (
    SingleWorkerDeclaration,
    SingleWorkerScope,
    record_single_worker,
)
from cayu.tasks.store import TaskStore
from cayu.tasks.until_idle import run_task_worker_until_idle

BACKENDS = ["memory", "sqlite", "postgres"]


def _store(backend: str, tmp_path: Path, request: pytest.FixtureRequest) -> TaskStore:
    if backend == "memory":
        return InMemoryTaskStore()
    if backend == "sqlite":
        return SQLiteTaskStore(tmp_path / "tasks.db")
    from cayu.storage import PostgresTaskStore

    return PostgresTaskStore(
        request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.MIGRATE
    )


async def _run(store: TaskStore, worker_id: str, **options) -> None:
    async def handler(app, task, worker):
        raise AssertionError("nothing is queued")

    await run_task_worker_until_idle(
        CayuApp(task_store=store, enable_logging=False),
        store,
        handler,
        worker_id=worker_id,
        **options,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_latest_start_in_a_scope_is_what_the_store_says(backend, tmp_path, request):
    query = TaskQuery(types=("single-b", "single-a"))
    scope = SingleWorkerScope(types=("single-a", "single-b"))

    async def scenario():
        store = _store(backend, tmp_path, request)

        async def kept() -> list[SingleWorkerDeclaration]:
            return [
                item
                for item in await store.list_single_worker_declarations()
                if item.scope == scope
            ]

        try:
            await _run(store, "one", query=query, reconcile_abandoned_after_s=0)
            (first,) = await kept()
            assert (first.worker_id, first.reconcile_abandoned_after_s) == ("one", 0)
            assert first.restart_abandoned is False
            await _run(
                store,
                "two",
                # The same types in another order are the same scope.
                query=TaskQuery(types=("single-a", "single-b")),
                reconcile_abandoned_after_s=30,
                restart_abandoned=True,
                max_abandoned_restarts=5,
            )
            (second,) = await kept()
            assert (second.worker_id, second.restart_abandoned, second.max_restarts) == (
                "two",
                True,
                5,
            )
            assert second.declared_at >= first.declared_at
            # A worker of another scope says nothing of this one.
            await _run(store, "other", query=TaskQuery(type="single-c"))
            assert await kept() == [second]
            await _run(store, "three", query=query)
            assert await kept() == []
            assert await store.delete_single_worker_declaration(scope.key) is False
        finally:
            close = getattr(store, "close", None)
            if close is not None:
                await close()

    asyncio.run(scenario())


def test_a_start_removes_the_declarations_its_scope_overlaps():
    async def scenario():
        store = InMemoryTaskStore()

        async def scopes() -> set[tuple[str, ...] | None]:
            return {item.scope.types for item in await store.list_single_worker_declarations()}

        await _run(store, "all", reconcile_abandoned_after_s=0)
        assert await scopes() == {None}
        # The deployment now has one worker for each of two types: none scans every type.
        await _run(store, "a", query=TaskQuery(type="a"), reconcile_abandoned_after_s=0)
        await _run(store, "b", query=TaskQuery(type="b"), reconcile_abandoned_after_s=0)
        assert await scopes() == {("a",), ("b",)}
        await _run(store, "undeclared", query=TaskQuery(types=("b", "c")))
        assert await scopes() == {("a",)}

    asyncio.run(scenario())


def test_a_store_that_cannot_record_it_never_stops_the_worker(caplog):
    class Failing(InMemoryTaskStore):
        async def save_single_worker_declaration(self, declaration):
            raise RuntimeError("down")

    class Without(InMemoryTaskStore):
        supports_single_worker_declarations = False

        async def save_single_worker_declaration(self, declaration):
            raise AssertionError("not asked")

    def record(store: TaskStore) -> None:
        asyncio.run(
            record_single_worker(
                store,
                query=None,
                worker_id="one",
                reconcile_abandoned_after_s=0,
                restart_abandoned=False,
                max_restarts=2,
                now=datetime.now(UTC),
            )
        )

    record(Without())
    assert "is the only one" not in caplog.text
    record(Failing())
    assert "Recording that worker one is the only one" in caplog.text


def test_a_declaration_written_by_a_later_release_is_read():
    value = SingleWorkerDeclaration(
        scope=SingleWorkerScope(),
        worker_id="one",
        reconcile_abandoned_after_s=1,
        max_restarts=2,
        declared_at=datetime.now(UTC),
    )
    later = value.model_dump(mode="json") | {"new_field": 1}
    assert SingleWorkerDeclaration.model_validate(later) == value


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_store_keeps_the_latest_stop_of_each_tasks_worker(backend, tmp_path, request):
    from cayu.tasks.worker_stops import TaskWorkerStop

    def stop(task_id: str, worker_id: str) -> TaskWorkerStop:
        return TaskWorkerStop(
            task_id=task_id,
            worker_id=worker_id,
            claim_generation=1,
            requested_at=datetime(2026, 1, 1, tzinfo=UTC),
        )

    async def scenario():
        store = _store(backend, tmp_path, request)
        try:
            await store.save_task_worker_stop(stop("stop-a", "one"))
            await store.save_task_worker_stop(stop("stop-a", "two"))
            await store.save_task_worker_stop(stop("stop-b", "one"))
            kept = await store.load_task_worker_stops(["stop-a", "stop-b", "stop-c"])
            assert {item.task_id: item.worker_id for item in kept} == {
                "stop-a": "two",
                "stop-b": "one",
            }
            for task_id in ("stop-a", "stop-b", "stop-c"):
                await store.delete_task_worker_stop(task_id)
            assert await store.load_task_worker_stops(["stop-a", "stop-b"]) == []
        finally:
            close = getattr(store, "close", None)
            if close is not None:
                await close()

    asyncio.run(scenario())
