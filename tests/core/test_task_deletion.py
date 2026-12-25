"""``CayuApp.delete_task``: a finished task goes with everything stored for it, or not at all."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from tests.core.task_invocation_fixtures import task_backed_session_invocation

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.external_wait_hosting import EXTERNAL_WAIT_SERVICE_TASK_TYPE
from cayu.external_wait_scheduler import EXTERNAL_WAIT_TASK_TYPE
from cayu.storage.migrations import SchemaMode
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    SESSION_WAKE_TASK_TYPE,
    InMemoryTaskStepStore,
    TaskCreate,
    TaskCreationOperation,
    TaskCreationResultDeleted,
    TaskNotDeletable,
    TaskRecurrence,
    TaskSeries,
    TaskTypeSpec,
    create_task_once,
    occurrence_task_id,
)
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import TaskRetryPolicy, TaskStatus
from cayu.tasks.retry import TaskRetryAttemptDisposition, TaskRetrySettlementRequest
from cayu.tasks.retry_budgets import TaskRetryBudgetExhausted
from cayu.tasks.scheduling import TaskMisfirePolicy, TaskSchedulePolicy
from cayu.tasks.store import TaskStore
from cayu.tasks.terminalization import TaskTerminalizationRequest, TaskTerminalKind
from cayu.tasks.worker import complete_managed_task

BASE = datetime(2030, 1, 7, tzinfo=UTC)
MARK = "delete-me-7f3a"


class _Clock:
    now = BASE

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def store(request: pytest.FixtureRequest, tmp_path: Path):
    clock = _Clock()
    if request.param == "memory":
        made: TaskStore = InMemoryTaskStore(clock=clock, ownership_clock=clock)
        made.marks = lambda: _memory_marks(made)  # type: ignore[attr-defined]
    elif request.param == "sqlite":
        path = tmp_path / "tasks.db"
        made = SQLiteTaskStore(path, clock=clock, ownership_clock=clock)
        made.marks = lambda: _sqlite_marks(path)  # type: ignore[attr-defined]
    else:
        from cayu.storage import PostgresTaskStore

        dsn = request.getfixturevalue("postgres_test_dsn")
        made = PostgresTaskStore(dsn, schema_mode=SchemaMode.MIGRATE, clock=clock)

        async def database_now(_cur: object) -> datetime:
            return clock.now

        made._database_now = database_now  # type: ignore[method-assign]
        made.marks = lambda: _postgres_marks(dsn)  # type: ignore[attr-defined]
    made.test_clock = clock  # type: ignore[attr-defined]
    return made


def _memory_marks(store: InMemoryTaskStore) -> set[str]:
    return {
        name
        for name, value in vars(store).items()
        if isinstance(value, dict) and MARK in repr(value)
    }


def _sqlite_marks(path: Path) -> set[str]:
    with sqlite3.connect(path) as connection:
        tables = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        return {
            table
            for (table,) in tables.fetchall()
            if MARK in repr(connection.execute(f'SELECT * FROM "{table}"').fetchall())
        }


def _postgres_marks(dsn: str) -> set[str]:
    import psycopg

    with psycopg.connect(dsn) as connection:
        tables = connection.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
        ).fetchall()
        return {
            table
            for (table,) in tables
            if MARK in repr(connection.execute(f'SELECT * FROM "{table}"').fetchall())  # type: ignore[arg-type]
        }


async def _finish(store: TaskStore, task_id: str) -> None:
    """Run the task to its end as a worker does, which keeps a receipt of the whole task."""

    task = await store.load_task(task_id)
    assert task is not None
    claimed = await store.claim_task("worker", TaskQuery(type=task.type))
    assert claimed is not None and claimed.id == task_id
    await store.terminalize_task(
        TaskTerminalizationRequest(
            task_id=task_id,
            worker_id="worker",
            claim_generation=claimed.claim_generation,
            lease_expires_at=claimed.lease_expires_at,
            idempotency_key=f"done:{task_id}",
            kind=TaskTerminalKind.COMPLETED,
            result={"note": MARK},
        )
    )


def _run(store: TaskStore, body) -> None:
    async def closing() -> None:
        try:
            await body()
        finally:
            if hasattr(store, "close"):  # The memory store has nothing to close.
                await store.close()

    asyncio.run(closing())


def test_a_finished_task_goes_with_everything_stored_for_it(store) -> None:
    async def body() -> None:
        steps = InMemoryTaskStepStore()
        app = CayuApp(task_store=store, task_step_store=steps, enable_logging=False)
        task = await store.create_task(TaskCreate(type="job", input={"note": MARK}))
        other = await store.create_task(TaskCreate(type="other", input={}))
        await _finish(store, task.id)
        await steps.save_step(task.id, "one", {"note": MARK})
        await steps.save_step(other.id, "one", {})
        assert await asyncio.to_thread(store.marks)

        assert await app.delete_task(task.id) == (task.id,)
        assert await store.load_task(task.id) is None
        assert await asyncio.to_thread(store.marks) == set()
        assert await steps.load_step(task.id, "one") is None
        assert await store.load_task(other.id) is not None
        assert await steps.load_step(other.id, "one") is not None
        assert await app.delete_task(task.id) == ()

    _run(store, body)


def test_unfinished_work_is_kept_with_its_steps(store) -> None:
    async def body() -> None:
        steps = InMemoryTaskStepStore()
        app = CayuApp(task_store=store, task_step_store=steps, enable_logging=False)
        task = await store.create_task(TaskCreate(type="job", input={}))
        await steps.save_step(task.id, "one", {})
        with pytest.raises(TaskNotDeletable, match="hasn't finished"):
            await app.delete_task(task.id)
        assert await steps.load_step(task.id, "one") is not None
        await _finish(store, task.id)
        child = await store.create_task(TaskCreate(type="child", input={}, parent_task_id=task.id))
        await store.cancel_task(child.id)
        # A finished child still names its parent, and reads of the tree need it.
        with pytest.raises(TaskNotDeletable, match="Delete the child first"):
            await app.delete_task(task.id)
        await app.delete_task(child.id)
        assert await app.delete_task(task.id) == (task.id,)

    _run(store, body)


def test_the_retry_key_outlives_the_task_unless_a_repeat_is_allowed(store) -> None:
    async def body() -> None:
        app = CayuApp(task_store=store, enable_logging=False)
        request = TaskCreate(type="job", input={"note": MARK}, retry_key="job-1")
        first = await create_task_once(store, request)
        assert first.task is not None
        await _finish(store, first.task.id)
        await app.delete_task(first.task.id)
        again = await create_task_once(store, request)
        assert (again.task, again.created) == (None, False)

        kept = await create_task_once(store, request.model_copy(update={"retry_key": "job-2"}))
        assert kept.task is not None
        await _finish(store, kept.task.id)
        await app.delete_task(kept.task.id, allow_repeat=True)
        assert await store.load_task_retry_key("job-2") is None
        assert await asyncio.to_thread(store.marks) == set()
        fresh = await create_task_once(store, request.model_copy(update={"retry_key": "job-2"}))
        assert fresh.created

    _run(store, body)


def test_a_deleted_attempt_ends_its_key(store) -> None:
    async def body() -> None:
        app = CayuApp(task_store=store, enable_logging=False)
        request = TaskCreate(type="job", input={}, retry_key="job-1")
        first = await create_task_once(store, request, attempts=3)
        await store.cancel_task(first.task.id)
        second = await create_task_once(store, request, attempts=3)
        with pytest.raises(TaskNotDeletable, match="shares its retry key and hasn't"):
            await app.delete_task(first.task.id)
        await store.cancel_task(second.task.id)
        # Dropping the key would leave the first task on the id its next attempt needs.
        with pytest.raises(TaskNotDeletable, match="Delete that one first"):
            await app.delete_task(second.task.id, allow_repeat=True)

        await app.delete_task(second.task.id)
        late = await create_task_once(store, request, attempts=3)
        assert (late.task, late.created) == (None, False)
        await app.delete_task(first.task.id, allow_repeat=True)
        # Every attempt's id is free again, the one deleted earlier included.
        again = await create_task_once(store, request, attempts=3)
        await store.cancel_task(again.task.id)
        assert (await create_task_once(store, request, attempts=3)).task.id == second.task.id

    _run(store, body)


def test_a_deleted_task_id_is_not_admitted_again(store) -> None:
    """As a webhook does it: an id of its own, and the default budget of three attempts."""

    async def body() -> None:
        app = CayuApp(task_store=store, enable_logging=False)
        request = TaskCreate(type="job", task_id="delivery-1", input={"event_id": "e-1"})
        await store.create_task(request)
        await store.cancel_task("delivery-1")
        await app.delete_task("delivery-1")
        with pytest.raises(TaskCreationResultDeleted):
            await app.create_task(request)
        # A new id for the same event is refused by its key.
        with pytest.raises(TaskRetryBudgetExhausted):
            await app.create_task(request.model_copy(update={"task_id": "delivery-2"}))

        # One with a parent has no key: its id alone says it was made.
        parent = await store.create_task(TaskCreate(type="job", input={}))
        child = TaskCreate(type="job", task_id="child-1", input={}, parent_task_id=parent.id)
        await store.create_task(child)
        await store.cancel_task("child-1")
        await app.delete_task("child-1")
        with pytest.raises(TaskCreationResultDeleted):
            await app.create_task(child)

    _run(store, body)


def test_a_repeat_frees_the_ids_of_declared_tasks_too(store) -> None:
    """A task created with an operation id already has a record of its own."""

    async def body() -> None:
        app = CayuApp(task_store=store, enable_logging=False)
        app.register_agent(AgentSpec(name="writer", model="model"))
        spec = app.register_task_type(
            TaskTypeSpec(name="job", agent_name="writer", input_schema={"type": "object"})
        )

        async def submit(name: str) -> None:
            request = TaskCreate(
                type="job",
                task_id=name,
                assigned_agent_name="writer",
                input={"event_id": "e-1"},
            )
            await app.create_task_operation(
                request, TaskCreationOperation(operation_id=name, declaration=spec)
            )

        for name in ("first", "second"):
            await submit(name)
            await store.cancel_task(name)
        await app.delete_task("first")
        with pytest.raises(TaskCreationResultDeleted):
            await submit("first")
        await app.delete_task("second", allow_repeat=True)
        await submit("first")

    _run(store, body)


def test_a_deleted_scheduled_task_is_refused_as_deleted(store) -> None:
    async def body() -> None:
        app = CayuApp(task_store=store, enable_logging=False)
        request = TaskCreate(
            type="job",
            task_id="scheduled-1",
            input={},
            available_at=BASE,
            schedule_policy=TaskSchedulePolicy(),
        )
        await app.create_task(request)
        claimed = await store.claim_task("worker")
        assert claimed is not None
        await complete_managed_task(store, claimed, "worker", {})
        await app.delete_task("scheduled-1")
        with pytest.raises(TaskCreationResultDeleted):
            await app.create_task(request)

    _run(store, body)


@pytest.mark.parametrize(
    "counted",
    [
        TaskCreate(type=SESSION_WAKE_TASK_TYPE, input={}),
        TaskCreate(type=EXTERNAL_WAIT_SERVICE_TASK_TYPE, input={}),
        TaskCreate(type=EXTERNAL_WAIT_TASK_TYPE, input={}),
        TaskCreate(type="job", task_id="own-task-probe-1", input={"own_task_probe": True}),
    ],
    ids=["wake", "external-wait-service", "external-wait-timer", "probe"],
)
def test_a_task_cayu_counts_is_kept(store, counted: TaskCreate) -> None:
    async def body() -> None:
        app = CayuApp(task_store=store, enable_logging=False)
        task = await store.create_task(counted)
        await store.cancel_task(task.id)
        with pytest.raises(TaskNotDeletable, match="counts its attempts"):
            await app.delete_task(task.id, allow_repeat=True)

    _run(store, body)


def test_an_app_without_step_stores_still_deletes_what_they_saved(tmp_path) -> None:
    """The steps and progress are in the task's own database, whichever stores an app opens."""

    async def body() -> None:
        path = tmp_path / "tasks.db"
        store = SQLiteTaskStore(path)
        await store.create_task(TaskCreate(type="job", task_id="t-1", input={}))
        await store.cancel_task("t-1")
        with sqlite3.connect(path) as connection:
            connection.execute(
                "INSERT INTO cayu_task_steps (task_id, step, result_json, saved_at_ms) "
                "VALUES ('t-1', 'one', '{}', 0)"
            )
            connection.execute(
                "INSERT INTO cayu_task_progress (task_id, done, total, counts_json, updated_at_ms, note) "
                "VALUES ('t-1', 1, 2, '{}', 0, ?)",
                (MARK,),
            )
        await CayuApp(task_store=store, enable_logging=False).delete_task("t-1")
        with sqlite3.connect(path) as connection:
            for table in ("cayu_task_steps", "cayu_task_progress"):
                assert connection.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
        await store.close()

    asyncio.run(body())


def test_a_long_task_id_is_deleted(store) -> None:
    async def body() -> None:
        steps = InMemoryTaskStepStore()
        app = CayuApp(task_store=store, task_step_store=steps, enable_logging=False)
        task_id = "t" * 513
        await store.create_task(TaskCreate(type="job", task_id=task_id, input={}))
        await store.cancel_task(task_id)
        assert await app.delete_task(task_id) == (task_id,)

    _run(store, body)


def test_every_attempt_of_a_retry_policy_goes_together(store) -> None:
    async def body() -> None:
        app = CayuApp(task_store=store, enable_logging=False)
        first = await store.create_task(
            TaskCreate(
                type="job",
                input={"note": MARK},
                retry_policy=TaskRetryPolicy(max_attempts=2, max_elapsed_seconds=3600),
            )
        )
        claimed = await store.claim_task("worker", TaskQuery(type="job"))
        assert claimed is not None and claimed.retry_series is not None
        settled = await store.settle_task_retry_attempt(
            TaskRetrySettlementRequest(
                task_id=first.id,
                worker_id="worker",
                claim_generation=claimed.claim_generation,
                lease_expires_at=claimed.lease_expires_at,
                causal_budget_id=claimed.retry_series.causal_budget_id,
                idempotency_key="settle-1",
                disposition=TaskRetryAttemptDisposition.RETRYABLE_FAILURE,
                error={"message": MARK},
            )
        )
        second = settled.successor
        with pytest.raises(TaskNotDeletable, match="hasn't finished"):
            await app.delete_task(first.id)
        await store.cancel_task(second.id)
        assert await app.delete_task(first.id) == tuple(sorted((first.id, second.id)))
        assert await asyncio.to_thread(store.marks) == set()

    _run(store, body)


def test_a_series_never_queues_a_deleted_occurrence_again(store) -> None:
    async def body() -> None:
        app = CayuApp(task_store=store, enable_logging=False)
        series = TaskSeries(
            series_id="audit",
            recurrence=TaskRecurrence(every_seconds=3600, start_at=BASE),
            misfire_policy=TaskMisfirePolicy.FIRE_ONCE,
            task=TaskCreate(type="audit", input={}),
        )
        await store.save_task_series(series)
        ran = occurrence_task_id("audit", BASE)
        await _finish(store, ran)
        with pytest.raises(TaskNotDeletable, match="latest occurrence"):
            await app.delete_task(ran)
        store.test_clock.now = BASE + timedelta(hours=1)
        assert await app.delete_task(ran) == (ran,)
        await store.save_task_series(series, requeue=True)
        assert await store.load_task(ran) is None
        assert (await store.load_task_series("audit")).next_task_id == occurrence_task_id(
            "audit", BASE + timedelta(hours=1)
        )

        ahead = occurrence_task_id("audit", BASE + timedelta(hours=1))
        store.test_clock.now = BASE + timedelta(minutes=30)
        assert await store.delete_task_series("audit", withdraw_queued=True)
        assert (await store.load_task(ahead)).status is TaskStatus.CANCELLED
        # The application may publish a series the store doesn't keep, so it has to say.
        with pytest.raises(TaskNotDeletable, match="doesn't keep"):
            await app.delete_task(ahead)
        assert await app.delete_task(ahead, allow_repeat=True) == (ahead,)

    _run(store, body)


def test_a_sessions_task_is_left_to_the_session(store) -> None:
    async def body() -> None:
        app = CayuApp(task_store=store, enable_logging=False)
        task = await store.create_task(TaskCreate(type="job", input={}, session_id="s-1"))
        await store.cancel_task(task.id)
        with pytest.raises(TaskNotDeletable, match="session 's-1'"):
            await app.delete_task(task.id)

    _run(store, body)


def test_deleting_a_sessions_tasks_leaves_no_copy_of_them_either(store) -> None:
    async def body() -> None:
        await store.create_task(TaskCreate(type="job", task_id="t-1", input={"note": MARK}))
        claimed = await store.claim_task("worker")
        assert claimed is not None
        attached = await store.attach_task(
            "t-1",
            session_id="s-1",
            session_invocation=await task_backed_session_invocation(store, "t-1", "s-1"),
            worker_id="worker",
            lease_expires_at=claimed.lease_expires_at,
        )
        await store.terminalize_task(
            TaskTerminalizationRequest(
                task_id="t-1",
                worker_id="worker",
                claim_generation=attached.claim_generation,
                lease_expires_at=attached.lease_expires_at,
                idempotency_key="done",
                kind=TaskTerminalKind.COMPLETED,
                result={"note": MARK},
            )
        )
        assert await asyncio.to_thread(store.marks)
        await store.delete_session_tasks("s-1", task_ids=("t-1",), policy=None)
        assert await asyncio.to_thread(store.marks) == set()

    _run(store, body)
