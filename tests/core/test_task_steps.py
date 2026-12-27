"""Saved task step results: one contract suite for memory, SQLite and PostgreSQL."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import threading
from datetime import datetime
from uuid import uuid4

import pytest

from cayu._validation import DURABLE_METADATA_LIMITS, DurableValueError
from cayu.storage import SQLiteTaskStepStore, SQLiteTaskStore
from cayu.storage import migrations as schema
from cayu.storage._task_step_schema import (
    POSTGRES_TASK_STEP_SIZES_QUERY,
    TASK_STEPS_REVISION,
    sqlite_task_step_sizes_query,
)
from cayu.tasks import (
    TASK_STEP_NOT_DONE,
    InMemoryTaskStepStore,
    TaskCreate,
    TaskStepClaim,
    TaskStepRecord,
    TaskSteps,
    TaskStepStore,
    TaskStepUnresolved,
    complete_managed_task,
    requeue_restartable_task,
    task_steps,
)
from cayu.tasks.steps import TaskStepResultTooLarge, task_step_result_bytes

pytestmark = pytest.mark.anyio


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def open_store(request, tmp_path):
    """Return a factory; each call opens a new store instance on one database."""

    backend = request.param
    address = (
        request.getfixturevalue("postgres_dsn")
        if backend == "postgres"
        else str(tmp_path / "steps.sqlite")
    )
    memory = InMemoryTaskStepStore()
    opened: list[TaskStepStore] = []

    def factory() -> TaskStepStore:
        if backend == "memory":
            return memory
        if backend == "sqlite":
            store: TaskStepStore = SQLiteTaskStepStore(address)
        else:
            from cayu.storage import PostgresTaskStepStore

            store = PostgresTaskStepStore(address, schema_mode=schema.SchemaMode.CREATE)
        opened.append(store)
        return store

    yield factory
    for store in opened:
        await store.close()


async def test_save_load_and_first_save_wins(open_store) -> None:
    store = open_store()
    assert await store.load_step("task-1", "checkout") is None

    saved = await store.save_step("task-1", "checkout", {"sha": "abc", "files": [1, 2]})
    assert isinstance(saved, TaskStepRecord)
    assert (saved.task_id, saved.step, saved.result) == (
        "task-1",
        "checkout",
        {"sha": "abc", "files": [1, 2]},
    )
    assert isinstance(saved.saved_at, datetime) and saved.saved_at.tzinfo is not None

    again = await store.save_step("task-1", "checkout", {"sha": "different"})
    assert again == saved

    reopened = open_store()
    assert await reopened.load_step("task-1", "checkout") == saved
    assert await reopened.load_step("task-2", "checkout") is None


@pytest.mark.parametrize("result", [None, 0, "text", [1, "two"], {"nested": {"ok": True}}])
async def test_any_json_value_round_trips(open_store, result) -> None:
    store = open_store()
    task_id = f"task-json-{uuid4().hex}"  # PostgreSQL keeps one database per module
    assert (await store.save_step(task_id, "step", result)).result == result
    loaded = await store.load_step(task_id, "step")
    assert loaded is not None and loaded.result == result


async def test_list_orders_by_step_pages_and_isolates_tasks(open_store) -> None:
    store = open_store()
    for step in ("verify:F2", "propose:F1", "verify:F1"):
        await store.save_step("task-a", step, step)
    await store.save_step("task-b", "other", 1)

    assert [r.step for r in await store.list_steps("task-a")] == [
        "propose:F1",
        "verify:F1",
        "verify:F2",
    ]
    assert [r.step for r in await store.list_steps("task-a", limit=2)] == [
        "propose:F1",
        "verify:F1",
    ]
    assert [r.step for r in await store.list_steps("task-a", after="verify:F1")] == ["verify:F2"]
    assert await store.list_steps("missing") == []
    with pytest.raises(ValueError, match="limit"):
        await store.list_steps("task-a", limit=0)


class _CustomStore(TaskStepStore):
    """A store from outside Cayu, with only what the contract requires."""

    def __init__(self, store: TaskStepStore) -> None:
        self._store = store

    async def load_step(self, task_id, step):
        return await self._store.load_step(task_id, step)

    async def save_step(self, task_id, step, result):
        return await self._store.save_step(task_id, step, result)

    async def list_steps(self, task_id, *, after=None, limit=100):
        return await self._store.list_steps(task_id, after=after, limit=limit)

    async def delete_steps(self, task_id, *, step=None):
        return await self._store.delete_steps(task_id, step=step)


async def test_sizes_are_those_of_the_results_a_list_would_return(open_store) -> None:
    """Every field of every page, against the contract's default, which reads the results."""

    store = open_store()
    task_id = f"task-sizes-{uuid4().hex}"
    claim = {"token": "t", "data": {"note": "\u00fc\u20ac"}}
    saved = {
        "result": {"rows": [1, 2.5, None, True], "text": 'quote " \u20ac \U0001f600'},
        "large": "x" * 1_000_000,
        "null": None,
        "claimed and done \u20ac": "done",
        "cayu:claim:claimed and done \u20ac": claim,
        "cayu:claim:unknown": claim,
        "cayu:claim:null": None,
        "cayu:claim:odd": "text",
        "cayu:claim": 1,
        "Cayu:claim:result": 1,
    }
    for step, result in saved.items():
        await store.save_step(task_id, step, result)
    await store.save_step(f"{task_id}-other", "unknown", 1)

    everything = await store.list_step_sizes(task_id)
    assert [item.step for item in everything] == sorted(saved)
    for item in everything:
        record = await store.load_step(task_id, item.step)
        assert record is not None and item.saved_at == record.saved_at
        assert item.result_bytes == len(task_step_result_bytes(saved[item.step]))
        is_claim = item.step.startswith("cayu:claim:")
        assert item.claim == (saved[item.step] if is_claim else None)
    assert {item.step for item in everything if item.claimed_step_saved} == {
        "cayu:claim:claimed and done \u20ac",
        "cayu:claim:null",
    }

    custom = _CustomStore(store)
    for after in (None, *sorted(saved), "zzz"):
        for limit in (1, 3, 100):
            page = await store.list_step_sizes(task_id, after=after, limit=limit)
            assert page == await custom.list_step_sizes(task_id, after=after, limit=limit)
    assert await store.list_step_sizes("missing") == []
    with pytest.raises(ValueError, match="limit"):
        await store.list_step_sizes(task_id, limit=0)


def test_an_older_sqlite_measures_the_same_sizes(tmp_path) -> None:
    """Without ``octet_length``, which SQLite has from 3.43 on."""

    path = tmp_path / "steps.sqlite"

    async def seed() -> None:
        store = SQLiteTaskStepStore(path)
        for step, result in (("a", "\u20ac"), ("cayu:claim:a", {"token": "t"}), ("b", None)):
            await store.save_step("task", step, result)
        await store.close()

    asyncio.run(seed())
    older = sqlite_task_step_sizes_query((3, 42, 0))
    assert "octet_length" not in older
    assert "octet_length" in sqlite_task_step_sizes_query((3, 43, 0))
    with sqlite3.connect(path) as connection:
        rows = connection.execute(older, ("task", None, None, 10)).fetchall()
    assert [row[1] for row in rows] == ["a", "b", "cayu:claim:a"]
    assert [row[3] for row in rows] == [len('"\u20ac"'.encode()), 4, len('{"token":"t"}')]
    assert [row[4:] for row in rows] == [(None, 0), (None, 0), ('{"token":"t"}', 1)]


async def test_sizes_are_utf8_in_a_utf16_sqlite_database(tmp_path) -> None:
    path = tmp_path / "steps.sqlite"
    with sqlite3.connect(path) as connection:
        connection.executescript("PRAGMA encoding = 'UTF-16'; CREATE TABLE other (id INTEGER);")
    store = SQLiteTaskStepStore(path)
    try:
        for step in ("a", "cayu:claim:a"):
            await store.save_step("task", step, "\u20ac")
        [result, claim] = await store.list_step_sizes("task")
        assert result.result_bytes == claim.result_bytes == len('"\u20ac"'.encode())
        assert claim.claimed_step_saved and claim.claim == "\u20ac"
    finally:
        await store.close()


async def test_a_list_of_sizes_returns_no_result_from_postgres(postgres_dsn) -> None:
    from cayu.storage import PostgresTaskStepStore

    store = PostgresTaskStepStore(postgres_dsn, schema_mode=schema.SchemaMode.CREATE)
    try:
        task_id = f"task-{uuid4().hex}"
        await store.save_step(task_id, "large", os.urandom(100_000).hex())
        async with store._ready_connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + POSTGRES_TASK_STEP_SIZES_QUERY,
                (task_id, None, None, 10),
            )
            [[[plan]]] = await cur.fetchall()
        # 100 KB of text that doesn't compress to a page or two stay unread.
        read = plan["Plan"]["Shared Hit Blocks"] + plan["Plan"]["Shared Read Blocks"]
        assert read < 10
    finally:
        await store.close()


async def test_saves_that_race_return_the_one_stored_result(open_store) -> None:
    task_id = f"task-race-{uuid4().hex}"
    stores = [open_store() for _ in range(4)]
    records = await asyncio.gather(
        *(store.save_step(task_id, "step", n) for n, store in enumerate(stores))
    )
    assert records == [await stores[0].load_step(task_id, "step")] * 4


async def test_delete_one_step_or_every_step_of_a_task(open_store) -> None:
    store = open_store()
    for step in ("a", "b", "c"):
        await store.save_step("task-d", step, step)
    await store.save_step("task-e", "a", "kept")

    assert await store.delete_steps("task-d", step="b") == 1
    assert await store.delete_steps("task-d", step="b") == 0
    assert [r.step for r in await store.list_steps("task-d")] == ["a", "c"]
    assert await store.delete_steps("task-d") == 2
    assert await store.list_steps("task-d") == []
    kept = await store.load_step("task-e", "a")
    assert kept is not None and kept.result == "kept"
    # A deleted step can be saved again with a new result.
    assert (await store.save_step("task-d", "a", "again")).result == "again"


async def test_a_large_result_is_saved_and_read_back_whole(open_store, monkeypatch) -> None:
    from cayu.tasks import steps as steps_module

    # Over 16 MiB, and more JSON values than any document Cayu bounds holds.
    rows = [{"id": number, "text": "\u20ac" * 24} for number in range(180_000)]
    encoded_in = []
    encode = steps_module.task_step_result_bytes

    def recorded(result):
        encoded_in.append(threading.get_ident())
        return encode(result)

    monkeypatch.setattr(steps_module, "task_step_result_bytes", recorded)
    steps = task_steps(open_store(), "task-large")
    assert await steps.run("rows", lambda: rows) == rows
    assert encoded_in and threading.get_ident() not in encoded_in
    reopened = task_steps(open_store(), "task-large")
    assert await reopened.run("rows", lambda: pytest.fail("ran again")) == rows
    [listed] = await open_store().list_step_sizes("task-large")
    assert listed.result_bytes == len(encode(rows)) > 16 * 1024 * 1024
    assert await reopened.clear() == 1


async def test_the_databases_own_limit_refuses_a_result_and_saves_nothing(
    open_store, monkeypatch
) -> None:
    from cayu.storage import task_steps_postgres

    store = open_store()
    if isinstance(store, InMemoryTaskStepStore):
        pytest.skip("Memory has no limit of its own.")
    if isinstance(store, SQLiteTaskStepStore):
        store._connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 100_000)
        owner = "this SQLite database"
    else:
        monkeypatch.setattr(task_steps_postgres, "_RESULT_MAX_BYTES", 100_000)
        owner = "PostgreSQL"
    steps = task_steps(store, "task-over")
    with pytest.raises(TaskStepResultTooLarge, match=f"{owner} holds at most 100,000 bytes") as no:
        await steps.run("export", lambda: "\u20ac" * 40_000)
    refused = no.value
    assert (refused.task_id, refused.step) == ("task-over", "export")
    assert (refused.result_bytes, refused.limit_bytes) == (120_002, 100_000)
    assert await store.list_steps("task-over") == []
    # The store still works, and the step runs again.
    assert await steps.run("export", lambda: {"path": "export.json"}) == {"path": "export.json"}


async def test_a_claims_data_is_bounded_as_metadata(open_store) -> None:
    steps = task_steps(open_store(), "task-claim-data")
    with pytest.raises(DurableValueError):
        await steps.begin("pay", "x" * DURABLE_METADATA_LIMITS.max_bytes)
    assert await steps.claim("pay") is None
    assert (await steps.begin("pay", "x" * 1000)).acquired


async def test_results_must_be_json(open_store) -> None:
    store = open_store()
    for value in (float("nan"), {1, 2}, ("tu", "ple"), object(), {1: "non-string key"}):
        with pytest.raises((TypeError, ValueError)):
            await store.save_step("task-bad", "step", value)
    assert await store.list_steps("task-bad") == []


@pytest.mark.parametrize(
    ("task_id", "step"),
    [
        ("", "step"),
        ("task", " "),
        ("task", " padded"),
        ("task", "x" * 513),
        (1, "step"),
        ("task", None),
    ],
)
async def test_keys_are_validated(open_store, task_id, step) -> None:
    store = open_store()
    with pytest.raises((TypeError, ValueError)):
        await store.save_step(task_id, step, 1)
    with pytest.raises((TypeError, ValueError)):
        await store.load_step(task_id, step)


async def test_run_calls_each_step_once_across_reruns(open_store) -> None:
    calls: list[str] = []

    async def checkout() -> dict:
        calls.append("checkout")
        return {"sha": "abc"}

    def propose() -> list:
        calls.append("propose")
        return ["F1", 3]

    async def handler(store: TaskStepStore) -> list:
        steps = TaskSteps(store, "task-run")
        return [await steps.run("checkout", checkout), await steps.run("propose:F1", propose)]

    first = await handler(open_store())
    second = await handler(open_store())

    assert first == second == [{"sha": "abc"}, ["F1", 3]]
    assert calls == ["checkout", "propose"]


async def test_failed_step_saves_nothing_and_forget_reruns(open_store) -> None:
    steps = task_steps(open_store(), "task-fail")
    attempts = 0

    async def flaky() -> int:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("boom")
        return attempts

    with pytest.raises(RuntimeError, match="boom"):
        await steps.run("flaky", flaky)
    assert await steps.load("flaky") is None
    assert await steps.run("flaky", flaky) == 2
    assert await steps.run("flaky", flaky) == 2

    assert await steps.forget("flaky") is True
    assert await steps.forget("flaky") is False
    await steps.save("keep", 1)
    with pytest.raises(TypeError):
        await steps.forget(None)  # type: ignore[arg-type]
    assert [r.step for r in await steps.saved()] == ["keep"]
    assert await steps.forget("keep") is True
    assert await steps.run("flaky", flaky) == 3

    await steps.save("other", {"ok": True})
    assert [r.step for r in await steps.saved()] == ["flaky", "other"]
    assert await steps.clear() == 2
    assert await steps.saved() == []


async def test_task_steps_accepts_a_task_or_its_id(tmp_path) -> None:
    store = InMemoryTaskStepStore()
    task_store = SQLiteTaskStore(tmp_path / "tasks.sqlite")
    try:
        task = await task_store.create_task(TaskCreate(task_id="task-object", type="job"))
    finally:
        await task_store.close()
    assert task_steps(store, task).task_id == "task-object"
    assert task_steps(store, "task-id").task_id == "task-id"
    with pytest.raises(TypeError):
        task_steps(store, 42)
    with pytest.raises(TypeError):
        TaskSteps(object(), "task")  # type: ignore[arg-type]


async def test_restarted_task_skips_steps_saved_before_the_restart(tmp_path) -> None:
    """Steps live beside the task in one SQLite file and survive a requeue."""

    path = tmp_path / "app.sqlite"
    task_store = SQLiteTaskStore(path)
    step_store = SQLiteTaskStepStore(path)
    calls: list[str] = []

    async def step(name: str) -> str:
        calls.append(name)
        return f"{name}-done"

    try:
        created = await task_store.create_task(TaskCreate(type="pipeline", restartable=True))
        first = await task_store.claim_task("worker-1")
        assert first is not None and first.id == created.id
        steps = task_steps(step_store, first)
        await steps.run("rank", lambda: step("rank"))
        # The first worker stops here and its task is requeued.
        requeued = await requeue_restartable_task(task_store, first, "worker-1")
        assert requeued.restart_count == 1

        second = await task_store.claim_task("worker-2")
        assert second is not None and second.id == created.id
        steps = task_steps(step_store, second)
        results = [await steps.run(name, lambda name=name: step(name)) for name in ("rank", "hunt")]
        await complete_managed_task(task_store, second, "worker-2", {"steps": results})
    finally:
        await step_store.close()
        await task_store.close()

    assert results == ["rank-done", "hunt-done"]
    assert calls == ["rank", "hunt"]


def test_step_revision_is_additive_and_only_step_stores_require_it(tmp_path) -> None:
    revision = schema.revision(TASK_STEPS_REVISION)
    assert revision.kind is schema.RevisionKind.ADDITIVE
    assert revision.compatible_from == schema.revision(TASK_STEPS_REVISION - 1).compatible_from

    # Task stores never use the step table: one validates a current database without it.
    current = tmp_path / "current-without-steps.sqlite"
    asyncio.run(SQLiteTaskStore(current).close())
    with sqlite3.connect(current) as connection:
        connection.execute("DROP TABLE cayu_task_steps")
    asyncio.run(SQLiteTaskStore(current, schema_mode=schema.SchemaMode.VALIDATE).close())

    path = tmp_path / "revision-before-steps.sqlite"
    asyncio.run(SQLiteTaskStore(path).close())
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TABLE cayu_task_steps")
        connection.execute(
            "DELETE FROM cayu_schema_migrations WHERE revision >= ?", (TASK_STEPS_REVISION,)
        )
        connection.execute(f"PRAGMA user_version = {TASK_STEPS_REVISION - 1}")

    # A step store asks for the step revision itself. A task store's floor comes
    # only from a later breaking revision, never from the step table.
    with pytest.raises(schema.SchemaTooOld, match=f"requires >= {TASK_STEPS_REVISION}\\."):
        SQLiteTaskStepStore(path)
    from cayu.storage.tasks_sqlite import _SQLITE_TASK_MIN_REQUIRED_REVISION as task_floor

    assert task_floor > TASK_STEPS_REVISION
    with pytest.raises(schema.SchemaTooOld, match=f"requires >= {task_floor}\\."):
        asyncio.run(SQLiteTaskStore(path, schema_mode=schema.SchemaMode.VALIDATE).close())

    async def migrate_and_use() -> object:
        await SQLiteTaskStore(path, schema_mode=schema.SchemaMode.MIGRATE).close()
        store = SQLiteTaskStepStore(path, schema_mode=schema.SchemaMode.VALIDATE)
        try:
            await store.save_step("task", "step", {"ok": True})
            return (await store.load_step("task", "step")).result
        finally:
            await store.close()

    assert asyncio.run(migrate_and_use()) == {"ok": True}


async def test_act_once_claims_then_saves_and_never_acts_twice(open_store) -> None:
    sent: list[str] = []

    def send(claim: TaskStepClaim) -> dict:
        assert claim.acquired and claim.data == {"to": "a@example.com"}
        sent.append(claim.token)
        return {"sent": claim.token}

    steps = task_steps(open_store(), "task-mail")
    first = await steps.act_once("send", send, data={"to": "a@example.com"})
    again = await task_steps(open_store(), "task-mail").act_once("send", send)

    assert first == again == {"sent": sent[0]}
    assert len(sent) == 1
    claim = await steps.claim("send")
    assert claim is not None and claim.token == sent[0] and not claim.acquired
    # Claims are bookkeeping, not saved steps.
    assert [r.step for r in await steps.saved()] == ["send"]


async def test_lost_run_leaves_a_claim_that_the_next_run_reconciles(open_store) -> None:
    store = open_store()
    lost = task_steps(store, "task-lost")
    claim = await lost.begin("send", {"draft": "d1"})
    assert claim.acquired
    # The first run dies here: maybe after the effect, certainly before the save.

    def act(_claim: TaskStepClaim) -> str:
        raise AssertionError("a claimed step must not act again")

    rerun = task_steps(open_store(), "task-lost")
    with pytest.raises(TaskStepUnresolved) as raised:
        await rerun.act_once("send", act)
    assert raised.value.claim.token == claim.token

    async def found(probe_claim: TaskStepClaim) -> dict:
        assert probe_claim.token == claim.token and probe_claim.data == {"draft": "d1"}
        return {"message": "m1"}

    assert await rerun.act_once("send", act, reconcile=found) == {"message": "m1"}
    assert await rerun.act_once("send", act) == {"message": "m1"}


async def test_probe_that_proves_no_effect_lets_the_step_act_again(open_store) -> None:
    steps = task_steps(open_store(), "task-retry")
    old = await steps.begin("send")
    tokens: list[str] = []

    def act(claim: TaskStepClaim) -> str:
        tokens.append(claim.token)
        return "sent"

    result = await steps.act_once("send", act, reconcile=lambda _claim: TASK_STEP_NOT_DONE)
    assert result == "sent"
    assert len(tokens) == 1 and tokens[0] != old.token


async def test_reconcile_release_and_failures_keep_the_claim(open_store) -> None:
    steps = task_steps(open_store(), "task-parts")
    with pytest.raises(LookupError):
        await steps.reconcile("send", lambda _claim: "x")

    first = await steps.begin("send")
    second = await steps.begin("send", {"ignored": True})
    assert first.acquired and not second.acquired and second.token == first.token

    def unknown(_claim: TaskStepClaim) -> str:
        raise RuntimeError("provider down")

    with pytest.raises(RuntimeError, match="provider down"):
        await steps.reconcile("send", unknown)
    assert await steps.claim("send") is not None
    assert await steps.reconcile("send", lambda _claim: TASK_STEP_NOT_DONE) is TASK_STEP_NOT_DONE
    assert await steps.claim("send") is None
    assert await steps.release("send") is False

    def fails(_claim: TaskStepClaim) -> str:
        raise RuntimeError("timed out")

    with pytest.raises(RuntimeError, match="timed out"):
        await steps.act_once("send", fails)
    # The effect may have happened, so the claim stays and nothing acts again.
    with pytest.raises(TaskStepUnresolved):
        await steps.act_once("send", fails)

    assert await steps.forget("send") is False
    assert await steps.claim("send") is None
    with pytest.raises(ValueError, match="reserved"):
        await steps.run("cayu:claim:send", lambda: 1)


async def test_saved_pages_past_claims(open_store) -> None:
    steps = task_steps(open_store(), "task-pages")
    for name in ("a", "b", "c"):
        await steps.begin(name)
    await steps.save("d", 1)
    await steps.save("e", 2)
    assert [r.step for r in await steps.saved(limit=1)] == ["d"]
    assert [r.step for r in await steps.saved(after="d", limit=2)] == ["e"]
    assert await steps.clear() == 5


async def test_probe_failure_is_unresolved_and_long_names_stay_usable(open_store) -> None:
    steps = task_steps(open_store(), "task-edges")
    claim = await steps.begin("send")

    def down(_claim: TaskStepClaim) -> str:
        raise TimeoutError("provider down")

    with pytest.raises(TaskStepUnresolved) as raised:
        await steps.act_once("send", lambda _claim: "x", reconcile=down)
    assert raised.value.claim.token == claim.token
    assert isinstance(raised.value.__cause__, TimeoutError)
    assert await steps.claim("send") is not None

    long_name = "x" * 505  # a valid step name whose claim name would be too long
    await steps.save(long_name, 1)
    assert await steps.forget(long_name) is True
    with pytest.raises(ValueError, match="claimed step name"):
        await steps.begin(long_name)
