"""Task progress counters: one contract suite for memory, SQLite and PostgreSQL."""

from __future__ import annotations

import asyncio
import sqlite3
from uuid import uuid4

import pytest

from cayu.storage import SQLiteTaskStore
from cayu.storage import migrations as schema
from cayu.storage._task_progress_schema import TASK_PROGRESS_NOTE_REVISION, TASK_PROGRESS_REVISION
from cayu.storage.task_progress_sqlite import SQLiteTaskProgressStore
from cayu.tasks.progress import (
    TASK_PROGRESS_KEY_MAX_BYTES,
    TASK_PROGRESS_MAX_COUNTS,
    InMemoryTaskProgressStore,
    TaskProgressStore,
)

pytestmark = pytest.mark.anyio


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def open_store(request, tmp_path):
    """Return a factory; each call opens a new store instance on one database."""

    backend = request.param
    address = (
        request.getfixturevalue("postgres_dsn")
        if backend == "postgres"
        else str(tmp_path / "progress.sqlite")
    )
    memory = InMemoryTaskProgressStore()
    opened: list[TaskProgressStore] = []

    def factory() -> TaskProgressStore:
        if backend == "memory":
            return memory
        if backend == "sqlite":
            store: TaskProgressStore = SQLiteTaskProgressStore(address)
        else:
            from cayu.storage.task_progress_postgres import PostgresTaskProgressStore

            store = PostgresTaskProgressStore(address, schema_mode=schema.SchemaMode.CREATE)
        opened.append(store)
        return store

    yield factory
    for store in opened:
        await store.close()


async def test_progress_is_set_added_read_and_deleted(open_store) -> None:
    store = open_store()
    task_id = f"review-{uuid4().hex}"
    assert await store.load_progress(task_id) is None

    started = await store.set_progress(task_id, total=40)
    assert (started.done, started.total, started.counts) == (0, 40, {})
    await store.add_progress(task_id, done=1, counts={"approved": 1})
    await store.add_progress(task_id, done=2, counts={"approved": 1, "failed": 1})
    # Another instance on the same database reads what this one wrote.
    progress = await open_store().load_progress(task_id)
    assert progress is not None
    assert (progress.done, progress.total, progress.counts) == (3, 40, {"approved": 2, "failed": 1})
    assert progress.updated_at >= started.updated_at

    replaced = await store.set_progress(task_id, done=5, counts={"approved": 5})
    assert (replaced.done, replaced.total, replaced.counts) == (5, 40, {"approved": 5})
    assert await store.delete_progress(task_id) is True
    assert await store.delete_progress(task_id) is False
    assert await store.load_progress(task_id) is None


async def test_a_note_is_set_kept_by_other_reports_and_cleared(open_store) -> None:
    store = open_store()
    task_id = f"review-{uuid4().hex}"
    assert (await store.set_progress(task_id, total=40)).note is None
    assert (await store.set_progress(task_id, note="grading trial 3")).note == "grading trial 3"
    await store.add_progress(task_id, done=1)
    await store.set_progress(task_id, total=41)
    progress = await open_store().load_progress(task_id)
    assert progress is not None
    assert (progress.done, progress.total, progress.note) == (1, 41, "grading trial 3")
    assert (await store.set_progress(task_id, note="")).note is None


async def test_concurrent_additions_are_all_counted(open_store) -> None:
    task_id = f"review-{uuid4().hex}"
    stores = [open_store() for _ in range(4)]
    await asyncio.gather(
        *(
            store.add_progress(task_id, done=1, counts={"approved": 1})
            for store in stores
            for _ in range(5)
        )
    )
    progress = await stores[0].load_progress(task_id)
    assert progress is not None and progress.done == 20 and progress.counts == {"approved": 20}


async def test_bad_values_are_refused_and_nothing_is_written(open_store) -> None:
    store = open_store()
    task_id = f"review-{uuid4().hex}"
    for call in (
        lambda: store.set_progress(task_id, done=-1),
        lambda: store.set_progress(task_id, total=True),
        lambda: store.set_progress(task_id, counts={"": 1}),
        lambda: store.set_progress(task_id, note="two\nlines"),
        lambda: store.set_progress(task_id, note="x" * (TASK_PROGRESS_KEY_MAX_BYTES + 1)),
        lambda: store.set_progress(task_id, note=3),  # type: ignore[arg-type]
        lambda: store.add_progress(task_id, done=-1),
        lambda: store.set_progress(
            task_id, counts={f"o{index}": 1 for index in range(TASK_PROGRESS_MAX_COUNTS + 1)}
        ),
    ):
        with pytest.raises((TypeError, ValueError)):
            await call()
    assert await store.load_progress(task_id) is None


def test_the_progress_revision_is_additive_and_task_stores_do_not_need_it(tmp_path) -> None:
    revision = schema.revision(TASK_PROGRESS_REVISION)
    assert revision.kind is schema.RevisionKind.ADDITIVE
    current = tmp_path / "current-without-progress.sqlite"
    asyncio.run(SQLiteTaskStore(current).close())
    with sqlite3.connect(current) as connection:
        connection.execute("DROP TABLE cayu_task_progress")
    asyncio.run(SQLiteTaskStore(current, schema_mode=schema.SchemaMode.VALIDATE).close())


def _before_notes(path) -> None:
    """Leave the SQLite file as revision 172 had it, with one task's counts."""

    async def seed() -> None:
        store = SQLiteTaskProgressStore(path)
        await store.set_progress("review-1", done=12, total=40)
        await store.close()

    asyncio.run(seed())
    with sqlite3.connect(path) as connection:
        connection.execute("ALTER TABLE cayu_task_progress DROP COLUMN note")
        connection.execute(
            "DELETE FROM cayu_schema_migrations WHERE revision >= ?", (TASK_PROGRESS_NOTE_REVISION,)
        )


def test_a_database_from_before_notes_is_upgraded_and_read_as_it_is(tmp_path) -> None:
    from cayu.cli._task_readers import SQLiteProgressReader

    path = tmp_path / "older.sqlite"
    _before_notes(path)
    # The CLI reads the counts of a file nobody has migrated.
    counts = asyncio.run(SQLiteProgressReader(path).load_progress("review-1"))
    assert counts is not None and (counts.done, counts.total, counts.note) == (12, 40, None)
    with pytest.raises(schema.SchemaTooOld):
        SQLiteTaskProgressStore(path, schema_mode=schema.SchemaMode.VALIDATE)

    async def migrated() -> None:
        store = SQLiteTaskProgressStore(path, schema_mode=schema.SchemaMode.MIGRATE)
        try:
            progress = await store.set_progress("review-1", note="grading trial 3")
            assert (progress.done, progress.total, progress.note) == (12, 40, "grading trial 3")
        finally:
            await store.close()

    asyncio.run(migrated())
    noted = asyncio.run(SQLiteProgressReader(path).load_progress("review-1"))
    assert noted is not None and noted.note == "grading trial 3"
    added = schema.revision(TASK_PROGRESS_NOTE_REVISION)
    assert added.kind is schema.RevisionKind.ADDITIVE
    assert added.compatible_from <= schema.ROLLBACK_REVISION


def test_the_cli_reads_postgres_counts_from_before_notes(postgres_test_dsn) -> None:
    import psycopg

    from cayu.storage.task_progress_postgres import (
        PostgresTaskProgressReader,
        PostgresTaskProgressStore,
    )

    async def read():
        reader = PostgresTaskProgressReader(
            postgres_test_dsn, schema_mode=schema.SchemaMode.VALIDATE
        )
        try:
            return await reader.load_progress("review-1")
        finally:
            await reader.close()

    async def seed() -> None:
        store = PostgresTaskProgressStore(postgres_test_dsn, schema_mode=schema.SchemaMode.CREATE)
        await store.set_progress("review-1", done=12, total=40, note="grading trial 3")
        await store.close()

    asyncio.run(seed())
    assert asyncio.run(read()).note == "grading trial 3"
    with psycopg.connect(postgres_test_dsn) as connection:
        connection.execute("ALTER TABLE cayu_task_progress DROP COLUMN note")
        connection.execute(
            "DELETE FROM cayu_schema_migrations WHERE revision >= %s",
            (TASK_PROGRESS_NOTE_REVISION,),
        )
    progress = asyncio.run(read())
    assert (progress.done, progress.total, progress.note) == (12, 40, None)

    async def write() -> None:
        store = PostgresTaskProgressStore(postgres_test_dsn, schema_mode=schema.SchemaMode.VALIDATE)
        try:
            await store.add_progress("review-1", done=1)
        finally:
            await store.close()

    with pytest.raises(schema.SchemaTooOld):
        asyncio.run(write())


async def test_a_task_id_too_long_for_a_progress_row_has_none(open_store) -> None:
    store = open_store()
    task_id = "x" * (TASK_PROGRESS_KEY_MAX_BYTES + 1)
    assert await store.load_progress(task_id) is None
    with pytest.raises(ValueError, match="task_id must not exceed"):
        await store.add_progress(task_id, done=1)


async def test_a_store_that_keeps_no_note_still_counts() -> None:
    class Counts(InMemoryTaskProgressStore):
        async def _write_progress(
            self, task_id, *, set_done, set_total, set_counts, add_done, add_counts
        ):
            return await super()._write_progress(
                task_id,
                set_done=set_done,
                set_total=set_total,
                set_counts=set_counts,
                add_done=add_done,
                add_counts=add_counts,
            )

    store = Counts()
    await store.set_progress("review-1", total=40)
    assert (await store.add_progress("review-1", done=1)).total == 40
    with pytest.raises(TypeError, match="set_note"):
        await store.set_progress("review-1", note="grading")
