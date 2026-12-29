"""A PostgreSQL task store opened with ``read_only=True`` writes nothing."""

from __future__ import annotations

import asyncio
import inspect
import re
from typing import Any

import pytest

from cayu.storage.migrations import SchemaMode
from cayu.tasks import TaskCreate

pytestmark = pytest.mark.store_semantics

_WRITES = re.compile(
    r"\b(INSERT INTO|UPDATE cayu_|DELETE FROM|FOR UPDATE|FOR SHARE|_update_task_snapshot"
    r"|_persist_event_expiry|_load_task_locked)"
)


def test_a_store_opened_for_reading_refuses_what_a_worker_and_a_person_do(
    postgres_test_dsn,
) -> None:
    from psycopg.errors import ReadOnlySqlTransaction

    from cayu.storage.tasks_postgres import PostgresTaskStore

    async def scenario() -> None:
        store = PostgresTaskStore(postgres_test_dsn, schema_mode=SchemaMode.CREATE)
        await store.ensure_schema()
        reader = PostgresTaskStore(
            postgres_test_dsn, schema_mode=SchemaMode.VALIDATE, read_only=True
        )

        async def refused(name: str, *args: Any, **kwargs: Any) -> Any:
            """Refused where it is opened for reading, and done where it isn't."""

            with pytest.raises(ReadOnlySqlTransaction):
                await getattr(reader, name)(*args, **kwargs)
            return await getattr(store, name)(*args, **kwargs)

        try:
            task = await refused("create_task", TaskCreate(type="demo", title="t"))
            await refused("pause_task", task.id)
            await refused("resume_task", task.id)
            claimed = await refused("claim_task", "worker")
            held = {"claim_generation": claimed.claim_generation}
            await refused("heartbeat", task.id, "worker", **held)
            await refused("release_task", task.id, "worker", **held)
            claimed = await store.claim_task("worker")
            assert claimed is not None
            held = {"claim_generation": claimed.claim_generation}
            await refused("complete_task", task.id, {"ok": True}, worker_id="worker", **held)
            loaded = await reader.load_task(task.id)
            assert loaded is not None and loaded.status == "completed"
        finally:
            await reader.close()
            await store.close()

    asyncio.run(scenario())


def test_what_writes_never_takes_its_connection_past_the_read_only_guard() -> None:
    from cayu.storage._postgres_verified_work import PostgresVerifiedWorkMixin
    from cayu.storage.tasks_postgres import PostgresTaskStore

    methods = {**vars(PostgresVerifiedWorkMixin), **vars(PostgresTaskStore)}
    sources = {
        name: inspect.getsource(method)
        for name, method in methods.items()
        if inspect.isfunction(inspect.unwrap(method)) and not isinstance(method, staticmethod)
    }
    writing = {name for name, source in sources.items() if _WRITES.search(source)}
    assert {"heartbeat", "release_task", "_terminalize_task"} <= writing
    past = {name for name in writing if "_pool.connection()" in sources[name]}
    assert not past, f"use self._connection() in {sorted(past)}"
