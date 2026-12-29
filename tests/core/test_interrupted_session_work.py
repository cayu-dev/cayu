"""Sweeps find interrupted sessions with actionable work without reading ordinary paused ones."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import sqlite3
from collections import Counter
from datetime import UTC, datetime

import pytest
from tests.core.test_close_leaves_forks_alone import _in_world
from tests.core.test_session_abandonment_sweep import _interrupted_session
from tests.core.test_session_execution_presence import _stores

from cayu import RunRequest, SessionStatus
from cayu.sessions import InMemorySessionStore, SessionIdentity
from cayu.sessions._access_rules import _query_bounds
from cayu.sessions._operation_records import SessionOperationPublication
from cayu.sessions.queries import SessionOrder, SessionQuery
from cayu.sessions.store import SessionStore
from cayu.storage import _interrupted_session_work as interrupted_work
from cayu.storage import _interrupted_session_work_schema as work_schema
from cayu.storage import _postgres_session_queries as pg_queries
from cayu.storage import _session_store_sql as session_store_sql
from cayu.storage import _sqlite_session_queries as sqlite_queries
from cayu.storage import migrations as schema
from cayu.storage.migrations import SchemaMode, SchemaState
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tasks import TaskCreate

BACKENDS = ["memory", "sqlite", "postgres"]
_IDENTITY = SessionIdentity(provider_name="fake", model="fake")


class _CheckpointReads:
    """Counts checkpoint reads per session during a sweep."""

    def __init__(self, store, monkeypatch) -> None:
        self.store = store
        self.calls: Counter[str] = Counter()
        self.session_ids: list[str] = []

        real_single = store.load_checkpoint

        @functools.wraps(real_single)
        async def counted_single(session_id: str, *args, **kwargs):
            self.calls["load_checkpoint"] += 1
            self.session_ids.append(session_id)
            return await real_single(session_id, *args, **kwargs)

        monkeypatch.setattr(store, "load_checkpoint", counted_single)

        real_batch = store.load_checkpoints

        @functools.wraps(real_batch)
        async def counted_batch(session_ids, *args, **kwargs):
            ids = list(session_ids)
            self.calls["load_checkpoints"] += 1
            self.session_ids.extend(ids)
            return await real_batch(ids, *args, **kwargs)

        monkeypatch.setattr(store, "load_checkpoints", counted_batch)

    async def count(self, sweep) -> int:
        self.calls.clear()
        self.session_ids.clear()
        await sweep()
        return sum(self.calls.values())


async def _create_interrupted(
    store: SessionStore,
    session_id: str,
    *,
    agent_name: str = "writer",
    checkpoint: dict[str, object] | None = None,
    operations: dict[str, dict[str, object]] | None = None,
    status: SessionStatus = SessionStatus.INTERRUPTED,
) -> None:
    await store.create(
        RunRequest(agent_name=agent_name, session_id=session_id, messages=[]),
        identity=_IDENTITY,
    )
    if checkpoint is not None or operations is not None:
        key = next(iter(operations or {"seed:v1": {}}))
        await store.publish_session_operation(
            session_id,
            idempotency_key=key,
            operation_transform=lambda _s, current, _prev: SessionOperationPublication(
                checkpoint=checkpoint if checkpoint is not None else (current or {}),
                operation_records=operations or {},
            ),
            events=[],
        )
    if status is not SessionStatus.PENDING:
        await store.transition_status(
            session_id,
            from_statuses={SessionStatus.PENDING},
            to_status=SessionStatus.RUNNING,
        )
        if status is not SessionStatus.RUNNING:
            await store.transition_status(
                session_id,
                from_statuses={SessionStatus.RUNNING},
                to_status=status,
            )


async def _collect_all_pages(
    list_page,
    query: SessionQuery,
) -> list[str]:
    seen: list[str] = []
    cursor: str | None = None
    while True:
        page = await list_page(query.model_copy(update={"cursor": cursor}))
        assert page is not None
        seen.extend(session.id for session in page.sessions)
        if page.next_cursor is None:
            return seen
        assert page.next_cursor != cursor
        cursor = page.next_cursor


async def _cleanup_store(store: SessionStore) -> None:
    if type(store).__name__ == "PostgresSessionStore":
        async with store._connection() as conn, conn.cursor() as cur:  # type: ignore[attr-defined]
            await cur.execute("DELETE FROM cayu_sessions")
            await conn.commit()


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", BACKENDS)
def test_sweeps_read_zero_checkpoints_for_ordinary_interrupted_sessions(
    backend, monkeypatch, request, sqlite_resources
) -> None:
    async def scenario(world) -> None:
        try:
            for index in range(16):
                await world.source(f"paused-{index:02d}")
                assert await world.status(f"paused-{index:02d}") is SessionStatus.INTERRUPTED

            # Ordinary paused sessions carrying non-actionable markers or finished effects.
            await _create_interrupted(
                world.store,
                "pcf-without-discard",
                checkpoint={
                    "checkpoint_schema_version": 12,
                    "pending_completion_finalization": {
                        "version": 1,
                        "outcome": "interrupted",
                        "environment_name": "local",
                        "binding_generation_id": "gen-1",
                        "execution_profile_fingerprint": "0" * 64,
                        "binding_state": {},
                    },
                },
            )
            await _create_interrupted(
                world.store,
                "unsaved-not-owed",
                checkpoint={
                    "checkpoint_schema_version": 12,
                    "unsaved_bind": {
                        "version": 1,
                        "environment_name": "local",
                        "binding_generation_id": "gen-2",
                        "bind_id": "bind-2",
                        "operation_key": "unsaved-bind:v1:abc",
                        "owed_after_stop": False,
                        "reattaches": True,
                    },
                },
            )
            await _create_interrupted(
                world.store,
                "unsaved-out-of-reach",
                checkpoint={
                    "checkpoint_schema_version": 12,
                    "unsaved_bind": {
                        "version": 1,
                        "environment_name": "local",
                        "binding_generation_id": "gen-3",
                        "bind_id": "bind-3",
                        "operation_key": "unsaved-bind:v1:def",
                        "owed_after_stop": True,
                        "reattaches": False,
                    },
                },
            )
            await _create_interrupted(
                world.store,
                "settled-effect-and-other-op",
                checkpoint={"checkpoint_schema_version": 12},
                operations={
                    "tool-effect:v1:done": {"state": "completed"},
                    "tool-effect:v1:reconciled": {"state": "reconciled_completed"},
                    "other-op:v1:exec": {"state": "executing"},
                },
            )

            reads = _CheckpointReads(world.store, monkeypatch)
            assert (
                await reads.count(
                    lambda: world.app.reconcile_orphaned_sessions(inactive_for_seconds=0)
                )
                == 0
            )
            assert (
                await reads.count(
                    lambda: world.app.recover_abandoned_sessions(
                        inactive_for_seconds=0, abandon_sessions_of_terminal_tasks=True
                    )
                )
                == 0
            )
        finally:
            await _cleanup_store(world.store)

    _in_world(scenario, backend, request, sqlite_resources)


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", BACKENDS)
def test_pending_work_predicate_matches_every_actionable_branch(
    backend, request, sqlite_resources
) -> None:
    async def scenario() -> None:
        async with _stores(backend, request, sqlite_resources) as (store, _):
            # Actionable interrupted sessions covering every predicate branch.
            await _create_interrupted(
                store,
                "act-interrupt",
                checkpoint={"checkpoint_schema_version": 12, "pending_session_interrupt": {"v": 1}},
            )
            await _create_interrupted(
                store,
                "act-interrupt-null",
                checkpoint={"checkpoint_schema_version": 12, "pending_session_interrupt": None},
            )
            await _create_interrupted(
                store,
                "act-discard",
                checkpoint={
                    "checkpoint_schema_version": 12,
                    "pending_completion_finalization": {"discarded": {"reason": "done"}},
                },
            )
            await _create_interrupted(
                store,
                "act-discard-null",
                checkpoint={
                    "checkpoint_schema_version": 12,
                    "pending_completion_finalization": {"discarded": None},
                },
            )
            await _create_interrupted(
                store,
                "act-intent",
                checkpoint={
                    "checkpoint_schema_version": 12,
                    "approval_resolution_intent": {"approval_id": "appr-1"},
                },
            )
            await _create_interrupted(
                store,
                "act-taken",
                checkpoint={
                    "checkpoint_schema_version": 12,
                    "held_tool_calls_taken": ["call-1"],
                },
            )
            await _create_interrupted(
                store,
                "act-unsaved-reattaches",
                checkpoint={
                    "checkpoint_schema_version": 12,
                    "unsaved_bind": {"owed_after_stop": True, "reattaches": True},
                },
            )
            await _create_interrupted(
                store,
                "act-unsaved-default-reattach",
                checkpoint={
                    "checkpoint_schema_version": 12,
                    "unsaved_bind": {"owed_after_stop": True},
                },
            )

            # Non-matching sessions: ordinary paused, non-actionable variants, and other statuses.
            await _create_interrupted(
                store, "skip-plain", checkpoint={"checkpoint_schema_version": 12}
            )
            await _create_interrupted(
                store,
                "skip-pcf-no-discard",
                checkpoint={
                    "checkpoint_schema_version": 12,
                    "pending_completion_finalization": {"version": 1},
                },
            )
            await _create_interrupted(
                store,
                "skip-unsaved-false",
                checkpoint={
                    "checkpoint_schema_version": 12,
                    "unsaved_bind": {"owed_after_stop": False, "reattaches": True},
                },
            )
            await _create_interrupted(
                store,
                "skip-unsaved-out-of-reach",
                checkpoint={
                    "checkpoint_schema_version": 12,
                    "unsaved_bind": {"owed_after_stop": True, "reattaches": False},
                },
            )
            await _create_interrupted(
                store,
                "skip-running-with-marker",
                checkpoint={"checkpoint_schema_version": 12, "pending_session_interrupt": {"v": 1}},
                status=SessionStatus.RUNNING,
            )
            await _create_interrupted(
                store,
                "skip-failed-with-marker",
                checkpoint={"checkpoint_schema_version": 12, "pending_session_interrupt": {"v": 1}},
                status=SessionStatus.FAILED,
            )

            expected = {
                "act-interrupt",
                "act-interrupt-null",
                "act-discard",
                "act-discard-null",
                "act-intent",
                "act-taken",
                "act-unsaved-reattaches",
                "act-unsaved-default-reattach",
            }
            first_page = await store._list_interrupted_sessions_with_pending_work(
                SessionQuery(
                    status=SessionStatus.INTERRUPTED,
                    order_by=SessionOrder.UPDATED_AT_DESC,
                    limit=2,
                    include_total_count=True,
                )
            )
            assert first_page is not None
            assert first_page.total_count == len(expected)

            found = await _collect_all_pages(
                store._list_interrupted_sessions_with_pending_work,
                SessionQuery(
                    status=SessionStatus.INTERRUPTED,
                    order_by=SessionOrder.UPDATED_AT_DESC,
                    limit=2,
                ),
            )
            assert len(found) == len(expected)
            assert set(found) == expected
            await _cleanup_store(store)

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", BACKENDS)
def test_reconcile_handles_decided_approval_and_taken_calls_without_reading_ordinary_paused(
    backend, monkeypatch, request, sqlite_resources
) -> None:
    async def scenario(world) -> None:
        try:
            for index in range(5):
                await world.source(f"ordinary-{index}")

            await _create_interrupted(
                world.store,
                "with-decided",
                checkpoint={
                    "checkpoint_schema_version": 12,
                    "pending_tool_approval": {"approval_id": "appr-1"},
                    "approval_resolution_intent": {
                        "approval_id": "appr-1",
                        "pause_resolved_at": datetime.now(UTC).isoformat(),
                    },
                },
            )
            await _create_interrupted(
                world.store,
                "with-taken",
                checkpoint={
                    "checkpoint_schema_version": 12,
                    "held_tool_calls_taken": ["missing-proposal"],
                },
            )

            reads = _CheckpointReads(world.store, monkeypatch)
            await reads.count(lambda: world.app.reconcile_orphaned_sessions(inactive_for_seconds=0))

            assert set(reads.session_ids) <= {"with-decided", "with-taken", "missing-proposal"}
            assert not any(sid.startswith("ordinary-") for sid in reads.session_ids)
            assert [d.session_id for d in world.app._session_abandonment.decided_approvals] == [
                "with-decided"
            ]
            taken_cp = await world.store.load_checkpoint("with-taken")
            assert "held_tool_calls_taken" not in (taken_cp or {})
        finally:
            await _cleanup_store(world.store)

    _in_world(scenario, backend, request, sqlite_resources)


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", BACKENDS)
def test_unresolved_tool_effects_revisited_after_task_ends_and_deduped_across_pages(
    backend, monkeypatch, request, sqlite_resources
) -> None:
    async def scenario() -> None:
        async with _stores(backend, request, sqlite_resources) as (store, _):
            app, _, _, _ = await _interrupted_session(store)
            # Re-add a non-terminal task so pass 1 cannot abandon the session yet.
            await app.task_store.create_task(
                TaskCreate(task_id="still-running", type="job", session_id="sweep")
            )
            # Add ordinary paused sessions and a session with multiple unresolved effects.
            for index in range(5):
                await _create_interrupted(
                    store,
                    f"ordinary-{index}",
                    checkpoint={"checkpoint_schema_version": 12},
                )
            await _create_interrupted(
                store,
                "multi-effects",
                checkpoint={"checkpoint_schema_version": 12},
                operations={
                    "tool-effect:v1:a": {"state": "executing"},
                    "tool-effect:v1:b": {"state": "outcome_unknown"},
                    "tool-effect:v1:c": {"state": "outcome_unknown"},
                    "tool-effect:v1:d": {"state": "completed"},
                },
            )
            # Non-interrupted session with an executing effect must not be listed.
            await _create_interrupted(
                store,
                "running-effect",
                checkpoint={"checkpoint_schema_version": 12},
                operations={"tool-effect:v1:r": {"state": "executing"}},
                status=SessionStatus.RUNNING,
            )

            # Verify deduplication and exact total_count across limit=1 keyset pages.
            first = await store._list_interrupted_sessions_with_unresolved_tool_effects(
                SessionQuery(
                    status=SessionStatus.INTERRUPTED,
                    order_by=SessionOrder.CREATED_AT_ASC,
                    limit=1,
                    include_total_count=True,
                )
            )
            assert first is not None
            assert first.total_count == 2
            listed = await _collect_all_pages(
                store._list_interrupted_sessions_with_unresolved_tool_effects,
                SessionQuery(
                    status=SessionStatus.INTERRUPTED,
                    order_by=SessionOrder.CREATED_AT_ASC,
                    limit=1,
                ),
            )
            assert listed == ["sweep", "multi-effects"]

            reads = _CheckpointReads(app._session_abandonment._session_store, monkeypatch)
            # Pass 1: task is still non-terminal -> stays INTERRUPTED, ordinary sessions untouched.
            await reads.count(
                lambda: app.recover_abandoned_sessions(
                    inactive_for_seconds=0, abandon_sessions_of_terminal_tasks=True
                )
            )
            assert (await store.load("sweep")).status is SessionStatus.INTERRUPTED
            assert not any(sid.startswith("ordinary-") for sid in reads.session_ids)

            # End the task with zero writes to the session.
            await app.task_store.cancel_task("still-running")

            # Pass 2: finds and abandons "sweep" even though the session row/checkpoint never changed.
            await reads.count(
                lambda: app.recover_abandoned_sessions(
                    inactive_for_seconds=0, abandon_sessions_of_terminal_tasks=True
                )
            )
            assert (await store.load("sweep")).status is SessionStatus.FAILED
            assert not any(sid.startswith("ordinary-") for sid in reads.session_ids)

            # Pass 3: "sweep" is now FAILED (settled), only "multi-effects" remains indexed.
            listed_after = await _collect_all_pages(
                store._list_interrupted_sessions_with_unresolved_tool_effects,
                SessionQuery(
                    status=SessionStatus.INTERRUPTED,
                    order_by=SessionOrder.CREATED_AT_ASC,
                    limit=10,
                ),
            )
            assert listed_after == ["multi-effects"]
            await _cleanup_store(store)

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", BACKENDS)
def test_scoped_caller_returns_none_to_fall_back_to_bounded_list_sessions(
    backend, request, sqlite_resources
) -> None:
    async def scenario() -> None:
        async with _stores(backend, request, sqlite_resources) as (store, _):
            try:
                await _create_interrupted(
                    store,
                    "scoped-target",
                    checkpoint={
                        "checkpoint_schema_version": 12,
                        "pending_session_interrupt": {"v": 1},
                    },
                    operations={"tool-effect:v1:x": {"state": "outcome_unknown"}},
                )
                token = _query_bounds.set(object())  # type: ignore[arg-type]
                try:
                    assert await store._list_interrupted_sessions_with_pending_work() is None
                    assert (
                        await store._list_interrupted_sessions_with_unresolved_tool_effects()
                        is None
                    )
                finally:
                    _query_bounds.reset(token)
            finally:
                await _cleanup_store(store)

    asyncio.run(scenario())


def test_custom_session_store_inherits_none_and_falls_back_to_list_sessions(monkeypatch) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        monkeypatch.setattr(
            store,
            "_list_interrupted_sessions_with_pending_work",
            SessionStore._list_interrupted_sessions_with_pending_work.__get__(store, SessionStore),
        )
        monkeypatch.setattr(
            store,
            "_list_interrupted_sessions_with_unresolved_tool_effects",
            SessionStore._list_interrupted_sessions_with_unresolved_tool_effects.__get__(
                store, SessionStore
            ),
        )
        assert await store._list_interrupted_sessions_with_pending_work() is None
        assert await store._list_interrupted_sessions_with_unresolved_tool_effects() is None

        app, _, _, _ = await _interrupted_session(store)
        await _create_interrupted(
            store,
            "fallback-decided",
            agent_name="agent",
            checkpoint={
                "checkpoint_schema_version": 12,
                "pending_tool_approval": {"approval_id": "appr-fallback"},
                "approval_resolution_intent": {
                    "approval_id": "appr-fallback",
                    "pause_resolved_at": datetime.now(UTC).isoformat(),
                },
            },
        )
        await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
        assert [d.session_id for d in app._session_abandonment.decided_approvals] == [
            "fallback-decided"
        ]

        results = await app.recover_abandoned_sessions(
            inactive_for_seconds=0, abandon_sessions_of_terminal_tasks=True
        )
        assert any(r.session_id == "sweep" and r.status is SessionStatus.FAILED for r in results)

    asyncio.run(scenario())


def test_sqlite_query_plans_use_partial_indexes(tmp_path) -> None:
    path = tmp_path / "plans.sqlite"

    async def setup() -> None:
        store = SQLiteSessionStore(path)
        try:
            await store.list_sessions(SessionQuery(limit=1))
        finally:
            await store.close()

    asyncio.run(setup())

    with contextlib.closing(sqlite3.connect(path)) as conn:
        plan_pending = session_store_sql.build_session_query_sql(
            SessionQuery(
                status=SessionStatus.INTERRUPTED,
                order_by=SessionOrder.UPDATED_AT_DESC,
                limit=100,
            ),
            dialect=sqlite_queries.SQL_DIALECT,
        )
        pending_rows = conn.execute(
            f"""
            EXPLAIN QUERY PLAN
            SELECT cayu_sessions.id
            FROM {interrupted_work._SQLITE_PENDING_WORK_SOURCE}
            {plan_pending.page_where_sql}
            ORDER BY {plan_pending.order_sql}
            {plan_pending.pagination_sql}
            """,
            plan_pending.page_params,
        ).fetchall()
        pending_plan = "\n".join(str(row[-1]) for row in pending_rows)
        assert work_schema.INTERRUPTED_SESSION_PENDING_WORK_INDEX in pending_plan, pending_plan
        assert "SCAN cayu_checkpoints\n" not in pending_plan + "\n", pending_plan

        plan_effects = session_store_sql.build_session_query_sql(
            SessionQuery(
                status=SessionStatus.INTERRUPTED,
                order_by=SessionOrder.CREATED_AT_ASC,
                limit=100,
            ),
            dialect=sqlite_queries.SQL_DIALECT,
        )
        effects_rows = conn.execute(
            f"""
            EXPLAIN QUERY PLAN
            SELECT cayu_sessions.id
            FROM {interrupted_work._SQLITE_UNRESOLVED_EFFECTS_SOURCE}
            {plan_effects.page_where_sql}
            ORDER BY {plan_effects.order_sql}
            {plan_effects.pagination_sql}
            """,
            plan_effects.page_params,
        ).fetchall()
        effects_plan = "\n".join(str(row[-1]) for row in effects_rows)
        assert work_schema.UNRESOLVED_TOOL_EFFECT_INDEX in effects_plan, effects_plan
        assert "SCAN cayu_session_operations\n" not in effects_plan + "\n", effects_plan


@pytest.mark.store_semantics
def test_postgres_query_plans_use_partial_indexes(request) -> None:
    import psycopg

    from cayu.storage.postgres import PostgresSessionStore

    dsn = request.getfixturevalue("postgres_dsn")

    async def scenario() -> tuple[str, str]:
        store = PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)
        try:
            await store.ensure_schema()
        finally:
            await store.close()
        async with await psycopg.AsyncConnection.connect(dsn) as conn, conn.cursor() as cur:
            await cur.execute("SET LOCAL enable_seqscan = off")
            plan_pending = session_store_sql.build_session_query_sql(
                SessionQuery(
                    status=SessionStatus.INTERRUPTED,
                    order_by=SessionOrder.UPDATED_AT_DESC,
                    limit=100,
                ),
                dialect=pg_queries.SQL_DIALECT,
            )
            await cur.execute(
                f"""
                EXPLAIN
                SELECT cayu_sessions.id
                FROM {interrupted_work._POSTGRES_PENDING_WORK_SOURCE}
                {plan_pending.page_where_sql}
                ORDER BY {plan_pending.order_sql}
                {plan_pending.pagination_sql}
                """,  # type: ignore[arg-type]
                plan_pending.page_params,
            )
            pending_plan = "\n".join(str(row[0]) for row in await cur.fetchall())

            plan_effects = session_store_sql.build_session_query_sql(
                SessionQuery(
                    status=SessionStatus.INTERRUPTED,
                    order_by=SessionOrder.CREATED_AT_ASC,
                    limit=100,
                ),
                dialect=pg_queries.SQL_DIALECT,
            )
            await cur.execute(
                f"""
                EXPLAIN
                SELECT cayu_sessions.id
                FROM {interrupted_work._POSTGRES_UNRESOLVED_EFFECTS_SOURCE}
                {plan_effects.page_where_sql}
                ORDER BY {plan_effects.order_sql}
                {plan_effects.pagination_sql}
                """,  # type: ignore[arg-type]
                plan_effects.page_params,
            )
            effects_plan = "\n".join(str(row[0]) for row in await cur.fetchall())
            await conn.rollback()
            return pending_plan, effects_plan

    pending_plan, effects_plan = asyncio.run(scenario())
    assert work_schema.INTERRUPTED_SESSION_PENDING_WORK_INDEX in pending_plan, pending_plan
    assert work_schema.UNRESOLVED_TOOL_EFFECT_INDEX in effects_plan, effects_plan


def test_revision_192_is_additive_and_rollback_compatible() -> None:
    from cayu.storage import postgres, sqlite

    rev = schema.revision(work_schema.INTERRUPTED_SESSION_WORK_REVISION)
    prev = schema.revision(work_schema.INTERRUPTED_SESSION_WORK_REVISION - 1)
    assert rev.kind is schema.RevisionKind.ADDITIVE
    assert rev.compatible_from == prev.compatible_from
    assert rev.compatible_from <= schema.ROLLBACK_REVISION
    assert rev.revision <= sqlite._SQLITE_SESSION_MIN_REQUIRED_REVISION
    assert rev.revision <= postgres._POSTGRES_SESSION_MIN_REQUIRED_REVISION
    # An older binary (revision 191) can still operate against a revision-192 database.
    schema.validate(
        SchemaState(revision=rev.revision, compatible_from=rev.compatible_from),
        app_latest=prev.revision,
        app_min_supported=prev.compatible_from,
    )


def test_sqlite_migration_from_191_to_192_indexes_existing_rows(tmp_path) -> None:
    path = tmp_path / "upgrade.sqlite"
    rev = work_schema.INTERRUPTED_SESSION_WORK_REVISION

    async def seed() -> None:
        store = SQLiteSessionStore(path)
        try:
            await _create_interrupted(
                store, "ordinary", checkpoint={"checkpoint_schema_version": 12}
            )
            await _create_interrupted(
                store,
                "pending-work",
                checkpoint={"checkpoint_schema_version": 12, "pending_session_interrupt": {"v": 1}},
            )
            await _create_interrupted(
                store,
                "unresolved-effect",
                checkpoint={"checkpoint_schema_version": 12},
                operations={"tool-effect:v1:call": {"state": "outcome_unknown"}},
            )
        finally:
            await store.close()

    asyncio.run(seed())

    with contextlib.closing(sqlite3.connect(path)) as conn:
        conn.execute(f"DROP INDEX {work_schema.INTERRUPTED_SESSION_PENDING_WORK_INDEX}")
        conn.execute(f"DROP INDEX {work_schema.UNRESOLVED_TOOL_EFFECT_INDEX}")
        conn.execute("DELETE FROM cayu_schema_migrations WHERE revision >= ?", (rev,))
        conn.execute(f"PRAGMA user_version = {rev - 1}")
        conn.commit()

    with pytest.raises(schema.SchemaTooOld, match="cayu storage migrate"):
        SQLiteSessionStore(path, schema_mode=SchemaMode.VALIDATE)

    async def migrate_and_verify() -> None:
        store = SQLiteSessionStore(path, schema_mode=SchemaMode.MIGRATE)
        try:
            pending = await store._list_interrupted_sessions_with_pending_work()
            effects = await store._list_interrupted_sessions_with_unresolved_tool_effects()
            assert pending is not None
            assert effects is not None
            assert [s.id for s in pending.sessions] == ["pending-work"]
            assert [s.id for s in effects.sessions] == ["unresolved-effect"]
        finally:
            await store.close()

    asyncio.run(migrate_and_verify())


@pytest.mark.store_semantics
def test_postgres_migration_from_191_to_192_indexes_existing_rows(request) -> None:
    import psycopg

    from cayu.storage.postgres import PostgresSessionStore

    dsn = request.getfixturevalue("postgres_test_dsn")
    rev = work_schema.INTERRUPTED_SESSION_WORK_REVISION

    async def run() -> None:
        store = PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)
        try:
            await store.ensure_schema()
            await _create_interrupted(
                store, "ordinary", checkpoint={"checkpoint_schema_version": 12}
            )
            await _create_interrupted(
                store,
                "pending-work",
                checkpoint={"checkpoint_schema_version": 12, "pending_session_interrupt": {"v": 1}},
            )
            await _create_interrupted(
                store,
                "unresolved-effect",
                checkpoint={"checkpoint_schema_version": 12},
                operations={"tool-effect:v1:call": {"state": "outcome_unknown"}},
            )
        finally:
            await store.close()

        async with await psycopg.AsyncConnection.connect(dsn) as conn:
            await conn.execute(f"DROP INDEX {work_schema.INTERRUPTED_SESSION_PENDING_WORK_INDEX}")
            await conn.execute(f"DROP INDEX {work_schema.UNRESOLVED_TOOL_EFFECT_INDEX}")
            await conn.execute("DELETE FROM cayu_schema_migrations WHERE revision >= %s", (rev,))
            await conn.commit()

        validator = PostgresSessionStore(dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(schema.SchemaTooOld, match="cayu storage migrate"):
                await validator.ensure_schema()
        finally:
            await validator.close()

        migrator = PostgresSessionStore(dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await migrator.ensure_schema()
            pending = await migrator._list_interrupted_sessions_with_pending_work()
            effects = await migrator._list_interrupted_sessions_with_unresolved_tool_effects()
            assert pending is not None
            assert effects is not None
            assert [s.id for s in pending.sessions] == ["pending-work"]
            assert [s.id for s in effects.sessions] == ["unresolved-effect"]
        finally:
            await migrator.close()

        async with await psycopg.AsyncConnection.connect(dsn) as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT cls.relname, idx.indisvalid
                FROM pg_catalog.pg_class AS cls
                JOIN pg_catalog.pg_index AS idx ON idx.indexrelid = cls.oid
                JOIN pg_catalog.pg_namespace AS ns ON ns.oid = cls.relnamespace
                WHERE ns.nspname = current_schema()
                  AND cls.relname = ANY(%s)
                ORDER BY cls.relname
                """,
                (
                    [
                        work_schema.INTERRUPTED_SESSION_PENDING_WORK_INDEX,
                        work_schema.UNRESOLVED_TOOL_EFFECT_INDEX,
                    ],
                ),
            )
            rows = await cur.fetchall()
            assert rows == [
                (work_schema.INTERRUPTED_SESSION_PENDING_WORK_INDEX, True),
                (work_schema.UNRESOLVED_TOOL_EFFECT_INDEX, True),
            ]

    asyncio.run(run())
