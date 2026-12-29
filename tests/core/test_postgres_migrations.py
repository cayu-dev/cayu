"""Postgres schema-migrator behavior.

Proves the per-backend realization of the shared migration model against a real
Postgres: validate-at-startup fail-fast, create-records-baseline, migrate, and
advisory-lock-coordinated reconciliation across stores that share a database.
These skip automatically when Postgres is unavailable (see ``conftest.py``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from dataclasses import replace
from uuid import uuid4

import pytest
from tests.conftest import _disposable_postgres_database
from tests.core.task_invocation_fixtures import task_backed_session_invocation

from cayu.cli import main
from cayu.cli import storage as storage_cli
from cayu.events import Event, EventType
from cayu.messages import Message
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.records import SessionIdentity
from cayu.sessions.requests import RunRequest
from cayu.sessions.transcript_queries import TRANSCRIPT_SEARCH_TOKENIZER_VERSION
from cayu.storage import _postgres_base as postgres_base
from cayu.storage import _postgres_catalog as postgres_catalog
from cayu.storage import _postgres_schema_history as postgres_schema_history
from cayu.storage import _postgres_session_queries as postgres_queries
from cayu.storage import _session_store_sql as session_store_sql
from cayu.storage import migrations as schema
from cayu.storage import postgres as postgres_storage
from cayu.storage import tasks_postgres as tasks_postgres
from cayu.storage.migrations import SchemaError, SchemaMode
from cayu.storage.postgres import PostgresSessionStore
from cayu.storage.tasks_postgres import PostgresTaskStore
from cayu.tasks.creation import TaskCreate
from cayu.tasks.handoff import interrupted_task_handoff_request
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import TaskStatus
from cayu.tasks.terminalization import TaskTerminalizationRequest, TaskTerminalKind

pytestmark = pytest.mark.usefixtures("postgres_dsn")


def test_revision_seventeen_builds_hot_indexes_concurrently() -> None:
    assert all(
        "CREATE INDEX" not in statement
        for statement in postgres_schema_history._MIGRATION_STEPS.get(17, ())
    )
    indexes = {
        index.index_name: index
        for index in postgres_schema_history._CONCURRENT_INDEX_MIGRATIONS[17]
    }
    assert {
        "idx_cayu_checkpoints_pending_control_action",
        "idx_cayu_events_pending_action_barrier",
        "idx_cayu_events_pending_action_lookup",
    } == indexes.keys()
    assert all("CREATE INDEX CONCURRENTLY" in index.create_statement for index in indexes.values())
    barrier_index = indexes["idx_cayu_events_pending_action_barrier"]
    assert barrier_index.key_definitions == ("session_id", "sequence")
    assert all(
        event_type in (barrier_index.predicate_definition or "")
        for event_type in ("session.resumed", "session.completed", "session.failed")
    )
    assert "tool.call" not in (barrier_index.predicate_definition or "")
    assert "session_id > %s" in postgres_schema_history._REVISION_17_CHECKPOINT_BACKFILL_SQL
    assert "sequence > %s" in postgres_schema_history._REVISION_17_EVENT_BACKFILL_SMALL_SQL
    assert "LIMIT 25" in postgres_schema_history._REVISION_17_EVENT_BACKFILL_SMALL_SQL
    assert "sequence > %s" in postgres_schema_history._REVISION_17_EVENT_BACKFILL_LARGE_SQL
    assert "LIMIT 1" in postgres_schema_history._REVISION_17_EVENT_BACKFILL_LARGE_SQL


def test_revision_twenty_nine_builds_workflow_replay_indexes_concurrently() -> None:
    indexes = {
        index.index_name: index
        for index in postgres_schema_history._CONCURRENT_INDEX_MIGRATIONS[29]
    }
    assert indexes.keys() == {
        "idx_cayu_events_workflow_step_replay",
        "idx_cayu_events_workflow_step_attempt",
        "idx_cayu_events_workflow_attempt_marker",
    }
    replay = indexes["idx_cayu_events_workflow_step_replay"]
    assert replay.key_definitions == (
        "session_id",
        "workflow_name",
        "event -> 'payload' ->> 'step_id'",
        "event_type",
        "sequence",
    )
    assert "sequence DESC" in replay.create_statement
    assert all(
        event_type in (replay.predicate_definition or "")
        for event_type in ("workflow.step.started", "workflow.step.completed")
    )
    marker = indexes["idx_cayu_events_workflow_attempt_marker"]
    assert marker.key_definitions == ("session_id", "workflow_name", "sequence")
    assert "sequence DESC" in marker.create_statement
    assert "custom.cayu.workflow.attempt" in (marker.predicate_definition or "")
    exact = indexes["idx_cayu_events_workflow_step_attempt"]
    assert exact.key_definitions == (
        "session_id",
        "workflow_name",
        "event -> 'payload' ->> 'attempt_id'",
        "event -> 'payload' ->> 'step_id'",
        "event_type",
        "sequence",
    )
    assert all("CREATE INDEX CONCURRENTLY" in index.create_statement for index in indexes.values())


def test_constraint_fragment_matching_is_catalog_order_independent() -> None:
    candidates = (
        (
            "c",
            "check (((receipt_item_ordinal >= 0) and (receipt_item_ordinal < 64)))",
        ),
        ("c", "check (((ordinal >= 0) and (ordinal < 64)))"),
    )
    required = (
        ("c", ("ordinal >= 0", "ordinal < 64")),
        (
            "c",
            ("receipt_item_ordinal >= 0", "receipt_item_ordinal < 64"),
        ),
    )

    assert postgres_catalog._constraint_fragments_match_exactly(candidates, required)
    assert postgres_catalog._constraint_fragments_match_exactly(
        tuple(reversed(candidates)),
        required,
    )
    assert not postgres_catalog._constraint_fragments_match_exactly(
        candidates[:1],
        required,
    )


def test_revision_thirty_rebuilds_session_lineage_index_with_c_collation() -> None:
    indexes = postgres_schema_history._CONCURRENT_INDEX_MIGRATIONS[30]

    assert len(indexes) == 1
    index = indexes[0]
    assert index.index_name == "idx_cayu_sessions_parent_created_id"
    assert index.required_key_collations == (None, None, "C")
    assert index.replace_existing is True
    assert 'id COLLATE "C"' in index.create_statement
    required = postgres_schema_history._required_concurrent_indexes(30)
    matching = [
        candidate
        for candidate in required
        if candidate.index_name == "idx_cayu_sessions_parent_created_id"
    ]
    assert matching == [index]


def test_revision_thirty_four_builds_task_availability_index_concurrently() -> None:
    indexes = postgres_schema_history._CONCURRENT_INDEX_MIGRATIONS[34]

    assert len(indexes) == 1
    index = indexes[0]
    assert index.index_name == "idx_cayu_tasks_claim_availability"
    assert index.key_definitions == ("created_at", "id", "available_at")
    assert index.predicate_definition == "status = 'pending' AND session_id IS NULL"
    assert "CREATE INDEX CONCURRENTLY" in index.create_statement
    assert postgres_schema_history._required_concurrent_indexes(34)[-1] == index


def test_revision_forty_six_builds_transcript_search_index_concurrently() -> None:
    indexes = postgres_schema_history._CONCURRENT_INDEX_MIGRATIONS[46]

    assert len(indexes) == 1
    index = indexes[0]
    assert index.index_name == "idx_cayu_transcript_messages_narrative_fts"
    assert index.table_name == "cayu_transcript_messages"
    assert index.access_method == "gin"
    assert index.key_definitions == (
        "to_tsvector('simple'::regconfig, transcript_search_document)",
    )
    assert "message ->> 'role'" in (index.predicate_definition or "")
    assert "CREATE INDEX CONCURRENTLY" in index.create_statement
    assert "USING GIN" in index.create_statement
    assert postgres_schema_history._required_concurrent_indexes(46)[-1] == index


def test_revision_seventy_builds_handoff_recovery_index_concurrently() -> None:
    indexes = postgres_schema_history._CONCURRENT_INDEX_MIGRATIONS[70]

    assert len(indexes) == 1
    index = indexes[0]
    assert index.index_name == "idx_cayu_tasks_interrupted_handoff_recovery"
    assert index.table_name == "cayu_tasks"
    assert index.key_definitions == ("status", "lease_expires_at", "id")
    assert "CREATE INDEX CONCURRENTLY" in index.create_statement
    assert postgres_schema_history._required_concurrent_indexes(70)[-1] == index


def test_revision_109_indexes_session_budget_inventory_concurrently() -> None:
    (index,) = postgres_schema_history._CONCURRENT_INDEX_MIGRATIONS[109]
    assert index.table_name == "cayu_budget_reservations"
    assert index.key_definitions == ("session_id", "reservation_id")
    assert index.predicate_definition is None
    assert "CREATE INDEX CONCURRENTLY" in index.create_statement
    assert postgres_schema_history._required_concurrent_indexes(109)[-1] == index


def test_revision_seventy_six_builds_bounded_continuation_index_concurrently() -> None:
    indexes = postgres_schema_history._CONCURRENT_INDEX_MIGRATIONS[76]

    assert len(indexes) == 2
    continuation_index, generation_index = indexes
    assert continuation_index.index_name == "idx_cayu_tasks_interrupted_handoff_continuation"
    assert continuation_index.table_name == "cayu_tasks"
    assert continuation_index.key_definitions == ("status", "created_at", "id")
    predicate = continuation_index.predicate_definition or ""
    assert "worker_id IS NULL" in predicate
    assert "interrupted_handoff_id IS NOT NULL" in predicate
    assert "CREATE INDEX CONCURRENTLY" in continuation_index.create_statement
    assert generation_index.index_name == "idx_cayu_tasks_interrupted_handoff_generation"
    assert generation_index.key_definitions == ("interrupted_handoff_id",)
    assert generation_index.unique
    assert "CREATE UNIQUE INDEX CONCURRENTLY" in generation_index.create_statement
    assert postgres_schema_history._required_concurrent_indexes(76)[-1] == generation_index


@pytest.mark.parametrize("conflicting", [False, True])
def test_pending_action_index_upgrade_preserves_exact_replacement_contract(
    postgres_dsn: str, conflicting: bool
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()
        validator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            await validator.ensure_schema()
        finally:
            await validator.close()

        old = next(
            index
            for index in postgres_schema_history._CONCURRENT_INDEX_MIGRATIONS[17]
            if index.index_name == "idx_cayu_events_pending_action_lookup"
        )
        statement = old.transactional_create_statement()
        if conflicting:
            statement = statement.replace("'session.interrupted'", "'custom.unrelated'")
        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP INDEX idx_cayu_events_pending_action_lookup")
                await cur.execute(statement)
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 86")
            await conn.commit()

        migrated = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            if conflicting:
                with pytest.raises(RuntimeError, match="conflicts with the required"):
                    await migrated.ensure_schema()
                return
            await migrated.ensure_schema()
        finally:
            await migrated.close()
        reopened = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            await reopened.ensure_schema()
        finally:
            await reopened.close()

    asyncio.run(runner())


def test_closure_revisions_preserve_health_and_defer_pending_action_index() -> None:
    assert "idx_cayu_side_effect_health" in " ".join(postgres_schema_history._MIGRATION_STEPS[86])
    assert "cayu_session_closure_tombstones" in " ".join(
        postgres_schema_history._MIGRATION_STEPS[87]
    )
    assert "cayu_task_session_closure_claims" in " ".join(
        postgres_schema_history._MIGRATION_STEPS[88]
    )
    original = next(
        index
        for index in postgres_schema_history._CONCURRENT_INDEX_MIGRATIONS[17]
        if index.index_name == "idx_cayu_events_pending_action_lookup"
    )
    effective = next(
        index
        for index in postgres_schema_history._required_concurrent_indexes(88)
        if index.index_name == "idx_cayu_events_pending_action_lookup"
    )
    assert effective == original


def test_revision_forty_nine_migrates_existing_ordinary_tasks(postgres_dsn: str) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.create_task(TaskCreate(task_id="pre-49-task", type="ordinary"))
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                for table in (
                    "cayu_work_attempt_lifecycle_receipts",
                    "cayu_work_attempt_preparation_holds",
                    "cayu_work_attempt_execution_claims",
                    "cayu_work_attempt_admissions",
                    "cayu_completion_decision_application_receipts",
                    "cayu_completion_decisions",
                    "cayu_completion_verification_claims",
                    "cayu_completion_verifier_profiles",
                    "cayu_completion_evaluation_runs",
                    "cayu_completion_verifier_dispatches",
                    "cayu_completion_proposals",
                    "cayu_work_attempts",
                    "cayu_task_session_execution_authority",
                    "cayu_work_contracts",
                ):
                    await cur.execute(f"DROP TABLE {table}")
                await cur.execute("ALTER TABLE cayu_tasks DROP COLUMN work_contract")
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 49")
            await conn.commit()

        migrated = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            task = await migrated.load_task("pre-49-task")
            assert task is not None
            assert task.work_contract is None
        finally:
            await migrated.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 49"
            )
            assert await cur.fetchone() == ("breaking", 49)

    asyncio.run(runner())


def test_revision_sixty_one_migrates_work_attempt_admission_tables(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.create_task(TaskCreate(task_id="pre-61-task", type="ordinary"))
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP TABLE cayu_work_attempt_lifecycle_receipts")
                await cur.execute("DROP TABLE cayu_work_attempt_preparation_holds")
                await cur.execute("DROP TABLE cayu_work_attempt_execution_claims")
                await cur.execute("DROP TABLE cayu_work_attempt_admissions")
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 61")
            await conn.commit()

        migrated = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            task = await migrated.load_task("pre-61-task")
            assert task is not None
        finally:
            await migrated.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                "SELECT to_regclass('cayu_work_attempt_admissions'), "
                "to_regclass('cayu_work_attempt_execution_claims')"
            )
            assert await cur.fetchone() == (
                "cayu_work_attempt_admissions",
                "cayu_work_attempt_execution_claims",
            )
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 61"
            )
            assert await cur.fetchone() == ("breaking", 61)

    asyncio.run(runner())


def test_revision_sixty_two_migrates_deferred_interaction_payload(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        source = Message.text("user", "preserve source input")
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.create(
                RunRequest(
                    agent_name="assistant",
                    session_id="revision-62-session",
                    messages=[source],
                ),
                identity=_identity(),
                interaction_started_event=Event(
                    id="revision-62-started",
                    type=EventType.INTERACTION_STARTED,
                    session_id="revision-62-session",
                    interaction_id="revision-62-interaction",
                ),
                interaction_source_messages=[source],
            )
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "UPDATE cayu_deferred_interaction_inputs SET source_messages = %s::jsonb",
                    (json.dumps([source.model_dump(mode="json")]),),
                )
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 62")
            await conn.commit()

        migrated = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            deferred = await migrated.load_deferred_interaction_input("revision-62-session")
            assert deferred is not None
            assert deferred.source_messages == [source]
            assert deferred.initial_transcript_messages is None
        finally:
            await migrated.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                "SELECT source_messages, "
                "(SELECT kind FROM cayu_schema_migrations WHERE revision = 62), "
                "(SELECT compatible_from FROM cayu_schema_migrations WHERE revision = 62) "
                "FROM cayu_deferred_interaction_inputs"
            )
            row = await cur.fetchone()
        assert row is not None
        assert row[0] == {
            "source_messages": [source.model_dump(mode="json")],
            "initial_transcript_messages": None,
        }
        assert row[1:] == ("breaking", 62)

    asyncio.run(runner())


def test_revision_fifty_five_migrates_reconciliation_rejection_registry(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.create_task(TaskCreate(task_id="pre-53-task", type="ordinary"))
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP TABLE cayu_task_retry_reconciliation_rejections")
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 55")
            await conn.commit()

        migrated = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            assert await migrated.load_task("pre-53-task") is not None
        finally:
            await migrated.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 55"
            )
            assert await cur.fetchone() == ("breaking", 55)
            await cur.execute("SELECT to_regclass('cayu_task_retry_reconciliation_rejections')")
            assert await cur.fetchone() == ("cayu_task_retry_reconciliation_rejections",)

    asyncio.run(runner())


def test_revision_fifty_five_rejects_missing_reconciliation_rejection_registry(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP TABLE cayu_task_retry_reconciliation_rejections")
            await conn.commit()

        validator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(RuntimeError, match="retry-reconciliation schema"):
                await validator.ensure_schema()
        finally:
            await validator.close()

    asyncio.run(runner())


def test_revision_fifty_nine_rejects_a_populated_verified_work_registry(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "INSERT INTO cayu_work_contracts "
                    "(contract_id, version, fingerprint, contract_json) "
                    "VALUES (%s, %s, %s, %s::jsonb)",
                    ("pre-59-contract", 1, "0" * 64, "{}"),
                )
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 59")
            await conn.commit()

        migrated = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            with pytest.raises(
                schema.SchemaTooOld,
                match="requires an exact result-resolver identity",
            ):
                await migrated.ensure_schema()
        finally:
            await migrated.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT MAX(revision) FROM cayu_schema_migrations")
            assert await cur.fetchone() == (58,)
            await cur.execute("SELECT contract_id FROM cayu_work_contracts")
            assert await cur.fetchone() == ("pre-59-contract",)

    asyncio.run(runner())


def test_postgres_task_store_validation_requires_current_minimum(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 70")
            await conn.commit()

        validator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(
                schema.SchemaTooOld,
                match=rf"requires >= {tasks_postgres._POSTGRES_TASK_MIN_REQUIRED_REVISION}",
            ):
                await validator.ensure_schema()
        finally:
            await validator.close()

    asyncio.run(runner())


def test_revision_forty_nine_rejects_weakened_authority_index(postgres_dsn: str) -> None:
    async def runner() -> None:
        import psycopg
        from psycopg import sql

        await _drop_all(postgres_dsn)
        creator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        await creator.ensure_schema()
        await creator.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("DROP INDEX idx_cayu_completion_claim_current")
            await cur.execute(
                "CREATE INDEX idx_cayu_completion_claim_current "
                "ON cayu_completion_verification_claims(proposal_id)"
            )
            await conn.commit()

        validator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(RuntimeError, match="idx_cayu_completion_claim_current"):
                await validator.ensure_schema()
        finally:
            await validator.close()

        migrator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            with pytest.raises(RuntimeError, match="idx_cayu_completion_claim_current"):
                await migrator.ensure_schema()
        finally:
            await migrator.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("DROP INDEX idx_cayu_completion_claim_current")
            await cur.execute(
                "CREATE UNIQUE INDEX idx_cayu_completion_claim_current "
                "ON cayu_completion_verification_claims(proposal_id) WHERE is_current"
            )
            await cur.execute(
                "SELECT conname FROM pg_catalog.pg_constraint "
                "WHERE conrelid = 'cayu_work_attempts'::regclass "
                "AND contype = 'c' "
                "AND pg_get_constraintdef(oid) LIKE '%request_sha256%'"
            )
            row = await cur.fetchone()
            assert row is not None
            await cur.execute(
                sql.SQL("ALTER TABLE cayu_work_attempts DROP CONSTRAINT {}").format(
                    sql.Identifier(row[0])
                )
            )
            await conn.commit()

        constraint_validator = PostgresTaskStore(
            postgres_dsn,
            schema_mode=SchemaMode.VALIDATE,
        )
        try:
            with pytest.raises(RuntimeError, match="cayu_work_attempts"):
                await constraint_validator.ensure_schema()
        finally:
            await constraint_validator.close()

    asyncio.run(runner())


def test_revision_forty_six_rejects_populated_transcript_database_without_mutation(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
            await creator.create(
                RunRequest(
                    agent_name="recall",
                    session_id="pre-transcript-search",
                    messages=[],
                ),
                identity=_identity(),
            )
            await creator.append_transcript_messages(
                "pre-transcript-search",
                [Message.text("assistant", "visible")],
                interaction_id="old-interaction",
            )
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP INDEX idx_cayu_transcript_messages_narrative_fts")
                await cur.execute("DROP TABLE cayu_transcript_search_configuration")
                await cur.execute(
                    "ALTER TABLE cayu_transcript_messages DROP COLUMN transcript_search_document"
                )
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 46")
            await conn.commit()

        migrator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            with pytest.raises(schema.SchemaTooOld, match="does not backfill"):
                await migrator.ensure_schema()
        finally:
            await migrator.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT MAX(revision) FROM cayu_schema_migrations")
            assert await cur.fetchone() == (45,)
            await cur.execute(
                "SELECT COUNT(*) "
                "FROM cayu_transcript_messages "
                "WHERE session_id = 'pre-transcript-search'"
            )
            assert await cur.fetchone() == (1,)
            await cur.execute("SELECT to_regclass('idx_cayu_transcript_messages_narrative_fts')")
            assert await cur.fetchone() == (None,)
            await cur.execute(
                "SELECT COUNT(*) FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_transcript_messages' "
                "AND column_name = 'transcript_search_document'"
            )
            assert await cur.fetchone() == (0,)

    asyncio.run(runner())


def test_revision_forty_six_migrates_empty_transcript_database(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP INDEX idx_cayu_transcript_messages_narrative_fts")
                await cur.execute("DROP TABLE cayu_transcript_search_configuration")
                await cur.execute(
                    "ALTER TABLE cayu_transcript_messages DROP COLUMN transcript_search_document"
                )
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 46")
            await conn.commit()

        migrator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await migrator.ensure_schema()
        finally:
            await migrator.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                "SELECT data_type, is_nullable, is_generated "
                "FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_transcript_messages' "
                "AND column_name = 'transcript_search_document'"
            )
            assert await cur.fetchone() == ("text", "NO", "NEVER")
            await cur.execute("SELECT to_regclass('idx_cayu_transcript_messages_narrative_fts')")
            assert await cur.fetchone() == ("idx_cayu_transcript_messages_narrative_fts",)
            await cur.execute("SELECT MAX(revision) FROM cayu_schema_migrations")
            assert await cur.fetchone() == (schema.LATEST_REVISION,)
            await cur.execute(
                "SELECT singleton, tokenizer_version FROM cayu_transcript_search_configuration"
            )
            assert await cur.fetchone() == (True, TRANSCRIPT_SEARCH_TOKENIZER_VERSION)

    asyncio.run(runner())


def test_postgres_transcript_tokenizer_identity_mismatch_fails_closed(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "UPDATE cayu_transcript_search_configuration "
                    "SET tokenizer_version = 'incompatible-tokenizer'"
                )
            await conn.commit()

        validator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            with pytest.raises(SchemaError) as excinfo:
                await validator.ensure_schema()
        finally:
            await validator.close()
        message = str(excinfo.value)
        assert message.startswith(
            "Postgres transcript search tokenizer identity conflicts with this runtime. "
        )
        assert "The database records an unrecognized tokenizer identity" in message
        assert "incompatible-tokenizer" not in message

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT tokenizer_version FROM cayu_transcript_search_configuration")
            assert await cur.fetchone() == ("incompatible-tokenizer",)

    asyncio.run(runner())


def test_postgres_workflow_replay_is_fenced_atomic_and_indexed(postgres_dsn: str) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        store = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await store.create(
                RunRequest(
                    agent_name="workflow",
                    session_id="postgres-workflow-replay",
                    messages=[],
                ),
                identity=_identity(),
            )
            await store.append_events(
                "postgres-workflow-replay",
                [
                    Event(
                        id="attempt-1-marker",
                        type="custom.cayu.workflow.attempt",
                        session_id="postgres-workflow-replay",
                        workflow_name="maintenance",
                        payload={"attempt_id": "attempt-1"},
                    ),
                    Event(
                        id="attempt-1-completed",
                        type=EventType.WORKFLOW_STEP_COMPLETED,
                        session_id="postgres-workflow-replay",
                        workflow_name="maintenance",
                        payload={
                            "attempt_id": "attempt-1",
                            "step_id": "step-a",
                            "child_session_id": "child-completed",
                        },
                    ),
                    Event(
                        id="attempt-2-marker",
                        type="custom.cayu.workflow.attempt",
                        session_id="postgres-workflow-replay",
                        workflow_name="maintenance",
                        payload={"attempt_id": "attempt-2"},
                    ),
                ],
            )
            stale_reserved = await store.append_workflow_step_started(
                "postgres-workflow-replay",
                Event(
                    id="stale-reservation",
                    type=EventType.WORKFLOW_STEP_STARTED,
                    session_id="postgres-workflow-replay",
                    workflow_name="maintenance",
                    payload={"attempt_id": "attempt-1", "step_id": "step-a"},
                ),
                workflow_name="maintenance",
                attempt_id="attempt-1",
            )
            current_reserved = await store.append_workflow_step_started(
                "postgres-workflow-replay",
                Event(
                    id="current-reservation",
                    type=EventType.WORKFLOW_STEP_STARTED,
                    session_id="postgres-workflow-replay",
                    workflow_name="maintenance",
                    payload={"attempt_id": "attempt-2", "step_id": "step-a"},
                ),
                workflow_name="maintenance",
                attempt_id="attempt-2",
            )
            assert stale_reserved is False
            assert current_reserved is True

            competitor = PostgresSessionStore(
                postgres_dsn,
                schema_mode=SchemaMode.VALIDATE,
            )
            try:
                concurrent_event = Event(
                    id="concurrent-reservation",
                    type=EventType.WORKFLOW_STEP_STARTED,
                    session_id="postgres-workflow-replay",
                    workflow_name="maintenance",
                    payload={"attempt_id": "attempt-2", "step_id": "step-b"},
                )
                concurrent_outcomes = await asyncio.gather(
                    store.append_workflow_step_started(
                        "postgres-workflow-replay",
                        concurrent_event,
                        workflow_name="maintenance",
                        attempt_id="attempt-2",
                    ),
                    competitor.append_workflow_step_started(
                        "postgres-workflow-replay",
                        concurrent_event,
                        workflow_name="maintenance",
                        attempt_id="attempt-2",
                    ),
                )
                assert sorted(concurrent_outcomes) == [False, True]
            finally:
                await competitor.close()

            fenced_query = EventQuery(
                session_id="postgres-workflow-replay",
                workflow_name="maintenance",
                workflow_step_id="step-a",
                workflow_attempt_fenced=True,
                event_type=EventType.WORKFLOW_STEP_STARTED,
                order_by=EventOrder.SEQUENCE_DESC,
                limit=1,
            )
            records = await store.query_events(fenced_query)
            assert [record.event.id for record in records] == ["current-reservation"]

            plan = session_store_sql.build_event_query_sql(
                fenced_query,
                dialect=postgres_queries.SQL_DIALECT,
            )
            exact_query = fenced_query.model_copy(
                update={
                    "workflow_attempt_id": "attempt-2",
                    "workflow_attempt_fenced": False,
                }
            )
            exact_plan = session_store_sql.build_event_query_sql(
                exact_query,
                dialect=postgres_queries.SQL_DIALECT,
            )
            async with (
                await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
                conn.cursor() as cur,
            ):
                await cur.execute("SET enable_seqscan = off")
                await cur.execute(
                    f"""
                    EXPLAIN (FORMAT JSON)
                    SELECT cayu_events.sequence, cayu_events.event
                    FROM cayu_events
                    JOIN cayu_sessions ON cayu_sessions.id = cayu_events.session_id
                    {plan.where_sql}
                    ORDER BY cayu_events.sequence {plan.order_direction}
                    LIMIT %s
                    """,
                    (*plan.params, fenced_query.limit),
                )
                fenced_explain = json.dumps((await cur.fetchone())[0])
                await cur.execute(
                    f"""
                    EXPLAIN (FORMAT JSON)
                    SELECT cayu_events.sequence, cayu_events.event
                    FROM cayu_events
                    JOIN cayu_sessions ON cayu_sessions.id = cayu_events.session_id
                    {exact_plan.where_sql}
                    ORDER BY cayu_events.sequence {exact_plan.order_direction}
                    LIMIT %s
                    """,
                    (*exact_plan.params, exact_query.limit),
                )
                exact_explain = json.dumps((await cur.fetchone())[0])
            assert "idx_cayu_events_workflow_step_replay" in fenced_explain
            assert "idx_cayu_events_workflow_attempt_marker" in fenced_explain
            assert "idx_cayu_events_workflow_step_attempt" in exact_explain
        finally:
            await store.close()

    asyncio.run(runner())


def _request(agent_name: str) -> RunRequest:
    return RunRequest(agent_name=agent_name, messages=[Message.text("user", "hi")])


def _identity() -> SessionIdentity:
    return SessionIdentity(provider_name="fake", model="fake-model")


def _expected_revisions() -> list[tuple[int, str, int]]:
    return [(rev.revision, str(rev.kind), rev.compatible_from) for rev in schema.REVISIONS]


async def _drop_all(dsn: str) -> None:
    """Drop every Cayu table in the database, whichever revision created it.

    The catalog decides, not a list of names kept here: a table the list missed
    would outlive the reset without the foreign keys that dropping its parent
    with CASCADE removed, and CREATE would keep that weaker table. A test would
    then start from another schema after an earlier test than it does alone.
    """
    import psycopg
    from psycopg import sql

    async with await psycopg.AsyncConnection.connect(dsn) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT tablename FROM pg_tables "
                "WHERE schemaname = current_schema() AND tablename LIKE 'cayu\\_%' ESCAPE '\\'"
            )
            for (table,) in await cur.fetchall():
                await cur.execute(
                    sql.SQL("DROP TABLE IF EXISTS {} CASCADE").format(sql.Identifier(table))
                )
        await conn.commit()


def test_reset_leaves_no_table_behind(postgres_dsn: str) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()
        await _drop_all(postgres_dsn)

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = current_schema() "
                "ORDER BY tablename"
            )
            # Any table at all: one outside the reset's name pattern has to fail here.
            assert [name for (name,) in await cur.fetchall()] == []

    asyncio.run(runner())


# The tables that revisions after 42 hang on cayu_knowledge_revisions by foreign key.
_LATER_KNOWLEDGE_REVISION_TABLES = (
    "cayu_knowledge_relation_publication_receipts",
    "cayu_knowledge_relations",
    "cayu_knowledge_revision_validity",
    "cayu_knowledge_contradicting_evidence",
    "cayu_knowledge_erasures",
    "cayu_knowledge_maintenance_erasures",
    "cayu_knowledge_confirmations",
    "cayu_knowledge_check_renewals",
)


async def _drop_later_knowledge_revision_tables(cur) -> None:
    """Finish a rewind below revision 42 of a schema created at the latest revision.

    Revision 42 rebuilds cayu_knowledge_revisions with a plain DROP TABLE. No
    database that old holds the tables later revisions reference it from, so a
    hand-made rewind has to remove them, or PostgreSQL refuses the drop.
    """
    for table in _LATER_KNOWLEDGE_REVISION_TABLES:
        await cur.execute(f"DROP TABLE {table}")


async def _recorded_revisions(dsn: str) -> list[tuple[int, str, int]]:
    import psycopg

    async with await psycopg.AsyncConnection.connect(dsn) as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT revision, kind, compatible_from FROM cayu_schema_migrations "
            "ORDER BY revision ASC"
        )
        return [tuple(row) for row in await cur.fetchall()]


def test_cli_migrate_rejects_foreign_progress_after_preflight(
    postgres_dsn: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    latest_breaking = max(
        revision.revision
        for revision in schema.REVISIONS
        if revision.kind is schema.RevisionKind.BREAKING
    )

    async def prepare() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()
        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            await conn.execute(
                "DELETE FROM cayu_schema_migrations WHERE revision >= %s",
                (latest_breaking,),
            )
            await conn.commit()

    asyncio.run(prepare())
    real_asyncio_run = asyncio.run
    run_calls = 0

    def interleave_after_preflight(coroutine):
        nonlocal run_calls
        run_calls += 1
        result = real_asyncio_run(coroutine)
        if run_calls != 2:
            return result

        input_state, _planned, _input_empty = result

        async def advance_with_foreign_operation() -> None:
            foreign = PostgresSessionStore(
                postgres_dsn,
                schema_mode=SchemaMode.MIGRATE,
                migration_expected_input_state=input_state,
                migration_operation_sha256="b" * 64,
            )
            try:
                await foreign.ensure_schema()
            finally:
                await foreign.close()

        real_asyncio_run(advance_with_foreign_operation())
        return result

    monkeypatch.setattr(storage_cli.asyncio, "run", interleave_after_preflight)
    assert (
        main(
            [
                "storage",
                "migrate",
                "--postgres",
                postgres_dsn,
                "--waive-backup",
                "--acknowledge-breaking",
                str(latest_breaking),
            ]
        )
        == 1
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"]["code"] == "STORAGE_COMMAND_FAILED"
    assert "progress belongs to another migration operation" in payload["error"]["message"]
    assert "migration_receipt" not in payload


def test_cli_migrate_and_status_bring_a_new_database_to_head(
    _postgres_server_dsn: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Every schema check runs on the server under test, so a head schema must pass
    # them all, including PostgreSQL 18, which lists NOT NULL constraints in
    # pg_constraint.
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    database = f"cayu_test_{uuid4().hex}"
    with psycopg.connect(_postgres_server_dsn, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))
    try:
        dsn = make_conninfo(_postgres_server_dsn, dbname=database)
        assert main(["storage", "migrate", "--postgres", dsn]) == 0
        migrated = json.loads(capsys.readouterr().out)
        assert migrated["up_to_date"] is True
        assert main(["storage", "status", "--postgres", dsn]) == 0
        status = json.loads(capsys.readouterr().out)
    finally:
        with psycopg.connect(_postgres_server_dsn, autocommit=True) as connection:
            connection.execute(
                sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(database))
            )
    assert status["up_to_date"] is True
    assert status["database"]["revision"] == status["application"]["latest_revision"]
    assert status["database"]["revision"] == schema.REVISIONS[-1].revision


@pytest.mark.parametrize("encoding", ["SQL_ASCII", "LATIN1"])
def test_non_utf8_postgres_database_is_refused_without_creating_cayu_tables(
    _postgres_server_dsn: str,
    capsys: pytest.CaptureFixture[str],
    encoding: str,
) -> None:
    expected_message = (
        f"This database's encoding is {encoding}; Cayu needs UTF8. "
        "Create it with `createdb -E UTF8 -T template0 NAME`."
    )

    async def cayu_relations(dsn: str) -> list[object]:
        import psycopg

        async with await psycopg.AsyncConnection.connect(dsn) as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT c.relname "
                "FROM pg_catalog.pg_class AS c "
                "JOIN pg_catalog.pg_namespace AS n ON n.oid = c.relnamespace "
                "WHERE n.nspname = current_schema() AND c.relname LIKE %s",
                ("cayu\\_%",),
            )
            return [row[0] for row in await cur.fetchall()]

    with contextlib.contextmanager(_disposable_postgres_database)(
        _postgres_server_dsn, encoding=encoding
    ) as dsn:
        assert main(["storage", "migrate", "--postgres", dsn]) == 1
        assert json.loads(capsys.readouterr().out)["error"]["message"] == expected_message
        assert asyncio.run(cayu_relations(dsn)) == []

        assert main(["storage", "status", "--postgres", dsn]) == 1
        assert json.loads(capsys.readouterr().out)["error"]["message"] == expected_message
        assert asyncio.run(cayu_relations(dsn)) == []

        async def check_store_mode(mode: SchemaMode) -> None:
            store = PostgresSessionStore(dsn, schema_mode=mode)
            try:
                with pytest.raises(schema.UnsupportedDatabaseEncoding) as exc_info:
                    await store.ensure_schema()
                assert isinstance(exc_info.value, SchemaError)
                assert str(exc_info.value) == expected_message
            finally:
                await store.close()
            assert await cayu_relations(dsn) == []

        for mode in (SchemaMode.VALIDATE, SchemaMode.CREATE, SchemaMode.MIGRATE):
            asyncio.run(check_store_mode(mode))

        async def check_autocommit_caller_pool_create() -> None:
            from psycopg_pool import AsyncConnectionPool

            pool = AsyncConnectionPool(
                dsn,
                min_size=1,
                max_size=2,
                open=False,
                kwargs={"autocommit": True},
            )
            await pool.open()
            try:
                store = PostgresSessionStore(pool=pool, schema_mode=SchemaMode.CREATE)
                try:
                    with pytest.raises(schema.UnsupportedDatabaseEncoding) as exc_info:
                        await store.ensure_schema()
                    assert isinstance(exc_info.value, SchemaError)
                    assert str(exc_info.value) == expected_message
                finally:
                    await store.close()
            finally:
                await pool.close()
            assert await cayu_relations(dsn) == []

        asyncio.run(check_autocommit_caller_pool_create())


def test_cli_migrate_records_postgres_operation_identity(
    postgres_dsn: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def prepare() -> None:
        await _drop_all(postgres_dsn)

    asyncio.run(prepare())
    assert (
        main(
            [
                "storage",
                "migrate",
                "--postgres",
                postgres_dsn,
                "--waive-backup",
            ]
        )
        == 0
    )
    receipt = json.loads(capsys.readouterr().out)["migration_receipt"]
    operation_sha256 = receipt["runtime"]["operation_sha256"]

    async def recorded_checksums() -> tuple[str | None, ...]:
        import psycopg

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            rows = await (
                await conn.execute("SELECT checksum FROM cayu_schema_migrations ORDER BY revision")
            ).fetchall()
            return tuple(row[0] for row in rows)

    assert len(operation_sha256) == 64
    assert receipt["input_revision"] == schema.UNINITIALIZED
    assert receipt["migration_steps"] == [revision.revision for revision in schema.REVISIONS]
    assert asyncio.run(recorded_checksums()) == (operation_sha256,) * len(schema.REVISIONS)


def test_cli_migrate_recovers_postgres_receipt_after_delivery_failure(
    postgres_dsn: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def prepare() -> None:
        await _drop_all(postgres_dsn)

    asyncio.run(prepare())
    original_render = storage_cli._render_migration

    def fail_delivery(*_args, **_kwargs) -> None:
        raise OSError("injected Postgres receipt delivery failure")

    monkeypatch.setattr(storage_cli, "_render_migration", fail_delivery)
    arguments = [
        "storage",
        "migrate",
        "--postgres",
        postgres_dsn,
        "--waive-backup",
    ]
    assert main(arguments) == 1
    error = json.loads(capsys.readouterr().out)["error"]
    assert "injected Postgres receipt delivery failure" in error["message"]

    async def pending_receipt() -> tuple[int, int, dict[str, object]]:
        import psycopg

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            state = await postgres_base.read_schema_state(conn.cursor())
            row = await (
                await conn.execute(
                    "SELECT operation_sha256, receipt_json "
                    "FROM cayu_schema_migration_receipts WHERE singleton = TRUE"
                )
            ).fetchone()
            assert row is not None
            return state.revision, state.compatible_from, dict(row[1])

    revision, compatible_from, persisted = asyncio.run(pending_receipt())
    assert revision == schema.LATEST_REVISION
    assert compatible_from == schema.revision(schema.LATEST_REVISION).compatible_from
    assert persisted["input_revision"] == schema.UNINITIALIZED

    monkeypatch.setattr(storage_cli, "_render_migration", original_render)
    assert main(arguments) == 0
    recovered = json.loads(capsys.readouterr().out)["migration_receipt"]
    assert recovered["receipt_sha256"] == persisted["receipt_sha256"]
    assert recovered["migration_steps"] == [revision.revision for revision in schema.REVISIONS]

    async def receipt_count() -> int:
        import psycopg

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            row = await (
                await conn.execute("SELECT COUNT(*) FROM cayu_schema_migration_receipts")
            ).fetchone()
            assert row is not None
            return int(row[0])

    assert asyncio.run(receipt_count()) == 0


def test_cli_migrate_invalid_output_fails_before_postgres_schema_write(
    postgres_dsn: str,
    tmp_path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def prepare() -> None:
        await _drop_all(postgres_dsn)

    asyncio.run(prepare())
    assert (
        main(
            [
                "storage",
                "migrate",
                "--postgres",
                postgres_dsn,
                "--waive-backup",
                "--output",
                str(tmp_path / "missing" / "receipt.json"),
            ]
        )
        == 1
    )
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "STORAGE_COMMAND_FAILED"

    async def schema_objects() -> tuple[int, object, object]:
        import psycopg

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            state = await postgres_base.read_schema_state(cur)
            await cur.execute(
                "SELECT to_regclass('cayu_schema_migrations'), "
                "to_regclass('cayu_schema_migration_receipts')"
            )
            row = await cur.fetchone()
            assert row is not None
            return state.revision, row[0], row[1]

    assert asyncio.run(schema_objects()) == (schema.UNINITIALIZED, None, None)


def test_validate_mode_fails_fast_on_uninitialized(postgres_dsn: str) -> None:
    async def runner() -> None:
        await _drop_all(postgres_dsn)
        store = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(schema.SchemaUninitialized):
                await store.create(_request("a"), identity=_identity())
        finally:
            await store.close()

    asyncio.run(runner())


def test_create_mode_initializes_and_records_baseline(postgres_dsn: str) -> None:
    async def runner() -> None:
        await _drop_all(postgres_dsn)
        store = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            session = await store.create(_request("a"), identity=_identity())
            assert session.id
        finally:
            await store.close()
        # A new database is initialized through every known revision.
        assert await _recorded_revisions(postgres_dsn) == _expected_revisions()

    asyncio.run(runner())


def test_revision_52_rejects_a_conflicting_targeted_grant_index(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP INDEX idx_cayu_targeted_tool_grants_interaction")
                await cur.execute(
                    "CREATE INDEX idx_cayu_targeted_tool_grants_interaction "
                    "ON cayu_targeted_tool_grants(grant_id)"
                )
            await conn.commit()

        validator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(RuntimeError, match="targeted-grant durability contract"):
                await validator.ensure_schema()
        finally:
            await validator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 52")
            await conn.commit()

        migrator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            with pytest.raises(RuntimeError, match="targeted-grant durability contract"):
                await migrator.ensure_schema()
        finally:
            await migrator.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT COUNT(*) FROM cayu_schema_migrations WHERE revision = 52")
            assert await cur.fetchone() == (0,)

    asyncio.run(runner())


def test_revision_52_rejects_a_populated_pre_grant_session_store(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.create(
                RunRequest(agent_name="assistant", session_id="existing", messages=[]),
                identity=_identity(),
            )
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP TABLE cayu_targeted_tool_grant_uses")
                await cur.execute("DROP TABLE cayu_targeted_tool_grants")
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 52")
            await conn.commit()

        migrator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            with pytest.raises(schema.SchemaTooOld, match="clean prerelease break"):
                await migrator.ensure_schema()
        finally:
            await migrator.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT MAX(revision) FROM cayu_schema_migrations")
            assert await cur.fetchone() == (51,)
            await cur.execute("SELECT id FROM cayu_sessions")
            assert await cur.fetchall() == [("existing",)]
            await cur.execute(
                "SELECT to_regclass('cayu_targeted_tool_grants'), "
                "to_regclass('cayu_targeted_tool_grant_uses')"
            )
            assert await cur.fetchone() == (None, None)

    asyncio.run(runner())


def test_revision_52_requires_the_targeted_use_lookup_index(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP INDEX idx_cayu_targeted_tool_grant_uses_grant")
            await conn.commit()

        validator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(RuntimeError, match="targeted-grant durability contract"):
                await validator.ensure_schema()
        finally:
            await validator.close()

    asyncio.run(runner())


def test_recorded_revision_52_requires_both_targeted_grant_tables(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP TABLE cayu_targeted_tool_grant_uses")
            await conn.commit()

        validator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(RuntimeError, match="targeted-grant durability contract"):
                await validator.ensure_schema()
        finally:
            await validator.close()

    asyncio.run(runner())


async def _create_then_rewind_agent_snapshot_revision(postgres_dsn: str) -> None:
    """Leave a database recorded at revision 119, before the snapshot tables."""

    import psycopg

    from cayu.storage._agent_snapshot_schema import AGENT_SNAPSHOT_TABLES

    await _drop_all(postgres_dsn)
    creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
    try:
        await creator.ensure_schema()
    finally:
        await creator.close()
    async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
        await conn.execute("DROP TABLE " + ", ".join(AGENT_SNAPSHOT_TABLES))
        await conn.execute("DROP TABLE cayu_retired_task_sessions")
        await conn.execute("ALTER TABLE cayu_tasks DROP COLUMN restartable")
        await conn.execute("ALTER TABLE cayu_tasks DROP COLUMN restart_count")
        await conn.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 120")
        await conn.commit()


def test_revision_120_adds_agent_snapshot_tables_without_raising_the_floor(
    postgres_dsn: str,
) -> None:
    from cayu.storage import PostgresAgentSnapshotStore

    assert schema.revision(120).kind is schema.RevisionKind.ADDITIVE
    assert schema.revision(120).compatible_from == schema.revision(119).compatible_from

    async def runner() -> None:
        await _create_then_rewind_agent_snapshot_revision(postgres_dsn)
        # Session stores need revision 129 for transcript message sizes.
        session_store = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(schema.SchemaTooOld, match="cayu storage migrate"):
                await session_store.ensure_schema()
        finally:
            await session_store.close()
        snapshot_store = PostgresAgentSnapshotStore(postgres_dsn)
        try:
            with pytest.raises(schema.SchemaTooOld, match="cayu storage migrate"):
                await snapshot_store.ensure_schema()
        finally:
            await snapshot_store.close()

        migrator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await migrator.ensure_schema()
        finally:
            await migrator.close()
        assert await _recorded_revisions(postgres_dsn) == _expected_revisions()
        snapshot_store = PostgresAgentSnapshotStore(postgres_dsn)
        try:
            await snapshot_store.ensure_schema()
            assert await snapshot_store.retention_held_identifiers() == frozenset()
        finally:
            await snapshot_store.close()

    asyncio.run(runner())


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("DROP TABLE cayu_agent_snapshot_gc_receipts", "gc_receipts is missing"),
        (
            "ALTER TABLE cayu_agent_snapshot_nodes ALTER COLUMN document TYPE JSONB "
            "USING document::jsonb",
            "nodes is missing or conflicting",
        ),
        (
            "ALTER TABLE cayu_agent_snapshot_gc_plans DROP CONSTRAINT "
            "cayu_agent_snapshot_gc_plans_plan_id_key",
            "identity constraints",
        ),
        (
            "ALTER TABLE cayu_agent_snapshot_pins DROP CONSTRAINT "
            "cayu_agent_snapshot_pins_released_check",
            "release flags",
        ),
        ("DROP INDEX cayu_agent_snapshot_root_nodes_by_node", "root_nodes_by_node"),
    ],
)
def test_recorded_revision_120_rejects_missing_or_conflicting_snapshot_schema(
    postgres_dsn: str, damage: str, message: str
) -> None:
    from cayu.storage import PostgresAgentSnapshotStore

    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresAgentSnapshotStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()
        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            await conn.execute(damage)
            await conn.commit()
        for store_type in (PostgresAgentSnapshotStore, PostgresSessionStore):
            validator = store_type(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
            try:
                with pytest.raises(schema.SchemaError, match=message):
                    await validator.ensure_schema()
            finally:
                await validator.close()

    asyncio.run(runner())


def test_memory_evidence_schema_validation_fails_closed(postgres_dsn: str) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP INDEX idx_cayu_context_exposures_interaction_step_page")
                await cur.execute(
                    """
                    CREATE INDEX idx_cayu_context_exposures_interaction_step_page
                    ON cayu_context_exposures(
                        session_id, interaction_id, model_step_id, created_at, exposure_id
                    )
                    WHERE state = 'planned'
                    """
                )
            await conn.commit()

        validator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(RuntimeError, match="revision-51 memory evidence contract"):
                await validator.ensure_schema()
        finally:
            await validator.close()

    asyncio.run(runner())


@pytest.mark.parametrize(
    "unique_index_ddl",
    (
        "CREATE UNIQUE INDEX unexpected_memory_receipt_session_unique "
        "ON cayu_recall_receipts(session_id)",
        "CREATE UNIQUE INDEX unexpected_memory_exposure_session_unique "
        "ON cayu_context_exposures(session_id)",
        "CREATE UNIQUE INDEX unexpected_memory_item_receipt_unique "
        "ON cayu_recall_item_exposures(receipt_id)",
    ),
)
def test_memory_evidence_schema_rejects_standalone_unique_indexes(
    postgres_dsn: str,
    unique_index_ddl: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute(unique_index_ddl)
            await conn.commit()

        validator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(RuntimeError, match="revision-51 memory evidence contract"):
                await validator.ensure_schema()
        finally:
            await validator.close()

    asyncio.run(runner())


def test_create_mode_rolls_back_schema_when_transactional_index_creation_fails(
    postgres_dsn: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        availability_index = postgres_schema_history._CONCURRENT_INDEX_MIGRATIONS[34][0]
        broken_index = replace(
            availability_index,
            create_statement=(
                "CREATE INDEX CONCURRENTLY idx_cayu_tasks_claim_availability "
                "ON cayu_tasks(column_that_does_not_exist)"
            ),
        )
        monkeypatch.setitem(
            postgres_schema_history._CONCURRENT_INDEX_MIGRATIONS,
            34,
            (broken_index,),
        )

        store = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            with pytest.raises(psycopg.errors.UndefinedColumn):
                await store.ensure_schema()
        finally:
            await store.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                "SELECT to_regclass('cayu_schema_migrations'), to_regclass('cayu_tasks')"
            )
            assert await cur.fetchone() == (None, None)

    asyncio.run(runner())


def test_validate_mode_succeeds_after_create(postgres_dsn: str) -> None:
    async def runner() -> None:
        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.create(_request("a"), identity=_identity())
        finally:
            await creator.close()
        # A second process that only validates now starts cleanly.
        validator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            session = await validator.create(_request("b"), identity=_identity())
            assert session.id
        finally:
            await validator.close()

    asyncio.run(runner())


def test_revision_twenty_six_rejects_populated_session_database(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            session = await creator.create(
                RunRequest(
                    agent_name="assistant",
                    session_id="sess_transcript_order_migration",
                    messages=[],
                ),
                identity=_identity(),
            )
            await creator.append_transcript_messages(
                session.id,
                [Message.text("user", "first")],
                interaction_id="interaction-one",
            )
            await creator.append_transcript_messages(
                session.id,
                [Message.text("user", "other")],
                interaction_id="interaction-two",
            )
            await creator.append_transcript_messages(
                session.id,
                [Message.text("assistant", "second")],
                interaction_id="interaction-one",
            )
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "DROP TRIGGER cayu_assign_transcript_order ON cayu_transcript_messages"
                )
                await cur.execute("DROP FUNCTION cayu_assign_transcript_order()")
                await cur.execute("ALTER TABLE cayu_transcript_messages DROP COLUMN session_order")
                await cur.execute("ALTER TABLE cayu_sessions DROP COLUMN transcript_seq")
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 26")
            await conn.commit()

        migrator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            with pytest.raises(
                schema.SchemaTooOld,
                match="clean prerelease break",
            ):
                await migrator.ensure_schema()
        finally:
            await migrator.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                "SELECT COUNT(*) FROM cayu_transcript_messages WHERE session_id = %s",
                ("sess_transcript_order_migration",),
            )
            assert (await cur.fetchone())[0] == 3
            await cur.execute("SELECT MAX(revision) FROM cayu_schema_migrations")
            assert (await cur.fetchone())[0] == 25
            await cur.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'cayu_transcript_messages' "
                "AND column_name = 'session_order'"
            )
            assert await cur.fetchone() is None

    asyncio.run(runner())


def test_revision_thirty_six_rejects_populated_session_database(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.create(
                RunRequest(
                    agent_name="assistant",
                    session_id="sess_invocation_migration",
                    messages=[],
                ),
                identity=_identity(),
            )
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 36")
                await cur.execute("ALTER TABLE cayu_sessions DROP COLUMN invocation")
            await conn.commit()

        migrator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            with pytest.raises(
                schema.SchemaTooOld,
                match="requires invocation provenance for every session",
            ):
                await migrator.ensure_schema()
        finally:
            await migrator.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT MAX(revision) FROM cayu_schema_migrations")
            assert await cur.fetchone() == (35,)
            await cur.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_sessions' AND column_name = 'invocation'"
            )
            assert await cur.fetchone() is None

    asyncio.run(runner())


def test_revision_thirty_nine_rejects_populated_task_database(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.create_task(TaskCreate(task_id="existing", type="work"))
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 39")
            await conn.commit()

        migrator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            with pytest.raises(
                schema.SchemaTooOld,
                match="requires invocation provenance for every task",
            ):
                await migrator.ensure_schema()
        finally:
            await migrator.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT MAX(revision) FROM cayu_schema_migrations")
            assert await cur.fetchone() == (38,)

    asyncio.run(runner())


def test_revision_forty_one_rejects_populated_knowledge_receipt_database(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        revisions = schema.REVISIONS
        schema.REVISIONS = tuple(revision for revision in revisions if revision.revision <= 40)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()
            schema.REVISIONS = revisions

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO cayu_knowledge_publication_receipts (
                        operation_id,
                        entry_id,
                        request_sha256,
                        entry_created_at,
                        entry_updated_at,
                        committed_at
                    ) VALUES (
                        'op_existing',
                        'entry_existing',
                        repeat('a', 64),
                        NOW(),
                        NOW(),
                        NOW()
                    )
                    """
                )
            await conn.commit()

        migrator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            with pytest.raises(
                schema.SchemaTooOld,
                match="cannot infer one for existing receipts",
            ):
                await migrator.ensure_schema()
        finally:
            await migrator.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT MAX(revision) FROM cayu_schema_migrations")
            assert await cur.fetchone() == (40,)
            await cur.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_knowledge_publication_receipts' "
                "AND column_name = 'access_snapshot'"
            )
            assert await cur.fetchone() is None

    asyncio.run(runner())


@pytest.mark.parametrize(
    ("column_ddl", "expected_shape"),
    [
        (
            "ALTER TABLE cayu_sessions ADD COLUMN invocation TEXT",
            ("text", "YES", "NEVER"),
        ),
        (
            "ALTER TABLE cayu_sessions ADD COLUMN invocation JSONB "
            "GENERATED ALWAYS AS ('{}'::jsonb) STORED NOT NULL",
            ("jsonb", "NO", "ALWAYS"),
        ),
    ],
    ids=["wrong-type", "generated-lookalike"],
)
def test_revision_thirty_six_rejects_conflicting_invocation_column_before_recording(
    postgres_dsn: str,
    column_ddl: str,
    expected_shape: tuple[str, str, str],
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 36")
                await cur.execute("ALTER TABLE cayu_sessions DROP COLUMN invocation")
                await cur.execute(column_ddl)
            await conn.commit()

        migrator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            with pytest.raises(RuntimeError, match="invocation-provenance contract"):
                await migrator.ensure_schema()
        finally:
            await migrator.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT MAX(revision) FROM cayu_schema_migrations")
            assert await cur.fetchone() == (35,)
            await cur.execute(
                "SELECT data_type, is_nullable, is_generated "
                "FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_sessions' AND column_name = 'invocation'"
            )
            assert await cur.fetchone() == expected_shape

    asyncio.run(runner())


def test_migrate_mode_rejects_recorded_revision_thirty_six_with_bad_column(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("ALTER TABLE cayu_sessions ALTER COLUMN invocation DROP NOT NULL")
            await conn.commit()

        migrator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            with pytest.raises(RuntimeError, match="invocation-provenance contract"):
                await migrator.ensure_schema()
        finally:
            await migrator.close()

        assert await _recorded_revisions(postgres_dsn) == _expected_revisions()

    asyncio.run(runner())


def test_task_store_rejects_recorded_revision_thirty_eight_without_receipt_table(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP TABLE cayu_task_terminalization_receipts")
            await conn.commit()

        validator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(RuntimeError, match="terminalization receipt table"):
                await validator.ensure_schema()
        finally:
            await validator.close()

        assert await _recorded_revisions(postgres_dsn) == _expected_revisions()

    asyncio.run(runner())


@pytest.mark.parametrize("schema_mode", [SchemaMode.VALIDATE, SchemaMode.MIGRATE])
def test_task_store_rejects_recorded_revision_seventy_without_handoff_table(
    postgres_dsn: str,
    schema_mode: SchemaMode,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP TABLE cayu_task_interrupted_handoff_receipts")
            await conn.commit()

        validator = PostgresTaskStore(postgres_dsn, schema_mode=schema_mode)
        try:
            with pytest.raises(RuntimeError, match="interrupted-task handoff receipt table"):
                await validator.ensure_schema()
        finally:
            await validator.close()

        assert await _recorded_revisions(postgres_dsn) == _expected_revisions()

    asyncio.run(runner())


def test_task_store_validate_rejects_pre_handoff_generation_schema(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP INDEX idx_cayu_tasks_interrupted_handoff_continuation")
                await cur.execute("DROP INDEX idx_cayu_tasks_interrupted_handoff_generation")
                await cur.execute("DROP TABLE cayu_task_interrupted_continuation_claims")
                await cur.execute("ALTER TABLE cayu_tasks DROP COLUMN interrupted_handoff_id")
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 76")
            await conn.commit()

        validator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(
                schema.SchemaTooOld,
                match=rf"requires >= {tasks_postgres._POSTGRES_TASK_MIN_REQUIRED_REVISION}",
            ):
                await validator.ensure_schema()
        finally:
            await validator.close()

    asyncio.run(runner())


def test_task_store_rejects_missing_continuation_claim_registry(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP TABLE cayu_task_interrupted_continuation_claims")
            await conn.commit()

        validator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(RuntimeError, match="continuation-claim generation registry"):
                await validator.ensure_schema()
        finally:
            await validator.close()

    asyncio.run(runner())


def test_revision_seventy_six_backfills_live_handoff_authority(
    postgres_dsn: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(postgres_base, "_INTERRUPTED_HANDOFF_MIGRATION_BATCH_SIZE", 1)

    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()

            async def release(task_id: str, task_type: str, session_id: str):
                await creator.create_task(TaskCreate(task_id=task_id, type=task_type))
                worker_id = f"prior-{task_id}"
                claimed = await creator.claim_task(worker_id, TaskQuery(type=task_type))
                assert claimed is not None
                attached = await creator.attach_task(
                    task_id,
                    session_id=session_id,
                    session_invocation=await task_backed_session_invocation(
                        creator,
                        task_id,
                        session_id,
                    ),
                    worker_id=worker_id,
                    lease_expires_at=claimed.lease_expires_at,
                )
                request = interrupted_task_handoff_request(attached, session_run_epoch=1)
                await creator.release_interrupted_task_worker(request)
                return request

            live = await release("migrated-live", "migration-live", "migrated-live-session")
            historical = await release(
                "migrated-history",
                "migration-history",
                "migrated-history-session",
            )
            history_owner = (
                await creator.claim_interrupted_task_continuation(
                    "history-owner",
                    TaskQuery(type="migration-history"),
                    handoff_id=str(uuid4()),
                )
            ).task
            assert history_owner is not None
            current = interrupted_task_handoff_request(history_owner, session_run_epoch=2)
            await creator.release_interrupted_task_worker(current)
            terminal = await release(
                "migrated-terminal",
                "migration-terminal",
                "migrated-terminal-session",
            )
            terminal_owner = (
                await creator.claim_interrupted_task_continuation(
                    "terminal-owner",
                    TaskQuery(type="migration-terminal"),
                    handoff_id=str(uuid4()),
                )
            ).task
            assert terminal_owner is not None
            await creator.terminalize_task(
                TaskTerminalizationRequest(
                    task_id=terminal_owner.id,
                    worker_id="terminal-owner",
                    handoff_id=terminal_owner.interrupted_handoff_id,
                    kind=TaskTerminalKind.COMPLETED,
                    result={"outcome": "done"},
                    idempotency_key="migration-terminal-complete",
                )
            )
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "UPDATE cayu_task_interrupted_handoff_receipts "
                    "SET task_json = task_json - 'interrupted_handoff_id'"
                )
                await cur.execute("DROP INDEX idx_cayu_tasks_interrupted_handoff_continuation")
                await cur.execute("DROP INDEX idx_cayu_tasks_interrupted_handoff_generation")
                await cur.execute("DROP TABLE cayu_task_interrupted_continuation_claims")
                await cur.execute("ALTER TABLE cayu_tasks DROP COLUMN interrupted_handoff_id")
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 76")
            await conn.commit()

        migrator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await migrator.ensure_schema()
            task = await migrator.load_task(live.task_id)
            assert task is not None
            assert task.interrupted_handoff_id == live.handoff_id
            for request in (live, historical, current, terminal):
                receipt = await migrator.load_interrupted_task_handoff_receipt(
                    request.task_id,
                    request.handoff_id,
                )
                assert receipt is not None
                assert receipt.task.interrupted_handoff_id == request.handoff_id
            historical_task = await migrator.load_task(historical.task_id)
            assert historical_task is not None
            assert historical_task.interrupted_handoff_id == current.handoff_id
            terminal_task = await migrator.load_task(terminal.task_id)
            assert terminal_task is not None
            assert terminal_task.status is TaskStatus.COMPLETED
            assert terminal_task.interrupted_handoff_id is None
            owner = (
                await migrator.claim_interrupted_task_continuation(
                    "migration-owner",
                    TaskQuery(type="migration-live"),
                    handoff_id=str(uuid4()),
                )
            ).task
            assert owner is not None
            assert owner.worker_id == "migration-owner"
            assert owner.interrupted_handoff_id not in {None, live.handoff_id}
        finally:
            await migrator.close()

    asyncio.run(runner())


def test_revision_thirty_eight_rejects_receipt_table_without_primary_key_before_recording(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 38")
                await cur.execute("DROP TABLE cayu_task_terminalization_receipts")
                await cur.execute("ALTER TABLE cayu_tasks DROP COLUMN invocation")
                await cur.execute(
                    """
                    CREATE TABLE cayu_task_terminalization_receipts (
                        task_id TEXT NOT NULL,
                        idempotency_key TEXT NOT NULL,
                        request_sha256 TEXT NOT NULL,
                        worker_id TEXT NOT NULL,
                        terminal_kind TEXT NOT NULL,
                        task_json JSONB NOT NULL,
                        committed_at TIMESTAMPTZ NOT NULL
                    )
                    """
                )
            await conn.commit()

        migrator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            with pytest.raises(RuntimeError, match="terminalization receipt table"):
                await migrator.ensure_schema()
        finally:
            await migrator.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT MAX(revision) FROM cayu_schema_migrations")
            assert await cur.fetchone() == (37,)

    asyncio.run(runner())


def test_latest_migrates_queue_and_event_side_effect_handoff(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 19")
                await _drop_later_knowledge_revision_tables(cur)
                await cur.execute("DROP TABLE cayu_mcp_manifest_baselines")
                await cur.execute("DROP TABLE cayu_persisted_event_side_effects")
                await cur.execute("DROP TABLE cayu_session_message_queue")
                await cur.execute("DROP INDEX idx_cayu_sessions_parent_created_id")
                await cur.execute("DROP INDEX idx_cayu_tasks_session_created_id")
                await cur.execute("DROP INDEX idx_cayu_tasks_parent_created_id")
                await cur.execute("ALTER TABLE cayu_sessions DROP COLUMN invocation")
            await conn.commit()

        validator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(
                schema.SchemaTooOld,
                match=rf"requires >= {postgres_storage._POSTGRES_SESSION_MIN_REQUIRED_REVISION}",
            ):
                await validator.ensure_schema()
        finally:
            await validator.close()

        task_validator = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(
                schema.SchemaTooOld,
                match=rf"requires >= {tasks_postgres._POSTGRES_TASK_MIN_REQUIRED_REVISION}",
            ):
                await task_validator.ensure_schema()
        finally:
            await task_validator.close()

        migrator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await migrator.ensure_schema()
        finally:
            await migrator.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT to_regclass('cayu_session_message_queue')")
            assert (await cur.fetchone())[0] == "cayu_session_message_queue"
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 19"
            )
            assert await cur.fetchone() == ("breaking", 19)
            await cur.execute("SELECT to_regclass('cayu_persisted_event_side_effects')")
            assert (await cur.fetchone())[0] == "cayu_persisted_event_side_effects"
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 20"
            )
            assert await cur.fetchone() == ("additive", 19)
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 21"
            )
            assert await cur.fetchone() == ("breaking", 21)
            await cur.execute("SELECT to_regclass('cayu_mcp_manifest_baselines')")
            assert (await cur.fetchone())[0] == "cayu_mcp_manifest_baselines"
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 22"
            )
            assert await cur.fetchone() == ("breaking", 22)
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 23"
            )
            assert await cur.fetchone() == ("breaking", 23)
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 24"
            )
            assert await cur.fetchone() == ("additive", 23)
            await cur.execute("SELECT to_regclass('idx_cayu_sessions_parent_created_id')")
            assert (await cur.fetchone())[0] == "idx_cayu_sessions_parent_created_id"
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 25"
            )
            assert await cur.fetchone() == ("breaking", 25)
            await cur.execute("SELECT to_regclass('cayu_budget_settlements')")
            assert (await cur.fetchone())[0] == "cayu_budget_settlements"
            await cur.execute(
                "SELECT to_regclass('idx_cayu_budget_reservation_identities_session')"
            )
            assert (await cur.fetchone())[0] == ("idx_cayu_budget_reservation_identities_session")
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 27"
            )
            assert await cur.fetchone() == ("additive", 26)
            await cur.execute("SELECT to_regclass('idx_cayu_tasks_session_created_id')")
            assert (await cur.fetchone())[0] == "idx_cayu_tasks_session_created_id"
            await cur.execute("SELECT to_regclass('idx_cayu_tasks_parent_created_id')")
            assert (await cur.fetchone())[0] == "idx_cayu_tasks_parent_created_id"
            await cur.execute(
                """
                SELECT pg_get_indexdef(index_class.oid)
                FROM pg_catalog.pg_class AS index_class
                JOIN pg_catalog.pg_namespace AS namespace
                  ON namespace.oid = index_class.relnamespace
                WHERE namespace.nspname = current_schema()
                  AND index_class.relname IN (
                      'idx_cayu_tasks_session_created_id',
                      'idx_cayu_tasks_parent_created_id'
                  )
                ORDER BY index_class.relname
                """
            )
            task_topology_index_definitions = [row[0] for row in await cur.fetchall()]
            assert len(task_topology_index_definitions) == 2
            assert all(
                'id COLLATE "C"' in definition for definition in task_topology_index_definitions
            )
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 30"
            )
            assert await cur.fetchone() == ("additive", 28)
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 31"
            )
            assert await cur.fetchone() == ("breaking", 31)
            await cur.execute(
                "SELECT data_type, is_nullable, column_default "
                "FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_events' "
                "AND column_name = 'input_contract_runtime_owned'"
            )
            proof_column = await cur.fetchone()
            assert proof_column[:2] == ("boolean", "NO")
            assert proof_column[2] in {"false", "false::boolean"}
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 54"
            )
            assert await cur.fetchone() == ("breaking", 54)
            await cur.execute(
                "SELECT data_type, is_nullable, column_default "
                "FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_events' "
                "AND column_name = 'file_attachment_attestations_runtime_owned'"
            )
            file_attestation_proof_column = await cur.fetchone()
            assert file_attestation_proof_column[:2] == ("boolean", "NO")
            assert file_attestation_proof_column[2] in {"false", "false::boolean"}
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 34"
            )
            assert await cur.fetchone() == ("breaking", 34)
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 35"
            )
            assert await cur.fetchone() == ("breaking", 35)
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 36"
            )
            assert await cur.fetchone() == ("breaking", 36)
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 37"
            )
            assert await cur.fetchone() == ("breaking", 37)
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 38"
            )
            assert await cur.fetchone() == ("additive", 37)
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 39"
            )
            assert await cur.fetchone() == ("breaking", 39)
            await cur.execute("SELECT to_regclass('cayu_task_terminalization_receipts')")
            assert (await cur.fetchone())[0] == "cayu_task_terminalization_receipts"
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 40"
            )
            assert await cur.fetchone() == ("breaking", 40)
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 41"
            )
            assert await cur.fetchone() == ("breaking", 41)
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 42"
            )
            assert await cur.fetchone() == ("breaking", 42)
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 43"
            )
            assert await cur.fetchone() == ("breaking", 43)
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 44"
            )
            assert await cur.fetchone() == ("breaking", 44)
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 45"
            )
            assert await cur.fetchone() == ("breaking", 45)
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 46"
            )
            assert await cur.fetchone() == ("breaking", 46)
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 47"
            )
            assert await cur.fetchone() == ("breaking", 47)
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 48"
            )
            assert await cur.fetchone() == ("breaking", 48)
            await cur.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 49"
            )
            assert await cur.fetchone() == ("breaking", 49)
            await cur.execute(
                "SELECT data_type, is_nullable FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_tasks' AND column_name = 'work_contract'"
            )
            assert await cur.fetchone() == ("jsonb", "YES")
            await cur.execute(
                "SELECT to_regclass(table_name) FROM unnest(%s::text[]) AS table_name",
                (
                    [
                        "cayu_work_contracts",
                        "cayu_task_session_execution_authority",
                        "cayu_work_attempts",
                        "cayu_completion_proposals",
                        "cayu_completion_verification_claims",
                        "cayu_completion_decisions",
                        "cayu_completion_decision_application_receipts",
                    ],
                ),
            )
            assert [row[0] for row in await cur.fetchall()] == [
                "cayu_work_contracts",
                "cayu_task_session_execution_authority",
                "cayu_work_attempts",
                "cayu_completion_proposals",
                "cayu_completion_verification_claims",
                "cayu_completion_decisions",
                "cayu_completion_decision_application_receipts",
            ]
            await cur.execute(
                "SELECT data_type, is_nullable, is_generated "
                "FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_transcript_messages' "
                "AND column_name = 'transcript_search_document'"
            )
            assert await cur.fetchone() == ("text", "NO", "NEVER")
            await cur.execute("SELECT to_regclass('idx_cayu_transcript_messages_narrative_fts')")
            assert (await cur.fetchone())[0] == "idx_cayu_transcript_messages_narrative_fts"
            await cur.execute(
                "SELECT to_regclass(table_name) FROM unnest(%s::text[]) AS table_name",
                (
                    [
                        "cayu_eval_result_records",
                        "cayu_eval_baselines",
                        "cayu_eval_baseline_mutations",
                    ],
                ),
            )
            assert [row[0] for row in await cur.fetchall()] == [
                "cayu_eval_result_records",
                "cayu_eval_baselines",
                "cayu_eval_baseline_mutations",
            ]
            await cur.execute(
                "SELECT data_type, is_nullable FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_tasks' AND column_name = 'retry_series'"
            )
            assert await cur.fetchone() == ("jsonb", "YES")
            await cur.execute("SELECT to_regclass('cayu_task_retry_settlements')")
            assert (await cur.fetchone())[0] == "cayu_task_retry_settlements"
            await cur.execute("SELECT to_regclass('cayu_task_retry_reconciliation_rejections')")
            assert (await cur.fetchone())[0] == "cayu_task_retry_reconciliation_rejections"
            await cur.execute(
                "SELECT data_type, is_nullable FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_knowledge_publication_receipts' "
                "AND column_name = 'access_snapshot'"
            )
            assert await cur.fetchone() == ("jsonb", "NO")
            await cur.execute(
                "SELECT data_type, is_nullable FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_sessions' AND column_name = 'invocation'"
            )
            assert await cur.fetchone() == ("jsonb", "NO")
            await cur.execute(
                "SELECT data_type, is_nullable FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_tasks' AND column_name = 'available_at'"
            )
            assert await cur.fetchone() == ("timestamp with time zone", "YES")
            await cur.execute("SELECT to_regclass('idx_cayu_tasks_claim_availability')")
            assert (await cur.fetchone())[0] == "idx_cayu_tasks_claim_availability"
            await cur.execute(
                """
                SELECT pg_get_indexdef(index_class.oid)
                FROM pg_catalog.pg_class AS index_class
                JOIN pg_catalog.pg_namespace AS namespace
                  ON namespace.oid = index_class.relnamespace
                WHERE namespace.nspname = current_schema()
                  AND index_class.relname = 'idx_cayu_sessions_parent_created_id'
                """
            )
            session_lineage_index_definition = (await cur.fetchone())[0]
            assert 'id COLLATE "C"' in session_lineage_index_definition
            await cur.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_budget_reservations' "
                "AND column_name = 'budget_limit_id'"
            )
            assert await cur.fetchone() == ("budget_limit_id",)
            await cur.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_budget_reservations' "
                "AND column_name IN ('model_step_id', 'model_attempt_id') "
                "ORDER BY column_name"
            )
            assert await cur.fetchall() == [
                ("model_attempt_id",),
                ("model_step_id",),
            ]
            await cur.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_budget_reservations' "
                "AND column_name IN ("
                "'environment_name', 'settlement_event_payload', "
                "'settlement_fallback', 'dispatch_id', 'dispatched_at'"
                ") ORDER BY column_name"
            )
            assert await cur.fetchall() == [
                ("dispatch_id",),
                ("dispatched_at",),
                ("environment_name",),
                ("settlement_event_payload",),
                ("settlement_fallback",),
            ]
            await cur.execute(
                "SELECT EXISTS(SELECT 1 FROM pg_trigger "
                "WHERE tgname = 'cayu_events_enqueue_persisted_side_effect' "
                "AND NOT tgisinternal)"
            )
            assert await cur.fetchone() == (False,)

    asyncio.run(runner())


def test_validate_mode_rejects_pre_insert_xid_postgres_schema(postgres_dsn: str) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 14")
            await conn.commit()

        validator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(
                schema.SchemaTooOld,
                match=rf"requires >= {postgres_storage._POSTGRES_SESSION_MIN_REQUIRED_REVISION}",
            ):
                await validator.ensure_schema()
        finally:
            await validator.close()

    asyncio.run(runner())


def test_revision_fourteen_requires_cascade_index_migration(postgres_dsn: str) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 15")
                await _drop_later_knowledge_revision_tables(cur)
                await cur.execute("DROP INDEX idx_cayu_checkpoints_pending_interruption_cascade")
                # Rebuild the index from its historical revision-17 definition.
                await cur.execute("DROP INDEX idx_cayu_events_pending_action_lookup")
            await conn.commit()

        validator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(
                schema.SchemaTooOld,
                match=rf"requires >= {postgres_storage._POSTGRES_SESSION_MIN_REQUIRED_REVISION}",
            ):
                await validator.ensure_schema()
        finally:
            await validator.close()

        migrator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await migrator.ensure_schema()
        finally:
            await migrator.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                "SELECT 1 FROM pg_indexes WHERE schemaname = current_schema() "
                "AND indexname = "
                "'idx_cayu_checkpoints_pending_interruption_cascade'"
            )
            assert await cur.fetchone() is not None

    asyncio.run(runner())


@pytest.mark.parametrize("delay_historical_index", [False, True])
def test_revision_fifteen_requires_session_sequence_index_migration(
    postgres_dsn: str,
    monkeypatch: pytest.MonkeyPatch,
    delay_historical_index: bool,
) -> None:
    async def runner() -> None:
        import psycopg

        history = postgres_schema_history._CONCURRENT_INDEX_MIGRATIONS
        lookup_index = next(
            index
            for index in history[17]
            if index.index_name == "idx_cayu_events_pending_action_lookup"
        )
        replacement = next(
            index
            for number, indexes in sorted(history.items(), reverse=True)
            for index in indexes
            if index.index_name == lookup_index.index_name
        )
        assert replacement is not lookup_index
        # Only the revisions this test is about: a database that never went past
        # revision 15, and migrators that stop at the revision that replaces the
        # revision-17 index. The replacement comes right after it here; each of the
        # many revisions between costs a transaction and the whole preflight.
        replaced_in = 18
        assert replaced_in not in history
        monkeypatch.setattr(
            postgres_schema_history,
            "_CONCURRENT_INDEX_MIGRATIONS",
            {number: history[number] for number in history if number <= 17}
            | {replaced_in: (replacement,)},
        )
        revisions = schema.REVISIONS

        def store_at(latest: int, mode: SchemaMode) -> PostgresSessionStore:
            monkeypatch.setattr(
                schema, "REVISIONS", tuple(item for item in revisions if item.revision <= latest)
            )
            store = PostgresSessionStore(postgres_dsn, schema_mode=mode)
            store._min_required_revision = latest
            return store

        await _drop_all(postgres_dsn)
        creator = store_at(15, SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()
        assert (await _recorded_revisions(postgres_dsn))[-1][0] == 15

        # A new database gets both indexes with its first tables; one that grew
        # up to revision 15 has neither.
        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP INDEX idx_cayu_events_session_sequence")
                await cur.execute(f"DROP INDEX {lookup_index.index_name}")
            await conn.commit()

        validator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(
                schema.SchemaTooOld,
                match=rf"requires >= {postgres_storage._POSTGRES_SESSION_MIN_REQUIRED_REVISION}",
            ):
                await validator.ensure_schema()
        finally:
            await validator.close()

        first_migrator = store_at(replaced_in, SchemaMode.MIGRATE)
        second_migrator = store_at(replaced_in, SchemaMode.MIGRATE)
        paused = asyncio.Event()
        resume = asyncio.Event()
        ensure_index = first_migrator._ensure_concurrent_index

        async def delayed_index(conn, index, **kwargs):
            if index is lookup_index:
                paused.set()
                await resume.wait()
            await ensure_index(conn, index, **kwargs)

        if delay_historical_index:
            monkeypatch.setattr(first_migrator, "_ensure_concurrent_index", delayed_index)
        first = asyncio.create_task(first_migrator.ensure_schema())
        try:
            async with asyncio.timeout(30):
                if delay_historical_index:
                    await paused.wait()
                    # Finish the replacement index before the first migrator
                    # gets its lock for the historical revision-17 definition.
                    await second_migrator.ensure_schema()
                    resume.set()
                    await first
                else:
                    await asyncio.gather(first, second_migrator.ensure_schema())
        finally:
            resume.set()
            if not first.done():
                first.cancel()
            await asyncio.gather(first, return_exceptions=True)
            await first_migrator.close()
            await second_migrator.close()

        validator = store_at(replaced_in, SchemaMode.VALIDATE)
        try:
            await validator.ensure_schema()
        finally:
            await validator.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                """
                SELECT index_definition.indisvalid
                FROM pg_catalog.pg_class AS index_class
                JOIN pg_catalog.pg_namespace AS namespace
                  ON namespace.oid = index_class.relnamespace
                JOIN pg_catalog.pg_index AS index_definition
                  ON index_definition.indexrelid = index_class.oid
                WHERE namespace.nspname = current_schema()
                  AND index_class.relname = 'idx_cayu_events_session_sequence'
                """
            )
            assert await cur.fetchone() == (True,)

            await cur.execute("SELECT COUNT(*) FROM cayu_schema_migrations WHERE revision = 16")
            assert await cur.fetchone() == (1,)

    asyncio.run(runner())


def test_revision_seventeen_requires_session_operation_migration(postgres_dsn: str) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 18")
                await _drop_later_knowledge_revision_tables(cur)
                await cur.execute("DROP TABLE cayu_session_operations")
            await conn.commit()

        validator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(
                schema.SchemaTooOld,
                match=rf"requires >= {postgres_storage._POSTGRES_SESSION_MIN_REQUIRED_REVISION}",
            ):
                await validator.ensure_schema()
        finally:
            await validator.close()

        migrator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await migrator.ensure_schema()
        finally:
            await migrator.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT to_regclass('cayu_session_operations')")
            assert await cur.fetchone() == ("cayu_session_operations",)

    asyncio.run(runner())


def test_revision_seventeen_rejects_incomplete_lookup_index(postgres_dsn: str) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 17")
                await cur.execute("DROP INDEX idx_cayu_checkpoints_pending_control_action")
                await cur.execute("DROP INDEX idx_cayu_events_pending_action_barrier")
                await cur.execute("DROP INDEX idx_cayu_events_pending_action_lookup")
                await cur.execute(
                    """
                    CREATE INDEX idx_cayu_events_pending_action_lookup
                    ON cayu_events(
                        session_id,
                        md5(COALESCE(
                            payload ->> 'approval_id',
                            payload #>> '{approval,approval_id}',
                            payload ->> 'input_id',
                            payload #>> '{user_input,input_id}',
                            payload ->> 'tool_call_id',
                            payload ->> 'tool_round_id'
                        )),
                        sequence
                    )
                    WHERE event_type IN (
                        'tool.call.approval_requested',
                        'tool.call.approval_denied'
                    )
                    """
                )
            await conn.commit()

        migrator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            with pytest.raises(RuntimeError, match="conflicts with the required B-tree index"):
                await migrator.ensure_schema()
        finally:
            await migrator.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT COUNT(*) FROM cayu_schema_migrations WHERE revision = 17")
            assert await cur.fetchone() == (0,)

    asyncio.run(runner())


def test_recorded_revision_seventeen_validates_and_repairs_missing_index(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP INDEX idx_cayu_events_pending_action_lookup")
            await conn.commit()

        validator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(
                RuntimeError,
                match="Required Cayu Postgres index is missing",
            ):
                await validator.ensure_schema()
        finally:
            await validator.close()

        migrator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await migrator.ensure_schema()
        finally:
            await migrator.close()

        validated = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            await validated.ensure_schema()
        finally:
            await validated.close()

    asyncio.run(runner())


def test_recorded_revision_twenty_three_requires_the_unique_reservation_index(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP INDEX idx_cayu_events_budget_reservation_identity")
                await cur.execute(
                    "CREATE INDEX idx_cayu_events_budget_reservation_identity "
                    "ON cayu_events ((payload ->> 'reservation_id')) "
                    "WHERE event_type = 'budget.reserved'"
                )
            await conn.commit()

        validator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(RuntimeError, match="required unique B-tree index"):
                await validator.ensure_schema()
        finally:
            await validator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP INDEX idx_cayu_events_budget_reservation_identity")
            await conn.commit()

        migrator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await migrator.ensure_schema()
        finally:
            await migrator.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                "SELECT index_definition.indisunique "
                "FROM pg_catalog.pg_class AS index_class "
                "JOIN pg_catalog.pg_namespace AS namespace "
                "ON namespace.oid = index_class.relnamespace "
                "JOIN pg_catalog.pg_index AS index_definition "
                "ON index_definition.indexrelid = index_class.oid "
                "WHERE namespace.nspname = current_schema() "
                "AND index_class.relname = "
                "'idx_cayu_events_budget_reservation_identity'"
            )
            assert await cur.fetchone() == (True,)

    asyncio.run(runner())


def test_recorded_revision_twenty_three_fails_closed_without_reservation_registry(
    postgres_dsn: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            session = await creator.create(
                RunRequest(
                    session_id="sess_registry_repair",
                    agent_name="assistant",
                    messages=[Message.text("user", "seed")],
                ),
                identity=_identity(),
            )
            reservation_id = "bres_registry_repair"
            reserved = Event(
                type=EventType.BUDGET_RESERVED,
                session_id=session.id,
                payload={"reservation_id": reservation_id},
            )
            await creator.append_event(session.id, reserved)
            reserved_claim = await creator.claim_persisted_event_side_effect(
                session_id=session.id,
                event_id=reserved.id,
            )
            assert reserved_claim is not None
            await creator.mark_persisted_event_side_effect_delivered(reserved_claim)
            released = Event(
                type=EventType.BUDGET_RESERVATION_RELEASED,
                session_id=session.id,
                payload={"reservation_id": reservation_id},
            )
            await creator.append_event(session.id, released)
            released_claim = await creator.claim_persisted_event_side_effect(
                session_id=session.id,
                event_id=released.id,
            )
            assert released_claim is not None
            await creator.mark_persisted_event_side_effect_delivered(released_claim)
            await creator.delete_session(session.id)
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP TABLE cayu_budget_reservation_identities")
                await cur.execute(
                    "CREATE TABLE cayu_budget_reservation_identities ("
                    "reservation_id TEXT PRIMARY KEY, publication_id TEXT NOT NULL)"
                )
            await conn.commit()

        validator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(RuntimeError, match="reservation identity contract"):
                await validator.ensure_schema()
        finally:
            await validator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP TABLE cayu_budget_reservation_identities")
            await conn.commit()

        migrator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            with pytest.raises(RuntimeError, match="permanent reservation ownership registry"):
                await migrator.ensure_schema()
        finally:
            await migrator.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT to_regclass('cayu_budget_reservation_identities')")
            assert (await cur.fetchone())[0] is None

    asyncio.run(runner())


@pytest.mark.parametrize(
    ("conflict_ddl", "cleanup_ddl"),
    [
        (
            "CREATE INDEX idx_cayu_events_session_sequence ON cayu_events(session_id)",
            "DROP INDEX idx_cayu_events_session_sequence",
        ),
        (
            "CREATE TABLE idx_cayu_events_session_sequence (id INTEGER)",
            "DROP TABLE idx_cayu_events_session_sequence",
        ),
    ],
    ids=["wrong-index-definition", "non-index-relation"],
)
def test_revision_sixteen_rejects_conflicting_schema_objects(
    postgres_dsn: str,
    conflict_ddl: str,
    cleanup_ddl: str,
) -> None:
    async def runner() -> None:
        import psycopg

        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 16")
                await cur.execute("DROP INDEX idx_cayu_events_session_sequence")
                await cur.execute(conflict_ddl)
            await conn.commit()

        try:
            migrator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
            try:
                with pytest.raises(RuntimeError, match="conflicts with the required B-tree index"):
                    await migrator.ensure_schema()
            finally:
                await migrator.close()

            async with (
                await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
                conn.cursor() as cur,
            ):
                await cur.execute("SELECT COUNT(*) FROM cayu_schema_migrations WHERE revision = 16")
                assert await cur.fetchone() == (0,)
        finally:
            async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
                async with conn.cursor() as cur:
                    await cur.execute(cleanup_ddl)
                await conn.commit()

    asyncio.run(runner())


def test_auxiliary_accounting_migration_preserves_pending_action_index(postgres_dsn: str) -> None:
    import psycopg

    from cayu.storage._accounting_schema import POSTGRES_ACCOUNTING_DDL

    async def runner() -> None:
        await _drop_all(postgres_dsn)
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            session = await creator.create(_request("auxiliary-migration"), identity=_identity())
            session_id = session.id
            await creator.append_event(
                session_id,
                Event(type=EventType.MODEL_COMPLETED, session_id=session_id),
            )
        finally:
            await creator.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            # Reconstruct the pre-accounting-migration definitions. The pending
            # action index is owned by the current baseline (including
            # delegated-action events); the accounting migration must preserve
            # that definition rather than replacing it.
            await conn.execute("DROP INDEX idx_cayu_events_cost_attempt")
            await conn.execute("DROP INDEX idx_cayu_events_cost_sequence")
            for statement in POSTGRES_ACCOUNTING_DDL:
                await conn.execute(statement.replace("'model.auxiliary.attempt_settled', ", ""))
            await conn.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 89")
            cursor = await conn.execute("SELECT generation FROM cayu_accounting_state")
            generation = (await cursor.fetchone())[0]
            cursor = await conn.execute(
                "SELECT pg_get_indexdef('idx_cayu_events_pending_action_lookup'::regclass)"
            )
            pending_index = (await cursor.fetchone())[0]
            assert "session.delegated_action.updated" in pending_index

        for mode in (SchemaMode.MIGRATE, SchemaMode.VALIDATE):
            store = PostgresSessionStore(postgres_dsn, schema_mode=mode)
            try:
                assert await store.load(session_id) is not None
                events = await store.load_events(session_id)
                assert len(events) == 1 and events[0].type is EventType.MODEL_COMPLETED
            finally:
                await store.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            cursor = await conn.execute("SELECT generation FROM cayu_accounting_state")
            assert (await cursor.fetchone())[0] == generation + 1
            cursor = await conn.execute(
                "SELECT pg_get_indexdef('idx_cayu_events_pending_action_lookup'::regclass)"
            )
            assert (await cursor.fetchone())[0] == pending_index
            cursor = await conn.execute(
                "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema() "
                "AND indexname IN ('idx_cayu_events_cost_attempt', 'idx_cayu_events_cost_sequence')"
            )
            definitions = await cursor.fetchall()
            assert len(definitions) == 2
            assert all("model.auxiliary.attempt_settled" in row[0] for row in definitions)
            cursor = await conn.execute(
                "SELECT kind, compatible_from FROM cayu_schema_migrations WHERE revision = 89"
            )
            assert await cursor.fetchone() == ("breaking", 89)

    asyncio.run(runner())


def test_migrate_mode_initializes_baseline_idempotently(postgres_dsn: str) -> None:
    async def runner() -> None:
        await _drop_all(postgres_dsn)
        first = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await first.create(_request("a"), identity=_identity())
        finally:
            await first.close()
        # Re-running migrate is a no-op: still exactly the known revisions.
        second = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await second.create(_request("b"), identity=_identity())
        finally:
            await second.close()
        assert await _recorded_revisions(postgres_dsn) == _expected_revisions()

    asyncio.run(runner())


def test_session_and_task_stores_share_one_baseline(postgres_dsn: str) -> None:
    async def runner() -> None:
        await _drop_all(postgres_dsn)
        # The production pattern: two stores, each reconciling the shared schema.
        sessions = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        tasks = PostgresTaskStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await sessions.create(_request("a"), identity=_identity())
            listed = await tasks.list_tasks()
            assert listed == []
        finally:
            await sessions.close()
            await tasks.close()
        # The advisory lock serialized init: revisions are recorded once, not twice.
        assert await _recorded_revisions(postgres_dsn) == _expected_revisions()

    asyncio.run(runner())
