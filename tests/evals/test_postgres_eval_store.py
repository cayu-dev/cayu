from __future__ import annotations

import asyncio
import json
import threading
from contextlib import suppress

import pytest
from tests.evals.eval_store_conformance import (
    _scenario,
    assert_captured_eval_store_conformance,
    assert_eval_store_conformance,
    assert_eval_store_reconstruction_releases_heartbeat_capacity,
    assert_has_outstanding_runs_conformance,
    assert_judge_calibration_store_conformance,
    assert_scenario_progress_conformance,
    assert_trial_distribution_conformance,
    captured_result_for_corpus,
)
from tests.evals.test_artifact_assertions import structural_corpus, structural_target
from tests.evals.test_corpus_execution import (
    _corpus,
    _provider,
    _target,
    _tool_json_corpus,
    _tool_json_target,
)
from tests.evals.test_judge_calibration import _calibration_report

from cayu.evals.execution import run_corpus_suite
from cayu.evals.store import (
    EvalBaselineKey,
    EvalBaselineUpdate,
    EvalRunClaim,
    EvalRunInvocation,
    EvalRunRecord,
    EvalRunRequest,
    EvalRunStatus,
)
from cayu.vaults.redaction import SecretRedactor

pytestmark = pytest.mark.usefixtures("postgres_dsn")
_NO_SECRETS = SecretRedactor()


async def _save_corpus(store, corpus):
    return await store.save_corpus(
        corpus,
        redact_json=_NO_SECRETS.redact_json,
    )


async def _admit_run(store, request):
    return await store.admit_run(
        request,
        redact_json=_NO_SECRETS.redact_json,
    )


async def _publish_result(store, claim, result):
    return await store.publish_result(
        claim,
        result,
        redact_json=_NO_SECRETS.redact_json,
    )


def _request(
    corpus,
    *,
    run_id: str = "run-1",
    idempotency_digit: str = "1",
    max_concurrency: int = 1,
) -> EvalRunRequest:
    suite = corpus.suites[0]
    return EvalRunRequest(
        run_id=run_id,
        idempotency_key="sha256:" + idempotency_digit * 64,
        corpus_revision=corpus.revision,
        target_key=corpus.target_key,
        suite_id=suite.id,
        suite_revision=suite.revision,
        max_concurrency=max_concurrency,
    )


async def _drop_eval_tables(dsn: str) -> None:
    import psycopg
    from psycopg import sql

    async with await psycopg.AsyncConnection.connect(dsn) as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT tablename FROM pg_tables "
            "WHERE schemaname = current_schema() AND tablename LIKE 'cayu_%'"
        )
        for (table,) in await cur.fetchall():
            await cur.execute(sql.SQL("DROP TABLE {} CASCADE").format(sql.Identifier(table)))
        await conn.commit()


def test_postgres_eval_store_shared_conformance(postgres_dsn, tmp_path) -> None:
    async def exercise() -> None:
        from cayu.storage.evals_postgres import PostgresEvalStore
        from cayu.storage.migrations import SchemaMode

        await _drop_eval_tables(postgres_dsn)
        corpus = _corpus(trials=1)
        result = await run_corpus_suite(
            _target(_provider(trials=1)),
            corpus,
            corpus.suites[0].id,
            max_concurrency=1,
        )
        tool_corpus = _tool_json_corpus(target_key="tool-json-agent")
        tool_result = await run_corpus_suite(
            _tool_json_target(
                query="cayu",
                limit=5,
                count=2,
                application_release_id="release-tool-store",
                target_key=tool_corpus.target_key,
            ),
            tool_corpus,
            tool_corpus.suites[0].id,
        )
        structure_corpus = structural_corpus(target_key="structural-store-agent")
        structure_result = await run_corpus_suite(
            structural_target(
                tmp_path / "structural-runtime",
                target_key=structure_corpus.target_key,
            ),
            structure_corpus,
            structure_corpus.suites[0].id,
        )
        store = PostgresEvalStore(
            postgres_dsn,
            min_size=1,
            max_size=2,
            schema_mode=SchemaMode.MIGRATE,
        )
        try:
            await assert_eval_store_conformance(store, corpus=corpus, result=result)
            await assert_captured_eval_store_conformance(
                store,
                corpus=corpus,
                result=result,
            )
            await assert_scenario_progress_conformance(store, corpus=corpus)
            await assert_trial_distribution_conformance(store, corpus=corpus)
            await assert_judge_calibration_store_conformance(
                store,
                report=await _calibration_report(),
            )
            await _save_corpus(store, tool_corpus)
            tool_request = EvalRunRequest(
                run_id="tool-json-restart",
                idempotency_key="sha256:" + "0" * 64,
                corpus_revision=tool_corpus.revision,
                target_key=tool_corpus.target_key,
                suite_id=tool_corpus.suites[0].id,
                suite_revision=tool_corpus.suites[0].revision,
                max_concurrency=1,
            )
            await _admit_run(store, tool_request)
            tool_lease = await store.claim_run(target_key=tool_corpus.target_key)
            assert tool_lease is not None
            await _publish_result(store, tool_lease.claim, tool_result)
            await _save_corpus(store, structure_corpus)
            structure_request = EvalRunRequest(
                run_id="structural-restart",
                idempotency_key="sha256:" + "2" * 64,
                corpus_revision=structure_corpus.revision,
                target_key=structure_corpus.target_key,
                suite_id=structure_corpus.suites[0].id,
                suite_revision=structure_corpus.suites[0].revision,
                max_concurrency=1,
            )
            await _admit_run(store, structure_request)
            structure_lease = await store.claim_run(target_key=structure_corpus.target_key)
            assert structure_lease is not None
            await _publish_result(store, structure_lease.claim, structure_result)
        finally:
            await store.close()

        restarted = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            assert await restarted.load_corpus(tool_corpus.revision) == tool_corpus
            assert await restarted.load_result("tool-json-restart") == tool_result
            assert await restarted.load_corpus(structure_corpus.revision) == structure_corpus
            assert await restarted.load_result("structural-restart") == structure_result
        finally:
            await restarted.close()

    asyncio.run(exercise())


def test_postgres_eval_store_requires_and_migrates_revision_seventy_four(
    postgres_dsn,
    monkeypatch,
) -> None:
    async def exercise() -> None:
        import psycopg

        import cayu.storage.evals_postgres as evals_postgres_module
        from cayu.evals.capacity import EVAL_MAX_CONCURRENCY
        from cayu.storage import migrations as schema_migrations
        from cayu.storage.evals_postgres import PostgresEvalStore
        from cayu.storage.migrations import SchemaMode, SchemaTooOld

        await _drop_eval_tables(postgres_dsn)
        corpus = _corpus(trials=1)
        result = await run_corpus_suite(
            _target(_provider(trials=1)),
            corpus,
            corpus.suites[0].id,
            max_concurrency=1,
        )

        with monkeypatch.context() as legacy:
            legacy.setattr(
                schema_migrations,
                "REVISIONS",
                tuple(
                    revision for revision in schema_migrations.REVISIONS if revision.revision <= 73
                ),
            )
            legacy.setattr(
                evals_postgres_module.PostgresEvalStore,
                "_min_required_revision",
                72,
            )
            old_store = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
            try:
                await _save_corpus(old_store, corpus)
            finally:
                await old_store.close()

        old_request = _request(corpus, run_id="old-run")
        result_document = json.dumps(
            result.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        timestamp = "2026-08-30T00:00:00+00:00"
        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                """
                INSERT INTO cayu_eval_runs (
                    run_id, idempotency_key, corpus_revision, target_key,
                    suite_id, suite_revision, max_concurrency, invocation_json,
                    status, created_at, updated_at, started_at, finished_at,
                    result_revision, result_status, result_score, result_duration_ms
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                """,
                (
                    old_request.run_id,
                    old_request.idempotency_key,
                    old_request.corpus_revision,
                    old_request.target_key,
                    old_request.suite_id,
                    old_request.suite_revision,
                    old_request.max_concurrency,
                    old_request.invocation.model_dump_json(),
                    "completed",
                    timestamp,
                    timestamp,
                    timestamp,
                    timestamp,
                    result.revision,
                    result.run.status,
                    result.run.score,
                    result.run.duration_ms,
                ),
            )
            await cur.execute(
                """
                INSERT INTO cayu_eval_results (
                    run_id, revision, result, result_bytes, created_at
                ) VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    old_request.run_id,
                    result.revision,
                    result_document,
                    len(result_document.encode("utf-8")),
                    timestamp,
                ),
            )
            await conn.commit()

        validating = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(SchemaTooOld, match="requires >= 156"):
                await validating.list_corpora()
        finally:
            await validating.close()

        migrated = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            admitted = await _admit_run(
                migrated,
                _request(
                    corpus,
                    run_id="wide-run",
                    idempotency_digit="2",
                    max_concurrency=EVAL_MAX_CONCURRENCY,
                ),
            )
            assert admitted.spec.max_concurrency == EVAL_MAX_CONCURRENCY
            assert await migrated.load_result("old-run") == result
        finally:
            await migrated.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT revision FROM cayu_schema_migrations WHERE revision = 72")
            assert await cur.fetchone() == (72,)
            await cur.execute(
                "SELECT data_type FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_eval_runs' AND column_name = 'max_concurrency'"
            )
            assert await cur.fetchone() == ("integer",)

    asyncio.run(exercise())


def test_postgres_eval_store_creates_revision_sixty_eight_schema(postgres_dsn) -> None:
    async def exercise() -> None:
        import psycopg

        from cayu.storage.evals_postgres import PostgresEvalStore
        from cayu.storage.migrations import SchemaMode

        await _drop_eval_tables(postgres_dsn)
        store = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await store.list_corpora()
        finally:
            await store.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                "SELECT revision, kind, compatible_from FROM cayu_schema_migrations "
                "WHERE revision BETWEEN 47 AND 68 "
                "ORDER BY revision"
            )
            assert await cur.fetchall() == [
                (47, "breaking", 47),
                (48, "breaking", 48),
                (49, "breaking", 49),
                (50, "breaking", 50),
                (51, "additive", 50),
                (52, "breaking", 52),
                (53, "additive", 52),
                (54, "breaking", 54),
                (55, "breaking", 55),
                (56, "additive", 55),
                (57, "breaking", 57),
                (58, "breaking", 58),
                (59, "breaking", 59),
                (60, "breaking", 60),
                (61, "breaking", 61),
                (62, "breaking", 62),
                (63, "breaking", 63),
                (64, "additive", 63),
                (65, "breaking", 65),
                (66, "breaking", 66),
                (67, "breaking", 67),
                (68, "additive", 67),
            ]
            await cur.execute(
                "SELECT data_type, is_nullable, column_default "
                "FROM information_schema.columns WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_eval_runs' AND column_name = 'invocation_json'"
            )
            assert await cur.fetchone() == ("text", "NO", None)
            await cur.execute(
                "SELECT data_type, is_nullable, column_default "
                "FROM information_schema.columns WHERE table_schema = current_schema() "
                "AND table_name = 'cayu_eval_runs' "
                "AND column_name = 'scenario_progress_json'"
            )
            assert await cur.fetchone() == ("text", "YES", None)
            await cur.execute(
                """
                SELECT pg_get_constraintdef(constraint_record.oid)
                FROM pg_catalog.pg_constraint AS constraint_record
                JOIN pg_catalog.pg_class AS table_record
                  ON table_record.oid = constraint_record.conrelid
                JOIN pg_catalog.pg_namespace AS namespace
                  ON namespace.oid = table_record.relnamespace
                WHERE namespace.nspname = current_schema()
                  AND table_record.relname = 'cayu_eval_cases'
                  AND constraint_record.conname = 'cayu_eval_cases_message_count_check'
                """
            )
            constraint = await cur.fetchone()
            assert constraint is not None
            normalized_constraint = "".join(constraint[0].lower().split())
            assert "message_count>=0" in normalized_constraint
            assert "message_count<=16" in normalized_constraint
            await cur.execute(
                "SELECT indexname FROM pg_indexes WHERE schemaname = current_schema() "
                "AND (indexname LIKE 'idx_cayu_eval_runs_target_%' "
                "OR indexname LIKE 'idx_cayu_eval_result_records_%' "
                "OR indexname LIKE 'idx_cayu_eval_scenarios_%' "
                "OR indexname LIKE 'idx_cayu_eval_authored_suites_%' "
                "OR indexname LIKE 'idx_cayu_eval_judge_calibrations_%' "
                "OR indexname = 'idx_cayu_eval_baseline_mutations_scope') "
                "ORDER BY indexname"
            )
            assert [row[0] for row in await cur.fetchall()] == [
                "idx_cayu_eval_authored_suites_catalog",
                "idx_cayu_eval_authored_suites_id_catalog",
                "idx_cayu_eval_authored_suites_target_catalog",
                "idx_cayu_eval_baseline_mutations_scope",
                "idx_cayu_eval_judge_calibrations_definition",
                "idx_cayu_eval_judge_calibrations_target",
                "idx_cayu_eval_result_records_contract",
                "idx_cayu_eval_result_records_target_catalog",
                "idx_cayu_eval_runs_target_catalog",
                "idx_cayu_eval_runs_target_status_claim",
                "idx_cayu_eval_scenarios_catalog",
                "idx_cayu_eval_scenarios_id_catalog",
                "idx_cayu_eval_scenarios_target_catalog",
            ]
            await cur.execute(
                "SELECT tablename FROM pg_tables "
                "WHERE schemaname = current_schema() AND tablename LIKE 'cayu_eval_%'"
            )
            assert {row[0] for row in await cur.fetchall()} == {
                "cayu_eval_baseline_mutations",
                "cayu_eval_baselines",
                "cayu_eval_authored_suites",
                "cayu_eval_judge_calibrations",
                "cayu_eval_cases",
                "cayu_eval_corpora",
                "cayu_eval_result_records",
                "cayu_eval_results",
                "cayu_eval_run_trial_checkpoints",
                "cayu_eval_run_trial_slots",
                "cayu_eval_case_outcomes",
                "cayu_eval_result_comparisons",
                "cayu_eval_result_summaries",
                "cayu_eval_suite_catalog",
                "cayu_eval_trial_checkpoint_summaries",
                "cayu_eval_runs",
                "cayu_eval_scenarios",
                "cayu_eval_suites",
                "cayu_eval_session_additions",
                "cayu_eval_case_addition_sources",
                "cayu_eval_report_series",
                "cayu_eval_reports",
            }
            await cur.execute(
                "SELECT table_name, column_name, data_type FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND "
                "((table_name = 'cayu_eval_corpora' AND column_name = 'document') OR "
                "(table_name = 'cayu_eval_results' AND column_name = 'result')) "
                "ORDER BY table_name"
            )
            assert await cur.fetchall() == [
                ("cayu_eval_corpora", "document", "text"),
                ("cayu_eval_results", "result", "text"),
            ]
            await cur.execute(
                "SELECT table_name, column_name, collation_name "
                "FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND "
                "((table_name = 'cayu_eval_corpora' AND column_name = 'revision') OR "
                "(table_name = 'cayu_eval_suites' AND column_name = 'suite_id') OR "
                "(table_name = 'cayu_eval_cases' AND column_name = 'case_id') OR "
                "(table_name = 'cayu_eval_runs' AND column_name = 'run_id')) "
                "ORDER BY table_name"
            )
            assert await cur.fetchall() == [
                ("cayu_eval_cases", "case_id", "C"),
                ("cayu_eval_corpora", "revision", "C"),
                ("cayu_eval_runs", "run_id", "C"),
                ("cayu_eval_suites", "suite_id", "C"),
            ]

    asyncio.run(exercise())


def test_postgres_revision_sixty_four_rejects_missing_authored_suite_constraint(
    postgres_dsn,
) -> None:
    async def exercise() -> None:
        import psycopg

        from cayu.storage.evals_postgres import PostgresEvalStore
        from cayu.storage.migrations import SchemaMode

        await _drop_eval_tables(postgres_dsn)
        initialized = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await initialized.list_authored_suites()
        finally:
            await initialized.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "ALTER TABLE cayu_eval_authored_suites DROP CONSTRAINT "
                    "cayu_eval_authored_suites_document_size_check"
                )
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision = 64")
            await conn.commit()

        conflicting = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            with pytest.raises(RuntimeError, match="authored suite constraints"):
                await conflicting.list_authored_suites()
        finally:
            await conflicting.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT 1 FROM cayu_schema_migrations WHERE revision = 64")
            assert await cur.fetchone() is None

    asyncio.run(exercise())


def test_postgres_revision_sixty_eight_rejects_missing_calibration_constraint(
    postgres_dsn,
) -> None:
    async def exercise() -> None:
        import psycopg

        from cayu.storage.evals_postgres import PostgresEvalStore
        from cayu.storage.migrations import SchemaMode

        await _drop_eval_tables(postgres_dsn)
        initialized = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await initialized.load_judge_calibration("sha256:" + "a" * 64)
        finally:
            await initialized.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "ALTER TABLE cayu_eval_judge_calibrations DROP CONSTRAINT "
                    "cayu_eval_judge_calibrations_document_size_check"
                )
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 68")
            await conn.commit()

        conflicting = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            with pytest.raises(RuntimeError, match="judge calibration constraints"):
                await conflicting.load_judge_calibration("sha256:" + "a" * 64)
        finally:
            await conflicting.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT 1 FROM cayu_schema_migrations WHERE revision = 68")
            assert await cur.fetchone() is None

    asyncio.run(exercise())


def test_postgres_revision_fifty_three_adds_scenarios_without_rewriting_corpora(
    postgres_dsn,
) -> None:
    async def exercise() -> None:
        import psycopg

        from cayu.storage.evals_postgres import PostgresEvalStore
        from cayu.storage.migrations import SchemaMode

        await _drop_eval_tables(postgres_dsn)
        corpus = _corpus(trials=1)
        initialized = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await _save_corpus(initialized, corpus)
        finally:
            await initialized.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP TABLE cayu_eval_scenarios")
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 53")
            await conn.commit()

        migrated = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            assert await migrated.load_corpus(corpus.revision) == corpus
            assert (await migrated.list_scenarios()).items == ()
        finally:
            await migrated.close()

    asyncio.run(exercise())


def test_postgres_revision_fifty_three_rejects_missing_scenario_constraint(
    postgres_dsn,
) -> None:
    async def exercise() -> None:
        import psycopg

        from cayu.storage.evals_postgres import PostgresEvalStore
        from cayu.storage.migrations import SchemaMode

        await _drop_eval_tables(postgres_dsn)
        initialized = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await initialized.list_scenarios()
        finally:
            await initialized.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "ALTER TABLE cayu_eval_scenarios DROP CONSTRAINT "
                    "cayu_eval_scenarios_document_size_check"
                )
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 53")
            await conn.commit()

        conflicting = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            with pytest.raises(RuntimeError, match="eval scenario constraints"):
                await conflicting.list_scenarios()
        finally:
            await conflicting.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT 1 FROM cayu_schema_migrations WHERE revision = 53")
            assert await cur.fetchone() is None

    asyncio.run(exercise())


def test_postgres_revision_fifty_three_rejects_unique_scenario_catalog_index(
    postgres_dsn,
) -> None:
    async def exercise() -> None:
        import psycopg

        from cayu.storage.evals_postgres import PostgresEvalStore
        from cayu.storage.migrations import SchemaMode

        await _drop_eval_tables(postgres_dsn)
        initialized = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await initialized.list_scenarios()
        finally:
            await initialized.close()

        async with await psycopg.AsyncConnection.connect(postgres_dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute("DROP INDEX idx_cayu_eval_scenarios_catalog")
                await cur.execute(
                    "CREATE UNIQUE INDEX idx_cayu_eval_scenarios_catalog "
                    "ON cayu_eval_scenarios(created_at DESC, revision ASC)"
                )
                await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 53")
            await conn.commit()

        conflicting = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            with pytest.raises(RuntimeError, match="idx_cayu_eval_scenarios_catalog"):
                await conflicting.list_scenarios()
        finally:
            await conflicting.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT 1 FROM cayu_schema_migrations WHERE revision = 53")
            assert await cur.fetchone() is None

    asyncio.run(exercise())


def test_postgres_revision_forty_eight_preserves_cases_and_admits_zero_messages(
    postgres_dsn,
) -> None:
    async def exercise() -> None:
        import psycopg

        from cayu.storage.evals_postgres import PostgresEvalStore
        from cayu.storage.migrations import SchemaMode

        await _drop_eval_tables(postgres_dsn)
        corpus = _corpus(trials=1)
        initialized = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await _save_corpus(initialized, corpus)
        finally:
            await initialized.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                "ALTER TABLE cayu_eval_cases DROP CONSTRAINT cayu_eval_cases_message_count_check"
            )
            await cur.execute(
                "ALTER TABLE cayu_eval_cases ADD CONSTRAINT "
                "cayu_eval_cases_message_count_check "
                "CHECK (message_count >= 1 AND message_count <= 16)"
            )
            await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 48")

        migrated = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            assert await migrated.load_corpus(corpus.revision) == corpus
        finally:
            await migrated.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                "SELECT message_count FROM cayu_eval_cases "
                "WHERE corpus_revision = %s AND case_id = %s",
                (corpus.revision, corpus.cases[0].id),
            )
            assert await cur.fetchone() == (len(corpus.cases[0].input.messages),)
            await cur.execute(
                """
                INSERT INTO cayu_eval_cases (
                    corpus_revision, case_id, case_revision, suite_id, name,
                    description, message_count, assertion_count
                ) VALUES (%s, %s, %s, %s, %s, NULL, 0, 1)
                """,
                (
                    corpus.revision,
                    "captured-contract-check",
                    "sha256:" + "f" * 64,
                    corpus.suites[0].id,
                    "Captured contract check",
                ),
            )

    asyncio.run(exercise())


def test_postgres_revision_fifty_backfills_existing_eval_run_invocation(
    postgres_dsn,
) -> None:
    async def exercise() -> None:
        import psycopg

        from cayu.storage.evals_postgres import PostgresEvalStore
        from cayu.storage.migrations import SchemaMode

        await _drop_eval_tables(postgres_dsn)
        corpus = _corpus(trials=1)
        initialized = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await _save_corpus(initialized, corpus)
            await _admit_run(initialized, _request(corpus))
        finally:
            await initialized.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("ALTER TABLE cayu_eval_runs DROP COLUMN invocation_json")
            await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 50")

        migrated = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            run = await migrated.load_run("run-1")
            assert run.spec.invocation == EvalRunInvocation()
        finally:
            await migrated.close()

    asyncio.run(exercise())


def test_postgres_eval_store_is_restart_durable_and_idempotent(postgres_dsn) -> None:
    async def exercise() -> None:
        from cayu.storage.evals_postgres import PostgresEvalStore
        from cayu.storage.migrations import SchemaMode

        await _drop_eval_tables(postgres_dsn)
        corpus = _corpus(trials=1)
        result = await run_corpus_suite(
            _target(_provider(trials=1)),
            corpus,
            corpus.suites[0].id,
            max_concurrency=1,
        )
        first = PostgresEvalStore(
            postgres_dsn,
            min_size=1,
            max_size=2,
            schema_mode=SchemaMode.MIGRATE,
        )
        try:
            await _save_corpus(first, corpus)
            scenario = _scenario(corpus, text="Persist this scenario.")
            await first.save_scenario(scenario, redact_json=_NO_SECRETS.redact_json)
            admitted = await _admit_run(first, _request(corpus))
            assert admitted.status is EvalRunStatus.QUEUED
            claimed = await first.claim_run()
            assert claimed is not None
            completed = await _publish_result(first, claimed.claim, result)
            assert completed.status is EvalRunStatus.COMPLETED
            captured = captured_result_for_corpus(corpus, result)
            await first.save_captured_result(
                corpus,
                captured,
                redact_json=_NO_SECRETS.redact_json,
            )
            baseline_key = EvalBaselineKey(
                target_key=corpus.target_key,
                corpus_revision=corpus.revision,
                suite_id=corpus.suites[0].id,
            )
            baseline_mutation = await first.set_baseline(
                EvalBaselineUpdate(
                    key=baseline_key,
                    result_revision=captured.revision,
                    expected_generation=0,
                    operation_id="sha256:" + "9" * 64,
                    actor_id="restart-operator",
                ),
                redact_json=_NO_SECRETS.redact_json,
            )
        finally:
            await first.close()

        reopened = PostgresEvalStore(
            postgres_dsn,
            min_size=1,
            max_size=2,
            schema_mode=SchemaMode.VALIDATE,
        )
        try:
            assert await reopened.load_corpus(corpus.revision) == corpus
            assert await reopened.load_scenario(scenario.revision) == scenario
            assert await reopened.load_run(completed.id) == completed
            assert await reopened.load_result(completed.id) == result
            assert await reopened.load_result_by_revision(result.revision) == result
            assert await reopened.load_result_by_revision(captured.revision) == captured
            baseline = await reopened.load_baseline(baseline_key)
            assert baseline is not None
            assert baseline.result_revision == captured.revision
            assert (
                await reopened.load_baseline_mutation(baseline_mutation.operation_id)
                == baseline_mutation
            )
            assert await _admit_run(reopened, _request(corpus, run_id="retry-id")) == completed
        finally:
            await reopened.close()

    asyncio.run(exercise())


def test_postgres_revision_forty_seven_indexes_existing_fresh_results(postgres_dsn) -> None:
    async def exercise() -> None:
        import psycopg

        from cayu.storage.evals_postgres import PostgresEvalStore
        from cayu.storage.migrations import SchemaMode

        await _drop_eval_tables(postgres_dsn)
        corpus = _corpus(trials=1)
        result = await run_corpus_suite(
            _target(_provider(trials=1)),
            corpus,
            corpus.suites[0].id,
            max_concurrency=1,
        )
        first = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await _save_corpus(first, corpus)
            await _admit_run(first, _request(corpus, run_id="pre-revision-47"))
            lease = await first.claim_run()
            assert lease is not None
            await _publish_result(first, lease.claim, result)
        finally:
            await first.close()

        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            # Revision 156's summary tables reference the result records.
            for table in (
                "cayu_eval_case_outcomes",
                "cayu_eval_result_comparisons",
                "cayu_eval_result_summaries",
            ):
                await cur.execute(f"DROP TABLE {table}")
            await cur.execute("DROP TABLE cayu_eval_baseline_mutations")
            await cur.execute("DROP TABLE cayu_eval_baselines")
            await cur.execute("DROP TABLE cayu_eval_result_records")
            await cur.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 47")
            await conn.commit()

        migrated = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            record = await migrated.load_result_record(result.revision)
            assert record is not None
            assert record.target.target_key == corpus.target_key
            assert await migrated.load_result_by_revision(result.revision) == result
        finally:
            await migrated.close()

    asyncio.run(exercise())


def test_postgres_revision_forty_seven_rejects_a_nonunique_baseline_audit_index(
    postgres_dsn,
) -> None:
    async def exercise() -> None:
        import psycopg

        from cayu.storage.evals_postgres import PostgresEvalStore
        from cayu.storage.migrations import SchemaMode

        await _drop_eval_tables(postgres_dsn)
        initialized = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.MIGRATE)
        try:
            await initialized.list_corpora()
        finally:
            await initialized.close()
        async with (
            await psycopg.AsyncConnection.connect(postgres_dsn) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("DROP INDEX idx_cayu_eval_baseline_mutations_scope")
            await cur.execute(
                "CREATE INDEX idx_cayu_eval_baseline_mutations_scope "
                "ON cayu_eval_baseline_mutations("
                "target_key, corpus_revision, suite_id, resulting_generation)"
            )
            await conn.commit()

        validator = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            with pytest.raises(RuntimeError, match="revision-47 Evals result"):
                await validator.list_corpora()
        finally:
            await validator.close()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("read_kind", "parser_name"),
    [
        ("corpus", "eval_corpus_from_json"),
        ("result", "corpus_execution_result_from_json"),
    ],
)
def test_postgres_eval_reconstruction_releases_its_pool_connection(
    postgres_dsn,
    monkeypatch,
    read_kind: str,
    parser_name: str,
) -> None:
    async def exercise() -> None:
        from cayu.storage import evals_postgres as evals_postgres_module
        from cayu.storage.evals_postgres import PostgresEvalStore
        from cayu.storage.migrations import SchemaMode

        await _drop_eval_tables(postgres_dsn)
        corpus = _corpus(trials=1)
        result = await run_corpus_suite(
            _target(_provider(trials=1)),
            corpus,
            corpus.suites[0].id,
            max_concurrency=1,
        )
        store = PostgresEvalStore(
            postgres_dsn,
            min_size=1,
            max_size=1,
            schema_mode=SchemaMode.MIGRATE,
        )
        try:
            await assert_eval_store_reconstruction_releases_heartbeat_capacity(
                store,
                corpus=corpus,
                result=result,
                read_kind=read_kind,
                parser_owner=evals_postgres_module,
                parser_name=parser_name,
                monkeypatch=monkeypatch,
            )
        finally:
            await store.close()

    asyncio.run(exercise())


def test_postgres_result_validation_releases_heartbeat_capacity(
    postgres_dsn,
    monkeypatch,
) -> None:
    async def exercise() -> None:
        from cayu.storage import evals_postgres as evals_postgres_module
        from cayu.storage.evals_postgres import PostgresEvalStore
        from cayu.storage.migrations import SchemaMode

        await _drop_eval_tables(postgres_dsn)
        corpus = _corpus(trials=1)
        result = await run_corpus_suite(
            _target(_provider(trials=1)),
            corpus,
            corpus.suites[0].id,
            max_concurrency=1,
        )
        store = PostgresEvalStore(
            postgres_dsn,
            min_size=1,
            max_size=1,
            schema_mode=SchemaMode.MIGRATE,
        )
        validation_started = threading.Event()
        release_validation = threading.Event()
        heartbeats_observed = asyncio.Event()
        stop_heartbeats = asyncio.Event()
        original_validate = evals_postgres_module.validate_result_for_run
        heartbeat_count = 0
        publication: asyncio.Task[EvalRunRecord] | None = None
        heartbeats: asyncio.Task[None] | None = None

        def blocking_validate(*args, **kwargs):
            validation_started.set()
            if not release_validation.wait(timeout=30):
                raise AssertionError("Timed out releasing eval result validation.")
            return original_validate(*args, **kwargs)

        async def maintain_claim(claim: EvalRunClaim) -> None:
            nonlocal heartbeat_count
            while not stop_heartbeats.is_set():
                await store.heartbeat_run(claim, extend_seconds=30)
                heartbeat_count += 1
                if heartbeat_count >= 4:
                    heartbeats_observed.set()
                with suppress(TimeoutError):
                    await asyncio.wait_for(stop_heartbeats.wait(), timeout=0.1)

        try:
            await _save_corpus(store, corpus)
            await _admit_run(store, _request(corpus))
            lease = await store.claim_run(lease_seconds=30)
            assert lease is not None
            monkeypatch.setattr(
                evals_postgres_module,
                "validate_result_for_run",
                blocking_validate,
            )
            publication = asyncio.create_task(_publish_result(store, lease.claim, result))
            assert await asyncio.to_thread(validation_started.wait, 30)
            heartbeats = asyncio.create_task(maintain_claim(lease.claim))
            heartbeats.add_done_callback(lambda _: heartbeats_observed.set())

            await asyncio.wait_for(heartbeats_observed.wait(), timeout=15)
            if heartbeats.done():
                await heartbeats
            assert heartbeat_count >= 4

            stop_heartbeats.set()
            await asyncio.wait_for(heartbeats, timeout=15)
            release_validation.set()
            completed = await asyncio.wait_for(publication, timeout=15)
            assert completed.status is EvalRunStatus.COMPLETED
        finally:
            stop_heartbeats.set()
            release_validation.set()
            tasks = tuple(task for task in (publication, heartbeats) if task is not None)
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            await store.close()

    asyncio.run(exercise())


def test_postgres_eval_store_serializes_concurrent_logical_admission(postgres_dsn) -> None:
    async def exercise() -> None:
        from cayu.storage.evals_postgres import PostgresEvalStore
        from cayu.storage.migrations import SchemaMode

        await _drop_eval_tables(postgres_dsn)
        corpus = _corpus()
        setup = PostgresEvalStore(
            postgres_dsn,
            min_size=1,
            max_size=2,
            schema_mode=SchemaMode.MIGRATE,
        )
        await _save_corpus(setup, corpus)
        await setup.close()

        left = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        right = PostgresEvalStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
        try:
            first, second = await asyncio.gather(
                _admit_run(left, _request(corpus, run_id="run-left")),
                _admit_run(right, _request(corpus, run_id="run-right")),
            )
            assert first == second
            assert first.id in {"run-left", "run-right"}
            claims = await asyncio.gather(
                left.claim_run(),
                right.claim_run(),
            )
            assert sum(claim is not None for claim in claims) == 1
        finally:
            await left.close()
            await right.close()

    asyncio.run(exercise())


def test_postgres_eval_store_cancels_expired_claim_without_requeue(postgres_dsn) -> None:
    async def exercise() -> None:
        from cayu.storage.evals_postgres import PostgresEvalStore
        from cayu.storage.migrations import SchemaMode

        await _drop_eval_tables(postgres_dsn)
        store = PostgresEvalStore(
            postgres_dsn,
            min_size=1,
            max_size=2,
            schema_mode=SchemaMode.MIGRATE,
        )
        corpus = _corpus()
        try:
            await _save_corpus(store, corpus)
            await _admit_run(store, _request(corpus))
            lease = await store.claim_run(lease_seconds=1)
            assert lease is not None
            await asyncio.sleep(1.05)

            cancelled = await store.request_cancel(lease.run.id)
            assert cancelled.status is EvalRunStatus.CANCELLED
            assert cancelled.ownership is None
            assert await store.claim_run() is None
        finally:
            await store.close()

    asyncio.run(exercise())


def test_postgres_eval_store_has_outstanding_runs_conformance_and_mvcc(postgres_dsn) -> None:
    import psycopg

    from cayu.storage._diagnostic_inspection import diagnostic_store_inspection
    from cayu.storage.evals_postgres import PostgresEvalStore
    from cayu.storage.migrations import SchemaMode

    async def exercise() -> None:
        await _drop_eval_tables(postgres_dsn)
        corpus = _corpus(trials=1)
        result = await run_corpus_suite(
            _target(_provider(trials=1)),
            corpus,
            corpus.suites[0].id,
            max_concurrency=1,
        )
        store = PostgresEvalStore(
            postgres_dsn,
            min_size=1,
            max_size=4,
            schema_mode=SchemaMode.MIGRATE,
        )
        try:
            await assert_has_outstanding_runs_conformance(
                store,
                corpus=corpus,
                result=result,
            )

            # Row locked FOR UPDATE by another worker's in-flight claim:
            # claim_run skips it (SKIP LOCKED -> None), while has_outstanding_runs
            # reads one plain MVCC snapshot and still reports True without blocking.
            await _admit_run(store, _request(corpus, run_id="locked-run", idempotency_digit="a"))
            async with await psycopg.AsyncConnection.connect(postgres_dsn) as locker:
                async with locker.cursor() as cur:
                    await cur.execute(
                        "SELECT run_id FROM cayu_eval_runs WHERE run_id = %s FOR UPDATE",
                        ("locked-run",),
                    )
                    assert await cur.fetchone() == ("locked-run",)
                    assert await store.claim_run(target_key=corpus.target_key) is None
                    assert (
                        await asyncio.wait_for(
                            store.has_outstanding_runs((corpus.target_key,)),
                            timeout=5,
                        )
                        is True
                    )
                await locker.rollback()

            # Read-only diagnostic inspection store can check outstanding runs.
            with diagnostic_store_inspection():
                ro_store = PostgresEvalStore(
                    postgres_dsn,
                    min_size=1,
                    max_size=2,
                    schema_mode=SchemaMode.VALIDATE,
                    read_only=True,
                )
            try:
                assert await ro_store.has_outstanding_runs((corpus.target_key,)) is True
                assert await ro_store.has_outstanding_runs(("other-target",)) is False
            finally:
                await ro_store.close()

            # Process interrupted between durable claim and completion:
            # a restarted store still sees the run as outstanding before and after expiry.
            claimed = await store.claim_run(target_key=corpus.target_key, lease_seconds=1)
            assert claimed is not None
            assert claimed.run.id == "locked-run"
        finally:
            await store.close()

        restarted = PostgresEvalStore(
            postgres_dsn,
            min_size=1,
            max_size=2,
            schema_mode=SchemaMode.VALIDATE,
        )
        try:
            assert await restarted.has_outstanding_runs((corpus.target_key,)) is True
            await asyncio.sleep(1.05)
            assert await restarted.has_outstanding_runs((corpus.target_key,)) is True
            reclaimed = await restarted.claim_run(target_key=corpus.target_key, lease_seconds=60)
            assert reclaimed is not None
            assert reclaimed.run.id == "locked-run"
            await _publish_result(restarted, reclaimed.claim, result)
            assert await restarted.has_outstanding_runs((corpus.target_key,)) is False
        finally:
            await restarted.close()

    asyncio.run(exercise())
