from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

POSTGRES_CONTENTION_TABLES = (
    "cayu_budget_settlements",
    "cayu_budget_request_charges",
    "cayu_budget_reservations",
    "cayu_knowledge_embeddings",
    "cayu_task_terminalization_receipts",
    "cayu_completion_decision_application_receipts",
    "cayu_completion_decisions",
    "cayu_completion_verification_claims",
    "cayu_completion_evaluation_runs",
    "cayu_completion_verifier_dispatches",
    "cayu_completion_verifier_profiles",
    "cayu_completion_proposals",
    "cayu_work_attempt_execution_claims",
    "cayu_work_attempt_lifecycle_receipts",
    "cayu_work_attempt_preparation_holds",
    "cayu_work_attempt_admissions",
    "cayu_work_attempts",
    "cayu_task_session_execution_authority",
    "cayu_work_contracts",
    "cayu_recall_item_exposures",
    "cayu_context_exposures",
    "cayu_recall_receipts",
    "cayu_knowledge_publication_receipts",
    "cayu_knowledge_labels",
    "cayu_knowledge_aspects",
    "cayu_knowledge_impact_targets",
    "cayu_knowledge_chunks",
    "cayu_knowledge_revisions",
    "cayu_knowledge_entries",
    "cayu_event_watcher_dead_letters",
    "cayu_event_watcher_state",
    "cayu_budget_reservation_identities",
    "cayu_session_usage",
    "cayu_usage_hourly",
    "cayu_usage_hourly_pending",
    "cayu_tool_usage",
    "cayu_tool_usage_pending",
    "cayu_usage_price_identities",
    "cayu_task_counts",
    "cayu_task_count_changes",
    "cayu_task_prerequisites",
    "cayu_usage_events",
    "cayu_session_summary_dependencies",
    "cayu_session_summaries",
    "cayu_knowledge_lookup_totals",
    "cayu_knowledge_lookup_removals",
    "cayu_knowledge_lookups",
    "cayu_knowledge_entry_order",
    "cayu_trace_events",
    "cayu_child_session_lifecycle_candidates",
    "cayu_events",
    "cayu_session_labels",
    "cayu_targeted_tool_grant_uses",
    "cayu_targeted_tool_grants",
    "cayu_public_authority_aliases",
    "cayu_artifact_index",
    "cayu_artifact_index_stores",
    "cayu_public_authority_alias_key_first_uses",
    "cayu_public_authority_alias_keys",
    "cayu_public_authority_alias_config",
    "cayu_transcript_search_configuration",
    "cayu_transcript_messages",
    "cayu_session_message_queue",
    "cayu_persisted_event_side_effects",
    "cayu_mcp_manifest_baselines",
    "cayu_checkpoints",
    "cayu_session_operations",
    "cayu_external_contents",
    "cayu_local_execution_attempts",
    "cayu_tasks",
    "cayu_participant_session_bindings",
    "cayu_sessions",
    "cayu_eval_case_outcomes",
    "cayu_eval_result_comparisons",
    "cayu_eval_result_summaries",
    "cayu_eval_suite_catalog",
    "cayu_eval_trial_checkpoint_summaries",
    "cayu_eval_baseline_mutations",
    "cayu_eval_baselines",
    "cayu_eval_result_records",
    "cayu_eval_results",
    "cayu_eval_run_trial_checkpoints",
    "cayu_eval_runs",
    "cayu_eval_cases",
    "cayu_eval_suites",
    "cayu_eval_corpora",
    "cayu_storage_retention_entries",
    "cayu_storage_retention_runs",
    "cayu_tool_authorization_grant_uses",
    "cayu_tool_authorization_grants",
    "cayu_agent_snapshot_records",
    "cayu_agent_snapshot_materialization_progress",
    "cayu_agent_snapshot_nodes",
    "cayu_agent_snapshot_roots",
    "cayu_agent_snapshot_root_nodes",
    "cayu_agent_snapshot_bindings",
    "cayu_agent_snapshot_pins",
    "cayu_agent_snapshot_protections",
    "cayu_agent_snapshot_lifecycle_operations",
    "cayu_agent_snapshot_gc_plans",
    "cayu_agent_snapshot_gc_receipts",
    "cayu_task_steps",
    "cayu_task_progress",
    "cayu_eval_run_trial_slots",
    "cayu_schema_migrations",
)


async def drop_cayu_tables(dsn: str) -> None:
    import psycopg

    async with await psycopg.AsyncConnection.connect(dsn) as conn:
        async with conn.cursor() as cur:
            for table in POSTGRES_CONTENTION_TABLES:
                await cur.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
        await conn.commit()


async def recorded_revisions(dsn: str) -> list[tuple[int, str, int]]:
    import psycopg

    async with await psycopg.AsyncConnection.connect(dsn) as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT revision, kind, compatible_from FROM cayu_schema_migrations "
            "ORDER BY revision ASC"
        )
        return [tuple(row) for row in await cur.fetchall()]


async def assert_waiting(task: asyncio.Task[Any], *, seconds: float = 0.1) -> None:
    await asyncio.sleep(seconds)
    assert task.done() is False


@asynccontextmanager
async def hold_advisory_xact_lock(dsn: str, lock_key: int) -> AsyncIterator[None]:
    import psycopg

    async with await psycopg.AsyncConnection.connect(dsn) as conn:
        async with conn.cursor() as cur:
            await cur.execute("SELECT pg_advisory_xact_lock(%s)", (lock_key,))
            yield
        await conn.commit()
