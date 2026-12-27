from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from tests.core._budget_ledger_contract import (
    assert_budget_reservation_store_time_conformance,
    assert_crash_safe_dispatch_and_settlement_outbox,
    assert_idempotent_terminal_settlements,
    assert_load_reservation_reconstructs_exact_record,
    assert_maximum_reservation_ttl_preserves_minimum_timestamp,
    assert_portable_text_boundaries,
    assert_prepriced_reservation_stores_only_durable_billing_identity,
    assert_reservation_identity_collision_is_rejected,
    assert_runtime_manual_model_recovery_settles_dispatched_reservation,
    assert_runtime_publishes_cross_session_ttl_release,
    assert_runtime_reconstructs_dispatch_fence_acknowledgement,
)
from tests.core._execution_unit_fixtures import model_attempt_identity

from cayu._validation import MAX_DURABLE_JSON_INTEGER
from cayu.applications import CayuApp
from cayu.budgets.aggregates import (
    aggregate_usage_metrics_from_event_payload,
    summary_usage_metrics_from_event_payload,
)
from cayu.budgets.base import (
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    BudgetReservationIdentityConflict,
    BudgetWindow,
    InMemoryBudgetLedger,
    InMemoryBudgetStore,
    SessionBudgetStore,
    budget_check_from_events,
    budget_limits_for_session,
    copy_budget_window,
    copy_request_budget_limits,
    events_for_budget_window,
    request_budget_limits_for_session,
)
from cayu.budgets.pricing import (
    ModelPrice,
    PriceBook,
    default_price_book,
    estimate_causal_budget_cost,
    estimate_session_cost,
)
from cayu.budgets.run_limits import RunLimits, copy_run_limits, has_run_limits
from cayu.budgets.usage import (
    ModelCompletionPurpose,
    SessionUsageSummary,
    aggregate_usage_metrics_from_durable_payload,
    build_aggregate_usage_metrics,
    causal_budget_usage_summary,
    combine_session_usage_summaries,
    count_model_steps_with_usage,
    durable_model_completed_payload,
    is_conversational_model_completion_payload,
    normalize_usage_metrics,
    session_usage_summary,
    usage_metrics_from_event_payload,
)
from cayu.events import Event, EventType
from cayu.messages import Message
from cayu.providers import (
    UsageDialect,
    bedrock_billing_identity,
    completed_bedrock_billing_identity,
)
from cayu.runtime.stop_policy import StopDecision, StopLimit, first_reached_limit
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionIdentity
from cayu.sessions.requests import RunRequest
from cayu.storage import SQLiteBudgetLedger, SQLiteSessionStore
from cayu.storage import migrations as schema_migrations
from cayu.vaults import REDACTED_SECRET, SecretRedactor


class MutableClock:
    def __init__(self, value: datetime) -> None:
        self.value = value

    def __call__(self) -> datetime:
        return self.value


def test_combined_usage_summary_preserves_exact_durable_aggregate_counts() -> None:
    first = SessionUsageSummary(
        session_id="session",
        usage=build_aggregate_usage_metrics(
            input_tokens=MAX_DURABLE_JSON_INTEGER,
            total_tokens=MAX_DURABLE_JSON_INTEGER,
        ),
    )
    second = SessionUsageSummary(
        session_id="session",
        usage=build_aggregate_usage_metrics(input_tokens=1, total_tokens=1),
    )

    combined = combine_session_usage_summaries("session", [first, second])
    durable = combined.usage.model_dump(mode="json")

    assert durable["input_tokens"] == str(MAX_DURABLE_JSON_INTEGER + 1)
    assert aggregate_usage_metrics_from_durable_payload(durable) == combined.usage


async def _reserve(ledger, **kwargs):
    kwargs.setdefault("model_attempt_identity", model_attempt_identity())
    return await ledger.reserve(**kwargs)


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({}, False),
        ({"transcript_cursor": 0}, True),
        (
            {"purpose": ModelCompletionPurpose.CONTEXT_COMPACTION.value},
            False,
        ),
        ({"purpose": "future_auxiliary_call"}, False),
        (
            {
                "purpose": ModelCompletionPurpose.CONTEXT_COMPACTION.value,
                "transcript_cursor": 2,
            },
            True,
        ),
        ({"purpose": "future_auxiliary_call", "transcript_cursor": True}, False),
        ({"purpose": "future_auxiliary_call", "transcript_cursor": -1}, False),
        ({"transcript_cursor": "0"}, False),
    ],
    ids=[
        "markerless-cursorless",
        "runtime-cursored-ordinary",
        "context-compaction",
        "future-auxiliary",
        "provider-purpose-collision",
        "boolean-cursor",
        "negative-cursor",
        "string-cursor",
    ],
)
def test_model_completion_context_eligibility_is_fail_closed(
    payload: dict[str, object],
    expected: bool,
) -> None:
    assert is_conversational_model_completion_payload(payload) is expected


def test_durable_completion_projection_drops_only_undurable_metadata() -> None:
    payload = durable_model_completed_payload(
        {
            "model": "gpt-served",
            "provider_metadata": "invalid\x00metadata",
            "usage": {"input_tokens": 10, "output_tokens": 2},
            "usage_metrics": {
                "provider_name": "renamed-openai",
                "model": "gpt-served",
                "input_tokens": 10,
                "output_tokens": 2,
                "total_tokens": 12,
                "cache": {"uncached_input_tokens": 10},
            },
        },
        fallback_fields={
            "provider_name": "renamed-openai",
            "model": "gpt-test",
        },
        unavailable_reason="invalid model completion usage telemetry",
    )

    assert "provider_metadata" not in payload
    assert payload["model"] == "gpt-served"
    assert payload["usage"] == {"input_tokens": 10, "output_tokens": 2}
    assert payload["usage_metrics"]["total_tokens"] == 12
    assert "usage_normalization_failed" not in payload
    assert "usage_unavailable_reason" not in payload


@pytest.mark.parametrize("invalid_text", ["identity\x00", "\ud800"], ids=["nul", "surrogate"])
def test_durable_completion_projection_fails_closed_when_billing_identity_is_lost(
    invalid_text: str,
) -> None:
    payload = durable_model_completed_payload(
        {
            "model": "gpt-served",
            "billing_identity": {
                "provider_name": invalid_text,
                "resource_id": "commercial-model",
                "request_evidence": {},
                "completion_evidence": {},
                "pricing_contexts": [],
            },
            "usage": {"input_tokens": 10, "output_tokens": 2},
            "usage_metrics": {
                "provider_name": "renamed-openai",
                "model": "gpt-served",
                "input_tokens": 10,
                "output_tokens": 2,
                "total_tokens": 12,
                "cache": {"uncached_input_tokens": 10},
            },
        },
        fallback_fields={
            "provider_name": "renamed-openai",
            "model": "gpt-test",
        },
        unavailable_reason="invalid model completion usage telemetry",
    )

    assert "billing_identity" not in payload
    assert payload["usage"] == {"input_tokens": 10, "output_tokens": 2}
    assert "usage_metrics" not in payload
    assert payload["usage_normalization_failed"] is True
    assert payload["usage_unavailable_reason"] == ("invalid model completion usage telemetry")
    cost = estimate_session_cost(
        session_id="lost-billing-identity",
        events=[
            Event(
                type=EventType.MODEL_COMPLETED,
                session_id="lost-billing-identity",
                payload=payload,
            )
        ],
        pricing=PriceBook(
            prices=(
                ModelPrice.fixed(
                    provider_name="renamed-openai",
                    model="gpt-served",
                    input_per_million=Decimal("1"),
                    output_per_million=Decimal("1"),
                ),
            )
        ),
    )
    assert cost.priced_model_steps == 0
    assert cost.unpriced_model_steps == 1
    assert cost.total_cost == 0


@pytest.mark.parametrize("invalid_text", ["10\x00", "\ud800"], ids=["nul", "surrogate"])
def test_durable_completion_projection_keeps_failure_evidence_when_raw_usage_is_undurable(
    invalid_text: str,
) -> None:
    payload = durable_model_completed_payload(
        {
            "model": "gpt-test",
            "usage": {"input_tokens": invalid_text, "output_tokens": 2},
            "usage_normalization_failed": True,
        },
        fallback_fields={
            "provider_name": "renamed-openai",
            "model": "gpt-test",
        },
        unavailable_reason="invalid model completion usage telemetry",
    )

    assert "usage" not in payload
    assert payload["usage_normalization_failed"] is True
    assert payload["usage_unavailable_reason"] == ("invalid model completion usage telemetry")


@pytest.mark.parametrize("invalid_text", ["note\x00", "\ud800"], ids=["nul", "surrogate"])
def test_durable_completion_projection_invalidates_metrics_when_raw_usage_is_lost(
    invalid_text: str,
) -> None:
    payload = durable_model_completed_payload(
        {
            "model": "gpt-test",
            "usage": {
                "input_tokens": 10,
                "output_tokens": 2,
                "provider_note": invalid_text,
            },
            "usage_metrics": {
                "provider_name": "renamed-openai",
                "model": "gpt-test",
                "input_tokens": 10,
                "output_tokens": 2,
                "total_tokens": 12,
                "cache": {"uncached_input_tokens": 10},
            },
        },
        fallback_fields={
            "provider_name": "renamed-openai",
            "model": "gpt-test",
        },
        unavailable_reason="invalid model completion usage telemetry",
    )

    assert "usage" not in payload
    assert "usage_metrics" not in payload
    assert payload["usage_normalization_failed"] is True
    assert payload["usage_unavailable_reason"] == ("invalid model completion usage telemetry")


def test_durable_completion_projection_fails_closed_when_normalized_usage_is_undurable() -> None:
    payload = durable_model_completed_payload(
        {
            "usage_metrics": {
                "provider_name": "renamed-openai",
                "model": "invalid\ud800model",
                "input_tokens": 10,
                "output_tokens": 2,
                "total_tokens": 12,
            }
        },
        fallback_fields={
            "provider_name": "renamed-openai",
            "model": "gpt-test",
        },
        unavailable_reason="invalid model completion usage telemetry",
    )

    assert "usage_metrics" not in payload
    assert payload["usage_normalization_failed"] is True
    assert payload["usage_unavailable_reason"] == ("invalid model completion usage telemetry")


def test_normalize_openai_usage_metrics() -> None:
    metrics = normalize_usage_metrics(
        provider_name="openai",
        model="gpt-5.5",
        raw_usage={
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 60},
            "output_tokens": 20,
            "output_tokens_details": {"reasoning_tokens": 5},
            "total_tokens": 120,
        },
    )

    assert metrics is not None
    assert metrics.provider_name == "openai"
    assert metrics.model == "gpt-5.5"
    assert metrics.input_tokens == 100
    assert metrics.output_tokens == 20
    assert metrics.total_tokens == 120
    assert metrics.reasoning_output_tokens == 5
    assert metrics.cache.read_tokens == 60
    assert metrics.cache.write_tokens == 0
    assert metrics.cache.cached_input_tokens == 60
    assert metrics.cache.uncached_input_tokens == 40


def test_usage_event_promotes_and_validates_the_durable_billing_identity() -> None:
    identity = bedrock_billing_identity(
        invoked_model="global.anthropic.claude-sonnet-4-6",
        source_region="us-east-1",
        resource_type="inference_profile",
        profile_scope="global",
    )
    payload = {
        "billing_identity": identity.model_dump(mode="json"),
        "usage_metrics": {
            "provider_name": "bedrock",
            "model": identity.resource_id,
            "input_tokens": 1,
            "total_tokens": 1,
        },
    }

    metrics = usage_metrics_from_event_payload(payload)

    assert metrics is not None
    assert metrics.billing_identity == identity

    payload["usage_metrics"]["billing_identity"] = identity.model_copy(
        update={
            "request_evidence": {
                **identity.request_evidence,
                "source_region": "us-west-2",
            }
        }
    ).model_dump(mode="json")
    with pytest.raises(ValueError, match="billing identities do not match"):
        usage_metrics_from_event_payload(payload)


def test_normalize_openai_chat_usage_shape() -> None:
    metrics = normalize_usage_metrics(
        provider_name="openai",
        model="gpt-5.5",
        raw_usage={
            "prompt_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 40},
            "completion_tokens": 10,
            "completion_tokens_details": {"reasoning_tokens": 3},
        },
    )

    assert metrics is not None
    assert metrics.input_tokens == 100
    assert metrics.output_tokens == 10
    assert metrics.total_tokens == 110
    assert metrics.reasoning_output_tokens == 3
    assert metrics.cache.read_tokens == 40
    assert metrics.cache.cached_input_tokens == 40
    assert metrics.cache.uncached_input_tokens == 60


def test_normalize_openrouter_usage_preserves_cache_write_and_reasoning_tokens() -> None:
    raw_usage = {
        "prompt_tokens": 100,
        "prompt_tokens_details": {
            "cached_tokens": 40,
            "cache_write_tokens": 10,
        },
        "completion_tokens": 20,
        "completion_tokens_details": {"reasoning_tokens": 7},
        "total_tokens": 120,
        "cost": 0.0123,
        "cost_details": {"upstream_inference_cost": 0.01},
    }

    metrics = normalize_usage_metrics(
        provider_name="openrouter",
        model="anthropic/claude-sonnet-4.6",
        requested_model="openrouter/auto",
        raw_usage=raw_usage,
        usage_dialect=UsageDialect.OPENAI,
    )

    assert metrics is not None
    assert metrics.provider_name == "openrouter"
    assert metrics.requested_model == "openrouter/auto"
    assert metrics.model == "anthropic/claude-sonnet-4.6"
    assert metrics.reasoning_output_tokens == 7
    assert metrics.cache.read_tokens == 40
    assert metrics.cache.write_tokens == 10
    assert metrics.cache.write_unknown_ttl_tokens == 10
    assert metrics.cache.uncached_input_tokens == 50
    # Raw provider cost remains separate completion evidence; it does not enter
    # normalized usage or Cayu's PriceBook estimate inputs.
    assert "cost" not in metrics.model_dump(mode="json")
    assert raw_usage["cost"] == 0.0123
    assert raw_usage["cost_details"] == {"upstream_inference_cost": 0.01}


def test_openrouter_fallback_is_priced_only_by_its_effective_model() -> None:
    metrics = normalize_usage_metrics(
        provider_name="openrouter",
        requested_model="openrouter/auto",
        model="anthropic/claude-sonnet-4.6",
        raw_usage={
            "prompt_tokens": 1_000,
            "completion_tokens": 100,
            "total_tokens": 1_100,
            "cost": 99,
        },
        usage_dialect=UsageDialect.OPENAI,
    )
    assert metrics is not None
    event = Event(
        type=EventType.MODEL_COMPLETED,
        session_id="openrouter-fallback-cost",
        payload={"usage_metrics": metrics.model_dump(mode="json")},
    )

    requested_only = estimate_session_cost(
        session_id="openrouter-fallback-cost",
        events=[event],
        pricing=PriceBook(
            prices=(
                ModelPrice.fixed(
                    provider_name="openrouter",
                    model="openrouter/auto",
                    input_per_million=Decimal("1"),
                    output_per_million=Decimal("1"),
                ),
            )
        ),
    )
    effective = estimate_session_cost(
        session_id="openrouter-fallback-cost",
        events=[event],
        pricing=PriceBook(
            prices=(
                ModelPrice.fixed(
                    provider_name="openrouter",
                    model="anthropic/claude-sonnet-4.6",
                    input_per_million=Decimal("1"),
                    output_per_million=Decimal("1"),
                ),
            )
        ),
    )

    assert requested_only.priced_model_steps == 0
    assert requested_only.unpriced_model_steps == 1
    assert requested_only.total_cost == 0
    assert effective.priced_model_steps == 1
    assert effective.unpriced_model_steps == 0
    assert effective.line_items[0].model == "anthropic/claude-sonnet-4.6"
    assert effective.line_items[0].requested_model == "openrouter/auto"
    assert effective.total_cost == Decimal("0.0011")


def test_normalize_openrouter_usage_rejects_cache_write_larger_than_prompt() -> None:
    assert (
        normalize_usage_metrics(
            provider_name="openrouter",
            model="vendor/model",
            raw_usage={
                "prompt_tokens": 3,
                "prompt_tokens_details": {
                    "cached_tokens": 2,
                    "cache_write_tokens": 2,
                },
                "completion_tokens": 0,
            },
            usage_dialect=UsageDialect.OPENAI,
        )
        is None
    )


@pytest.mark.parametrize(
    ("input_tokens", "cached_tokens", "expected_uncached"),
    [(100, 0, 100), (100, 40, 60), (100, 100, 0)],
)
def test_declared_openai_usage_partitions_every_input_token_once(
    input_tokens: int,
    cached_tokens: int,
    expected_uncached: int,
) -> None:
    metrics = normalize_usage_metrics(
        provider_name="renamed-gateway",
        model="gpt",
        raw_usage={
            "input_tokens": input_tokens,
            "output_tokens": 0,
            "input_tokens_details": {"cached_tokens": cached_tokens},
        },
        usage_dialect=UsageDialect.OPENAI,
    )

    assert metrics is not None
    assert metrics.cache.read_tokens == cached_tokens
    assert metrics.cache.cached_input_tokens == cached_tokens
    assert metrics.cache.uncached_input_tokens == expected_uncached
    assert metrics.cache.read_tokens + metrics.cache.uncached_input_tokens == input_tokens


def test_generic_openai_shaped_usage_keeps_all_input_billable_at_the_ordinary_rate() -> None:
    metrics = normalize_usage_metrics(
        provider_name="unknown-gateway",
        model="unknown-model",
        raw_usage={
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 80},
        },
    )

    assert metrics is not None
    assert metrics.input_tokens == 100
    assert metrics.cache.read_tokens == 0
    assert metrics.cache.cached_input_tokens == 0
    assert metrics.cache.uncached_input_tokens == 100


@pytest.mark.parametrize(
    "raw_usage",
    [
        {"input_tokens": "100", "output_tokens": 20},
        {"input_tokens": True, "output_tokens": 20},
        {"input_tokens": -1, "output_tokens": 20},
        {"input_tokens": 100, "prompt_tokens": 200, "output_tokens": 20},
        {"input_tokens": 100, "output_tokens": 10, "completion_tokens": 20},
        {"input_tokens": 100, "output_tokens": 20, "total_tokens": 119},
        {
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_read_input_tokens": "80",
        },
        {
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_creation_input_tokens": -1,
        },
        {
            "input_tokens": 100,
            "prompt_tokens": 200,
            "output_tokens": 1,
            "total_tokens": 201,
            "input_tokens_details": {"cached_tokens": 80},
        },
        {
            "input_tokens": 100,
            "prompt_tokens": 200,
            "output_tokens": 1,
            "total_tokens": 201,
            "input_tokens_details": {},
        },
        {
            "input_tokens": 100,
            "output_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 120,
            "input_tokens_details": {"cached_tokens": 80},
        },
        {
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 119,
            "input_tokens_details": {"cached_tokens": 80},
        },
    ],
    ids=(
        "malformed-input-string-without-details",
        "malformed-input-bool-without-details",
        "malformed-input-negative-without-details",
        "input-aliases-without-details",
        "output-aliases-without-details",
        "total-without-details",
        "malformed-inferred-cache-read",
        "malformed-inferred-cache-write",
        "input-aliases",
        "input-aliases-empty-details",
        "output-aliases",
        "total",
    ),
)
def test_generic_openai_shaped_usage_rejects_contradictory_primary_counters(
    raw_usage: dict[str, object],
) -> None:
    assert (
        normalize_usage_metrics(
            provider_name="unknown-gateway",
            model="unknown-model",
            raw_usage=raw_usage,
        )
        is None
    )


@pytest.mark.parametrize(
    "raw_usage",
    [
        {"input_tokens": 100, "total_tokens": 100},
        {"output_tokens": 20, "total_tokens": 20},
    ],
    ids=("missing-output", "missing-input"),
)
def test_declared_openai_usage_requires_both_primary_counters(
    raw_usage: dict[str, object],
) -> None:
    assert (
        normalize_usage_metrics(
            provider_name="renamed-gateway",
            model="gpt",
            raw_usage=raw_usage,
            usage_dialect=UsageDialect.OPENAI,
        )
        is None
    )


@pytest.mark.parametrize(
    "raw_usage",
    [
        {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 101}},
        {"input_tokens": 100, "input_tokens_details": {"cached_tokens": -1}},
        {"input_tokens": 100, "input_tokens_details": {"cached_tokens": "80"}},
        {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 80},
            "prompt_tokens_details": {"cached_tokens": 70},
        },
        {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 80},
            "cache_read_input_tokens": 70,
        },
        {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 80},
            "cache_read_input_tokens": -1,
        },
        {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 80},
            "cache_read_input_tokens": "80",
        },
        {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 80},
            "cache_read_input_tokens": True,
        },
        {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 80},
            "cache_creation_input_tokens": 10,
        },
        {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 80},
            "cache_creation_input_tokens": -1,
        },
        {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 80},
            "cache_creation_input_tokens": "10",
        },
        {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 80},
            "cache_creation_input_tokens": True,
        },
        {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 80},
            "cache_creation": {"ephemeral_5m_input_tokens": "10"},
        },
        {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 80},
            "cache_details": [{"input_tokens": -1}],
        },
        {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 80},
            "cache_details": ["invalid"],
        },
        {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 80},
            "cache_details": [{"ttl": "5m"}],
        },
        {"input_tokens": "100", "output_tokens": 1},
        {"input_tokens": True, "output_tokens": 1},
        {"input_tokens": -1, "output_tokens": 1},
        {"input_tokens": 50, "prompt_tokens": 100, "output_tokens": 1},
        {"input_tokens": 100, "prompt_tokens": "100", "output_tokens": 1},
        {"input_tokens": 100, "output_tokens": "20"},
        {"input_tokens": 100, "output_tokens": True},
        {"input_tokens": 100, "output_tokens": -1},
        {"input_tokens": 100, "output_tokens": 10, "completion_tokens": 20},
        {"input_tokens": 100, "output_tokens": 20, "total_tokens": "120"},
        {"input_tokens": 100, "output_tokens": 20, "total_tokens": 119},
    ],
)
def test_declared_openai_usage_rejects_malformed_or_contradictory_counters(
    raw_usage: dict[str, object],
) -> None:
    assert (
        normalize_usage_metrics(
            provider_name="renamed-gateway",
            model="gpt",
            raw_usage={"output_tokens": 0, **raw_usage},
            usage_dialect=UsageDialect.OPENAI,
        )
        is None
    )


def test_declared_openai_usage_counts_equivalent_duplicate_cache_counters_once() -> None:
    metrics = normalize_usage_metrics(
        provider_name="renamed-gateway",
        model="gpt",
        raw_usage={
            "input_tokens": 100,
            "prompt_tokens": 100,
            "output_tokens": 20,
            "completion_tokens": 20,
            "total_tokens": 120,
            "input_tokens_details": {"cached_tokens": 80},
            "prompt_tokens_details": {"cached_tokens": 80},
            "cache_read_input_tokens": 80,
            "cache_creation_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0},
            "cache_details": [],
        },
        usage_dialect=UsageDialect.OPENAI,
    )

    assert metrics is not None
    assert metrics.input_tokens == 100
    assert metrics.output_tokens == 20
    assert metrics.total_tokens == 120
    assert metrics.cache.read_tokens == 80
    assert metrics.cache.uncached_input_tokens == 20


def test_declared_openai_usage_accepts_explicit_zero_cache_counters_without_details() -> None:
    metrics = normalize_usage_metrics(
        provider_name="renamed-gateway",
        model="gpt",
        raw_usage={
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        },
        usage_dialect=UsageDialect.OPENAI,
    )

    assert metrics is not None
    assert metrics.input_tokens == 100
    assert metrics.cache.read_tokens == 0
    assert metrics.cache.uncached_input_tokens == 100


@pytest.mark.parametrize(
    ("provider_name", "usage_dialect", "raw_usage"),
    [
        (
            "renamed-openai",
            UsageDialect.OPENAI,
            {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        ),
        (
            "anthropic",
            UsageDialect.AUTO,
            {"input_tokens": 0, "output_tokens": 0},
        ),
        (
            "renamed-anthropic",
            UsageDialect.ANTHROPIC,
            {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        ),
        (
            "gemini-gateway",
            UsageDialect.GEMINI,
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        ),
        (
            "generic-gateway",
            UsageDialect.GENERIC,
            {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        ),
    ],
    ids=("openai", "anthropic-name", "anthropic-declared", "gemini", "generic"),
)
def test_authoritative_usage_accepts_explicit_zero_primary_counters(
    provider_name: str,
    usage_dialect: UsageDialect,
    raw_usage: dict[str, int],
) -> None:
    metrics = normalize_usage_metrics(
        provider_name=provider_name,
        model="test-model",
        raw_usage=raw_usage,
        usage_dialect=usage_dialect,
    )

    assert metrics is not None
    assert metrics.input_tokens == 0
    assert metrics.output_tokens == 0
    assert metrics.total_tokens == 0
    assert metrics.cache.read_tokens == 0
    assert metrics.cache.uncached_input_tokens == 0


@pytest.mark.parametrize(
    ("provider_name", "usage_dialect", "raw_usage"),
    [
        ("anthropic", UsageDialect.ANTHROPIC, {}),
        ("anthropic", UsageDialect.ANTHROPIC, {"input_tokens": 0}),
        (
            "unknown-gateway",
            UsageDialect.AUTO,
            {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        ),
    ],
    ids=("empty", "incomplete", "unknown-auto-dialect"),
)
def test_zero_usage_requires_complete_authoritative_primary_counters(
    provider_name: str,
    usage_dialect: UsageDialect,
    raw_usage: dict[str, int],
) -> None:
    assert (
        normalize_usage_metrics(
            provider_name=provider_name,
            model="test-model",
            raw_usage=raw_usage,
            usage_dialect=usage_dialect,
        )
        is None
    )


@pytest.mark.parametrize(
    "output_details",
    [
        {"thinking_tokens": 1},
        {"thinking_tokens": "1"},
        {"thinking_tokens": True},
        {"thinking_tokens": -1},
        {"reasoning_tokens": 1, "thinking_tokens": 2},
    ],
    ids=("exceeds-output", "string", "boolean", "negative", "conflicting-aliases"),
)
@pytest.mark.parametrize(
    ("provider_name", "usage_dialect"),
    [
        ("anthropic", UsageDialect.ANTHROPIC),
        ("generic-gateway", UsageDialect.GENERIC),
    ],
    ids=("anthropic", "generic"),
)
def test_authoritative_zero_usage_rejects_contradictory_thinking_evidence(
    provider_name: str,
    usage_dialect: UsageDialect,
    output_details: dict[str, object],
) -> None:
    assert (
        normalize_usage_metrics(
            provider_name=provider_name,
            model="test-model",
            raw_usage={
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "output_tokens_details": output_details,
            },
            usage_dialect=usage_dialect,
        )
        is None
    )


def test_declared_generic_usage_accepts_coherent_thinking_evidence() -> None:
    metrics = normalize_usage_metrics(
        provider_name="generic-gateway",
        model="test-model",
        raw_usage={
            "input_tokens": 1,
            "output_tokens": 2,
            "total_tokens": 3,
            "output_tokens_details": {"thinking_tokens": 1},
        },
        usage_dialect=UsageDialect.GENERIC,
    )

    assert metrics is not None
    assert metrics.output_tokens == 2
    assert metrics.total_tokens == 3
    assert metrics.reasoning_output_tokens == 1


@pytest.mark.parametrize("nullable_details_key", ["input_tokens_details", "prompt_tokens_details"])
def test_declared_openai_usage_treats_nullable_cache_details_as_absent(
    nullable_details_key: str,
) -> None:
    metrics = normalize_usage_metrics(
        provider_name="renamed-gateway",
        model="gpt",
        raw_usage={
            "input_tokens": 100,
            nullable_details_key: None,
            "output_tokens": 20,
        },
        usage_dialect=UsageDialect.OPENAI,
    )

    assert metrics is not None
    assert metrics.input_tokens == 100
    assert metrics.output_tokens == 20
    assert metrics.cache.read_tokens == 0
    assert metrics.cache.uncached_input_tokens == 100


@pytest.mark.parametrize("details_key", ["input_tokens_details", "prompt_tokens_details"])
def test_declared_openai_usage_treats_nullable_cached_counter_as_absent(
    details_key: str,
) -> None:
    metrics = normalize_usage_metrics(
        provider_name="renamed-gateway",
        model="gpt",
        raw_usage={
            "input_tokens": 100,
            "output_tokens": 20,
            details_key: {"cached_tokens": None},
        },
        usage_dialect=UsageDialect.OPENAI,
    )

    assert metrics is not None
    assert metrics.input_tokens == 100
    assert metrics.output_tokens == 20
    assert metrics.cache.read_tokens == 0
    assert metrics.cache.uncached_input_tokens == 100


@pytest.mark.parametrize(
    "output_details",
    [
        {"reasoning_tokens": "10"},
        {"reasoning_tokens": True},
        {"reasoning_tokens": -1},
        {"reasoning_tokens": 11},
        {"reasoning_tokens": 5, "thinking_tokens": 4},
    ],
    ids=("string", "boolean", "negative", "exceeds-output", "conflicting-aliases"),
)
def test_declared_openai_usage_rejects_malformed_reasoning_details(
    output_details: dict[str, object],
) -> None:
    assert (
        normalize_usage_metrics(
            provider_name="renamed-gateway",
            model="gpt",
            raw_usage={
                "input_tokens": 100,
                "output_tokens": 10,
                "output_tokens_details": output_details,
            },
            usage_dialect=UsageDialect.OPENAI,
        )
        is None
    )


@pytest.mark.parametrize(
    ("details_key", "counter_key"),
    [
        ("output_tokens_details", "reasoning_tokens"),
        ("completion_tokens_details", "reasoning_tokens"),
        ("output_tokens_details", "thinking_tokens"),
        ("completion_tokens_details", "thinking_tokens"),
    ],
)
def test_declared_openai_usage_treats_nullable_reasoning_counter_as_absent(
    details_key: str,
    counter_key: str,
) -> None:
    metrics = normalize_usage_metrics(
        provider_name="renamed-gateway",
        model="gpt",
        raw_usage={
            "input_tokens": 100,
            "output_tokens": 10,
            details_key: {counter_key: None},
        },
        usage_dialect=UsageDialect.OPENAI,
    )

    assert metrics is not None
    assert metrics.reasoning_output_tokens == 0


@pytest.mark.parametrize("usage_dialect", [UsageDialect.AUTO, UsageDialect.GENERIC])
def test_undeclared_usage_rejects_matching_mixed_cache_evidence(
    usage_dialect: UsageDialect,
) -> None:
    assert (
        normalize_usage_metrics(
            provider_name="unknown-gateway",
            model="unknown-model",
            raw_usage={
                "input_tokens": 100,
                "output_tokens": 20,
                "input_tokens_details": {"cached_tokens": 80},
                "cache_read_input_tokens": 80,
            },
            usage_dialect=usage_dialect,
        )
        is None
    )


@pytest.mark.parametrize(
    ("usage_dialect", "expected_input_tokens", "expected_uncached_input_tokens"),
    [
        (UsageDialect.OPENAI, 100, 20),
        (UsageDialect.ANTHROPIC, 180, 100),
    ],
)
def test_authoritative_dialect_resolves_matching_mixed_cache_evidence(
    usage_dialect: UsageDialect,
    expected_input_tokens: int,
    expected_uncached_input_tokens: int,
) -> None:
    metrics = normalize_usage_metrics(
        provider_name="unknown-gateway",
        model="unknown-model",
        raw_usage={
            "input_tokens": 100,
            "output_tokens": 20,
            "input_tokens_details": {"cached_tokens": 80},
            "cache_read_input_tokens": 80,
        },
        usage_dialect=usage_dialect,
    )

    assert metrics is not None
    assert metrics.input_tokens == expected_input_tokens
    assert metrics.total_tokens == expected_input_tokens + 20
    assert metrics.cache.read_tokens == 80
    assert metrics.cache.cached_input_tokens == 80
    assert metrics.cache.uncached_input_tokens == expected_uncached_input_tokens
    assert (
        metrics.cache.cached_input_tokens + metrics.cache.uncached_input_tokens
        == metrics.input_tokens
    )


@pytest.mark.parametrize(
    "raw_usage",
    [
        {
            "input_tokens": 100,
            "output_tokens": 20,
            "input_tokens_details": {"cached_tokens": 80},
            "cache_read_input_tokens": 70,
        },
        {
            "input_tokens": 100,
            "output_tokens": 20,
            "input_tokens_details": {"cached_tokens": "80"},
            "cache_read_input_tokens": 80,
        },
        {
            "input_tokens": 100,
            "output_tokens": 20,
            "input_tokens_details": "invalid",
            "cache_read_input_tokens": 80,
        },
        {
            "input_tokens": 100,
            "output_tokens": 20,
            "input_tokens_details": {"cached_tokens": 80},
            "cache_read_input_tokens": "80",
        },
        {
            "input_tokens": 100,
            "output_tokens": 20,
            "input_tokens_details": {"cached_tokens": 80},
            "cache_creation_input_tokens": 10,
        },
    ],
    ids=(
        "conflicting-read-counters",
        "malformed-nested-read",
        "malformed-nested-details",
        "malformed-top-level-read",
        "nested-read-without-top-level-read",
    ),
)
def test_auto_usage_rejects_unreconciled_mixed_cache_evidence(
    raw_usage: dict[str, object],
) -> None:
    assert (
        normalize_usage_metrics(
            provider_name="unknown-gateway",
            model="unknown-model",
            raw_usage=raw_usage,
        )
        is None
    )


def test_durable_normalization_failure_is_not_reinterpreted_from_raw_usage() -> None:
    payload = {
        "provider_name": "renamed-openai",
        "usage_normalization_failed": True,
        "usage_metrics": {
            "input_tokens": 1,
            "cache": {"uncached_input_tokens": 1},
        },
        "usage": {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 80},
            "cache_read_input_tokens": 70,
        },
    }
    event = Event(
        type=EventType.MODEL_COMPLETED,
        session_id="session_1",
        payload=payload,
    )

    assert usage_metrics_from_event_payload(payload) is None
    assert aggregate_usage_metrics_from_event_payload(payload) is None
    assert summary_usage_metrics_from_event_payload(payload) is None

    summary = session_usage_summary("session_1", [event])
    decision = first_reached_limit(
        limits=RunLimits(max_total_tokens=1),
        usage=summary,
        elapsed_seconds=0,
    )

    assert count_model_steps_with_usage([event]) == 0
    assert summary.model_steps == 1
    assert summary.usage.total_tokens == 0
    assert decision is None


def test_budget_policy_validates_scope_keys_and_keeps_duplicate_entries_distinct() -> None:
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="fake",
                model="fake-model",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("1"),
            ),
        )
    )

    policy = BudgetPolicy(
        limits=(
            BudgetLimit(
                scope="app",
                max_estimated_cost=Decimal("1"),
                pricing=pricing,
            ),
            BudgetLimit(
                scope="agent",
                key="builder",
                max_estimated_cost=Decimal("2"),
                pricing=pricing,
            ),
            BudgetLimit(
                scope="causal",
                key="job_1",
                max_estimated_cost=Decimal("3"),
                pricing=pricing,
            ),
        )
    )

    assert len(policy.limits) == 3
    tiered_policy = BudgetPolicy(
        limits=(
            BudgetLimit(
                scope="app",
                max_estimated_cost=Decimal("1"),
                pricing=pricing,
                action="notify",
            ),
            BudgetLimit(
                scope="app",
                max_estimated_cost=Decimal("2"),
                pricing=pricing,
                action="interrupt",
            ),
        )
    )
    assert [limit.action for limit in tiered_policy.limits] == ["notify", "interrupt"]
    from_mapping = BudgetPolicy(
        limits=(
            {
                "scope": "app",
                "max_estimated_cost": "3",
                "pricing": pricing.model_dump(mode="json"),
            },
        )
    )
    assert from_mapping.limits[0].max_estimated_cost == Decimal("3")
    with pytest.raises(ValueError, match="must not set key"):
        BudgetLimit(
            scope="app",
            key="global",
            max_estimated_cost=Decimal("1"),
            pricing=pricing,
        )
    with pytest.raises(ValueError, match="require key"):
        BudgetLimit(
            scope="agent",
            max_estimated_cost=Decimal("1"),
            pricing=pricing,
        )
    with pytest.raises(ValueError, match="require key"):
        BudgetLimit(
            scope="causal",
            max_estimated_cost=Decimal("1"),
            pricing=pricing,
        )
    duplicate_policy = BudgetPolicy(
        limits=(
            BudgetLimit(
                scope="app",
                max_estimated_cost=Decimal("1"),
                pricing=pricing,
            ),
            BudgetLimit(
                scope="app",
                max_estimated_cost=Decimal("1"),
                pricing=pricing,
            ),
        )
    )
    first_resolution = budget_limits_for_session(
        policy=duplicate_policy,
        agent_name="assistant",
        causal_budget_id="job_1",
    )
    reconstructed_resolution = budget_limits_for_session(
        policy=BudgetPolicy.model_validate(duplicate_policy.model_dump(mode="json")),
        agent_name="assistant",
        causal_budget_id="job_1",
    )
    assert first_resolution[0].budget_limit_id != first_resolution[1].budget_limit_id
    assert [limit.budget_limit_id for limit in reconstructed_resolution] == [
        limit.budget_limit_id for limit in first_resolution
    ]
    with pytest.raises(ValueError, match="request-scoped"):
        BudgetPolicy(
            limits=(
                BudgetLimit(
                    scope="session",
                    max_estimated_cost=Decimal("1"),
                    pricing=pricing,
                ),
            )
        )
    with pytest.raises(ValueError, match="require priced"):
        BudgetLimit(
            scope="app",
            max_estimated_cost=Decimal("1"),
            pricing=pricing,
            allow_unpriced=True,
            reservation=BudgetReservation(max_input_tokens=1, max_output_tokens=0),
        )
    with pytest.raises(ValueError, match="action='interrupt'"):
        BudgetLimit(
            scope="app",
            max_estimated_cost=Decimal("1"),
            pricing=pricing,
            action="notify",
            reservation=BudgetReservation(max_input_tokens=1, max_output_tokens=0),
        )


def test_budget_window_calendar_bounds_and_storage_key() -> None:
    window = BudgetWindow.calendar(period="day", timezone="America/New_York")
    since, until = window.bounds(now=datetime(2026, 6, 19, 13, 30, tzinfo=UTC))

    assert window.storage_key == "calendar:day:America/New_York"
    assert since == datetime(2026, 6, 19, 4, 0, tzinfo=UTC)
    assert until == datetime(2026, 6, 20, 4, 0, tzinfo=UTC)

    copied = BudgetWindow.model_validate({"kind": "calendar", "period": "month", "timezone": "UTC"})
    assert copied.storage_key == "calendar:month:UTC"
    assert copy_budget_window("calendar:week:UTC") == BudgetWindow.calendar(
        period="week",
        timezone="UTC",
    )
    assert BudgetWindow.calendar(period="week", timezone="UTC").bounds(
        now=datetime(2026, 6, 19, 13, 30, tzinfo=UTC)
    ) == (
        datetime(2026, 6, 15, 0, 0, tzinfo=UTC),
        datetime(2026, 6, 22, 0, 0, tzinfo=UTC),
    )


def test_budget_window_rejects_invalid_calendar_fields() -> None:
    with pytest.raises(ValueError, match="Unknown budget window timezone"):
        BudgetWindow.calendar(period="day", timezone="Not/AZone")
    with pytest.raises(ValueError, match="Calendar budget windows require timezone"):
        BudgetWindow(kind="calendar", period="day")
    with pytest.raises(ValueError, match="Rolling budget windows must not set calendar details"):
        BudgetWindow(kind="rolling", duration_seconds=60, timezone="UTC")


def _reservation_budget_limit(
    max_cost: str = "1",
    *,
    window: BudgetWindow | str | None = None,
    key: str | None = None,
) -> BudgetLimit:
    return BudgetLimit(
        scope="app" if key is None else "agent",
        key=key,
        max_estimated_cost=Decimal(max_cost),
        window=BudgetWindow.all_time() if window is None else window,
        pricing=PriceBook(
            prices=(
                ModelPrice.fixed(
                    provider_name="fake",
                    model="fake-model",
                    input_per_million=Decimal("1"),
                    output_per_million=Decimal("2"),
                    cache_read_input_per_million=Decimal("0.25"),
                    cache_write_input_per_million=Decimal("1.25"),
                ),
            )
        ),
        reservation=BudgetReservation(
            max_input_tokens=100_000,
            max_output_tokens=50_000,
            max_cache_read_input_tokens=40_000,
            max_cache_write_input_tokens=8_000,
        ),
    )


def test_budget_reservation_requires_reserved_tokens() -> None:
    with pytest.raises(ValueError, match="at least one token"):
        BudgetReservation(max_input_tokens=0, max_output_tokens=0)


def test_in_memory_budget_ledger_reserves_reconciles_and_releases() -> None:
    async def run():
        ledger = InMemoryBudgetLedger()
        limit = _reservation_budget_limit(max_cost="0.50")
        first = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_1",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        assert first.accepted is True
        assert first.requested == Decimal("0.22")
        assert first.record is not None
        second = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_2",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        assert second.accepted is True
        third = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_3",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        assert third.accepted is False
        reconciled = await ledger.reconcile(
            reservation_id=first.record.reservation_id,
            actual_amount=Decimal("0.05"),
            reason="actual usage",
        )
        assert reconciled.status == "reconciled"
        assert reconciled.released_amount == Decimal("0.17")
        retry = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_3",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        assert retry.accepted is True
        assert retry.record is not None
        released = await ledger.release(
            reservation_id=retry.record.reservation_id,
            reason="model failed",
        )
        assert released.status == "released"
        return third, retry, released

    third, retry, released = asyncio.run(run())

    assert "reservation failed" in third.message.lower()
    assert retry.actual == Decimal("0.49")
    assert released.released_amount == Decimal("0.22")


def test_in_memory_budget_ledger_terminal_settlements_are_idempotent() -> None:
    clock = MutableClock(datetime(2026, 1, 1, tzinfo=UTC))
    asyncio.run(
        assert_idempotent_terminal_settlements(
            InMemoryBudgetLedger(clock=clock),
            _reservation_budget_limit(
                max_cost="0.25",
                window=BudgetWindow.rolling(seconds=60),
            ),
            clock=clock,
        )
    )


def test_in_memory_budget_ledger_supports_runtime_manual_model_recovery() -> None:
    asyncio.run(
        assert_runtime_manual_model_recovery_settles_dispatched_reservation(
            InMemoryBudgetLedger(reservation_ttl_seconds=None),
            _reservation_budget_limit(max_cost="1"),
        )
    )


def test_in_memory_budget_ledger_reconstructs_reservations_by_identity() -> None:
    asyncio.run(
        assert_load_reservation_reconstructs_exact_record(
            InMemoryBudgetLedger(),
            _reservation_budget_limit(max_cost="0.25"),
        )
    )


def test_in_memory_budget_ledger_has_crash_safe_settlement_outbox() -> None:
    clock = MutableClock(datetime(2026, 1, 1, tzinfo=UTC))
    asyncio.run(
        assert_crash_safe_dispatch_and_settlement_outbox(
            InMemoryBudgetLedger(clock=clock, reservation_ttl_seconds=60),
            _reservation_budget_limit(max_cost="0.25"),
            clock=clock,
            ttl_seconds=60,
        )
    )


def test_in_memory_budget_ledger_uses_store_time_for_reservation_leases() -> None:
    clock = MutableClock(datetime(2026, 1, 1, tzinfo=UTC))
    asyncio.run(
        assert_budget_reservation_store_time_conformance(
            InMemoryBudgetLedger(clock=clock, reservation_ttl_seconds=60),
            _reservation_budget_limit(max_cost="0.25"),
            clock=clock,
            ttl_seconds=60,
        )
    )


def test_in_memory_budget_ledger_maximum_ttl_preserves_minimum_timestamp() -> None:
    clock = MutableClock(datetime.min.replace(tzinfo=UTC))
    asyncio.run(
        assert_maximum_reservation_ttl_preserves_minimum_timestamp(
            InMemoryBudgetLedger(
                clock=clock,
                reservation_ttl_seconds=MAX_DURABLE_JSON_INTEGER,
            ),
            _reservation_budget_limit(max_cost="0.25"),
        )
    )


def test_in_memory_budget_ledger_separates_pricing_and_durable_billing_identity() -> None:
    asyncio.run(
        assert_prepriced_reservation_stores_only_durable_billing_identity(
            InMemoryBudgetLedger(),
        )
    )


def test_in_memory_budget_ledger_reconstructs_dispatch_fence_acknowledgement() -> None:
    asyncio.run(
        assert_runtime_reconstructs_dispatch_fence_acknowledgement(
            InMemoryBudgetLedger(),
            _reservation_budget_limit(max_cost="0.25"),
        )
    )


def test_in_memory_budget_ledger_publishes_cross_session_ttl_release() -> None:
    clock = MutableClock(datetime(2026, 1, 1, tzinfo=UTC))
    asyncio.run(
        assert_runtime_publishes_cross_session_ttl_release(
            InMemoryBudgetLedger(clock=clock, reservation_ttl_seconds=60),
            _reservation_budget_limit(max_cost="0.25"),
            clock=clock,
            ttl_seconds=60,
        )
    )


def test_in_memory_budget_ledger_rejects_reservation_identity_collision() -> None:
    asyncio.run(
        assert_reservation_identity_collision_is_rejected(
            InMemoryBudgetLedger(),
            _reservation_budget_limit(max_cost="1"),
        )
    )


def test_in_memory_budget_ledger_rejects_nonportable_text() -> None:
    asyncio.run(
        assert_portable_text_boundaries(
            InMemoryBudgetLedger(),
            _reservation_budget_limit(max_cost="0.25"),
        )
    )


def test_in_memory_budget_ledger_window_bounds_active_reservations() -> None:
    async def run():
        clock = MutableClock(datetime(2026, 1, 1, 12, 0, tzinfo=UTC))
        ledger = InMemoryBudgetLedger(clock=clock)
        rolling_limit = _reservation_budget_limit(
            max_cost="0.25",
            window=BudgetWindow.rolling(seconds=60),
        )
        all_time_limit = _reservation_budget_limit(max_cost="0.25")
        rolling_first = await _reserve(
            ledger,
            limit=rolling_limit,
            session_id="sess_rolling_1",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        all_time_first = await _reserve(
            ledger,
            limit=all_time_limit,
            session_id="sess_all_time_1",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        clock.value = datetime(2026, 1, 1, 12, 0, 30, tzinfo=UTC)
        blocked_now = await _reserve(
            ledger,
            limit=rolling_limit,
            session_id="sess_rolling_blocked",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        clock.value = datetime(2026, 1, 1, 12, 2, tzinfo=UTC)
        rolling_second = await _reserve(
            ledger,
            limit=rolling_limit,
            session_id="sess_rolling_2",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        all_time_second = await _reserve(
            ledger,
            limit=all_time_limit,
            session_id="sess_all_time_2",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        return rolling_first, blocked_now, rolling_second, all_time_first, all_time_second

    rolling_first, blocked_now, rolling_second, all_time_first, all_time_second = asyncio.run(run())

    assert rolling_first.accepted is True
    assert blocked_now.accepted is False
    assert blocked_now.actual == Decimal("0.44")
    assert rolling_second.accepted is False
    assert rolling_second.actual == Decimal("0.44")
    assert all_time_first.accepted is True
    assert all_time_second.accepted is False
    assert all_time_second.actual == Decimal("0.44")


def test_in_memory_budget_ledger_uses_reconciliation_time_for_rolling_window() -> None:
    async def run():
        clock = MutableClock(datetime(2026, 1, 1, 12, 0, tzinfo=UTC))
        ledger = InMemoryBudgetLedger(clock=clock)
        limit = _reservation_budget_limit(
            max_cost="0.25",
            window=BudgetWindow.rolling(seconds=60),
        )
        first = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_1",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        assert first.record is not None
        await ledger.reconcile(
            reservation_id=first.record.reservation_id,
            actual_amount=Decimal("0.22"),
            occurred_at=datetime(2026, 1, 1, 12, 2, tzinfo=UTC),
        )
        clock.value = datetime(2026, 1, 1, 12, 2, 30, tzinfo=UTC)
        blocked = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_2",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        clock.value = datetime(2026, 1, 1, 12, 3, 1, tzinfo=UTC)
        accepted = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_3",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        return blocked, accepted

    blocked, accepted = asyncio.run(run())

    assert blocked.accepted is False
    assert blocked.actual == Decimal("0.44")
    assert accepted.accepted is True
    assert accepted.actual == Decimal("0.22")


def test_in_memory_budget_ledger_uses_reconciliation_time_for_calendar_window() -> None:
    async def run():
        clock = MutableClock(datetime(2026, 1, 1, 12, 0, tzinfo=UTC))
        ledger = InMemoryBudgetLedger(clock=clock)
        limit = _reservation_budget_limit(
            max_cost="0.25",
            window=BudgetWindow.calendar(period="day", timezone="UTC"),
        )
        first = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_1",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        assert first.record is not None
        await ledger.reconcile(
            reservation_id=first.record.reservation_id,
            actual_amount=Decimal("0.22"),
            occurred_at=datetime(2026, 1, 1, 23, 59, tzinfo=UTC),
        )
        clock.value = datetime(2026, 1, 2, 0, 1, tzinfo=UTC)
        next_day = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_2",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        active = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_3",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        return next_day, active

    next_day, active = asyncio.run(run())

    assert next_day.accepted is True
    assert active.accepted is False
    assert active.actual == Decimal("0.44")


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_budget_ledgers_keep_active_reservation_across_calendar_boundary(
    tmp_path,
    backend: str,
) -> None:
    async def run():
        clock = MutableClock(datetime(2026, 1, 1, 23, 59, tzinfo=UTC))
        ledger = (
            InMemoryBudgetLedger(clock=clock)
            if backend == "memory"
            else SQLiteBudgetLedger(tmp_path / "budget.sqlite", clock=clock)
        )
        try:
            limit = _reservation_budget_limit(
                max_cost="0.25",
                window=BudgetWindow.calendar(period="day", timezone="UTC"),
            )
            first = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_before_midnight",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            clock.value = datetime(2026, 1, 2, 0, 1, tzinfo=UTC)
            blocked = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_after_midnight",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            return first, blocked
        finally:
            close = getattr(ledger, "close", None)
            if close is not None:
                await close()

    first, blocked = asyncio.run(run())

    assert first.accepted is True
    assert blocked.accepted is False
    assert blocked.actual == Decimal("0.44")


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_budget_ledgers_accept_maximum_durable_ttl_without_overflow(
    tmp_path,
    backend: str,
) -> None:
    async def run() -> None:
        clock = MutableClock(datetime(2026, 1, 1, tzinfo=UTC))
        ledger = (
            InMemoryBudgetLedger(
                clock=clock,
                reservation_ttl_seconds=MAX_DURABLE_JSON_INTEGER,
            )
            if backend == "memory"
            else SQLiteBudgetLedger(
                tmp_path / "budget-max-ttl.sqlite",
                clock=clock,
                reservation_ttl_seconds=MAX_DURABLE_JSON_INTEGER,
            )
        )
        try:
            limit = _reservation_budget_limit(max_cost="0.25")
            first = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_maximum_ttl_owner",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            assert first.record is not None
            assert await ledger.heartbeat(reservation_id=first.record.reservation_id) is True
            blocked = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_maximum_ttl_contender",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            assert blocked.accepted is False
        finally:
            close = getattr(ledger, "close", None)
            if close is not None:
                await close()

    asyncio.run(run())


def test_sqlite_budget_ledger_reserves_reconciles_and_releases(tmp_path) -> None:
    async def run():
        ledger = SQLiteBudgetLedger(tmp_path / "budget.sqlite")
        try:
            limit = _reservation_budget_limit(max_cost="0.25")
            first = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_1",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            assert first.accepted is True
            assert first.record is not None
            blocked = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_2",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            assert blocked.accepted is False
            reconciled = await ledger.reconcile(
                reservation_id=first.record.reservation_id,
                actual_amount=Decimal("0.01"),
                reason="actual usage",
            )
            retry = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_2",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            assert retry.accepted is True
            assert retry.record is not None
            released = await ledger.release(
                reservation_id=retry.record.reservation_id,
                reason="unused",
            )
            return blocked, reconciled, released
        finally:
            await ledger.close()

    blocked, reconciled, released = asyncio.run(run())

    assert blocked.actual == Decimal("0.44")
    assert reconciled.released_amount == Decimal("0.21")
    assert released.status == "released"


def test_sqlite_budget_ledger_terminal_settlements_are_idempotent(tmp_path) -> None:
    async def run() -> None:
        clock = MutableClock(datetime(2026, 1, 1, tzinfo=UTC))
        ledger = SQLiteBudgetLedger(
            tmp_path / "budget-idempotency.sqlite",
            clock=clock,
        )
        try:
            await assert_idempotent_terminal_settlements(
                ledger,
                _reservation_budget_limit(
                    max_cost="0.25",
                    window=BudgetWindow.rolling(seconds=60),
                ),
                clock=clock,
            )
        finally:
            await ledger.close()

    asyncio.run(run())


def test_sqlite_budget_ledger_supports_runtime_manual_model_recovery(tmp_path) -> None:
    async def run() -> None:
        ledger = SQLiteBudgetLedger(
            tmp_path / "budget-manual-model-recovery.sqlite",
            reservation_ttl_seconds=None,
        )
        try:
            await assert_runtime_manual_model_recovery_settles_dispatched_reservation(
                ledger,
                _reservation_budget_limit(max_cost="1"),
            )
        finally:
            await ledger.close()

    asyncio.run(run())


def test_sqlite_budget_ledger_reconstructs_reservations_by_identity(tmp_path) -> None:
    async def run() -> None:
        ledger = SQLiteBudgetLedger(tmp_path / "budget-reservation-recovery.sqlite")
        try:
            await assert_load_reservation_reconstructs_exact_record(
                ledger,
                _reservation_budget_limit(max_cost="0.25"),
            )
        finally:
            await ledger.close()

    asyncio.run(run())


def test_sqlite_budget_ledger_has_crash_safe_settlement_outbox(tmp_path) -> None:
    async def run() -> None:
        clock = MutableClock(datetime(2026, 1, 1, tzinfo=UTC))
        ledger = SQLiteBudgetLedger(
            tmp_path / "budget-crash-safe.sqlite",
            clock=clock,
            reservation_ttl_seconds=60,
        )
        try:
            await assert_crash_safe_dispatch_and_settlement_outbox(
                ledger,
                _reservation_budget_limit(max_cost="0.25"),
                clock=clock,
                ttl_seconds=60,
            )
        finally:
            await ledger.close()

    asyncio.run(run())


def test_sqlite_budget_ledger_uses_store_time_for_reservation_leases(tmp_path) -> None:
    async def run() -> None:
        clock = MutableClock(datetime(2026, 1, 1, tzinfo=UTC))
        ledger = SQLiteBudgetLedger(
            tmp_path / "budget-store-time.sqlite",
            clock=clock,
            reservation_ttl_seconds=60,
        )
        contender = SQLiteBudgetLedger(
            tmp_path / "budget-store-time.sqlite",
            clock=clock,
            reservation_ttl_seconds=60,
        )
        try:
            await assert_budget_reservation_store_time_conformance(
                ledger,
                _reservation_budget_limit(max_cost="0.25"),
                clock=clock,
                ttl_seconds=60,
                contender_ledger=contender,
            )
        finally:
            await contender.close()
            await ledger.close()

    asyncio.run(run())


def test_sqlite_budget_ledger_maximum_ttl_preserves_minimum_timestamp(tmp_path) -> None:
    async def run() -> None:
        clock = MutableClock(datetime.min.replace(tzinfo=UTC))
        ledger = SQLiteBudgetLedger(
            tmp_path / "budget-minimum-timestamp.sqlite",
            clock=clock,
            reservation_ttl_seconds=MAX_DURABLE_JSON_INTEGER,
        )
        try:
            await assert_maximum_reservation_ttl_preserves_minimum_timestamp(
                ledger,
                _reservation_budget_limit(max_cost="0.25"),
            )
        finally:
            await ledger.close()

    asyncio.run(run())


def test_sqlite_budget_ledger_separates_pricing_and_durable_billing_identity(
    tmp_path,
) -> None:
    async def run() -> None:
        ledger = SQLiteBudgetLedger(tmp_path / "budget-pricing-identity.sqlite")
        try:
            await assert_prepriced_reservation_stores_only_durable_billing_identity(ledger)
        finally:
            await ledger.close()

    asyncio.run(run())


def test_sqlite_budget_ledger_reconstructs_dispatch_fence_acknowledgement(
    tmp_path,
) -> None:
    async def run() -> None:
        ledger = SQLiteBudgetLedger(tmp_path / "budget-dispatch-ack.sqlite")
        try:
            await assert_runtime_reconstructs_dispatch_fence_acknowledgement(
                ledger,
                _reservation_budget_limit(max_cost="0.25"),
            )
        finally:
            await ledger.close()

    asyncio.run(run())


def test_sqlite_budget_ledger_publishes_cross_session_ttl_release(tmp_path) -> None:
    async def run() -> None:
        clock = MutableClock(datetime(2026, 1, 1, tzinfo=UTC))
        ledger = SQLiteBudgetLedger(
            tmp_path / "budget-cross-session-reap.sqlite",
            clock=clock,
            reservation_ttl_seconds=60,
        )
        try:
            await assert_runtime_publishes_cross_session_ttl_release(
                ledger,
                _reservation_budget_limit(max_cost="0.25"),
                clock=clock,
                ttl_seconds=60,
            )
        finally:
            await ledger.close()

    asyncio.run(run())


def test_sqlite_budget_ledger_rejects_reservation_identity_collision(tmp_path) -> None:
    async def run() -> None:
        ledger = SQLiteBudgetLedger(tmp_path / "budget-identity-collision.sqlite")
        try:
            await assert_reservation_identity_collision_is_rejected(
                ledger,
                _reservation_budget_limit(max_cost="1"),
            )
        finally:
            await ledger.close()

    asyncio.run(run())


def test_sqlite_budget_ledger_rejects_nonportable_text(tmp_path) -> None:
    async def run() -> None:
        ledger = SQLiteBudgetLedger(tmp_path / "budget-portable-text.sqlite")
        try:
            await assert_portable_text_boundaries(
                ledger,
                _reservation_budget_limit(max_cost="0.25"),
            )
        finally:
            await ledger.close()

    asyncio.run(run())


def test_sqlite_budget_ledger_persists_reservation_identity_claims_across_instances(
    tmp_path,
) -> None:
    async def run() -> None:
        path = tmp_path / "budget-identity-claims.sqlite"
        first = SQLiteBudgetLedger(path)
        second = SQLiteBudgetLedger(path)
        claim = {
            "reservation_id": "bres_shared_identity",
            "publication_session_id": "sess_owner",
            "publication_id": "event_owner",
        }
        try:
            await first.claim_reservation_identity(**claim)
            await second.claim_reservation_identity(**claim)
            with pytest.raises(
                BudgetReservationIdentityConflict,
                match="reused a reservation identity",
            ):
                await second.claim_reservation_identity(
                    reservation_id=claim["reservation_id"],
                    publication_session_id="sess_colliding",
                    publication_id="event_colliding",
                )
        finally:
            await first.close()
            await second.close()

    asyncio.run(run())


def test_sqlite_budget_ledger_persists_rolling_window_key(tmp_path) -> None:
    async def run():
        ledger = SQLiteBudgetLedger(tmp_path / "budget.sqlite")
        try:
            rolling_limit = _reservation_budget_limit(
                max_cost="0.25",
                window=BudgetWindow.rolling(seconds=60),
            )
            all_time_limit = _reservation_budget_limit(max_cost="0.25")
            first = await _reserve(
                ledger,
                limit=rolling_limit,
                session_id="sess_1",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            blocked = await _reserve(
                ledger,
                limit=rolling_limit,
                session_id="sess_2",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            all_time = await _reserve(
                ledger,
                limit=all_time_limit,
                session_id="sess_3",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            return first, blocked, all_time
        finally:
            await ledger.close()

    first, blocked, all_time = asyncio.run(run())

    assert first.accepted is True
    assert first.window.storage_key == "rolling:60s"
    assert blocked.accepted is False
    assert blocked.actual == Decimal("0.44")
    assert all_time.accepted is True
    assert all_time.window.storage_key == "all_time"


def test_sqlite_budget_ledger_window_bounds_active_reservations(tmp_path) -> None:
    async def run():
        clock = MutableClock(datetime(2026, 1, 1, 12, 0, tzinfo=UTC))
        ledger = SQLiteBudgetLedger(tmp_path / "budget.sqlite", clock=clock)
        try:
            rolling_limit = _reservation_budget_limit(
                max_cost="0.25",
                window=BudgetWindow.rolling(seconds=60),
            )
            all_time_limit = _reservation_budget_limit(max_cost="0.25")
            rolling_first = await _reserve(
                ledger,
                limit=rolling_limit,
                session_id="sess_rolling_1",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            all_time_first = await _reserve(
                ledger,
                limit=all_time_limit,
                session_id="sess_all_time_1",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            clock.value = datetime(2026, 1, 1, 12, 0, 30, tzinfo=UTC)
            blocked_now = await _reserve(
                ledger,
                limit=rolling_limit,
                session_id="sess_rolling_blocked",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            clock.value = datetime(2026, 1, 1, 12, 2, tzinfo=UTC)
            rolling_second = await _reserve(
                ledger,
                limit=rolling_limit,
                session_id="sess_rolling_2",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            all_time_second = await _reserve(
                ledger,
                limit=all_time_limit,
                session_id="sess_all_time_2",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            return rolling_first, blocked_now, rolling_second, all_time_first, all_time_second
        finally:
            await ledger.close()

    rolling_first, blocked_now, rolling_second, all_time_first, all_time_second = asyncio.run(run())

    assert rolling_first.accepted is True
    assert blocked_now.accepted is False
    assert blocked_now.actual == Decimal("0.44")
    assert rolling_second.accepted is False
    assert rolling_second.actual == Decimal("0.44")
    assert all_time_first.accepted is True
    assert all_time_second.accepted is False
    assert all_time_second.actual == Decimal("0.44")


def test_sqlite_budget_ledger_uses_reconciliation_time_for_rolling_window(tmp_path) -> None:
    async def run():
        clock = MutableClock(datetime(2026, 1, 1, 12, 0, tzinfo=UTC))
        ledger = SQLiteBudgetLedger(tmp_path / "budget.sqlite", clock=clock)
        try:
            limit = _reservation_budget_limit(
                max_cost="0.25",
                window=BudgetWindow.rolling(seconds=60),
            )
            first = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_1",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            assert first.record is not None
            await ledger.reconcile(
                reservation_id=first.record.reservation_id,
                actual_amount=Decimal("0.22"),
                occurred_at=datetime(2026, 1, 1, 12, 2, tzinfo=UTC),
            )
            clock.value = datetime(2026, 1, 1, 12, 2, 30, tzinfo=UTC)
            blocked = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_2",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            clock.value = datetime(2026, 1, 1, 12, 3, 1, tzinfo=UTC)
            accepted = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_3",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            return blocked, accepted
        finally:
            await ledger.close()

    blocked, accepted = asyncio.run(run())

    assert blocked.accepted is False
    assert blocked.actual == Decimal("0.44")
    assert accepted.accepted is True
    assert accepted.actual == Decimal("0.22")


def test_sqlite_budget_ledger_uses_reconciliation_time_for_calendar_window(tmp_path) -> None:
    async def run():
        clock = MutableClock(datetime(2026, 1, 1, 12, 0, tzinfo=UTC))
        ledger = SQLiteBudgetLedger(tmp_path / "budget.sqlite", clock=clock)
        try:
            limit = _reservation_budget_limit(
                max_cost="0.25",
                window=BudgetWindow.calendar(period="day", timezone="UTC"),
            )
            first = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_1",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            assert first.record is not None
            await ledger.reconcile(
                reservation_id=first.record.reservation_id,
                actual_amount=Decimal("0.22"),
                occurred_at=datetime(2026, 1, 1, 23, 59, tzinfo=UTC),
            )
            clock.value = datetime(2026, 1, 2, 0, 1, tzinfo=UTC)
            next_day = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_2",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            active = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_3",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            return next_day, active
        finally:
            await ledger.close()

    next_day, active = asyncio.run(run())

    assert next_day.accepted is True
    assert next_day.window.storage_key == "calendar:day:UTC"
    assert active.accepted is False
    assert active.actual == Decimal("0.44")


def test_in_memory_budget_ledger_does_not_reap_dispatched_reservations() -> None:
    async def run():
        clock = MutableClock(datetime(2026, 1, 1, 12, 0, tzinfo=UTC))
        ledger = InMemoryBudgetLedger(clock=clock, reservation_ttl_seconds=60)
        limit = _reservation_budget_limit(max_cost="0.25")
        orphaned = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_orphaned",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        assert orphaned.accepted is True
        assert orphaned.record is not None
        await ledger.mark_dispatched(
            reservation_ids=(orphaned.record.reservation_id,),
            dispatch_id="dispatch:in-memory:expired",
        )
        clock.value = datetime(2026, 1, 1, 12, 1, tzinfo=UTC)
        blocked = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_blocked",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        reconciled = await ledger.reconcile(
            reservation_id=orphaned.record.reservation_id,
            actual_amount=Decimal("0.01"),
        )
        recovered = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_recovered",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        return blocked, reconciled, recovered

    blocked, reconciled, recovered = asyncio.run(run())

    assert blocked.accepted is False
    assert recovered.accepted is True
    assert recovered.actual == Decimal("0.23")
    assert reconciled.status == "reconciled"
    assert reconciled.actual_amount == Decimal("0.01")


def test_in_memory_budget_ledger_heartbeat_keeps_live_reservation_active() -> None:
    async def run():
        clock = MutableClock(datetime(2026, 1, 1, 12, 0, tzinfo=UTC))
        ledger = InMemoryBudgetLedger(clock=clock, reservation_ttl_seconds=60)
        limit = _reservation_budget_limit(max_cost="0.25")
        first = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_live",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        assert first.record is not None
        clock.value = datetime(2026, 1, 1, 12, 0, 30, tzinfo=UTC)
        assert await ledger.heartbeat(reservation_id=first.record.reservation_id) is True
        clock.value = datetime(2026, 1, 1, 12, 1, 1, tzinfo=UTC)
        blocked = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_blocked",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        clock.value = datetime(2026, 1, 1, 12, 1, 30, tzinfo=UTC)
        late_heartbeat = await ledger.heartbeat(reservation_id=first.record.reservation_id)
        recovered = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_recovered",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        return blocked, late_heartbeat, recovered

    blocked, late_heartbeat, recovered = asyncio.run(run())

    assert blocked.accepted is False
    assert late_heartbeat is False
    assert recovered.accepted is True


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_budget_ledgers_reap_only_the_matching_budget(tmp_path, backend: str) -> None:
    async def run():
        clock = MutableClock(datetime(2026, 1, 1, 12, 0, tzinfo=UTC))
        ledger = (
            InMemoryBudgetLedger(clock=clock, reservation_ttl_seconds=60)
            if backend == "memory"
            else SQLiteBudgetLedger(
                tmp_path / "budget.sqlite",
                clock=clock,
                reservation_ttl_seconds=60,
            )
        )
        try:
            first_limit = _reservation_budget_limit(max_cost="0.25", key="first")
            second_limit = _reservation_budget_limit(max_cost="0.25", key="second")
            first = await _reserve(
                ledger,
                limit=first_limit,
                session_id="sess_first_expired",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            second = await _reserve(
                ledger,
                limit=second_limit,
                session_id="sess_second_expired",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            assert first.record is not None
            assert second.record is not None
            clock.value = datetime(2026, 1, 1, 12, 1, tzinfo=UTC)
            replacement = await _reserve(
                ledger,
                limit=first_limit,
                session_id="sess_first_replacement",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            untouched = await ledger.release(
                reservation_id=second.record.reservation_id,
                reason="manual cleanup",
            )
            return replacement, untouched
        finally:
            close = getattr(ledger, "close", None)
            if close is not None:
                await close()

    replacement, untouched = asyncio.run(run())

    assert replacement.accepted is True
    assert untouched.reason == "manual cleanup"


def test_in_memory_budget_ledger_release_tolerates_ttl_reaped_reservation() -> None:
    async def run():
        clock = MutableClock(datetime(2026, 1, 1, 12, 0, tzinfo=UTC))
        ledger = InMemoryBudgetLedger(clock=clock, reservation_ttl_seconds=60)
        limit = _reservation_budget_limit(max_cost="0.25")
        orphaned = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_orphaned",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        assert orphaned.accepted is True
        assert orphaned.record is not None
        clock.value = datetime(2026, 1, 1, 12, 1, tzinfo=UTC)
        recovered = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_recovered",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        released = await ledger.release(
            reservation_id=orphaned.record.reservation_id,
            reason="cleanup",
        )
        return recovered, released

    recovered, released = asyncio.run(run())

    assert recovered.accepted is True
    assert released.status == "released"
    assert released.actual_amount is None
    assert released.released_amount == released.reserved_amount
    assert released.reason == "Reservation expired: not reconciled within 60s."


def test_in_memory_budget_ledger_reservation_ttl_none_disables_reap() -> None:
    async def run():
        clock = MutableClock(datetime(2026, 1, 1, 12, 0, tzinfo=UTC))
        ledger = InMemoryBudgetLedger(clock=clock, reservation_ttl_seconds=None)
        limit = _reservation_budget_limit(max_cost="0.25")
        first = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_1",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        assert first.accepted is True
        clock.value = datetime(2026, 1, 2, 12, 0, tzinfo=UTC)
        blocked = await _reserve(
            ledger,
            limit=limit,
            session_id="sess_2",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
        )
        return blocked

    blocked = asyncio.run(run())

    assert blocked.accepted is False
    assert blocked.actual == Decimal("0.44")


def test_budget_ledgers_reject_invalid_reservation_ttl(tmp_path) -> None:
    with pytest.raises(ValueError, match="positive integer or None"):
        InMemoryBudgetLedger(reservation_ttl_seconds=0)
    with pytest.raises(ValueError, match="positive integer or None"):
        SQLiteBudgetLedger(tmp_path / "budget.sqlite", reservation_ttl_seconds=-5)


def test_sqlite_budget_ledger_does_not_reap_dispatched_reservations(tmp_path) -> None:
    async def run():
        clock = MutableClock(datetime(2026, 1, 1, 12, 0, tzinfo=UTC))
        ledger = SQLiteBudgetLedger(
            tmp_path / "budget.sqlite",
            clock=clock,
            reservation_ttl_seconds=60,
        )
        try:
            limit = _reservation_budget_limit(max_cost="0.25")
            orphaned = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_orphaned",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            assert orphaned.accepted is True
            assert orphaned.record is not None
            await ledger.mark_dispatched(
                reservation_ids=(orphaned.record.reservation_id,),
                dispatch_id="dispatch:sqlite:expired",
            )
            clock.value = datetime(2026, 1, 1, 12, 1, tzinfo=UTC)
            blocked = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_blocked",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            reconciled = await ledger.reconcile(
                reservation_id=orphaned.record.reservation_id,
                actual_amount=Decimal("0.01"),
            )
            recovered = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_recovered",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            return blocked, reconciled, recovered
        finally:
            await ledger.close()

    blocked, reconciled, recovered = asyncio.run(run())

    assert blocked.accepted is False
    assert recovered.accepted is True
    assert recovered.actual == Decimal("0.23")
    assert reconciled.status == "reconciled"
    assert reconciled.actual_amount == Decimal("0.01")


def test_sqlite_budget_ledger_heartbeat_keeps_live_reservation_active(tmp_path) -> None:
    async def run():
        clock = MutableClock(datetime(2026, 1, 1, 12, 0, tzinfo=UTC))
        ledger = SQLiteBudgetLedger(
            tmp_path / "budget.sqlite",
            clock=clock,
            reservation_ttl_seconds=60,
        )
        try:
            limit = _reservation_budget_limit(max_cost="0.25")
            first = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_live",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            assert first.record is not None
            clock.value = datetime(2026, 1, 1, 12, 0, 30, tzinfo=UTC)
            assert await ledger.heartbeat(reservation_id=first.record.reservation_id) is True
            clock.value = datetime(2026, 1, 1, 12, 1, 1, tzinfo=UTC)
            blocked = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_blocked",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            clock.value = datetime(2026, 1, 1, 12, 1, 30, tzinfo=UTC)
            late_heartbeat = await ledger.heartbeat(reservation_id=first.record.reservation_id)
            recovered = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_recovered",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            return blocked, late_heartbeat, recovered
        finally:
            await ledger.close()

    blocked, late_heartbeat, recovered = asyncio.run(run())

    assert blocked.accepted is False
    assert late_heartbeat is False
    assert recovered.accepted is True


def test_sqlite_budget_ledger_release_tolerates_ttl_reaped_reservation(tmp_path) -> None:
    async def run():
        clock = MutableClock(datetime(2026, 1, 1, 12, 0, tzinfo=UTC))
        ledger = SQLiteBudgetLedger(
            tmp_path / "budget.sqlite",
            clock=clock,
            reservation_ttl_seconds=60,
        )
        try:
            limit = _reservation_budget_limit(max_cost="0.25")
            orphaned = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_orphaned",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            assert orphaned.accepted is True
            assert orphaned.record is not None
            clock.value = datetime(2026, 1, 1, 12, 1, tzinfo=UTC)
            recovered = await _reserve(
                ledger,
                limit=limit,
                session_id="sess_recovered",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            released = await ledger.release(
                reservation_id=orphaned.record.reservation_id,
                reason="cleanup",
            )
            return recovered, released
        finally:
            await ledger.close()

    recovered, released = asyncio.run(run())

    assert recovered.accepted is True
    assert released.status == "released"
    assert released.actual_amount is None
    assert released.released_amount == released.reserved_amount
    assert released.reason == "Reservation expired: not reconciled within 60s."


def test_sqlite_budget_ledger_database_can_be_shared_with_session_store(tmp_path) -> None:
    async def run():
        path = tmp_path / "shared.sqlite"
        ledger = SQLiteBudgetLedger(path)
        await ledger.close()
        session_store = SQLiteSessionStore(path)
        try:
            session = await session_store.create(
                RunRequest(
                    agent_name="assistant",
                    session_id="sess_shared_budget_db",
                    messages=[Message.text("user", "hello")],
                ),
                identity=SessionIdentity(provider_name="fake", model="fake-model"),
            )
            return session
        finally:
            await session_store.close()

    session = asyncio.run(run())

    assert session.id == "sess_shared_budget_db"


def test_sqlite_budget_ledger_preserves_bedrock_identity_across_reopen(tmp_path) -> None:
    path = tmp_path / "bedrock-budget.sqlite"
    requested_identity = bedrock_billing_identity(
        invoked_model="global.anthropic.claude-sonnet-4-6",
        source_region="us-east-1",
        resource_type="inference_profile",
        profile_scope="global",
    )
    completed_identity = completed_bedrock_billing_identity(
        requested_identity,
        effective_service_tier="default",
    )
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="bedrock",
                model=requested_identity.resource_id,
                match="exact",
                input_per_million=Decimal("3"),
                output_per_million=Decimal("15"),
                pricing_context={
                    "source_region": ("us-east-1",),
                    "service_tier": ("default",),
                },
            ),
        )
    )
    limit = BudgetLimit(
        scope="app",
        max_estimated_cost=Decimal("20"),
        pricing=pricing,
        reservation=BudgetReservation(
            max_input_tokens=1_000_000,
            max_output_tokens=1_000_000,
        ),
    )

    async def run():
        first = SQLiteBudgetLedger(path)
        try:
            reserved = await _reserve(
                first,
                limit=limit,
                session_id="sess_bedrock",
                agent_name="assistant",
                provider_name="bedrock",
                model=requested_identity.resource_id,
                billing_identity=requested_identity,
            )
        finally:
            await first.close()
        assert reserved.record is not None

        second = SQLiteBudgetLedger(path)
        try:
            reconciled = await second.reconcile(
                reservation_id=reserved.record.reservation_id,
                actual_amount=Decimal("9"),
                reason="model completed",
                billing_identity=completed_identity,
            )
        finally:
            await second.close()
        return reserved, reconciled

    reserved, reconciled = asyncio.run(run())

    assert reserved.accepted is True
    assert reserved.record is not None
    assert reserved.record.billing_identity == requested_identity
    assert reconciled.billing_identity == completed_identity
    assert reconciled.actual_amount == Decimal("9")


def test_sqlite_budget_ledger_revisions_21_through_25_add_settlement_schema(
    tmp_path,
) -> None:
    path = tmp_path / "bedrock-budget-migration.sqlite"

    async def create_current_schema() -> None:
        ledger = SQLiteBudgetLedger(path)
        await ledger.close()

    asyncio.run(create_current_schema())
    connection = sqlite3.connect(path)
    try:
        connection.execute("DROP TABLE IF EXISTS cayu_budget_settlements")
        connection.execute("DROP INDEX IF EXISTS idx_cayu_budget_reservations_model_attempt")
        connection.execute("DROP INDEX IF EXISTS idx_cayu_budget_reservations_limit")
        connection.execute("ALTER TABLE cayu_budget_reservations DROP COLUMN dispatched_at")
        connection.execute("ALTER TABLE cayu_budget_reservations DROP COLUMN dispatch_id")
        connection.execute(
            "ALTER TABLE cayu_budget_reservations DROP COLUMN settlement_event_payload_json"
        )
        connection.execute(
            "ALTER TABLE cayu_budget_reservations DROP COLUMN settlement_fallback_json"
        )
        connection.execute("ALTER TABLE cayu_budget_reservations DROP COLUMN environment_name")
        connection.execute("ALTER TABLE cayu_budget_reservations DROP COLUMN model_attempt_id")
        connection.execute("ALTER TABLE cayu_budget_reservations DROP COLUMN model_step_id")
        connection.execute("ALTER TABLE cayu_budget_reservations DROP COLUMN budget_limit_id")
        connection.execute("ALTER TABLE cayu_budget_reservations DROP COLUMN billing_identity_json")
        connection.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 21")
        # A database that old has no table that references the knowledge ones it rebuilds.
        connection.execute("DROP TABLE cayu_knowledge_contradicting_evidence")
        connection.execute("PRAGMA user_version = 20")
        connection.commit()
    finally:
        connection.close()

    from cayu.storage.budget_ledger import _SQLITE_MIN_REQUIRED_REVISION

    with pytest.raises(
        schema_migrations.SchemaTooOld, match=f"requires >= {_SQLITE_MIN_REQUIRED_REVISION}"
    ):
        SQLiteBudgetLedger(path, schema_mode=schema_migrations.SchemaMode.VALIDATE)

    async def migrate() -> None:
        ledger = SQLiteBudgetLedger(path, schema_mode=schema_migrations.SchemaMode.MIGRATE)
        await ledger.close()

    asyncio.run(migrate())
    connection = sqlite3.connect(path)
    try:
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(cayu_budget_reservations)")
        }
        revisions = connection.execute(
            "SELECT revision, kind, compatible_from FROM cayu_schema_migrations "
            "WHERE revision BETWEEN 21 AND 25 ORDER BY revision"
        ).fetchall()
        ownership_index = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' "
            "AND name = 'idx_cayu_budget_reservation_identities_session'"
        ).fetchone()
    finally:
        connection.close()
    assert "billing_identity_json" in columns
    assert "budget_limit_id" in columns
    assert "model_step_id" in columns
    assert "model_attempt_id" in columns
    assert "environment_name" in columns
    assert "settlement_event_payload_json" in columns
    assert "settlement_fallback_json" in columns
    assert "dispatch_id" in columns
    assert "dispatched_at" in columns
    assert ownership_index == ("idx_cayu_budget_reservation_identities_session",)
    assert revisions == [
        (21, "breaking", 21),
        (22, "breaking", 22),
        (23, "breaking", 23),
        (24, "additive", 23),
        (25, "breaking", 25),
    ]


def test_sqlite_revision_twenty_five_refuses_ambiguous_active_reservations(
    tmp_path,
) -> None:
    path = tmp_path / "active-budget-migration.sqlite"

    async def seed_active_reservation() -> None:
        ledger = SQLiteBudgetLedger(path)
        try:
            result = await ledger.reserve(
                limit=_reservation_budget_limit(max_cost="1"),
                session_id="sess_active_revision_25",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
                model_attempt_identity=model_attempt_identity(),
            )
            assert result.accepted is True
        finally:
            await ledger.close()

    asyncio.run(seed_active_reservation())
    connection = sqlite3.connect(path)
    try:
        connection.execute("DROP TABLE cayu_budget_settlements")
        connection.execute("ALTER TABLE cayu_budget_reservations DROP COLUMN dispatched_at")
        connection.execute("ALTER TABLE cayu_budget_reservations DROP COLUMN dispatch_id")
        connection.execute(
            "ALTER TABLE cayu_budget_reservations DROP COLUMN settlement_event_payload_json"
        )
        connection.execute(
            "ALTER TABLE cayu_budget_reservations DROP COLUMN settlement_fallback_json"
        )
        connection.execute("ALTER TABLE cayu_budget_reservations DROP COLUMN environment_name")
        # Reconstruct the real pre-revision-25 schema. A database cannot retain
        # the later interaction-contract revision while omitting revision 25.
        connection.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 25")
        connection.execute("PRAGMA user_version = 24")
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(
        RuntimeError,
        match="cannot migrate active budget reservations",
    ):
        SQLiteBudgetLedger(path, schema_mode=schema_migrations.SchemaMode.MIGRATE)

    connection = sqlite3.connect(path)
    try:
        revision = connection.execute(
            "SELECT revision FROM cayu_schema_migrations WHERE revision = 25"
        ).fetchone()
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(cayu_budget_reservations)")
        }
    finally:
        connection.close()
    assert revision is None
    assert "dispatch_id" not in columns
    assert "dispatched_at" not in columns


def test_sqlite_budget_ledger_fails_closed_on_missing_attempt_identity(
    tmp_path,
) -> None:
    path = tmp_path / "budget-attempt-identity-migration.sqlite"

    async def create_reservation() -> str:
        ledger = SQLiteBudgetLedger(path)
        try:
            result = await _reserve(
                ledger,
                limit=_reservation_budget_limit(max_cost="0.25"),
                session_id="sess_legacy_attempt",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
            )
            assert result.record is not None
            return result.record.reservation_id
        finally:
            await ledger.close()

    reservation_id = asyncio.run(create_reservation())
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            "UPDATE cayu_budget_reservations "
            "SET model_step_id = NULL, model_attempt_id = NULL "
            "WHERE reservation_id = ?",
            (reservation_id,),
        )
        connection.commit()
    finally:
        connection.close()

    async def migrate_and_reconcile() -> None:
        ledger = SQLiteBudgetLedger(path, schema_mode=schema_migrations.SchemaMode.MIGRATE)
        try:
            with pytest.raises(RuntimeError, match="predates durable model-attempt identity"):
                await ledger.reconcile(
                    reservation_id=reservation_id,
                    actual_amount=Decimal("0.01"),
                )
        finally:
            await ledger.close()

    asyncio.run(migrate_and_reconcile())
    connection = sqlite3.connect(path)
    try:
        row = connection.execute(
            "SELECT model_step_id, model_attempt_id, status "
            "FROM cayu_budget_reservations WHERE reservation_id = ?",
            (reservation_id,),
        ).fetchone()
    finally:
        connection.close()
    assert row == (None, None, "active")


def test_sqlite_budget_ledger_migrates_legacy_unprefixed_table(tmp_path) -> None:
    # Before revision 8 the ledger created an ad-hoc unprefixed
    # `budget_reservations` table. Opening such a database must carry terminal
    # reservations into `cayu_budget_reservations` and drop the legacy table.
    path = tmp_path / "budget.sqlite"
    now = datetime.now(UTC).isoformat()
    legacy = sqlite3.connect(path)
    legacy.execute(
        """
        CREATE TABLE budget_reservations (
            reservation_id TEXT PRIMARY KEY,
            scope TEXT NOT NULL,
            budget_key TEXT,
            window TEXT NOT NULL,
            currency TEXT NOT NULL,
            session_id TEXT NOT NULL,
            agent_name TEXT NOT NULL,
            provider_name TEXT NOT NULL,
            model TEXT NOT NULL,
            reserved_amount TEXT NOT NULL,
            actual_amount TEXT,
            status TEXT NOT NULL,
            reason TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    legacy.execute(
        "INSERT INTO budget_reservations VALUES "
        "(?, 'app', NULL, 'all_time', 'USD', 'sess_legacy', 'assistant', "
        "'fake', 'fake-model', '0.22', '0.01', 'reconciled', "
        "'terminal before schema migration', ?, ?)",
        ("bres_legacy", now, now),
    )
    legacy.commit()
    legacy.close()

    async def run():
        ledger = SQLiteBudgetLedger(path)
        try:
            limit = _reservation_budget_limit(max_cost="0.25")
            with pytest.raises(RuntimeError, match="pre-identity reservations"):
                await _reserve(
                    ledger,
                    limit=limit,
                    session_id="sess_1",
                    agent_name="assistant",
                    provider_name="fake",
                    model="fake-model",
                )
            with pytest.raises(RuntimeError, match="predates durable budget-limit identity"):
                await ledger.reconcile(
                    reservation_id="bres_legacy",
                    actual_amount=Decimal("0.01"),
                )
        finally:
            await ledger.close()

    asyncio.run(run())

    inspector = sqlite3.connect(path)
    try:
        tables = {
            row[0]
            for row in inspector.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        migrated = inspector.execute(
            "SELECT reservation_id, budget_limit_id, status "
            "FROM cayu_budget_reservations WHERE reservation_id = 'bres_legacy'"
        ).fetchone()
    finally:
        inspector.close()
    assert "cayu_budget_reservations" in tables
    assert "budget_reservations" not in tables
    assert migrated == ("bres_legacy", None, "reconciled")


def test_in_memory_budget_store_filters_app_and_agent_events() -> None:
    async def run():
        store = InMemoryBudgetStore()
        await store.append_event(
            Event(
                type=EventType.MODEL_COMPLETED,
                session_id="sess_1",
                agent_name="builder",
                payload={
                    "usage_metrics": {
                        "provider_name": "fake",
                        "model": "fake-model",
                        "input_tokens": 1,
                        "output_tokens": 0,
                        "total_tokens": 1,
                    }
                },
            )
        )
        await store.append_event(
            Event(
                type=EventType.MODEL_COMPLETED,
                session_id="sess_2",
                agent_name="researcher",
                payload={
                    "usage_metrics": {
                        "provider_name": "fake",
                        "model": "fake-model",
                        "input_tokens": 2,
                        "output_tokens": 0,
                        "total_tokens": 2,
                    }
                },
            )
        )
        app_events = await store.load_events_for_budget(
            scope="app",
            key=None,
            window="all_time",
        )
        builder_events = await store.load_events_for_budget(
            scope="agent",
            key="builder",
            window="all_time",
        )
        return app_events, builder_events

    app_events, builder_events = asyncio.run(run())

    assert len(app_events) == 2
    assert len(builder_events) == 1
    assert builder_events[0].agent_name == "builder"


def test_in_memory_budget_store_filters_rolling_window_events() -> None:
    async def run():
        store = InMemoryBudgetStore()
        await store.append_event(
            Event(
                type=EventType.MODEL_COMPLETED,
                session_id="sess_old",
                agent_name="builder",
                timestamp=datetime.now(UTC) - timedelta(seconds=120),
                payload={
                    "usage_metrics": {
                        "provider_name": "fake",
                        "model": "fake-model",
                        "input_tokens": 1,
                        "output_tokens": 0,
                        "total_tokens": 1,
                    }
                },
            )
        )
        await store.append_event(
            Event(
                type=EventType.MODEL_COMPLETED,
                session_id="sess_recent",
                agent_name="builder",
                timestamp=datetime.now(UTC),
                payload={
                    "usage_metrics": {
                        "provider_name": "fake",
                        "model": "fake-model",
                        "input_tokens": 2,
                        "output_tokens": 0,
                        "total_tokens": 2,
                    }
                },
            )
        )

        all_time_events = await store.load_events_for_budget(
            scope="app",
            key=None,
            window=BudgetWindow.all_time(),
        )
        rolling_events = await store.load_events_for_budget(
            scope="app",
            key=None,
            window=BudgetWindow.rolling(seconds=60),
        )
        return all_time_events, rolling_events

    all_time_events, rolling_events = asyncio.run(run())

    assert [event.session_id for event in all_time_events] == ["sess_old", "sess_recent"]
    assert [event.session_id for event in rolling_events] == ["sess_recent"]


def test_events_for_budget_window_uses_caller_supplied_now() -> None:
    now = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    boundary_event = Event(
        type=EventType.MODEL_COMPLETED,
        session_id="sess_boundary",
        timestamp=now - timedelta(seconds=60),
    )
    old_event = Event(
        type=EventType.MODEL_COMPLETED,
        session_id="sess_old",
        timestamp=now - timedelta(seconds=61),
    )

    filtered = events_for_budget_window(
        [old_event, boundary_event],
        BudgetWindow.rolling(seconds=60),
        now=now,
    )

    assert [event.session_id for event in filtered] == ["sess_boundary"]


def test_events_for_budget_window_filters_calendar_day() -> None:
    now = datetime(2026, 6, 19, 13, 30, tzinfo=UTC)
    previous_day = Event(
        type=EventType.MODEL_COMPLETED,
        session_id="sess_previous_day",
        timestamp=datetime(2026, 6, 19, 3, 59, 59, tzinfo=UTC),
    )
    current_day = Event(
        type=EventType.MODEL_COMPLETED,
        session_id="sess_current_day",
        timestamp=datetime(2026, 6, 19, 4, 0, tzinfo=UTC),
    )
    next_day = Event(
        type=EventType.MODEL_COMPLETED,
        session_id="sess_next_day",
        timestamp=datetime(2026, 6, 20, 4, 0, tzinfo=UTC),
    )

    filtered = events_for_budget_window(
        [previous_day, current_day, next_day],
        BudgetWindow.calendar(period="day", timezone="America/New_York"),
        now=now,
    )

    assert [event.session_id for event in filtered] == ["sess_current_day"]


def test_session_budget_store_reads_model_events_from_session_store() -> None:
    async def run():
        session_store = InMemorySessionStore()
        await session_store.create(
            RunRequest(
                agent_name="builder",
                session_id="sess_builder",
                causal_budget_id="job_shared",
                messages=[Message.text("user", "hello")],
            ),
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
        await session_store.create(
            RunRequest(
                agent_name="builder",
                session_id="sess_other_job",
                causal_budget_id="job_other",
                messages=[Message.text("user", "hello")],
            ),
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
        await session_store.append_event(
            "sess_builder",
            Event(
                type=EventType.MODEL_COMPLETED,
                session_id="sess_builder",
                agent_name="builder",
                timestamp=datetime.now(UTC) - timedelta(seconds=120),
                payload={
                    "usage_metrics": {
                        "provider_name": "fake",
                        "model": "fake-model",
                        "input_tokens": 1,
                        "output_tokens": 0,
                        "total_tokens": 1,
                    }
                },
            ),
        )
        await session_store.append_event(
            "sess_other_job",
            Event(
                type=EventType.MODEL_COMPLETED,
                session_id="sess_other_job",
                agent_name="builder",
                timestamp=datetime.now(UTC),
                payload={
                    "usage_metrics": {
                        "provider_name": "fake",
                        "model": "fake-model",
                        "input_tokens": 2,
                        "output_tokens": 0,
                        "total_tokens": 2,
                    }
                },
            ),
        )
        budget_store = SessionBudgetStore(session_store)
        agent_events = await budget_store.load_events_for_budget(
            scope="agent",
            key="builder",
            window="all_time",
        )
        causal_events = await budget_store.load_events_for_budget(
            scope="causal",
            key="job_shared",
            window="all_time",
        )
        rolling_events = await budget_store.load_events_for_budget(
            scope="agent",
            key="builder",
            window=BudgetWindow.rolling(seconds=60),
        )
        return agent_events, causal_events, rolling_events

    agent_events, causal_events, rolling_events = asyncio.run(run())

    assert len(agent_events) == 2
    assert len(causal_events) == 1
    assert causal_events[0].type == EventType.MODEL_COMPLETED
    assert causal_events[0].session_id == "sess_builder"
    assert [event.session_id for event in rolling_events] == ["sess_other_job"]


def test_session_budget_store_filters_calendar_window_events() -> None:
    async def run():
        session_store = InMemorySessionStore()
        window = BudgetWindow.calendar(period="day", timezone="UTC")
        since, until = window.bounds()
        assert since is not None
        assert until is not None
        for session_id in ("sess_previous", "sess_current", "sess_next"):
            await session_store.create(
                RunRequest(
                    agent_name="builder",
                    session_id=session_id,
                    messages=[Message.text("user", session_id)],
                ),
                identity=SessionIdentity(provider_name="fake", model="fake-model"),
            )
        for session_id, timestamp in (
            ("sess_previous", since - timedelta(seconds=1)),
            ("sess_current", since + ((until - since) / 2)),
            ("sess_next", until),
        ):
            await session_store.append_event(
                session_id,
                Event(
                    type=EventType.MODEL_COMPLETED,
                    session_id=session_id,
                    agent_name="builder",
                    timestamp=timestamp,
                    payload={
                        "usage_metrics": {
                            "provider_name": "fake",
                            "model": "fake-model",
                            "input_tokens": 1,
                            "output_tokens": 0,
                            "total_tokens": 1,
                        }
                    },
                ),
            )
        budget_store = SessionBudgetStore(session_store)
        return await budget_store.load_events_for_budget(
            scope="agent",
            key="builder",
            window=window,
        )

    events = asyncio.run(run())

    assert [event.session_id for event in events] == ["sess_current"]


def test_session_budget_store_reads_model_events_from_sqlite_store(tmp_path) -> None:
    async def run():
        session_store = SQLiteSessionStore(tmp_path / "sessions.sqlite")
        try:
            await session_store.create(
                RunRequest(
                    agent_name="builder",
                    session_id="sess_builder",
                    causal_budget_id="job_shared",
                    messages=[Message.text("user", "hello")],
                ),
                identity=SessionIdentity(provider_name="fake", model="fake-model"),
            )
            await session_store.create(
                RunRequest(
                    agent_name="researcher",
                    session_id="sess_researcher",
                    causal_budget_id="job_other",
                    messages=[Message.text("user", "hello")],
                ),
                identity=SessionIdentity(provider_name="fake", model="fake-model"),
            )
            await session_store.append_event(
                "sess_builder",
                Event(
                    type=EventType.MODEL_COMPLETED,
                    session_id="sess_builder",
                    agent_name="builder",
                    payload={
                        "usage_metrics": {
                            "provider_name": "fake",
                            "model": "fake-model",
                            "input_tokens": 1,
                            "output_tokens": 0,
                            "total_tokens": 1,
                        }
                    },
                ),
            )
            await session_store.append_event(
                "sess_researcher",
                Event(
                    type=EventType.MODEL_COMPLETED,
                    session_id="sess_researcher",
                    agent_name="researcher",
                    payload={
                        "usage_metrics": {
                            "provider_name": "fake",
                            "model": "fake-model",
                            "input_tokens": 2,
                            "output_tokens": 0,
                            "total_tokens": 2,
                        }
                    },
                ),
            )
            budget_store = SessionBudgetStore(session_store)
            app_events = await budget_store.load_events_for_budget(
                scope="app",
                key=None,
                window="all_time",
            )
            builder_events = await budget_store.load_events_for_budget(
                scope="agent",
                key="builder",
                window="all_time",
            )
            causal_events = await budget_store.load_events_for_budget(
                scope="causal",
                key="job_shared",
                window="all_time",
            )
            return app_events, builder_events, causal_events
        finally:
            await session_store.close()

    app_events, builder_events, causal_events = asyncio.run(run())

    assert len(app_events) == 2
    assert len(builder_events) == 1
    assert builder_events[0].session_id == "sess_builder"
    assert len(causal_events) == 1
    assert causal_events[0].session_id == "sess_builder"


def test_cayu_app_exposes_causal_budget_usage_and_cost() -> None:
    async def run():
        session_store = InMemorySessionStore()
        app = CayuApp(session_store=session_store)
        await session_store.create(
            RunRequest(
                agent_name="builder",
                session_id="sess_parent",
                causal_budget_id="job_shared",
                messages=[Message.text("user", "parent")],
            ),
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
        await session_store.create(
            RunRequest(
                agent_name="builder",
                session_id="sess_child",
                causal_budget_id="job_shared",
                messages=[Message.text("user", "child")],
            ),
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
        await session_store.create(
            RunRequest(
                agent_name="builder",
                session_id="sess_other",
                causal_budget_id="job_other",
                messages=[Message.text("user", "other")],
            ),
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
        for session_id, input_tokens in (
            ("sess_parent", 1000),
            ("sess_child", 500),
            ("sess_other", 9000),
        ):
            await session_store.append_event(
                session_id,
                Event(
                    type=EventType.MODEL_COMPLETED,
                    session_id=session_id,
                    payload={
                        "usage_metrics": {
                            "provider_name": "fake",
                            "model": "fake-model",
                            "input_tokens": input_tokens,
                            "output_tokens": 100,
                            "total_tokens": input_tokens + 100,
                        }
                    },
                ),
            )
        await session_store.append_event(
            "sess_child",
            Event(
                type=EventType.TOOL_CALL_STARTED,
                session_id="sess_child",
                tool_name="read_file",
            ),
        )
        pricing = PriceBook(
            prices=(
                ModelPrice.fixed(
                    provider_name="fake",
                    model="fake-model",
                    input_per_million=Decimal("2"),
                    output_per_million=Decimal("8"),
                ),
            )
        )
        usage = await app.get_causal_budget_usage("job_shared")
        cost = await app.get_causal_budget_cost("job_shared", pricing)
        return usage, cost

    usage, cost = asyncio.run(run())

    assert usage.causal_budget_id == "job_shared"
    assert usage.session_ids == ["sess_parent", "sess_child"]
    assert usage.session_count == 2
    assert usage.model_steps == 2
    assert usage.tool_calls == 1
    assert usage.usage.input_tokens == 1500
    assert usage.usage.output_tokens == 200
    assert [item.session_id for item in usage.session_summaries] == [
        "sess_parent",
        "sess_child",
    ]
    assert usage.session_summaries[0].usage.input_tokens == 1000
    assert usage.session_summaries[1].usage.input_tokens == 500
    assert cost.causal_budget_id == "job_shared"
    assert cost.session_ids == ["sess_parent", "sess_child"]
    assert cost.session_count == 2
    assert cost.model_steps == 2
    assert cost.total_cost == Decimal("0.0046")
    assert [item.session_id for item in cost.session_costs] == [
        "sess_parent",
        "sess_child",
    ]
    assert cost.session_costs[0].total_cost == Decimal("0.0028")
    assert cost.session_costs[1].total_cost == Decimal("0.0018")


def test_default_session_causal_budget_alias_round_trips_through_public_app_api() -> None:
    async def run():
        session_store = InMemorySessionStore()
        app = CayuApp(
            session_store=session_store,
            secret_redactor=SecretRedactor("private"),
            enable_logging=False,
        )
        private_session_id = "generated-private-session"
        await session_store.create(
            RunRequest(
                agent_name="builder",
                session_id=private_session_id,
                causal_budget_id=private_session_id,
                messages=[],
            ),
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
        public_session_id = app.project_session_id_for_exposure(private_session_id)
        pricing = PriceBook(
            prices=(
                ModelPrice.fixed(
                    provider_name="fake",
                    model="fake-model",
                    input_per_million=Decimal("1"),
                    output_per_million=Decimal("1"),
                ),
            )
        )
        return (
            private_session_id,
            public_session_id,
            await app.get_causal_budget_usage(public_session_id),
            await app.get_causal_budget_cost(public_session_id, pricing),
        )

    private_session_id, public_session_id, usage, cost = asyncio.run(run())
    assert public_session_id != private_session_id
    assert usage.causal_budget_id == public_session_id
    assert usage.session_ids == [public_session_id]
    assert [item.session_id for item in usage.session_summaries] == [public_session_id]
    assert cost.causal_budget_id == public_session_id
    assert cost.session_ids == [public_session_id]
    assert [item.session_id for item in cost.session_costs] == [public_session_id]


def test_alias_shaped_raw_causal_budget_id_keeps_legacy_authority() -> None:
    async def run():
        session_store = InMemorySessionStore()
        codec = session_store.public_authority_alias_codec
        raw_causal_budget_id = codec.encode(
            "not-a-session",
            field_name="session_id",
        )
        app = CayuApp(session_store=session_store, enable_logging=False)
        await session_store.create(
            RunRequest(
                agent_name="builder",
                session_id="raw-causal-budget-session",
                causal_budget_id=raw_causal_budget_id,
                messages=[],
            ),
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
        pricing = PriceBook(
            prices=(
                ModelPrice.fixed(
                    provider_name="fake",
                    model="fake-model",
                    input_per_million=Decimal("1"),
                    output_per_million=Decimal("1"),
                ),
            )
        )
        return (
            raw_causal_budget_id,
            await app.get_causal_budget_usage(raw_causal_budget_id),
            await app.get_causal_budget_cost(raw_causal_budget_id, pricing),
        )

    raw_causal_budget_id, usage, cost = asyncio.run(run())
    assert usage.causal_budget_id == raw_causal_budget_id
    assert cost.causal_budget_id == raw_causal_budget_id
    assert usage.session_ids == ["raw-causal-budget-session"]
    assert cost.session_ids == ["raw-causal-budget-session"]


def test_causal_budget_id_rejects_raw_and_public_alias_ambiguity() -> None:
    async def run() -> None:
        session_store = InMemorySessionStore()
        codec = session_store.public_authority_alias_codec
        aliased_session_id = "alias-target-session"
        ambiguous_id = codec.encode(aliased_session_id, field_name="session_id")
        app = CayuApp(session_store=session_store, enable_logging=False)
        await session_store.create(
            RunRequest(
                agent_name="builder",
                session_id=aliased_session_id,
                messages=[],
            ),
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
        await session_store.create(
            RunRequest(
                agent_name="builder",
                session_id="raw-budget-owner",
                causal_budget_id=ambiguous_id,
                messages=[],
            ),
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
        with pytest.raises(ValueError, match="ambiguous"):
            await app.get_causal_budget_usage(ambiguous_id)

    asyncio.run(run())


def test_non_session_causal_budget_secret_is_redacted_from_public_app_summaries() -> None:
    private_causal_budget_id = "legacy-secret-budget"

    async def run():
        session_store = InMemorySessionStore()
        app = CayuApp(
            session_store=session_store,
            secret_redactor=SecretRedactor("secret"),
            enable_logging=False,
        )
        await session_store.create(
            RunRequest(
                agent_name="builder",
                session_id="session-one",
                causal_budget_id=private_causal_budget_id,
                messages=[],
            ),
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
        pricing = PriceBook(
            prices=(
                ModelPrice.fixed(
                    provider_name="fake",
                    model="fake-model",
                    input_per_million=Decimal("1"),
                    output_per_million=Decimal("1"),
                ),
            )
        )
        return (
            await app.get_causal_budget_usage(private_causal_budget_id),
            await app.get_causal_budget_cost(private_causal_budget_id, pricing),
        )

    usage, cost = asyncio.run(run())
    public_causal_budget_id = f"legacy-{REDACTED_SECRET}-budget"
    assert usage.causal_budget_id == public_causal_budget_id
    assert cost.causal_budget_id == public_causal_budget_id
    assert private_causal_budget_id not in repr((usage, cost))


def test_budget_check_fails_closed_for_unpriced_model_steps() -> None:
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="fake",
                model="other-model",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("1"),
            ),
        )
    )
    check = budget_check_from_events(
        limit=BudgetLimit(
            scope="app",
            max_estimated_cost=Decimal("1"),
            pricing=pricing,
        ),
        events=[
            Event(
                type=EventType.MODEL_COMPLETED,
                session_id="sess_1",
                payload={
                    "usage_metrics": {
                        "provider_name": "fake",
                        "model": "fake-model",
                        "input_tokens": 1,
                        "output_tokens": 0,
                        "total_tokens": 1,
                    }
                },
            )
        ],
    )

    assert check.limit_reached is True
    assert check.unpriced_model_steps == 1
    assert "no matching pricing" in check.message


def test_normalize_anthropic_usage_metrics() -> None:
    metrics = normalize_usage_metrics(
        provider_name="anthropic",
        model="claude-sonnet-4-6",
        raw_usage={
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_read_input_tokens": 70,
            "cache_creation_input_tokens": 5,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 2,
                "ephemeral_1h_input_tokens": 3,
            },
        },
    )

    assert metrics is not None
    assert metrics.provider_name == "anthropic"
    assert metrics.model == "claude-sonnet-4-6"
    assert metrics.input_tokens == 175
    assert metrics.output_tokens == 20
    assert metrics.total_tokens == 195
    assert metrics.cache.read_tokens == 70
    assert metrics.cache.write_tokens == 5
    assert metrics.cache.write_5m_tokens == 2
    assert metrics.cache.write_1h_tokens == 3
    assert metrics.cache.write_unknown_ttl_tokens == 0
    assert metrics.cache.cached_input_tokens == 70
    assert metrics.cache.uncached_input_tokens == 100


@pytest.mark.parametrize(
    ("provider_name", "raw_usage"),
    [
        pytest.param(
            "openai",
            {"input_tokens": MAX_DURABLE_JSON_INTEGER + 1, "output_tokens": 1},
            id="top-level",
        ),
        pytest.param(
            "openai",
            {
                "input_tokens": 1,
                "output_tokens": 1,
                "input_tokens_details": {"cached_tokens": MAX_DURABLE_JSON_INTEGER + 1},
            },
            id="nested-cache-read",
        ),
        pytest.param(
            "openai",
            {
                "input_tokens": 1,
                "output_tokens": 1,
                "output_tokens_details": {"reasoning_tokens": MAX_DURABLE_JSON_INTEGER + 1},
            },
            id="nested-reasoning",
        ),
        pytest.param(
            "anthropic",
            {
                "input_tokens": 1,
                "output_tokens": 1,
                "cache_creation": {"ephemeral_5m_input_tokens": MAX_DURABLE_JSON_INTEGER + 1},
            },
            id="nested-cache-write",
        ),
        pytest.param(
            "anthropic",
            {
                "input_tokens": 1,
                "output_tokens": 1,
                "cache_details": [{"input_tokens": MAX_DURABLE_JSON_INTEGER + 1, "ttl": "5m"}],
            },
            id="nested-cache-detail",
        ),
        pytest.param(
            "anthropic",
            {
                "input_tokens": 1,
                "output_tokens": 1,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": MAX_DURABLE_JSON_INTEGER,
                    "ephemeral_1h_input_tokens": 1,
                },
            },
            id="derived-cache-write-total",
        ),
        pytest.param(
            "openai",
            {"input_tokens": MAX_DURABLE_JSON_INTEGER, "output_tokens": 1},
            id="derived-primary-total",
        ),
    ],
)
def test_normalize_usage_metrics_rejects_counter_outside_durable_range(
    provider_name: str,
    raw_usage: dict[str, object],
) -> None:
    assert (
        normalize_usage_metrics(
            provider_name=provider_name,
            model="gpt-test",
            raw_usage=raw_usage,
        )
        is None
    )


def test_normalize_vertex_usage_metrics_matches_anthropic() -> None:
    # Claude on Vertex returns the Anthropic-shaped usage payload, so the "vertex"
    # provider must fold cache tokens into input exactly like "anthropic".
    raw_usage = {
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_read_input_tokens": 70,
        "cache_creation_input_tokens": 5,
        "cache_creation": {
            "ephemeral_5m_input_tokens": 2,
            "ephemeral_1h_input_tokens": 3,
        },
    }
    metrics = normalize_usage_metrics(
        provider_name="vertex", model="claude-sonnet-4-6", raw_usage=dict(raw_usage)
    )

    assert metrics is not None
    assert metrics.input_tokens == 175
    assert metrics.total_tokens == 195
    assert metrics.cache.read_tokens == 70
    assert metrics.cache.write_tokens == 5
    assert metrics.cache.write_5m_tokens == 2
    assert metrics.cache.write_1h_tokens == 3
    assert metrics.cache.write_unknown_ttl_tokens == 0
    assert metrics.cache.cached_input_tokens == 70
    assert metrics.cache.uncached_input_tokens == 100


def test_normalize_cache_details_take_precedence_over_anthropic_cache_creation() -> None:
    metrics = normalize_usage_metrics(
        provider_name="bedrock",
        model="global.anthropic.claude-sonnet-4-6",
        raw_usage={
            "input_tokens": 1,
            "output_tokens": 0,
            "cache_creation_input_tokens": 7,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 2,
                "ephemeral_1h_input_tokens": 5,
            },
            "cache_details": [{"ttl": "5m", "input_tokens": 7}],
        },
    )

    assert metrics is not None
    assert metrics.cache.write_tokens == 7
    assert metrics.cache.write_5m_tokens == 7
    assert metrics.cache.write_1h_tokens == 0
    assert metrics.cache.write_unknown_ttl_tokens == 0


@pytest.mark.parametrize(
    "cache_evidence",
    [
        {
            "cache_creation_input_tokens": 5,
            "cache_creation": {"ephemeral_5m_input_tokens": 6},
        },
        {
            "cache_creation_input_tokens": 5,
            "cache_details": [{"ttl": "5m", "input_tokens": 6}],
        },
        {
            "cache_creation": {"ephemeral_5m_input_tokens": 5},
            "cache_details": [{"ttl": "1h", "input_tokens": 6}],
        },
        {
            "cache_creation_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 1},
            "cache_details": [{"ttl": "5m", "input_tokens": 1}],
        },
    ],
    ids=(
        "top-level-vs-creation",
        "top-level-vs-details",
        "creation-vs-details",
        "zero-vs-positive-details",
    ),
)
def test_normalize_anthropic_usage_rejects_conflicting_cache_write_totals(
    cache_evidence: dict[str, object],
) -> None:
    assert (
        normalize_usage_metrics(
            provider_name="anthropic",
            model="claude-test",
            raw_usage={"input_tokens": 1, "output_tokens": 0, **cache_evidence},
            usage_dialect=UsageDialect.ANTHROPIC,
        )
        is None
    )


def test_normalize_bedrock_anthropic_shape_by_payload() -> None:
    # Claude reached through Bedrock/a gateway registers under a name that is not
    # in the built-in alias set. The payload shape (Anthropic-only cache fields)
    # must still drive cache-token folding so tokens are not undercounted.
    raw_usage = {
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_read_input_tokens": 70,
        "cache_creation_input_tokens": 5,
    }
    metrics = normalize_usage_metrics(
        provider_name="bedrock", model="claude-sonnet-4-6", raw_usage=dict(raw_usage)
    )

    assert metrics is not None
    assert metrics.input_tokens == 175
    assert metrics.total_tokens == 195
    assert metrics.cache.read_tokens == 70
    assert metrics.cache.write_tokens == 5
    assert metrics.cache.cached_input_tokens == 70
    assert metrics.cache.uncached_input_tokens == 100


@pytest.mark.parametrize("reported_total_tokens", [13, 17])
def test_normalize_bedrock_total_before_expanding_separate_cache_tokens(
    reported_total_tokens: int,
) -> None:
    metrics = normalize_usage_metrics(
        provider_name="bedrock",
        model="us.anthropic.claude-sonnet-4-6-v1",
        raw_usage={
            "input_tokens": 11,
            "output_tokens": 2,
            "total_tokens": reported_total_tokens,
            "cache_read_input_tokens": 3,
            "cache_creation_input_tokens": 1,
            "cache_details": [{"ttl": "5m", "input_tokens": 1}],
        },
        usage_dialect=UsageDialect.ANTHROPIC,
    )

    assert metrics is not None
    assert metrics.input_tokens == 15
    assert metrics.output_tokens == 2
    assert metrics.total_tokens == 17
    assert metrics.cache.read_tokens == 3
    assert metrics.cache.write_tokens == 1
    assert metrics.cache.write_5m_tokens == 1
    assert metrics.cache.cached_input_tokens == 3
    assert metrics.cache.uncached_input_tokens == 11


def test_normalize_bedrock_rejects_contradictory_provider_total() -> None:
    assert (
        normalize_usage_metrics(
            provider_name="bedrock",
            model="us.anthropic.claude-sonnet-4-6-v1",
            raw_usage={
                "input_tokens": 11,
                "output_tokens": 2,
                "total_tokens": 14,
                "cache_read_input_tokens": 3,
                "cache_creation_input_tokens": 1,
            },
            usage_dialect=UsageDialect.ANTHROPIC,
        )
        is None
    )


def test_normalize_declared_anthropic_dialect_overrides_unknown_name() -> None:
    # A renamed adapter can declare its dialect even when the payload carries no
    # cache fields yet (so shape detection alone cannot classify it).
    metrics = normalize_usage_metrics(
        provider_name="claude-proxy",
        model="claude-sonnet-4-6",
        raw_usage={
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_read_input_tokens": 70,
            "cache_creation_input_tokens": 0,
        },
        usage_dialect=UsageDialect.ANTHROPIC,
    )

    assert metrics is not None
    assert metrics.input_tokens == 170
    assert metrics.cache.read_tokens == 70
    assert metrics.cache.cached_input_tokens == 70
    assert metrics.cache.uncached_input_tokens == 100


def test_normalize_declared_dialect_beats_name_alias() -> None:
    # An explicit dialect wins over the built-in name allowlist: a payload routed
    # through a provider registered as "vertex" but declaring the OpenAI dialect
    # must not fold cache tokens into input.
    metrics = normalize_usage_metrics(
        provider_name="vertex",
        model="gpt-5.5",
        raw_usage={
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 40},
        },
        usage_dialect="openai",
    )

    assert metrics is not None
    assert metrics.input_tokens == 100
    assert metrics.cache.read_tokens == 40
    assert metrics.cache.cached_input_tokens == 40
    assert metrics.cache.uncached_input_tokens == 60


def test_normalize_openai_usage_dialect_enum_marks_cached_tokens_as_reads() -> None:
    metrics = normalize_usage_metrics(
        provider_name="renamed-chat-provider",
        model="chat-model",
        raw_usage={
            "prompt_tokens": 9,
            "completion_tokens": 2,
            "prompt_tokens_details": {"cached_tokens": 3},
        },
        usage_dialect=UsageDialect.OPENAI,
    )

    assert metrics is not None
    assert metrics.cache.read_tokens == 3
    assert metrics.cache.cached_input_tokens == 3


def test_normalize_gemini_usage_retains_hidden_thinking_tokens() -> None:
    metrics = normalize_usage_metrics(
        provider_name="gemini",
        model="gemini-3.5-flash",
        raw_usage={
            "prompt_tokens": 5,
            "completion_tokens": 2,
            "total_tokens": 60,
        },
        usage_dialect=UsageDialect.GEMINI,
    )

    assert metrics is not None
    assert metrics.input_tokens == 5
    assert metrics.output_tokens == 55
    assert metrics.reasoning_output_tokens == 53
    assert metrics.total_tokens == 60


def test_normalize_gemini_usage_accepts_matching_explicit_thinking_tokens() -> None:
    metrics = normalize_usage_metrics(
        provider_name="gemini",
        model="gemini-3.5-flash",
        raw_usage={
            "prompt_tokens": 5,
            "completion_tokens": 2,
            "total_tokens": 60,
            "completion_tokens_details": {"reasoning_tokens": 53},
        },
        usage_dialect=UsageDialect.GEMINI,
    )

    assert metrics is not None
    assert metrics.output_tokens == 55
    assert metrics.reasoning_output_tokens == 53
    assert metrics.total_tokens == 60


def test_normalize_gemini_usage_accepts_thinking_included_in_completion_tokens() -> None:
    metrics = normalize_usage_metrics(
        provider_name="gemini",
        model="gemini-2.5-flash",
        raw_usage={
            "prompt_tokens": 5,
            "completion_tokens": 55,
            "total_tokens": 60,
            "completion_tokens_details": {"reasoning_tokens": 53},
        },
        usage_dialect=UsageDialect.GEMINI,
    )

    assert metrics is not None
    assert metrics.output_tokens == 55
    assert metrics.reasoning_output_tokens == 53
    assert metrics.total_tokens == 60


@pytest.mark.parametrize(
    "raw_usage",
    [
        {
            "prompt_tokens": 5,
            "completion_tokens": 2,
            "total_tokens": 6,
        },
        {
            "prompt_tokens": 5,
            "completion_tokens": 2,
            "total_tokens": 60,
            "completion_tokens_details": {"reasoning_tokens": 52},
        },
    ],
    ids=["total-below-visible-counters", "explicit-reasoning-disagrees-with-delta"],
)
def test_normalize_gemini_usage_rejects_contradictory_totals(
    raw_usage: dict[str, object],
) -> None:
    assert (
        normalize_usage_metrics(
            provider_name="gemini",
            model="gemini-3.5-flash",
            raw_usage=raw_usage,
            usage_dialect=UsageDialect.GEMINI,
        )
        is None
    )


def test_normalize_openai_usage_rejects_unexplained_total_mismatch() -> None:
    assert (
        normalize_usage_metrics(
            provider_name="openai-compatible-gateway",
            model="chat-model",
            raw_usage={
                "prompt_tokens": 5,
                "completion_tokens": 2,
                "total_tokens": 60,
            },
            usage_dialect=UsageDialect.OPENAI,
        )
        is None
    )


def test_normalize_unknown_dialect_falls_back_to_detection() -> None:
    # An unrecognized dialect string is treated as "auto" and detection applies.
    metrics = normalize_usage_metrics(
        provider_name="gateway",
        model="claude-sonnet-4-6",
        raw_usage={
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_read_input_tokens": 30,
        },
        usage_dialect="mystery",
    )

    assert metrics is not None
    assert metrics.input_tokens == 130
    assert metrics.cache.read_tokens == 30


def test_normalize_anthropic_top_level_cache_write_counter() -> None:
    metrics = normalize_usage_metrics(
        provider_name="anthropic",
        model="claude-sonnet-4-6",
        raw_usage={
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_creation_input_tokens": 10,
        },
    )

    assert metrics is not None
    assert metrics.cache.write_tokens == 10


def test_session_usage_summary_aggregates_model_steps_and_tools() -> None:
    events = [
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id="session_1",
            payload={
                "usage_metrics": {
                    "provider_name": "openai",
                    "model": "gpt-5.5",
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "total_tokens": 120,
                    "reasoning_output_tokens": 4,
                    "cache": {
                        "read_tokens": 60,
                        "write_tokens": 0,
                        "cached_input_tokens": 60,
                        "uncached_input_tokens": 40,
                    },
                }
            },
        ),
        Event(type=EventType.TOOL_CALL_STARTED, session_id="session_1", tool_name="read_file"),
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id="session_1",
            payload={
                "usage": {
                    "input_tokens": 50,
                    "output_tokens": 10,
                    "cache_read_input_tokens": 5,
                },
                "provider_name": "anthropic",
                "model": "claude-sonnet-4-6",
            },
        ),
    ]

    summary = session_usage_summary("session_1", events)

    assert summary.session_id == "session_1"
    assert summary.model_steps == 2
    assert summary.tool_calls == 1
    assert summary.provider_names == ["openai", "anthropic"]
    assert summary.models == ["gpt-5.5", "claude-sonnet-4-6"]
    assert summary.usage.input_tokens == 155
    assert summary.usage.output_tokens == 30
    assert summary.usage.total_tokens == 185
    assert summary.usage.reasoning_output_tokens == 4
    assert summary.usage.cache.read_tokens == 65
    assert summary.usage.cache.cached_input_tokens == 65
    assert summary.usage.cache.uncached_input_tokens == 90


def test_session_usage_summary_preserves_valid_counters_from_malformed_projection() -> None:
    events = [
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id="session_1",
            payload={
                "usage_metrics": {
                    "provider_name": " fake ",
                    "model": "valid-model",
                    "input_tokens": 7,
                    "output_tokens": 3,
                    "total_tokens": 10,
                    "reasoning_output_tokens": "not-an-integer",
                    "custom_counter": 1,
                    "cache": {
                        "read_tokens": 4,
                        "write_tokens": -1,
                    },
                }
            },
        )
    ]

    summary = session_usage_summary("session_1", events)
    decision = first_reached_limit(
        limits=RunLimits(max_total_tokens=5),
        usage=summary,
        elapsed_seconds=0,
    )

    assert summary.model_steps == 1
    assert count_model_steps_with_usage(events) == 1
    assert summary.provider_names == []
    assert summary.models == ["valid-model"]
    assert summary.usage.input_tokens == 7
    assert summary.usage.output_tokens == 3
    assert summary.usage.total_tokens == 10
    assert summary.usage.reasoning_output_tokens == 0
    assert summary.usage.cache.read_tokens == 4
    assert summary.usage.cache.write_tokens == 0
    assert decision is not None
    assert decision.limit is StopLimit.TOTAL_TOKENS
    assert decision.actual == 10


@pytest.mark.parametrize(
    "normalized_usage",
    [None, "invalid", []],
    ids=["null", "string", "array"],
)
def test_session_usage_summary_does_not_reinterpret_present_invalid_projection(
    normalized_usage: object,
) -> None:
    payload = {
        "provider_name": "fake",
        "model": "valid-model",
        "usage_metrics": normalized_usage,
        "usage": {
            "input_tokens": 7,
            "output_tokens": 3,
            "total_tokens": 10,
        },
    }
    events = [
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id="session_1",
            payload=payload,
        )
    ]

    assert aggregate_usage_metrics_from_event_payload(payload) is None
    assert summary_usage_metrics_from_event_payload(payload) is None

    summary = session_usage_summary("session_1", events)

    assert summary.model_steps == 1
    assert count_model_steps_with_usage(events) == 0
    assert summary.provider_names == []
    assert summary.models == []
    assert summary.usage.total_tokens == 0


def test_causal_budget_usage_summary_aggregates_related_sessions() -> None:
    events = [
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id="sess_parent",
            payload={
                "usage_metrics": {
                    "provider_name": "openai",
                    "model": "gpt-5.5",
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "total_tokens": 120,
                }
            },
        ),
        Event(type=EventType.TOOL_CALL_STARTED, session_id="sess_child", tool_name="read_file"),
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id="sess_child",
            payload={
                "usage_metrics": {
                    "provider_name": "openai",
                    "model": "gpt-5.5",
                    "input_tokens": 50,
                    "output_tokens": 10,
                    "total_tokens": 60,
                }
            },
        ),
    ]

    summary = causal_budget_usage_summary(
        causal_budget_id="job_shared",
        session_ids=["sess_parent", "sess_child"],
        events=events,
    )

    assert summary.causal_budget_id == "job_shared"
    assert summary.session_ids == ["sess_parent", "sess_child"]
    assert summary.session_count == 2
    assert summary.model_steps == 2
    assert summary.tool_calls == 1
    assert summary.provider_names == ["openai"]
    assert summary.models == ["gpt-5.5"]
    assert summary.usage.input_tokens == 150
    assert summary.usage.output_tokens == 30
    assert summary.usage.total_tokens == 180
    assert [item.session_id for item in summary.session_summaries] == [
        "sess_parent",
        "sess_child",
    ]
    assert summary.session_summaries[0].usage.input_tokens == 100
    assert summary.session_summaries[1].tool_calls == 1


def test_session_and_causal_usage_summaries_preserve_counters_beyond_int64() -> None:
    maximum = MAX_DURABLE_JSON_INTEGER
    expected = maximum * 2
    events = [
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id="sess_overflow",
            payload={
                "usage_metrics": {
                    "provider_name": "fake",
                    "model": "fake-model",
                    "input_tokens": maximum,
                    "output_tokens": maximum,
                    "total_tokens": maximum,
                    "reasoning_output_tokens": maximum,
                    "cache": {
                        "read_tokens": maximum,
                        "write_tokens": maximum,
                        "write_5m_tokens": maximum,
                        "write_1h_tokens": maximum,
                        "write_unknown_ttl_tokens": maximum,
                        "cached_input_tokens": maximum,
                        "uncached_input_tokens": maximum,
                    },
                }
            },
        )
        for _ in range(2)
    ]

    summary = session_usage_summary("sess_overflow", events)
    causal = causal_budget_usage_summary(
        causal_budget_id="budget_overflow",
        session_ids=["sess_overflow"],
        events=events,
    )

    assert summary.usage.input_tokens == expected
    assert summary.usage.output_tokens == expected
    assert summary.usage.total_tokens == expected
    assert summary.usage.reasoning_output_tokens == expected
    assert summary.usage.cache.read_tokens == expected
    assert summary.usage.cache.write_tokens == expected
    assert summary.usage.cache.write_5m_tokens == expected
    assert summary.usage.cache.write_1h_tokens == expected
    assert summary.usage.cache.write_unknown_ttl_tokens == expected
    assert summary.usage.cache.cached_input_tokens == expected
    assert summary.usage.cache.uncached_input_tokens == expected
    assert causal.usage.total_tokens == expected
    assert causal.session_summaries[0].usage.total_tokens == expected

    python_dump = summary.model_dump(mode="python")
    assert python_dump["usage"]["total_tokens"] == expected
    assert type(summary).model_validate(python_dump) == summary
    json_dump = summary.model_dump(mode="json")
    assert json_dump["usage"]["total_tokens"] == str(expected)
    assert type(summary).model_validate_json(summary.model_dump_json()) == summary

    decision = first_reached_limit(
        limits=RunLimits(max_total_tokens=maximum),
        usage=summary,
        elapsed_seconds=0,
    )
    assert decision is not None
    assert decision.limit is StopLimit.TOTAL_TOKENS
    assert decision.actual == expected


def test_estimate_session_cost_prices_each_model_step() -> None:
    events = [
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id="session_1",
            payload={
                "usage_metrics": {
                    "provider_name": "openai",
                    "model": "gpt-5.5-2026-04-23",
                    "input_tokens": 1000,
                    "output_tokens": 200,
                    "total_tokens": 1200,
                    "reasoning_output_tokens": 0,
                    "cache": {
                        "read_tokens": 400,
                        "write_tokens": 0,
                        "cached_input_tokens": 400,
                        "uncached_input_tokens": 600,
                    },
                }
            },
        ),
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id="session_1",
            payload={
                "usage_metrics": {
                    "provider_name": "anthropic",
                    "model": "claude-sonnet-4-6",
                    "input_tokens": 1000,
                    "output_tokens": 100,
                    "total_tokens": 1100,
                    "reasoning_output_tokens": 0,
                    "cache": {
                        "read_tokens": 300,
                        "write_tokens": 200,
                        "cached_input_tokens": 300,
                        "uncached_input_tokens": 500,
                    },
                }
            },
        ),
    ]
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="openai",
                model="gpt-5.5",
                match="prefix",
                input_per_million=Decimal("2"),
                output_per_million=Decimal("8"),
                cache_read_input_per_million=Decimal("0.5"),
            ),
            ModelPrice.fixed(
                provider_name="anthropic",
                model="claude-sonnet-4-6",
                input_per_million=Decimal("3"),
                output_per_million=Decimal("15"),
                cache_read_input_per_million=Decimal("0.3"),
                cache_write_input_per_million=Decimal("3.75"),
            ),
        )
    )

    summary = estimate_session_cost(session_id="session_1", events=events, pricing=pricing)

    assert summary.model_steps == 2
    assert summary.priced_model_steps == 2
    assert summary.unpriced_model_steps == 0
    assert summary.line_items[0].pricing_model == "gpt-5.5"
    assert summary.line_items[0].pricing_match == "prefix"
    assert summary.line_items[0].input_cost == Decimal("0.0012")
    assert summary.line_items[0].cache_read_input_cost == Decimal("0.0002")
    assert summary.line_items[0].output_cost == Decimal("0.0016")
    assert summary.line_items[0].total_cost == Decimal("0.0030")
    assert summary.line_items[1].input_cost == Decimal("0.0015")
    assert summary.line_items[1].cache_read_input_cost == Decimal("0.00009")
    assert summary.line_items[1].cache_write_input_cost == Decimal("0.00075")
    assert summary.line_items[1].output_cost == Decimal("0.0015")
    assert summary.line_items[1].total_cost == Decimal("0.00384")
    assert summary.total_cost == Decimal("0.00684")


def test_estimate_session_cost_prices_each_hosted_web_search_call() -> None:
    event = Event(
        type=EventType.MODEL_COMPLETED,
        session_id="session_1",
        payload={
            "usage_metrics": {
                "provider_name": "openai",
                "model": "gpt-test",
                "input_tokens": 1000,
                "output_tokens": 100,
                "total_tokens": 1100,
                "reasoning_output_tokens": 0,
                "cache": {
                    "read_tokens": 0,
                    "write_tokens": 0,
                    "cached_input_tokens": 0,
                    "uncached_input_tokens": 1000,
                },
                "hosted_tools": {
                    "web_search_calls": 3,
                    "web_search_outcome_unknown": 0,
                },
            }
        },
    )
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="openai",
                model="gpt-test",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("2"),
                web_search_per_thousand=Decimal("10"),
            ),
        )
    )

    summary = estimate_session_cost(session_id="session_1", events=[event], pricing=pricing)

    assert summary.priced_model_steps == 1
    assert summary.line_items[0].web_search_calls == 3
    assert summary.line_items[0].web_search_cost == Decimal("0.03")
    assert summary.line_items[0].total_cost == Decimal("0.0312")


@pytest.mark.parametrize(
    ("hosted_tools", "reason"),
    [
        (
            {"web_search_calls": 1, "web_search_outcome_unknown": 0},
            "hosted web-search pricing is unavailable",
        ),
        (
            {"web_search_calls": 0, "web_search_outcome_unknown": 1},
            "hosted web-search outcome and billing are unknown",
        ),
    ],
)
def test_estimate_session_cost_marks_unpriceable_hosted_search_unpriced(
    hosted_tools: dict[str, int], reason: str
) -> None:
    event = Event(
        type=EventType.MODEL_COMPLETED,
        session_id="session_1",
        payload={
            "usage_metrics": {
                "provider_name": "openai",
                "model": "gpt-test",
                "input_tokens": 1,
                "output_tokens": 1,
                "total_tokens": 2,
                "reasoning_output_tokens": 0,
                "cache": {
                    "read_tokens": 0,
                    "write_tokens": 0,
                    "cached_input_tokens": 0,
                    "uncached_input_tokens": 1,
                },
                "hosted_tools": hosted_tools,
            }
        },
    )
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="openai",
                model="gpt-test",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("1"),
            ),
        )
    )

    summary = estimate_session_cost(session_id="session_1", events=[event], pricing=pricing)

    assert summary.unpriced_model_steps == 1
    assert summary.line_items[0].missing_pricing_reason == reason


def test_session_usage_counts_unknown_hosted_search_without_model_completion() -> None:
    summary = session_usage_summary(
        "session_1",
        [
            Event(
                type=EventType.MODEL_HOSTED_TOOL_CALL,
                session_id="session_1",
                payload={
                    "tool_type": "web_search",
                    "call_id": "ws_1",
                    "status": "outcome_unknown",
                    "provider_name": "openai",
                    "model": "gpt-5.6",
                },
            ),
            Event(
                type=EventType.MODEL_HOSTED_TOOL_CALL,
                session_id="session_1",
                payload={
                    "tool_type": "future_hosted_tool",
                    "call_id": "future_1",
                    "status": "outcome_unknown",
                },
            ),
        ],
    )

    assert summary.model_steps == 0
    assert summary.usage.hosted_tools.web_search_calls == 0
    assert summary.usage.hosted_tools.web_search_outcome_unknown == 1
    assert summary.provider_names == ["openai"]
    assert summary.models == ["gpt-5.6"]


@pytest.mark.parametrize("status", ["completed", "incomplete", "failed"])
def test_terminal_hosted_search_is_usage_and_cost_evidence_without_completion(
    status: str,
) -> None:
    event = Event(
        type=EventType.MODEL_HOSTED_TOOL_CALL,
        session_id="session_1",
        payload={
            "tool_type": "web_search",
            "call_id": "ws_1",
            "status": status,
            "provider_name": "openai",
            "model": "gpt-test",
            "model_attempt_id": "attempt_1",
        },
    )
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="openai",
                model="gpt-test",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("1"),
                web_search_per_thousand=Decimal("10"),
            ),
        )
    )

    usage = session_usage_summary("session_1", [event])
    cost = estimate_session_cost(session_id="session_1", events=[event], pricing=pricing)

    assert usage.usage.hosted_tools.web_search_calls == 1
    assert cost.model_steps == 0
    assert cost.priced_model_steps == 0
    assert cost.line_items[0].model_step == 0
    assert cost.line_items[0].web_search_calls == 1
    assert cost.line_items[0].web_search_cost == Decimal("0.01")


def test_hosted_search_lifecycle_and_completion_cost_are_deduplicated() -> None:
    events = [
        Event(
            type=EventType.MODEL_HOSTED_TOOL_CALL,
            session_id="session_1",
            payload={
                "tool_type": "web_search",
                "call_id": "ws_1",
                "status": "completed",
                "provider_name": "openai",
                "model": "gpt-test",
                "model_attempt_id": "attempt_1",
            },
        ),
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id="session_1",
            payload={
                "provider_name": "openai",
                "requested_model": "gpt-test",
                "model": "gpt-test",
                "model_attempt_id": "attempt_1",
                "usage_metrics": {
                    "provider_name": "openai",
                    "requested_model": "gpt-test",
                    "model": "gpt-test",
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "total_tokens": 2,
                },
                "hosted_tool_usage": {
                    "web_search_calls": 1,
                    "web_search_outcome_unknown": 0,
                },
            },
        ),
    ]
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="openai",
                model="gpt-test",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("1"),
                web_search_per_thousand=Decimal("10"),
            ),
        )
    )

    usage = session_usage_summary("session_1", events)
    cost = estimate_session_cost(session_id="session_1", events=events, pricing=pricing)

    assert usage.usage.hosted_tools.web_search_calls == 1
    assert cost.model_steps == 1
    assert cost.line_items[0].web_search_calls == 1
    assert cost.line_items[0].web_search_cost == Decimal("0.01")


def _cost_by_every_reader(
    events: list[Event], pricing: PriceBook
) -> list[tuple[Decimal, int, int, int]]:
    """Cost, priced steps, unpriced steps and rows, from each reader of cost events."""

    from cayu.events import EventType
    from cayu.runtime._cost_accounting import CostAccountingReducer
    from cayu.sessions._call_inspection import CallPricer
    from cayu.sessions.event_queries import EventQuery

    reducer = CostAccountingReducer(
        EventQuery(session_id="session_1"), pricing, currency="USD", details=True
    )
    for sequence, event in enumerate(events, start=1):
        reducer.add(sequence, event)
    reduced = reducer.snapshot().details
    assert reduced is not None
    pricer = CallPricer(pricing)
    calls = [cost for event in events if (cost := pricer.observe(event)) is not None]
    steps = sum(event.type is EventType.MODEL_COMPLETED for event in events)
    assert len(calls) == steps
    loose = pricer.unclaimed()
    read = [
        (cost.total_cost, cost.priced_model_steps, cost.unpriced_model_steps, len(cost.line_items))
        for cost in (
            estimate_session_cost(session_id="session_1", events=events, pricing=pricing),
            reduced,
        )
    ]
    priced = sum(call.priced for call in calls)
    amount = sum((call.amount for call in (*calls, *loose)), Decimal(0))
    return [*read, (amount, priced, steps - priced, len(calls) + len(loose))]


@pytest.mark.parametrize(
    ("billed", "completion", "expected"),
    [
        # The completion counts one call, and the event says it was free.
        ([0], "usage", ("0.000002", 1, 0, 1)),
        ([3], "usage", ("0.030002", 1, 0, 1)),
        ([0, 2], "usage", ("0.020002", 1, 0, 1)),
        # A free call doesn't stand in for usage the completion lacks.
        ([0], "no usage", ("0", 0, 1, 1)),
        # Nor when the completion counts that call but reports no tokens.
        ([0], "searches only", ("0", 0, 1, 1)),
        # A billed call still prices such a completion, as its own count would.
        ([2], "searches only", ("0.02", 1, 0, 1)),
        # A free call without a completion is no cost row.
        ([0], None, ("0", 0, 0, 0)),
        ([2], None, ("0.02", 0, 0, 1)),
    ],
)
def test_every_cost_reader_charges_what_the_search_events_say_was_billed(
    billed: list[int], completion: str | None, expected: tuple[str, int, int, int]
) -> None:
    identity = {"provider_name": "example", "model": "m", "model_attempt_id": "attempt_1"}
    events = [
        Event(
            type=EventType.MODEL_HOSTED_TOOL_CALL,
            session_id="session_1",
            payload={
                **identity,
                "tool_type": "web_search",
                "call_id": f"search_{index}",
                "status": "completed" if count else "failed",
                "billed_searches": count,
            },
        )
        for index, count in enumerate(billed)
    ]
    if completion is not None:
        metrics = {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
        usage = {"usage_metrics": {"provider_name": "example", "model": "m", **metrics}}
        hosted = {"web_search_calls": len(billed), "web_search_outcome_unknown": 0}
        events.append(
            Event(
                type=EventType.MODEL_COMPLETED,
                session_id="session_1",
                payload={
                    **identity,
                    "requested_model": "m",
                    **({**usage, "hosted_tool_usage": hosted} if completion == "usage" else {}),
                    **({"hosted_tool_usage": hosted} if completion == "searches only" else {}),
                },
            )
        )
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="example",
                model="m",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("1"),
                web_search_per_thousand=Decimal("10"),
            ),
        )
    )
    cost, *counts = expected
    assert _cost_by_every_reader(events, pricing) == [(Decimal(cost), *counts)] * 3


@pytest.mark.parametrize(
    ("completion", "evidence", "expected"),
    [
        # The completion names the model that ran; the search event names the one asked for.
        (
            {"hosted_tool_usage": {"web_search_calls": 1, "web_search_outcome_unknown": 0}},
            True,
            ("0.01", 1, 0, 1),
        ),
        ({}, True, ("0.01", 1, 0, 1)),
        # Usage that is there but can't be read is missing, whatever the searches cost.
        ({"usage_metrics": "unreadable"}, True, ("0", 0, 1, 1)),
        (
            {"usage_metrics": "unreadable", "hosted_tool_usage": {"web_search_calls": 1}},
            False,
            ("0", 0, 1, 1),
        ),
        # A completion's own count of nothing is no usage either.
        (
            {"hosted_tool_usage": {"web_search_calls": 0, "web_search_outcome_unknown": 0}},
            False,
            ("0", 0, 1, 1),
        ),
    ],
)
def test_every_cost_reader_prices_a_completion_by_its_own_identity_and_usage(
    completion: dict[str, object], evidence: bool, expected: tuple[str, int, int, int]
) -> None:
    attempt = {"provider_name": "example", "model_attempt_id": "attempt_1"}
    events = [
        Event(
            type=EventType.MODEL_HOSTED_TOOL_CALL,
            session_id="session_1",
            payload={
                **attempt,
                "model": "alias",
                "tool_type": "web_search",
                "call_id": "search_1",
                "status": "completed",
            },
        )
    ] * evidence
    events.append(
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id="session_1",
            payload={**attempt, "requested_model": "alias", "model": "resolved", **completion},
        )
    )
    pricing = PriceBook(
        prices=tuple(
            ModelPrice.fixed(
                provider_name="example",
                model=model,
                input_per_million=Decimal("1"),
                output_per_million=Decimal("1"),
                web_search_per_thousand=Decimal(rate),
            )
            for model, rate in (("resolved", "10"), ("alias", "20"))
        )
    )
    cost, *counts = expected
    assert _cost_by_every_reader(events, pricing) == [(Decimal(cost), *counts)] * 3


def test_terminal_search_remains_priceable_when_completion_has_no_token_usage() -> None:
    events = [
        Event(
            type=EventType.MODEL_HOSTED_TOOL_CALL,
            session_id="session_1",
            payload={
                "tool_type": "web_search",
                "call_id": "ws_1",
                "status": "completed",
                "provider_name": "openai",
                "model": "gpt-test",
                "model_attempt_id": "attempt_1",
            },
        ),
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id="session_1",
            payload={
                "provider_name": "openai",
                "requested_model": "gpt-test",
                "model": "gpt-test",
                "model_attempt_id": "attempt_1",
            },
        ),
    ]
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="openai",
                model="gpt-test",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("1"),
                web_search_per_thousand=Decimal("10"),
            ),
        )
    )

    cost = estimate_session_cost(session_id="session_1", events=events, pricing=pricing)

    assert cost.model_steps == 1
    assert cost.line_items[0].web_search_calls == 1
    assert cost.line_items[0].web_search_cost == Decimal("0.01")


def test_estimate_cost_marks_malformed_normalized_usage_unpriced() -> None:
    malformed = Event(
        type=EventType.MODEL_COMPLETED,
        session_id="session_1",
        payload={
            "provider_name": " fake ",
            "requested_model": " valid-model ",
            "model": " valid-model ",
            "billing_identity": {
                "provider_name": " fake ",
                "resource_id": "valid-model",
            },
            "usage_metrics": {
                "provider_name": " fake ",
                "model": "valid-model",
                "input_tokens": 7,
                "output_tokens": 3,
                "total_tokens": 10,
                "reasoning_output_tokens": "not-an-integer",
                "cache": {
                    "read_tokens": 4,
                    "write_tokens": -1,
                },
            },
        },
    )
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="fake",
                model="valid-model",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("1"),
            ),
        )
    )

    session = estimate_session_cost(
        session_id="session_1",
        events=[malformed],
        pricing=pricing,
    )
    causal = estimate_causal_budget_cost(
        causal_budget_id="budget_1",
        session_ids=["session_1"],
        events=[malformed],
        pricing=pricing,
    )

    assert session.model_steps == 1
    assert session.priced_model_steps == 0
    assert session.unpriced_model_steps == 1
    assert session.total_cost == 0
    assert session.line_items[0].provider_name is None
    assert session.line_items[0].requested_model is None
    assert session.line_items[0].model is None
    assert session.line_items[0].billing_identity is None
    assert session.line_items[0].missing_pricing_reason == (
        "model.completed event has no valid normalized usage metrics"
    )
    assert causal.unpriced_model_steps == 1
    assert causal.session_costs == (session,)


def test_estimate_session_cost_matches_a_provider_dated_model_prefix() -> None:
    events = [
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id="session_1",
            payload={
                "usage_metrics": {
                    "provider_name": "openai",
                    "requested_model": "gpt-5.4-mini",
                    "model": "gpt-5.4-mini-2026-06-01",
                    "input_tokens": 1000,
                    "output_tokens": 100,
                    "total_tokens": 1100,
                    "reasoning_output_tokens": 0,
                    "cache": {
                        "read_tokens": 0,
                        "write_tokens": 0,
                        "cached_input_tokens": 0,
                        "uncached_input_tokens": 1000,
                    },
                }
            },
        )
    ]
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="openai",
                model="gpt-5.4-mini",
                match="prefix",
                input_per_million=Decimal("0.25"),
                output_per_million=Decimal("2.00"),
            ),
        )
    )

    summary = estimate_session_cost(session_id="session_1", events=events, pricing=pricing)

    assert summary.priced_model_steps == 1
    assert summary.unpriced_model_steps == 0
    assert summary.line_items[0].model == "gpt-5.4-mini-2026-06-01"
    assert summary.line_items[0].requested_model == "gpt-5.4-mini"
    assert summary.line_items[0].pricing_model == "gpt-5.4-mini"
    assert summary.line_items[0].pricing_match == "prefix"
    assert summary.total_cost == Decimal("0.00045")


def test_estimate_causal_budget_cost_prices_related_sessions() -> None:
    events = [
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id="sess_parent",
            payload={
                "usage_metrics": {
                    "provider_name": "openai",
                    "model": "gpt-5.5",
                    "input_tokens": 1000,
                    "output_tokens": 100,
                    "total_tokens": 1100,
                    "cache": {
                        "read_tokens": 200,
                        "write_tokens": 0,
                        "cached_input_tokens": 200,
                        "uncached_input_tokens": 800,
                    },
                }
            },
        ),
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id="sess_child",
            payload={
                "usage_metrics": {
                    "provider_name": "openai",
                    "model": "gpt-5.5",
                    "input_tokens": 500,
                    "output_tokens": 50,
                    "total_tokens": 550,
                }
            },
        ),
    ]
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="openai",
                model="gpt-5.5",
                input_per_million=Decimal("2"),
                output_per_million=Decimal("8"),
                cache_read_input_per_million=Decimal("0.5"),
            ),
        )
    )

    summary = estimate_causal_budget_cost(
        causal_budget_id="job_shared",
        session_ids=["sess_parent", "sess_child"],
        events=events,
        pricing=pricing,
    )

    assert summary.causal_budget_id == "job_shared"
    assert summary.session_ids == ["sess_parent", "sess_child"]
    assert summary.session_count == 2
    assert summary.model_steps == 2
    assert summary.priced_model_steps == 2
    assert summary.unpriced_model_steps == 0
    assert summary.line_items[0].total_cost == Decimal("0.0025")
    assert summary.line_items[1].total_cost == Decimal("0.0014")
    assert summary.total_cost == Decimal("0.0039")
    assert [item.session_id for item in summary.session_costs] == [
        "sess_parent",
        "sess_child",
    ]
    assert summary.session_costs[0].total_cost == Decimal("0.0025")
    assert summary.session_costs[1].total_cost == Decimal("0.0014")


def test_estimate_session_cost_reports_unpriced_model_steps() -> None:
    events = [
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id="session_1",
            payload={
                "usage_metrics": {
                    "provider_name": "openai",
                    "model": "gpt-unknown",
                    "input_tokens": 100,
                    "output_tokens": 10,
                    "total_tokens": 110,
                    "reasoning_output_tokens": 0,
                    "cache": {
                        "read_tokens": 0,
                        "write_tokens": 0,
                        "cached_input_tokens": 0,
                        "uncached_input_tokens": 100,
                    },
                }
            },
        ),
        Event(type=EventType.MODEL_COMPLETED, session_id="session_1", payload={}),
    ]
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="openai",
                model="gpt-5.5",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("2"),
            ),
        )
    )

    summary = estimate_session_cost(session_id="session_1", events=events, pricing=pricing)

    assert summary.total_cost == Decimal("0")
    assert summary.priced_model_steps == 0
    assert summary.unpriced_model_steps == 2
    assert summary.line_items[0].missing_pricing_reason == "no matching model pricing"
    assert (
        summary.line_items[1].missing_pricing_reason
        == "model.completed event has no token usage metrics"
    )


def test_estimate_session_cost_rejects_currency_mismatch() -> None:
    events = [
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id="session_1",
            payload={
                "usage_metrics": {
                    "provider_name": "openai",
                    "model": "gpt-5.5",
                    "input_tokens": 100,
                    "output_tokens": 10,
                    "total_tokens": 110,
                    "reasoning_output_tokens": 0,
                    "cache": {
                        "read_tokens": 0,
                        "write_tokens": 0,
                        "cached_input_tokens": 0,
                        "uncached_input_tokens": 100,
                    },
                }
            },
        )
    ]
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="openai",
                model="gpt-5.5",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("2"),
                currency="EUR",
            ),
        )
    )

    summary = estimate_session_cost(
        session_id="session_1",
        events=events,
        pricing=pricing,
        currency="USD",
    )

    assert summary.total_cost == Decimal("0")
    assert summary.unpriced_model_steps == 1
    assert summary.line_items[0].missing_pricing_reason == (
        "pricing currency EUR does not match requested USD"
    )


def test_estimate_session_cost_prefers_exact_pricing_over_prefix_pricing() -> None:
    events = [
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id="session_1",
            payload={
                "usage_metrics": {
                    "provider_name": "openai",
                    "model": "gpt-5.5-special",
                    "input_tokens": 1000,
                    "output_tokens": 0,
                    "total_tokens": 1000,
                    "reasoning_output_tokens": 0,
                    "cache": {
                        "read_tokens": 0,
                        "write_tokens": 0,
                        "cached_input_tokens": 0,
                        "uncached_input_tokens": 1000,
                    },
                }
            },
        )
    ]
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="openai",
                model="gpt-5.5",
                match="prefix",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("1"),
            ),
            ModelPrice.fixed(
                provider_name="openai",
                model="gpt-5.5-special",
                match="exact",
                input_per_million=Decimal("10"),
                output_per_million=Decimal("1"),
            ),
        )
    )

    summary = estimate_session_cost(
        session_id="session_1",
        events=events,
        pricing=pricing,
        currency="usd",
    )

    assert summary.currency == "USD"
    assert summary.line_items[0].pricing_match == "exact"
    assert summary.total_cost == Decimal("0.01")


def test_estimate_session_cost_respects_explicit_zero_cache_prices() -> None:
    events = [
        Event(
            type=EventType.MODEL_COMPLETED,
            session_id="session_1",
            payload={
                "usage_metrics": {
                    "provider_name": "openai",
                    "model": "gpt-5.5",
                    "input_tokens": 1000,
                    "output_tokens": 0,
                    "total_tokens": 1000,
                    "reasoning_output_tokens": 0,
                    "cache": {
                        "read_tokens": 800,
                        "write_tokens": 100,
                        "cached_input_tokens": 800,
                        "uncached_input_tokens": 100,
                    },
                }
            },
        )
    ]
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="openai",
                model="gpt-5.5",
                input_per_million=Decimal("10"),
                output_per_million=Decimal("10"),
                cache_read_input_per_million=Decimal("0"),
                cache_write_input_per_million=Decimal("0"),
            ),
        )
    )

    summary = estimate_session_cost(session_id="session_1", events=events, pricing=pricing)

    assert summary.line_items[0].input_cost == Decimal("0.001")
    assert summary.line_items[0].cache_read_input_cost == Decimal("0")
    assert summary.line_items[0].cache_write_input_cost == Decimal("0")
    assert summary.total_cost == Decimal("0.001")


def test_request_budget_limits_validate_currency_and_copy_pricing() -> None:
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="openai",
                model="gpt-5.5",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("2"),
            ),
        )
    )

    budget = BudgetLimit(
        scope="run",
        max_estimated_cost=Decimal("0.01"),
        pricing=pricing,
        currency="usd",
    )
    (copied,) = copy_request_budget_limits((budget,))

    assert copied is not budget
    assert copied.currency == "USD"
    assert copied.scope == "run"
    assert copied.pricing is not budget.pricing
    assert copied.pricing.prices[0] is not budget.pricing.prices[0]


def test_request_budget_limits_reject_reservations_on_session_and_run_scopes() -> None:
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="openai",
                model="gpt-5.5",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("2"),
            ),
        )
    )

    for scope in ("session", "run"):
        budget = BudgetLimit(
            scope=scope,
            max_estimated_cost=Decimal("0.01"),
            pricing=pricing,
            reservation=BudgetReservation(max_input_tokens=1, max_output_tokens=0),
        )
        with pytest.raises(ValueError, match="must not use reservations"):
            copy_request_budget_limits((budget,))


def test_request_budget_limits_allow_reservations_on_shared_scopes() -> None:
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="openai",
                model="gpt-5.5",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("2"),
            ),
        )
    )

    limits = copy_request_budget_limits(
        (
            BudgetLimit(
                scope="app",
                max_estimated_cost=Decimal("0.01"),
                pricing=pricing,
                reservation=BudgetReservation(max_input_tokens=1, max_output_tokens=0),
            ),
            BudgetLimit(
                scope="agent",
                key="assistant",
                max_estimated_cost=Decimal("0.02"),
                pricing=pricing,
                reservation=BudgetReservation(max_input_tokens=2, max_output_tokens=1),
            ),
            BudgetLimit(
                scope="causal",
                key="job_1",
                max_estimated_cost=Decimal("0.03"),
                pricing=pricing,
                reservation=BudgetReservation(max_input_tokens=3, max_output_tokens=0),
            ),
        )
    )

    assert [limit.scope for limit in limits] == ["app", "agent", "causal"]
    assert all(limit.reservation is not None for limit in limits)
    assert limits[1].reservation is not None
    assert limits[1].reservation.max_input_tokens == 2


def test_request_budget_limits_validate_agent_and_causal_keys() -> None:
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="openai",
                model="gpt-5.5",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("2"),
            ),
        )
    )

    limits = request_budget_limits_for_session(
        limits=(
            BudgetLimit(
                scope="agent",
                key="assistant",
                max_estimated_cost=Decimal("0.01"),
                pricing=pricing,
            ),
            BudgetLimit(
                scope="causal",
                key="job_1",
                max_estimated_cost=Decimal("0.02"),
                pricing=pricing,
            ),
        ),
        agent_name="assistant",
        causal_budget_id="job_1",
    )

    assert [limit.scope for limit in limits] == ["agent", "causal"]
    with pytest.raises(ValueError, match="does not match"):
        request_budget_limits_for_session(
            limits=(
                BudgetLimit(
                    scope="agent",
                    key="other",
                    max_estimated_cost=Decimal("0.01"),
                    pricing=pricing,
                ),
            ),
            agent_name="assistant",
            causal_budget_id="job_1",
        )


def test_usage_metrics_from_event_payload_rejects_non_usage_payload() -> None:
    assert usage_metrics_from_event_payload({"usage": "bad"}) is None
    assert usage_metrics_from_event_payload({"usage": {}}) is None


def test_run_limits_detect_reached_token_budget() -> None:
    summary = session_usage_summary(
        "session_1",
        [
            Event(
                type=EventType.MODEL_COMPLETED,
                session_id="session_1",
                payload={
                    "usage_metrics": {
                        "input_tokens": 7,
                        "output_tokens": 3,
                        "total_tokens": 10,
                        "reasoning_output_tokens": 0,
                        "cache": {
                            "read_tokens": 0,
                            "write_tokens": 0,
                            "cached_input_tokens": 0,
                            "uncached_input_tokens": 7,
                        },
                    }
                },
            )
        ],
    )

    decision = first_reached_limit(
        limits=RunLimits(max_total_tokens=10),
        usage=summary,
        elapsed_seconds=0,
    )

    assert decision is not None
    assert decision.limit == StopLimit.TOTAL_TOKENS
    assert decision.maximum == 10
    assert decision.actual == 10
    assert decision.message == "Run limit reached: total_tokens 10 >= 10."


def test_run_limits_allow_tool_call_until_capacity_is_exceeded() -> None:
    summary = session_usage_summary(
        "session_1",
        [Event(type=EventType.TOOL_CALL_STARTED, session_id="session_1")],
    )

    allowed = first_reached_limit(
        limits=RunLimits(max_tool_calls=2),
        usage=summary,
        elapsed_seconds=0,
        pending_tool_calls=1,
    )
    blocked = first_reached_limit(
        limits=RunLimits(max_tool_calls=2),
        usage=summary,
        elapsed_seconds=0,
        pending_tool_calls=2,
    )

    assert allowed is None
    assert blocked is not None
    assert blocked.limit == StopLimit.TOOL_CALLS
    assert blocked.actual == 3
    # Tool calls only stop past capacity, so the message uses a strict ">".
    assert blocked.message == "Run limit reached: tool_calls 3 > 2."


def test_has_run_limits_detects_empty_and_configured_limits() -> None:
    assert not has_run_limits(RunLimits())
    assert has_run_limits(RunLimits(max_elapsed_seconds=1))


def test_run_limits_scope_defaults_to_run() -> None:
    assert RunLimits().scope == "run"


def test_copy_run_limits_preserves_scope() -> None:
    copied = copy_run_limits(RunLimits(scope="run", max_tool_calls=3))
    assert copied.scope == "run"
    assert copied.max_tool_calls == 3


def test_run_limits_scope_alone_is_not_a_limit() -> None:
    assert not has_run_limits(RunLimits(scope="run"))


def test_stop_decision_supports_estimated_cost_with_decimal_values() -> None:
    decision = StopDecision(
        limit=StopLimit.ESTIMATED_COST,
        maximum=Decimal("0.50"),
        actual=Decimal("0.51"),
        message="Budget reached: 0.51 >= 0.50 USD.",
    )

    assert decision.limit == StopLimit.ESTIMATED_COST
    assert decision.maximum == Decimal("0.50")
    assert decision.actual == Decimal("0.51")


def test_cayu_app_get_session_cost_uses_durable_events() -> None:
    app = CayuApp()
    asyncio.run(
        app.session_store.create(
            RunRequest(
                agent_name="assistant",
                messages=[Message.text("user", "hi")],
                session_id="cost_session",
            ),
            identity=SessionIdentity(
                provider_name="openai",
                model="gpt-5.6",
                runtime_name="cayu",
                runtime_version=None,
            ),
        )
    )
    asyncio.run(
        app.session_store.append_events(
            "cost_session",
            [
                Event(
                    type=EventType.MODEL_HOSTED_TOOL_CALL,
                    session_id="cost_session",
                    payload={
                        "tool_type": "web_search",
                        "call_id": "ws_1",
                        "status": "failed",
                        "provider_name": "openai",
                        "model": "gpt-5.5",
                        "model_attempt_id": "attempt_1",
                    },
                ),
                Event(
                    type=EventType.MODEL_COMPLETED,
                    session_id="cost_session",
                    payload={
                        "model_attempt_id": "attempt_1",
                        "usage_metrics": {
                            "provider_name": "openai",
                            "model": "gpt-5.5",
                            "input_tokens": 1000,
                            "output_tokens": 100,
                            "total_tokens": 1100,
                            "reasoning_output_tokens": 0,
                            "cache": {
                                "read_tokens": 0,
                                "write_tokens": 0,
                                "cached_input_tokens": 0,
                                "uncached_input_tokens": 1000,
                            },
                        },
                    },
                ),
            ],
        )
    )
    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="openai",
                model="gpt-5.5",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("10"),
                web_search_per_thousand=Decimal("10"),
            ),
        )
    )

    summary = asyncio.run(app.get_session_cost("cost_session", pricing))

    assert summary.total_cost == Decimal("0.012")


def test_cayu_app_cost_methods_consume_the_price_book_directly() -> None:
    async def run():
        app = CayuApp()
        await app.session_store.create(
            RunRequest(
                agent_name="assistant",
                messages=[Message.text("user", "hi")],
                session_id="tiered_cost_session",
                causal_budget_id="tiered_cost_job",
            ),
            identity=SessionIdentity(
                provider_name="openai",
                model="gpt-5.5",
                runtime_name="cayu",
                runtime_version=None,
            ),
        )
        await app.session_store.append_event(
            "tiered_cost_session",
            Event(
                type=EventType.MODEL_COMPLETED,
                session_id="tiered_cost_session",
                payload={
                    "usage_metrics": {
                        "provider_name": "openai",
                        "model": "gpt-5.6",
                        "input_tokens": 300_000,
                        "output_tokens": 0,
                        "total_tokens": 300_000,
                        "reasoning_output_tokens": 0,
                        "cache": {
                            "read_tokens": 0,
                            "write_tokens": 0,
                            "cached_input_tokens": 0,
                            "uncached_input_tokens": 300_000,
                        },
                    }
                },
            ),
        )
        pricing = default_price_book()
        return (
            await app.get_session_cost("tiered_cost_session", pricing),
            await app.get_causal_budget_cost("tiered_cost_job", pricing),
        )

    session, causal = asyncio.run(run())

    assert causal.total_cost == session.total_cost
    assert session.total_cost > 0
    assert session.line_items[0].pricing_provenance is not None
