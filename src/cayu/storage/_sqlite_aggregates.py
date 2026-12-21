from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from typing import Any

from cayu._time_buckets import time_buckets
from cayu.budgets.aggregates import (
    _BEDROCK_AGGREGATE_COMPLETION_EVIDENCE,
    _BEDROCK_AGGREGATE_REQUEST_EVIDENCE,
    EXACT_AGGREGATE,
    MAX_AGGREGATE_USAGE_COUNTER,
    MAX_USAGE_COST_CANDIDATES,
    MAX_USAGE_PRICING_INPUT_BYTES,
    MAX_USAGE_PRICING_RAW_CANDIDATES,
    MAX_USAGE_ROLLUP_SESSION_ID_BYTES,
    AggregateAccuracy,
    AggregateAccuracyKind,
    BoundedUsagePricingInputAccumulator,
    UsageAggregateBreakdown,
    UsageAggregateGroup,
    UsageAggregateRemainder,
    UsageAggregateTotals,
    UsagePricingInput,
    UsageRollupResultTooLarge,
    UsageRollupStoreResult,
    UsageSessionAggregateBreakdown,
    UsageSessionAggregateCandidates,
    UsageSessionAggregateGroup,
    UsageSessionAggregateRemainder,
    UsageTimeBucket,
    UsageTimeSeries,
    aggregate_identity_value,
    build_aggregate_usage_metrics,
    usage_session_display,
)
from cayu.events import EventType
from cayu.sessions.usage import UsageRollupQuery
from cayu.storage._reported_costs import reported_cost_page, reported_cost_statement
from cayu.storage._session_store_sql import SessionQuerySqlPlan

# The searches one finished hosted call was billed for; matches hosted_billed_searches.
_BILLED_SEARCHES_SQL = f"""CASE
                WHEN json_type(event.payload_json, '$.billed_searches') = 'integer'
                 AND json_extract(event.payload_json, '$.billed_searches')
                     BETWEEN 0 AND {MAX_AGGREGATE_USAGE_COUNTER}
                THEN json_extract(event.payload_json, '$.billed_searches')
                ELSE 1 END"""

# Match aggregate_hosted_tool_usage_metrics_from_event_payload: progress is not usage.
# Reuse across headline/groups, series, per-session totals and pricing populations.
_HOSTED_USAGE_ELIGIBILITY_SQL = f"""(
          event.event_type != 'model.hosted_tool_call'
          OR (
              event.event_type = 'model.hosted_tool_call'
              AND json_extract(event.payload_json, '$.tool_type') = 'web_search'
              AND json_extract(event.payload_json, '$.status') IN (
                  'completed', 'incomplete', 'failed', 'outcome_unknown'
              )
              AND (
                  json_extract(event.payload_json, '$.status') = 'outcome_unknown'
                  OR {_BILLED_SEARCHES_SQL} > 0
              )
          )
      )"""

# These projections run once per event, when the revision-149 triggers copy it into
# cayu_usage_events (see usage_event_projection_sql); rollups read the stored values.
# Changing one changes what new copies store, so it needs a storage revision that
# recomputes the copy.
_HAS_USAGE_SQL = """        CASE
            WHEN json_type(
                     event.payload_json,
                     '$.usage_normalization_failed'
                 ) IS NOT 'true'
             AND json_type(event.payload_json, '$.usage_metrics') = 'object'
            THEN 1
            ELSE 0
        END"""

_PROVIDER_NAME_SQL = """        CASE
            WHEN json_type(
                     event.payload_json,
                     '$.usage_normalization_failed'
                 ) IS NOT 'true'
             AND json_type(event.payload_json, '$.usage_metrics.provider_name') = 'text'
             AND trim(
                 json_extract(event.payload_json, '$.usage_metrics.provider_name'),
                 (SELECT identity_trim FROM scope)
             ) = json_extract(event.payload_json, '$.usage_metrics.provider_name')
             AND json_extract(event.payload_json, '$.usage_metrics.provider_name') <> ''
            THEN json_extract(event.payload_json, '$.usage_metrics.provider_name')
            WHEN event.event_type = 'model.hosted_tool_call'
             AND json_type(event.payload_json, '$.provider_name') = 'text'
             AND trim(
                 json_extract(event.payload_json, '$.provider_name'),
                 (SELECT identity_trim FROM scope)
             ) = json_extract(event.payload_json, '$.provider_name')
             AND json_extract(event.payload_json, '$.provider_name') <> ''
            THEN json_extract(event.payload_json, '$.provider_name')
        END"""

_MODEL_SQL = """        CASE
            WHEN json_type(
                     event.payload_json,
                     '$.usage_normalization_failed'
                 ) IS NOT 'true'
             AND json_type(event.payload_json, '$.usage_metrics.model') = 'text'
             AND trim(
                 json_extract(event.payload_json, '$.usage_metrics.model'),
                 (SELECT identity_trim FROM scope)
             ) = json_extract(event.payload_json, '$.usage_metrics.model')
             AND json_extract(event.payload_json, '$.usage_metrics.model') <> ''
            THEN json_extract(event.payload_json, '$.usage_metrics.model')
            WHEN event.event_type = 'model.hosted_tool_call'
             AND json_type(event.payload_json, '$.model') = 'text'
             AND trim(
                 json_extract(event.payload_json, '$.model'),
                 (SELECT identity_trim FROM scope)
             ) = json_extract(event.payload_json, '$.model')
             AND json_extract(event.payload_json, '$.model') <> ''
            THEN json_extract(event.payload_json, '$.model')
        END"""

_USAGE_EVENTS_SQL = """
WITH
scope(group_limit, as_of) AS (
    SELECT ?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
),
matched_sessions AS MATERIALIZED (
    SELECT id, status
    FROM cayu_sessions
    {session_where_sql}
),
usage_events AS MATERIALIZED (
    SELECT
        event.session_id,
        event.event_type,
        event.timestamp,
        event.has_usage,
        event.provider_name,
        event.model,
        event.input_tokens,
        event.output_tokens,
        event.total_tokens,
        event.reasoning_output_tokens,
        event.cache_read_tokens,
        event.cache_write_tokens,
        event.cache_write_5m_tokens,
        event.cache_write_1h_tokens,
        event.cache_write_unknown_ttl_tokens,
        event.cached_input_tokens,
        event.uncached_input_tokens,
        event.web_search_calls,
        event.web_search_outcome_unknown
    FROM cayu_usage_events AS event
    JOIN matched_sessions AS session ON session.id = event.session_id
    CROSS JOIN scope
    WHERE event.timestamp >= ?
      AND event.timestamp < ?
      AND event.event_type IN (
          'model.completed', 'model.auxiliary.attempt_settled', 'tool.call.started', 'model.hosted_tool_call'
      )
      AND event.usage_eligible = 1
),
"""

_USAGE_TOTALS_SQL = """
    SELECT
        COUNT(DISTINCT session_id) AS session_count,
        COALESCE(SUM(event_type = 'model.completed'), 0) AS model_steps,
        COALESCE(SUM(event_type = 'model.completed' AND has_usage = 1), 0)
            AS model_steps_with_usage,
        COALESCE(SUM(event_type = 'tool.call.started'), 0) AS tool_calls,
        {overall_usage_sum} AS usage_sums
    FROM usage_events
"""

_RESULT_SQL = (
    _USAGE_EVENTS_SQL
    + "overall_grouped AS ("
    + _USAGE_TOTALS_SQL
    + """
),
overall AS (
    SELECT
        session_count, model_steps, model_steps_with_usage, tool_calls,
        {usage_sum_projection}
    FROM overall_grouped
),
provider_grouped_raw AS (
    SELECT
        provider_name,
        COUNT(DISTINCT session_id) AS session_count,
        SUM(event_type = 'model.completed') AS model_steps,
        SUM(event_type = 'model.completed' AND has_usage = 1) AS model_steps_with_usage,
        {group_usage_sum} AS usage_sums
    FROM usage_events
    WHERE event_type IN ('model.completed', 'model.auxiliary.attempt_settled')
       OR web_search_calls > 0
       OR web_search_outcome_unknown > 0
    GROUP BY provider_name
),
provider_grouped AS (
    SELECT
        provider_name, session_count, model_steps, model_steps_with_usage,
        {usage_sum_projection}
    FROM provider_grouped_raw
),
provider_ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            ORDER BY total_tokens DESC, model_steps DESC,
                     provider_name IS NULL, provider_name ASC
        ) AS group_rank,
        COUNT(*) OVER () AS total_groups
    FROM provider_grouped
),
provider_remainder_raw AS (
    SELECT
        COUNT(DISTINCT event.session_id) AS session_count,
        SUM(event.event_type = 'model.completed') AS model_steps,
        SUM(event.event_type = 'model.completed' AND event.has_usage = 1)
            AS model_steps_with_usage,
        {event_usage_sum} AS usage_sums,
        MAX(ranked.total_groups) - (SELECT group_limit FROM scope) AS group_count
    FROM usage_events AS event
    JOIN provider_ranked AS ranked ON event.provider_name IS ranked.provider_name
    WHERE (event.event_type IN ('model.completed', 'model.auxiliary.attempt_settled')
           OR event.web_search_calls > 0
           OR event.web_search_outcome_unknown > 0)
      AND ranked.group_rank > (SELECT group_limit FROM scope)
    HAVING COUNT(*) > 0
),
provider_remainder AS (
    SELECT
        session_count, model_steps, model_steps_with_usage,
        {usage_sum_projection}, group_count
    FROM provider_remainder_raw
),
model_grouped_raw AS (
    SELECT
        provider_name,
        model,
        COUNT(DISTINCT session_id) AS session_count,
        SUM(event_type = 'model.completed') AS model_steps,
        SUM(event_type = 'model.completed' AND has_usage = 1) AS model_steps_with_usage,
        {group_usage_sum} AS usage_sums
    FROM usage_events
    WHERE event_type IN ('model.completed', 'model.auxiliary.attempt_settled')
       OR web_search_calls > 0
       OR web_search_outcome_unknown > 0
    GROUP BY provider_name, model
),
model_grouped AS (
    SELECT
        provider_name, model, session_count, model_steps, model_steps_with_usage,
        {usage_sum_projection}
    FROM model_grouped_raw
),
model_ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            ORDER BY total_tokens DESC, model_steps DESC,
                     provider_name IS NULL, provider_name ASC,
                     model IS NULL, model ASC
        ) AS group_rank,
        COUNT(*) OVER () AS total_groups
    FROM model_grouped
),
model_remainder_raw AS (
    SELECT
        COUNT(DISTINCT event.session_id) AS session_count,
        SUM(event.event_type = 'model.completed') AS model_steps,
        SUM(event.event_type = 'model.completed' AND event.has_usage = 1)
            AS model_steps_with_usage,
        {event_usage_sum} AS usage_sums,
        MAX(ranked.total_groups) - (SELECT group_limit FROM scope) AS group_count
    FROM usage_events AS event
    JOIN model_ranked AS ranked
      ON event.provider_name IS ranked.provider_name
     AND event.model IS ranked.model
    WHERE (event.event_type IN ('model.completed', 'model.auxiliary.attempt_settled')
           OR event.web_search_calls > 0
           OR event.web_search_outcome_unknown > 0)
      AND ranked.group_rank > (SELECT group_limit FROM scope)
    HAVING COUNT(*) > 0
),
model_remainder AS (
    SELECT
        session_count, model_steps, model_steps_with_usage,
        {usage_sum_projection}, group_count
    FROM model_remainder_raw
)
SELECT
    'overall' AS section,
    NULL AS provider_name,
    NULL AS model,
    overall.session_count,
    overall.model_steps,
    overall.model_steps_with_usage,
    overall.tool_calls,
    overall.input_tokens,
    overall.output_tokens,
    overall.total_tokens,
    overall.reasoning_output_tokens,
    overall.cache_read_tokens,
    overall.cache_write_tokens,
    overall.cache_write_5m_tokens,
    overall.cache_write_1h_tokens,
    overall.cache_write_unknown_ttl_tokens,
    overall.cached_input_tokens,
    overall.uncached_input_tokens,
    overall.web_search_calls,
    overall.web_search_outcome_unknown,
    0 AS group_count,
    NULL AS effective_on,
    0 AS occurrences,
    NULL AS usage_metrics_json,
    NULL AS billing_identity_json,
    (SELECT COUNT(*) FROM matched_sessions) AS matching_session_count,
    (
        SELECT COUNT(*)
        FROM matched_sessions
        WHERE status IN ('pending', 'running', 'interrupting')
    ) AS active_session_count,
    (SELECT as_of FROM scope) AS as_of
FROM overall
UNION ALL
SELECT
    'provider', provider_name, NULL, session_count, model_steps,
    model_steps_with_usage, 0, input_tokens, output_tokens, total_tokens,
    reasoning_output_tokens, cache_read_tokens, cache_write_tokens,
    cache_write_5m_tokens, cache_write_1h_tokens, cache_write_unknown_ttl_tokens,
    cached_input_tokens, uncached_input_tokens, web_search_calls,
    web_search_outcome_unknown, total_groups, NULL, 0, NULL, NULL, 0, 0, NULL
FROM provider_ranked
WHERE group_rank <= (SELECT group_limit FROM scope)
UNION ALL
SELECT
    'provider_remainder', NULL, NULL, session_count, model_steps,
    model_steps_with_usage, 0, input_tokens, output_tokens, total_tokens,
    reasoning_output_tokens, cache_read_tokens, cache_write_tokens,
    cache_write_5m_tokens, cache_write_1h_tokens, cache_write_unknown_ttl_tokens,
    cached_input_tokens, uncached_input_tokens, web_search_calls,
    web_search_outcome_unknown, group_count, NULL, 0, NULL, NULL, 0, 0, NULL
FROM provider_remainder
UNION ALL
SELECT
    'model', provider_name, model, session_count, model_steps,
    model_steps_with_usage, 0, input_tokens, output_tokens, total_tokens,
    reasoning_output_tokens, cache_read_tokens, cache_write_tokens,
    cache_write_5m_tokens, cache_write_1h_tokens, cache_write_unknown_ttl_tokens,
    cached_input_tokens, uncached_input_tokens, web_search_calls,
    web_search_outcome_unknown, total_groups, NULL, 0, NULL, NULL, 0, 0, NULL
FROM model_ranked
WHERE group_rank <= (SELECT group_limit FROM scope)
UNION ALL
SELECT
    'model_remainder', NULL, NULL, session_count, model_steps,
    model_steps_with_usage, 0, input_tokens, output_tokens, total_tokens,
    reasoning_output_tokens, cache_read_tokens, cache_write_tokens,
    cache_write_5m_tokens, cache_write_1h_tokens, cache_write_unknown_ttl_tokens,
    cached_input_tokens, uncached_input_tokens, web_search_calls,
    web_search_outcome_unknown, group_count, NULL, 0, NULL, NULL, 0, 0, NULL
FROM model_remainder
"""
)

# Keep both pricing projections bounded by type/time even when a small requested
# session set makes SQLite prefer an unbounded session-history index scan.
_PRICING_INPUT_SQL = """
WITH
scope(max_input_bytes) AS (
    SELECT ?
),
matched_sessions AS MATERIALIZED (
    SELECT id
    FROM cayu_sessions
    {session_where_sql}
),
pricing_candidates AS (
    SELECT
        event.event_type,
        substr(event.timestamp, 1, 10) AS effective_on,
        event.usage_metrics_json,
        event.billing_identity_json
    FROM cayu_usage_events AS event INDEXED BY idx_cayu_usage_events_type_timestamp
    JOIN matched_sessions AS session ON session.id = event.session_id
    WHERE event.timestamp >= ?
      AND event.timestamp < ?
      AND event.event_type IN (
          'model.completed', 'model.auxiliary.attempt_settled', 'model.hosted_tool_call'
      )
      AND event.usage_eligible = 1
),
measured_candidates AS (
    SELECT
        *,
        COALESCE(length(CAST(usage_metrics_json AS BLOB)), 0)
            + COALESCE(length(CAST(billing_identity_json AS BLOB)), 0) AS input_bytes
    FROM pricing_candidates
),
bounded_candidates AS (
    SELECT
        event_type,
        effective_on,
        input_bytes > (SELECT max_input_bytes FROM scope) AS input_oversized,
        CASE
            WHEN input_bytes <= (SELECT max_input_bytes FROM scope)
            THEN cayu_canonical_accounting_json(usage_metrics_json)
        END AS usage_metrics_json,
        CASE
            WHEN input_bytes <= (SELECT max_input_bytes FROM scope)
            THEN cayu_canonical_accounting_json(billing_identity_json)
        END AS billing_identity_json
    FROM measured_candidates
)
SELECT
    event_type,
    effective_on,
    usage_metrics_json,
    billing_identity_json,
    input_oversized,
    occurrences,
    COUNT(*) OVER () AS raw_group_count
FROM (
    SELECT
        event_type,
        effective_on,
        usage_metrics_json,
        billing_identity_json,
        input_oversized,
        COUNT(*) AS occurrences
    FROM bounded_candidates
    GROUP BY
        event_type,
        effective_on,
        usage_metrics_json,
        billing_identity_json,
        input_oversized
)
LIMIT ?
"""

_SESSION_PRICING_INPUT_SQL = """
WITH
scope(max_input_bytes) AS (
    SELECT ?
),
requested_sessions(session_id) AS (
    VALUES {requested_session_values}
),
matched_sessions AS MATERIALIZED (
    SELECT cayu_sessions.id
    FROM cayu_sessions
    JOIN requested_sessions AS requested ON requested.session_id = cayu_sessions.id
    {session_where_sql}
),
pricing_candidates AS (
    SELECT
        event.event_type,
        event.session_id,
        substr(event.timestamp, 1, 10) AS effective_on,
        event.usage_metrics_json,
        event.billing_identity_json
    FROM cayu_usage_events AS event INDEXED BY idx_cayu_usage_events_type_timestamp
    JOIN matched_sessions AS session ON session.id = event.session_id
    WHERE event.timestamp >= ?
      AND event.timestamp < ?
      AND event.event_type IN (
          'model.completed', 'model.auxiliary.attempt_settled', 'model.hosted_tool_call'
      )
      AND event.usage_eligible = 1
),
measured_candidates AS (
    SELECT
        *,
        length(CAST(session_id AS BLOB))
            + COALESCE(length(CAST(usage_metrics_json AS BLOB)), 0)
            + COALESCE(length(CAST(billing_identity_json AS BLOB)), 0) AS input_bytes
    FROM pricing_candidates
),
bounded_candidates AS (
    SELECT
        event_type,
        session_id,
        effective_on,
        input_bytes > (SELECT max_input_bytes FROM scope) AS input_oversized,
        CASE
            WHEN input_bytes <= (SELECT max_input_bytes FROM scope)
            THEN cayu_canonical_accounting_json(usage_metrics_json)
        END AS usage_metrics_json,
        CASE
            WHEN input_bytes <= (SELECT max_input_bytes FROM scope)
            THEN cayu_canonical_accounting_json(billing_identity_json)
        END AS billing_identity_json
    FROM measured_candidates
)
SELECT
    event_type,
    session_id,
    effective_on,
    usage_metrics_json,
    billing_identity_json,
    input_oversized,
    occurrences,
    COUNT(*) OVER () AS raw_group_count
FROM (
    SELECT
        event_type,
        session_id,
        effective_on,
        usage_metrics_json,
        billing_identity_json,
        input_oversized,
        COUNT(*) AS occurrences
    FROM bounded_candidates
    GROUP BY
        event_type,
        session_id,
        effective_on,
        usage_metrics_json,
        billing_identity_json,
        input_oversized
)
LIMIT ?
"""

_SESSION_BREAKDOWN_SQL = """
WITH
scope(session_group_limit) AS (
    SELECT ?
),
matched_sessions AS MATERIALIZED (
    SELECT id, status, CASE WHEN length(agent_name) <= 256 THEN agent_name END AS agent_name,
        CASE WHEN json_type(metadata_json, '$."cayu:title"') = 'text' AND length(json_extract(metadata_json, '$."cayu:title"')) <= 256 THEN json_extract(metadata_json, '$."cayu:title"') END AS title
    FROM cayu_sessions
    {session_where_sql}
),
usage_events AS MATERIALIZED (
    SELECT
        event.session_id,
        event.event_type,
        event.has_usage,
        event.input_tokens,
        event.output_tokens,
        event.total_tokens,
        event.reasoning_output_tokens,
        event.cache_read_tokens,
        event.cache_write_tokens,
        event.cache_write_5m_tokens,
        event.cache_write_1h_tokens,
        event.cache_write_unknown_ttl_tokens,
        event.cached_input_tokens,
        event.uncached_input_tokens,
        event.web_search_calls,
        event.web_search_outcome_unknown
    FROM cayu_usage_events AS event
    JOIN matched_sessions AS session ON session.id = event.session_id
    WHERE event.timestamp >= ?
      AND event.timestamp < ?
      AND event.event_type IN (
          'model.completed', 'model.auxiliary.attempt_settled', 'tool.call.started', 'model.hosted_tool_call'
      )
      AND event.usage_eligible = 1
),
session_grouped_raw AS (
    SELECT
        session.id AS session_id,
        session.status, session.agent_name, session.title,
        session.status IN ('pending', 'running', 'interrupting') AS active,
        CASE WHEN COUNT(event.session_id) > 0 THEN 1 ELSE 0 END AS session_count,
        COALESCE(SUM(event.event_type = 'model.completed'), 0) AS model_steps,
        COALESCE(SUM(
            event.event_type = 'model.completed' AND event.has_usage = 1
        ), 0) AS model_steps_with_usage,
        COALESCE(SUM(event.event_type = 'tool.call.started'), 0) AS tool_calls,
        {session_usage_sum} AS usage_sums
    FROM matched_sessions AS session
    LEFT JOIN usage_events AS event ON event.session_id = session.id
    GROUP BY session.id, session.status, session.agent_name, session.title
),
session_grouped AS (
    SELECT
        session_id, status, agent_name, title, active, session_count, model_steps,
        model_steps_with_usage, tool_calls,
        {usage_sum_projection}
    FROM session_grouped_raw
),
retained_sessions AS MATERIALIZED (
    SELECT
        *
    FROM session_grouped
    ORDER BY total_tokens DESC, model_steps DESC, session_id ASC
    LIMIT (SELECT session_group_limit FROM scope)
),
session_identity_bound AS (
    SELECT EXISTS (
        SELECT 1
        FROM retained_sessions
        WHERE length(CAST(session_id AS BLOB)) > {session_id_max_bytes}
    ) AS exceeded
),
session_remainder_raw AS (
    SELECT
        COALESCE(SUM(session.session_count), 0) AS session_count,
        COALESCE(SUM(session.model_steps), 0) AS model_steps,
        COALESCE(SUM(session.model_steps_with_usage), 0) AS model_steps_with_usage,
        COALESCE(SUM(session.tool_calls), 0) AS tool_calls,
        {remainder_group_usage_sum} AS usage_sums,
        COUNT(*) AS group_count,
        COALESCE(SUM(session.active), 0) AS active_session_count
    FROM session_grouped AS session
    WHERE NOT EXISTS (
        SELECT 1
        FROM retained_sessions AS retained
        WHERE retained.session_id = session.session_id
    )
    HAVING COUNT(*) > 0
),
session_remainder AS (
    SELECT
        session_count, model_steps, model_steps_with_usage, tool_calls,
        {usage_sum_projection}, group_count, active_session_count
    FROM session_remainder_raw
)
SELECT
    'session' AS section,
    CASE
        WHEN length(CAST(session_id AS BLOB)) <= {session_id_max_bytes}
        THEN session_id
    END AS session_id,
    (SELECT exceeded FROM session_identity_bound) AS session_id_too_large,
    status,
    active,
    session_count,
    model_steps,
    model_steps_with_usage,
    tool_calls,
    input_tokens,
    output_tokens,
    total_tokens,
    reasoning_output_tokens,
    cache_read_tokens,
    cache_write_tokens,
    cache_write_5m_tokens,
    cache_write_1h_tokens,
    cache_write_unknown_ttl_tokens,
    cached_input_tokens,
    uncached_input_tokens,
    web_search_calls,
    web_search_outcome_unknown,
    0 AS group_count,
    0 AS active_session_count,
    agent_name, title
FROM retained_sessions
UNION ALL
SELECT
    'session_remainder',
    NULL,
    (SELECT exceeded FROM session_identity_bound),
    NULL,
    NULL,
    session_count,
    model_steps,
    model_steps_with_usage,
    tool_calls,
    input_tokens,
    output_tokens,
    total_tokens,
    reasoning_output_tokens,
    cache_read_tokens,
    cache_write_tokens,
    cache_write_5m_tokens,
    cache_write_1h_tokens,
    cache_write_unknown_ttl_tokens,
    cached_input_tokens,
    uncached_input_tokens,
    web_search_calls,
    web_search_outcome_unknown,
    group_count,
    active_session_count,
    NULL, NULL
FROM session_remainder
"""


_TOKEN_PATHS = {
    "input_tokens": "$.usage_metrics.input_tokens",
    "output_tokens": "$.usage_metrics.output_tokens",
    "total_tokens": "$.usage_metrics.total_tokens",
    "reasoning_tokens": "$.usage_metrics.reasoning_output_tokens",
    "cache_read_tokens": "$.usage_metrics.cache.read_tokens",
    "cache_write_tokens": "$.usage_metrics.cache.write_tokens",
    "cache_write_5m_tokens": "$.usage_metrics.cache.write_5m_tokens",
    "cache_write_1h_tokens": "$.usage_metrics.cache.write_1h_tokens",
    "cache_write_unknown_tokens": "$.usage_metrics.cache.write_unknown_ttl_tokens",
    "cached_input_tokens": "$.usage_metrics.cache.cached_input_tokens",
    "uncached_input_tokens": "$.usage_metrics.cache.uncached_input_tokens",
}

_USAGE_COUNTER_COLUMNS = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "reasoning_output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "cache_write_5m_tokens",
    "cache_write_1h_tokens",
    "cache_write_unknown_ttl_tokens",
    "cached_input_tokens",
    "uncached_input_tokens",
    "web_search_calls",
    "web_search_outcome_unknown",
)
_EXACT_SUM_ZERO = "0" * 38

_TOKEN_COLUMNS = {
    "input_tokens": "input_tokens",
    "output_tokens": "output_tokens",
    "total_tokens": "total_tokens",
    "reasoning_tokens": "reasoning_output_tokens",
    "cache_read_tokens": "cache_read_tokens",
    "cache_write_tokens": "cache_write_tokens",
    "cache_write_5m_tokens": "cache_write_5m_tokens",
    "cache_write_1h_tokens": "cache_write_1h_tokens",
    "cache_write_unknown_tokens": "cache_write_unknown_ttl_tokens",
    "cached_input_tokens": "cached_input_tokens",
    "uncached_input_tokens": "uncached_input_tokens",
}


def usage_event_projection_sql(*, identity_trim: str) -> tuple[tuple[str, str], ...]:
    """Columns and expressions the revision-149 triggers store for each copied event.

    Expressions read ``event.event_type`` and ``event.payload_json`` of the copy's
    reduced payload. ``identity_trim`` is the SQL for the identity trim characters,
    which a trigger cannot take from a parameter.
    """

    def trimmed(expression: str) -> str:
        return expression.replace("(SELECT identity_trim FROM scope)", identity_trim)

    eligible = f"CASE WHEN {_HOSTED_USAGE_ELIGIBILITY_SQL} THEN 1 ELSE 0 END"
    priced = (
        "event.event_type IN "
        "('model.completed', 'model.auxiliary.attempt_settled', 'model.hosted_tool_call')"
    )
    return (
        ("usage_eligible", eligible),
        ("has_usage", _HAS_USAGE_SQL),
        ("provider_name", trimmed(_PROVIDER_NAME_SQL)),
        ("model", trimmed(_MODEL_SQL)),
        *(
            (column, _nonnegative_json_integer(_TOKEN_PATHS[name]))
            for name, column in _TOKEN_COLUMNS.items()
        ),
        ("web_search_calls", _web_search_terminal_count()),
        ("web_search_outcome_unknown", _web_search_unknown_count()),
        (
            "usage_metrics_json",
            f"CASE WHEN {priced} THEN {trimmed(_sqlite_usage_metrics_projection())} END",
        ),
        (
            "billing_identity_json",
            f"CASE WHEN {priced} THEN "
            f"{trimmed(_sqlite_billing_identity_projection('$.billing_identity'))} END",
        ),
        (
            "reported_cost",
            "CASE WHEN event.event_type = 'model.completed' "
            "AND json_type(event.payload_json, '$.usage.cost_status') IS NOT NULL "
            "THEN 1 ELSE 0 END",
        ),
    )


def aggregate_session_usage(
    connection: sqlite3.Connection,
    *,
    session_plan: SessionQuerySqlPlan,
    query: UsageRollupQuery,
    from_events: bool = False,
) -> UsageRollupStoreResult:
    """Roll up usage in one read snapshot, from the stored totals.

    ``from_events`` reads every event instead, the reference the stored totals
    are checked against. A read the stored totals cannot answer exactly (a
    saturated counter) also falls back to it.
    """
    from cayu.storage import _usage_projection_reads as projection_reads

    owns_transaction = not connection.in_transaction
    if owns_transaction:
        connection.execute("BEGIN")
    try:
        result = None
        if not from_events:
            try:
                result = _aggregate_stored_totals(
                    connection, session_plan=session_plan, query=query
                )
            except projection_reads.StoredTotalsUnavailable:
                result = None
            except sqlite3.OperationalError as exc:
                if "integer overflow" not in str(exc):
                    raise
                result = None
        if result is None:
            result = _aggregate_events(connection, session_plan=session_plan, query=query)
        if owns_transaction:
            connection.commit()
        return result
    except Exception:
        if owns_transaction:
            connection.rollback()
        raise


def _aggregate_stored_totals(
    connection: sqlite3.Connection,
    *,
    session_plan: SessionQuerySqlPlan,
    query: UsageRollupQuery,
) -> UsageRollupStoreResult:
    from cayu.storage import _usage_projection_reads as projection_reads

    sql, params = projection_reads.rollup_statement(
        "sqlite", session_plan=session_plan, query=query
    )
    rows = connection.execute(sql, params).fetchall()
    if projection_reads.row_overflowed(rows):
        raise projection_reads.StoredTotalsUnavailable("A stored usage counter saturated.")
    session_breakdown = None
    if query.retained_session_limit is not None:
        session_sql, session_params = projection_reads.session_breakdown_statement(
            "sqlite", session_plan=session_plan, query=query
        )
        session_rows = connection.execute(session_sql, session_params).fetchall()
        if projection_reads.row_overflowed(session_rows):
            raise projection_reads.StoredTotalsUnavailable("A stored usage counter saturated.")
        session_breakdown = _session_breakdown_from_rows(
            session_rows, limit=query.retained_session_limit
        )
    pricing = _stored_pricing(connection, session_plan=session_plan, query=query)
    session_pricing = BoundedUsagePricingInputAccumulator(
        query.pricing_input_limit, tier_boundaries=query.pricing_tier_boundaries
    )
    if query.include_pricing_inputs and session_breakdown is not None and session_breakdown.groups:
        session_pricing = _stored_pricing(
            connection,
            session_plan=session_plan,
            query=query,
            session_ids=tuple(group.session_id for group in session_breakdown.groups),
        )
    series = None
    if query.series is not None:
        series_sql, series_params = projection_reads.series_statement(
            "sqlite", session_plan=session_plan, query=query
        )
        series_rows = connection.execute(series_sql, series_params).fetchall()
        if projection_reads.row_overflowed(series_rows):
            raise projection_reads.StoredTotalsUnavailable("A stored usage counter saturated.")
        series = _series_from_rows(series_rows, query)
    result = _result_from_rows(
        rows,
        query=query,
        pricing=pricing.result(),
        session_pricing=session_pricing.result(),
        session_breakdown=session_breakdown,
        series=series,
    )
    result.reported_costs = _reported_costs(connection, session_plan=session_plan, query=query)
    return result


def _stored_pricing(
    connection: sqlite3.Connection,
    *,
    session_plan: SessionQuerySqlPlan,
    query: UsageRollupQuery,
    session_ids: tuple[str, ...] | None = None,
) -> BoundedUsagePricingInputAccumulator:
    """Price inputs from the stored whole hours plus the window's partial edges.

    A stored group that spans one of the request's tier boundaries makes the
    whole window price from events, as the reference does.
    """
    from cayu.storage import _usage_projection_reads as projection_reads

    def accumulator() -> BoundedUsagePricingInputAccumulator:
        return BoundedUsagePricingInputAccumulator(
            query.pricing_input_limit, tier_boundaries=query.pricing_tier_boundaries
        )

    pricing = accumulator()
    if not query.include_pricing_inputs:
        return pricing
    split = projection_reads.stored_hours(query)
    try:
        if split.hours is not None:
            sql, params = projection_reads.pricing_statement(
                "sqlite", session_plan=session_plan, hours=split.hours, session_ids=session_ids
            )
            projection_reads.add_stored_pricing_rows(
                pricing,
                connection.execute(sql, params).fetchall(),
                with_session=session_ids is not None,
            )
        for edge in projection_reads.edge_queries(query, split):
            _event_pricing(connection, pricing, session_plan, edge, session_ids)
    except projection_reads.StoredTotalsUnavailable:
        pricing = accumulator()
        _event_pricing(connection, pricing, session_plan, query, session_ids)
    return pricing


def _event_pricing(
    connection: sqlite3.Connection,
    pricing: BoundedUsagePricingInputAccumulator,
    session_plan: SessionQuerySqlPlan,
    query: UsageRollupQuery,
    session_ids: tuple[str, ...] | None,
) -> None:
    if session_ids is None:
        sql, params = pricing_input_statement(session_plan=session_plan, query=query)
    else:
        sql, params = session_pricing_input_statement(
            session_plan=session_plan, query=query, session_ids=session_ids
        )
    for row in connection.execute(sql, params):
        if pricing.truncated:
            break
        _add_pricing_input_from_row(
            pricing, row, session_id=None if session_ids is None else row["session_id"]
        )


def _reported_costs(
    connection: sqlite3.Connection, *, session_plan: SessionQuerySqlPlan, query: UsageRollupQuery
):
    cost_rows = connection.execute(
        reported_cost_statement(session_plan.filter_where_sql, "sqlite"),
        (*session_plan.filter_params, query.start_at.isoformat(), query.end_at.isoformat()),
    ).fetchall()
    return reported_cost_page([tuple(row) for row in cost_rows])


def _aggregate_events(
    connection: sqlite3.Connection,
    *,
    session_plan: SessionQuerySqlPlan,
    query: UsageRollupQuery,
) -> UsageRollupStoreResult:
    """The event-level reference rollup, inside the caller's read transaction."""

    sql, params = usage_rollup_statement(session_plan=session_plan, query=query)
    rows = connection.execute(sql, params).fetchall()
    session_breakdown = None
    if query.retained_session_limit is not None:
        session_sql, session_params = session_breakdown_statement(
            session_plan=session_plan,
            query=query,
        )
        session_rows = connection.execute(session_sql, session_params).fetchall()
        session_breakdown = _session_breakdown_from_rows(
            session_rows,
            limit=query.retained_session_limit,
        )
    pricing = BoundedUsagePricingInputAccumulator(
        query.pricing_input_limit, tier_boundaries=query.pricing_tier_boundaries
    )
    if query.include_pricing_inputs:
        _event_pricing(connection, pricing, session_plan, query, None)
    session_pricing = BoundedUsagePricingInputAccumulator(
        query.pricing_input_limit, tier_boundaries=query.pricing_tier_boundaries
    )
    if query.include_pricing_inputs and session_breakdown is not None and session_breakdown.groups:
        _event_pricing(
            connection,
            session_pricing,
            session_plan,
            query,
            tuple(group.session_id for group in session_breakdown.groups),
        )
    series = None
    if query.series is not None:
        series_sql, series_params = usage_series_statement(session_plan=session_plan, query=query)
        series = _series_from_rows(connection.execute(series_sql, series_params).fetchall(), query)
    result = _result_from_rows(
        rows,
        query=query,
        pricing=pricing.result(),
        session_pricing=session_pricing.result(),
        session_breakdown=session_breakdown,
        series=series,
    )
    result.reported_costs = _reported_costs(connection, session_plan=session_plan, query=query)
    return result


def usage_rollup_statement(
    *,
    session_plan: SessionQuerySqlPlan,
    query: UsageRollupQuery,
) -> tuple[str, tuple[object, ...]]:
    """Build the exact SQLite statement used by the aggregate read path."""

    return _format_usage_statement(_RESULT_SQL, session_plan=session_plan, query=query)


def _format_usage_statement(
    template: str, *, session_plan: SessionQuerySqlPlan, query: UsageRollupQuery
) -> tuple[str, tuple[object, ...]]:
    sql = template.format(
        session_where_sql=session_plan.filter_where_sql,
        overall_usage_sum=_exact_event_usage_sum(),
        group_usage_sum=_exact_usage_sum("{column}"),
        event_usage_sum=_exact_usage_sum("event.{column}"),
        usage_sum_projection=_usage_sum_projection(),
    )
    return (
        sql,
        (
            query.group_limit,
            *session_plan.filter_params,
            query.start_at.isoformat(),
            query.end_at.isoformat(),
        ),
    )


def usage_series_statement(
    *, session_plan: SessionQuerySqlPlan, query: UsageRollupQuery
) -> tuple[str, tuple[object, ...]]:
    if query.series is None:
        raise ValueError("A usage series must be requested.")
    buckets = time_buckets(query.start_at, query.end_at, query.series)
    cases = " ".join(f"WHEN timestamp < ? THEN {i}" for i in range(len(buckets) - 1))
    index = f"CASE {cases} ELSE {len(buckets) - 1} END" if cases else "0"
    bucketed = f"bucketed_events AS (SELECT *, {index} AS bucket_index FROM usage_events),\n"
    selection = _USAGE_TOTALS_SQL.replace("SELECT", "SELECT bucket_index,", 1).replace(
        "FROM usage_events", "FROM bucketed_events"
    )
    grouped = selection + " GROUP BY bucket_index"
    template = (
        _USAGE_EVENTS_SQL
        + bucketed
        + "series_grouped AS ("
        + grouped
        + ") SELECT bucket_index, session_count, model_steps, model_steps_with_usage, tool_calls, {usage_sum_projection} FROM series_grouped"
    )
    sql, params = _format_usage_statement(template, session_plan=session_plan, query=query)
    return sql, (*params, *(bucket.end_at.isoformat() for bucket in buckets[:-1]))


def _series_from_rows(rows, query: UsageRollupQuery) -> UsageTimeSeries:
    assert query.series is not None
    by_index = {int(row["bucket_index"]): row for row in rows}
    return UsageTimeSeries(
        unit=query.series.unit,
        timezone=query.series.timezone,
        buckets=tuple(
            UsageTimeBucket(
                start_at=bucket.start_at,
                end_at=bucket.end_at,
                totals=_totals_from_row(by_index[index])
                if index in by_index
                else UsageAggregateTotals(
                    session_count=0,
                    model_steps=0,
                    model_steps_with_usage=0,
                    tool_calls=0,
                    usage=build_aggregate_usage_metrics(),
                ),
            )
            for index, bucket in enumerate(time_buckets(query.start_at, query.end_at, query.series))
        ),
    )


def session_breakdown_statement(
    *,
    session_plan: SessionQuerySqlPlan,
    query: UsageRollupQuery,
) -> tuple[str, tuple[object, ...]]:
    if query.retained_session_limit is None:
        raise ValueError("session_group_limit is required for a session breakdown.")
    sql = _SESSION_BREAKDOWN_SQL.format(
        session_where_sql=session_plan.filter_where_sql,
        session_usage_sum=_exact_event_usage_sum(qualifier="event."),
        remainder_group_usage_sum=_exact_usage_sum("session.{column}"),
        usage_sum_projection=_usage_sum_projection(),
        session_id_max_bytes=MAX_USAGE_ROLLUP_SESSION_ID_BYTES,
    )
    return (
        sql,
        (
            query.retained_session_limit,
            *session_plan.filter_params,
            query.start_at.isoformat(),
            query.end_at.isoformat(),
        ),
    )


def pricing_input_statement(
    *,
    session_plan: SessionQuerySqlPlan,
    query: UsageRollupQuery,
    max_input_bytes: int = MAX_USAGE_PRICING_INPUT_BYTES,
) -> tuple[str, tuple[object, ...]]:
    if type(max_input_bytes) is not int or max_input_bytes < 1:
        raise ValueError("max_input_bytes must be a positive integer.")
    return (
        _PRICING_INPUT_SQL.format(
            session_where_sql=session_plan.filter_where_sql,
        ),
        (
            max_input_bytes,
            *session_plan.filter_params,
            query.start_at.isoformat(),
            query.end_at.isoformat(),
            MAX_USAGE_PRICING_RAW_CANDIDATES,
        ),
    )


def session_pricing_input_statement(
    *,
    session_plan: SessionQuerySqlPlan,
    query: UsageRollupQuery,
    session_ids: tuple[str, ...],
    max_input_bytes: int = MAX_USAGE_PRICING_INPUT_BYTES,
) -> tuple[str, tuple[object, ...]]:
    if type(max_input_bytes) is not int or max_input_bytes < 1:
        raise ValueError("max_input_bytes must be a positive integer.")
    if not session_ids:
        raise ValueError("session_ids cannot be empty.")
    if len(session_ids) > MAX_USAGE_COST_CANDIDATES or len(set(session_ids)) != len(session_ids):
        raise ValueError("session_ids must contain at most 1000 distinct values.")
    return (
        _SESSION_PRICING_INPUT_SQL.format(
            requested_session_values=", ".join("(?)" for _ in session_ids),
            session_where_sql=session_plan.filter_where_sql,
        ),
        (
            max_input_bytes,
            *session_ids,
            *session_plan.filter_params,
            query.start_at.isoformat(),
            query.end_at.isoformat(),
            MAX_USAGE_PRICING_RAW_CANDIDATES + 1,
        ),
    )


def _sqlite_usage_metrics_projection() -> str:
    metrics_path = "$.usage_metrics"
    identity_path = f"{metrics_path}.billing_identity"
    metrics = f"json_extract(event.payload_json, '{metrics_path}')"
    identity = _sqlite_billing_identity_projection(identity_path)
    projected_metrics = f"""
        CASE
            WHEN json_type(event.payload_json, '{identity_path}') = 'object'
            THEN json_set(
                {metrics},
                '$.billing_identity',
                json({identity})
            )
            ELSE {metrics}
        END
    """.strip()
    return f"""
        CASE
            WHEN event.event_type = 'model.hosted_tool_call'
             AND json_extract(event.payload_json, '$.tool_type') = 'web_search'
             AND json_extract(event.payload_json, '$.status') IN (
                 'completed', 'incomplete', 'failed', 'outcome_unknown'
             )
            THEN json_object(
                'provider_name', json_extract(event.payload_json, '$.provider_name'),
                'model', json_extract(event.payload_json, '$.model'),
                'hosted_tools', json_object(
                    'web_search_calls', CASE
                        WHEN json_extract(event.payload_json, '$.status') = 'outcome_unknown'
                        THEN 0 ELSE {_BILLED_SEARCHES_SQL} END,
                    'web_search_outcome_unknown', CASE
                        WHEN json_extract(event.payload_json, '$.status') = 'outcome_unknown'
                        THEN 1 ELSE 0 END
                )
            )
            WHEN event.event_type IN ('model.completed', 'model.auxiliary.attempt_settled')
             AND json_type(
                     event.payload_json,
                     '$.usage_normalization_failed'
                 ) IS NOT 'true'
             AND json_type(event.payload_json, '{metrics_path}') = 'object'
            THEN {projected_metrics}
        END
    """.strip()


def _sqlite_billing_identity_projection(identity_path: str) -> str:
    identity = f"json_extract(event.payload_json, '{identity_path}')"
    request_evidence = _sqlite_text_evidence_projection(
        f"{identity_path}.request_evidence",
        _BEDROCK_AGGREGATE_REQUEST_EVIDENCE,
    )
    completion_evidence = _sqlite_text_evidence_projection(
        f"{identity_path}.completion_evidence",
        _BEDROCK_AGGREGATE_COMPLETION_EVIDENCE,
    )
    return f"""
        CASE
            WHEN json_type(event.payload_json, '{identity_path}') = 'object'
            THEN CASE
                WHEN json_extract(
                    event.payload_json,
                    '{identity_path}.provider_name'
                ) = 'bedrock'
                THEN json_patch(
                    json_remove({identity}, '$.request_evidence', '$.completion_evidence'),
                    json_object(
                        'request_evidence', CASE
                            WHEN json({request_evidence}) <> json('{{}}')
                            THEN json({request_evidence})
                        END,
                        'completion_evidence', CASE
                            WHEN json({completion_evidence}) <> json('{{}}')
                            THEN json({completion_evidence})
                        END
                    )
                )
                ELSE json_remove({identity}, '$.request_evidence', '$.completion_evidence')
            END
        END
    """.strip()


def _sqlite_text_evidence_projection(evidence_path: str, fields: tuple[str, ...]) -> str:
    projected = "'{}'"
    for field in fields:
        path = f"{evidence_path}.{field}"
        value = f"json_extract(event.payload_json, '{path}')"
        projected = f"""
            json_patch(
                {projected},
                CASE
                    WHEN json_type(event.payload_json, '{path}') = 'text'
                     AND {value} <> ''
                     AND trim(
                         {value},
                         (SELECT identity_trim FROM scope)
                     ) = {value}
                    THEN json_object('{field}', {value})
                    ELSE '{{}}'
                END
            )
        """.strip()
    return projected


def _nonnegative_json_integer(path: str) -> str:
    return f"""
        CASE
            WHEN json_type(
                     event.payload_json,
                     '$.usage_normalization_failed'
                 ) IS NOT 'true'
             AND json_type(event.payload_json, '{path}') = 'integer'
             AND json_extract(event.payload_json, '{path}') >= 0
             AND json_extract(event.payload_json, '{path}') <= {MAX_AGGREGATE_USAGE_COUNTER}
            THEN json_extract(event.payload_json, '{path}')
            ELSE 0
        END
    """.strip()


def _web_search_unknown_count() -> str:
    return """
        CASE
            WHEN event.event_type = 'model.hosted_tool_call'
             AND json_extract(event.payload_json, '$.tool_type') = 'web_search'
             AND json_extract(event.payload_json, '$.status') = 'outcome_unknown'
            THEN 1
            ELSE 0
        END
    """.strip()


def _web_search_terminal_count() -> str:
    return f"""
        CASE
            WHEN event.event_type = 'model.hosted_tool_call'
             AND json_extract(event.payload_json, '$.tool_type') = 'web_search'
             AND json_extract(event.payload_json, '$.status') IN (
                 'completed', 'incomplete', 'failed'
             )
            THEN {_BILLED_SEARCHES_SQL}
            ELSE 0
        END
    """.strip()


def _exact_usage_sum(expression: str) -> str:
    arguments = ",\n            ".join(
        expression.format(column=column) for column in _USAGE_COUNTER_COLUMNS
    )
    return f"cayu_exact_usage_sum(\n            {arguments}\n        )"


def _exact_event_usage_sum(*, qualifier: str = "") -> str:
    arguments = []
    event_type = f"{qualifier}event_type"
    for column in _USAGE_COUNTER_COLUMNS:
        value = f"{qualifier}{column}"
        include = f"{event_type} IN ('model.completed', 'model.auxiliary.attempt_settled')"
        if column in {"web_search_calls", "web_search_outcome_unknown"}:
            include = f"{event_type} = 'model.hosted_tool_call' AND {value} > 0"
        arguments.append(f"CASE WHEN {include} THEN {value} ELSE 0 END")
    joined = ",\n            ".join(arguments)
    # Other event types (tool call starts) contribute only zeros; skip them before
    # they reach the Python aggregate, which runs once per row.
    counted = (
        f"{event_type} IN "
        "('model.completed', 'model.auxiliary.attempt_settled', 'model.hosted_tool_call')"
    )
    return f"cayu_exact_usage_sum(\n            {joined}\n        ) FILTER (WHERE {counted})"


def _usage_sum_projection() -> str:
    return ",\n        ".join(
        (f"COALESCE(json_extract(usage_sums, '$[{index}]'), '{_EXACT_SUM_ZERO}') AS {column}")
        for index, column in enumerate(_USAGE_COUNTER_COLUMNS)
    )


def _result_from_rows(
    rows: list[sqlite3.Row],
    *,
    query: UsageRollupQuery,
    pricing: tuple[tuple[UsagePricingInput, ...], int, AggregateAccuracy],
    session_pricing: tuple[tuple[UsagePricingInput, ...], int, AggregateAccuracy],
    session_breakdown: UsageSessionAggregateBreakdown | None,
    series: UsageTimeSeries | None = None,
) -> UsageRollupStoreResult:
    overall = next(row for row in rows if row["section"] == "overall")
    provider_rows = _ordered_group_rows([row for row in rows if row["section"] == "provider"])
    model_rows = _ordered_group_rows([row for row in rows if row["section"] == "model"])
    provider_remainder = next(
        (row for row in rows if row["section"] == "provider_remainder"),
        None,
    )
    model_remainder = next(
        (row for row in rows if row["section"] == "model_remainder"),
        None,
    )
    pricing_inputs, pricing_group_count, pricing_accuracy = pricing
    (
        session_pricing_inputs,
        session_pricing_group_count,
        session_pricing_accuracy,
    ) = session_pricing

    return UsageRollupStoreResult(
        series=series,
        as_of=datetime.fromisoformat(overall["as_of"]).astimezone(UTC),
        start_at=query.start_at,
        end_at=query.end_at,
        totals=_totals_from_row(overall),
        provider_breakdown=_breakdown_from_rows(
            provider_rows,
            remainder=provider_remainder,
            limit=query.group_limit,
            dimension="provider",
        ),
        model_breakdown=_breakdown_from_rows(
            model_rows,
            remainder=model_remainder,
            limit=query.group_limit,
            dimension="model",
        ),
        session_breakdown=session_breakdown,
        pricing_inputs=tuple(pricing_inputs),
        pricing_inputs_included=query.include_pricing_inputs,
        pricing_input_group_count=pricing_group_count,
        pricing_inputs_accuracy=pricing_accuracy,
        session_pricing_inputs=tuple(session_pricing_inputs),
        session_pricing_inputs_included=(
            query.include_pricing_inputs and query.retained_session_limit is not None
        ),
        session_pricing_input_group_count=session_pricing_group_count,
        session_pricing_inputs_accuracy=session_pricing_accuracy,
        active_session_count=overall["active_session_count"],
        matching_session_count=overall["matching_session_count"],
    )


def _session_breakdown_from_rows(
    rows: list[sqlite3.Row],
    *,
    limit: int,
) -> UsageSessionAggregateBreakdown:
    if any(bool(row["session_id_too_large"]) for row in rows):
        raise UsageRollupResultTooLarge("A session identity exceeds the usage-rollup byte limit.")
    groups = tuple(
        UsageSessionAggregateGroup(
            session_id=row["session_id"],
            agent_name=usage_session_display(row["agent_name"]),
            title=usage_session_display(row["title"]),
            status=row["status"],
            active=bool(row["active"]),
            totals=_totals_from_row(row),
        )
        for row in sorted(
            (row for row in rows if row["section"] == "session"),
            key=lambda row: (
                -int(row["total_tokens"]),
                -int(row["model_steps"]),
                str(row["session_id"]),
            ),
        )
    )
    remainder_row = next(
        (row for row in rows if row["section"] == "session_remainder"),
        None,
    )
    remainder = (
        None
        if remainder_row is None
        else UsageSessionAggregateRemainder(
            group_count=_row_int(remainder_row, "group_count"),
            active_session_count=_row_int(remainder_row, "active_session_count"),
            totals=_totals_from_row(remainder_row),
        )
    )
    return (UsageSessionAggregateCandidates if limit > 100 else UsageSessionAggregateBreakdown)(
        groups=groups,
        remainder=remainder,
        accuracy=(
            EXACT_AGGREGATE.model_copy()
            if remainder is None
            else AggregateAccuracy(
                kind=AggregateAccuracyKind.TRUNCATED,
                reason="Matching sessions exceed session_group_limit.",
                limit=limit,
            )
        ),
    )


def _ordered_group_rows(rows: list[sqlite3.Row]) -> list[sqlite3.Row]:
    return sorted(
        rows,
        key=lambda row: (
            -int(row["total_tokens"]),
            -int(row["model_steps"]),
            row["provider_name"] is None,
            row["provider_name"] or "",
            row["model"] is None,
            row["model"] or "",
        ),
    )


def _breakdown_from_rows(
    rows: list[sqlite3.Row],
    *,
    remainder: sqlite3.Row | None,
    limit: int,
    dimension: str,
) -> UsageAggregateBreakdown:
    groups = tuple(
        UsageAggregateGroup(
            provider_name=aggregate_identity_value(row["provider_name"]),
            model=aggregate_identity_value(row["model"]),
            totals=_totals_from_row(row),
        )
        for row in rows
    )
    if remainder is None:
        return UsageAggregateBreakdown(
            groups=groups,
            remainder=None,
            accuracy=EXACT_AGGREGATE.model_copy(),
        )
    return UsageAggregateBreakdown(
        groups=groups,
        remainder=UsageAggregateRemainder(
            group_count=remainder["group_count"],
            totals=_totals_from_row(remainder),
        ),
        accuracy=AggregateAccuracy(
            kind=AggregateAccuracyKind.TRUNCATED,
            reason=f"Distinct {dimension} groups exceed group_limit.",
            limit=limit,
        ),
    )


def _totals_from_row(row: sqlite3.Row) -> UsageAggregateTotals:
    return UsageAggregateTotals(
        session_count=_row_int(row, "session_count"),
        model_steps=_row_int(row, "model_steps"),
        model_steps_with_usage=_row_int(row, "model_steps_with_usage"),
        tool_calls=_row_int(row, "tool_calls"),
        usage=build_aggregate_usage_metrics(
            input_tokens=_row_int(row, "input_tokens"),
            output_tokens=_row_int(row, "output_tokens"),
            total_tokens=_row_int(row, "total_tokens"),
            reasoning_output_tokens=_row_int(row, "reasoning_output_tokens"),
            cache_read_tokens=_row_int(row, "cache_read_tokens"),
            cache_write_tokens=_row_int(row, "cache_write_tokens"),
            cache_write_5m_tokens=_row_int(row, "cache_write_5m_tokens"),
            cache_write_1h_tokens=_row_int(row, "cache_write_1h_tokens"),
            cache_write_unknown_ttl_tokens=_row_int(row, "cache_write_unknown_ttl_tokens"),
            cached_input_tokens=_row_int(row, "cached_input_tokens"),
            uncached_input_tokens=_row_int(row, "uncached_input_tokens"),
            web_search_calls=_row_int(row, "web_search_calls"),
            web_search_outcome_unknown=_row_int(row, "web_search_outcome_unknown"),
        ),
    )


def _row_int(row: sqlite3.Row, column: str) -> int:
    value = row[column]
    return 0 if value is None else int(value)


def _add_pricing_input_from_row(
    pricing: BoundedUsagePricingInputAccumulator,
    row: sqlite3.Row,
    *,
    session_id: str | None = None,
) -> None:
    if row["input_oversized"]:
        pricing.reject_oversized_candidate()
        return
    if row["raw_group_count"] > MAX_USAGE_PRICING_RAW_CANDIDATES:
        pricing.reject_candidate_row_overflow(limit=MAX_USAGE_PRICING_RAW_CANDIDATES)
        return
    payload: dict[str, Any] = {}
    if row["usage_metrics_json"] is not None:
        payload["usage_metrics"] = json.loads(row["usage_metrics_json"])
    if row["billing_identity_json"] is not None:
        payload["billing_identity"] = json.loads(row["billing_identity_json"])
    pricing.add_payload(
        event_type=EventType(row["event_type"]),
        session_id=session_id,
        effective_on=row["effective_on"],
        occurrences=row["occurrences"],
        payload=payload,
    )
