"""Every place that rebuilds a completion's payload decides on each of its known fields.

These places copy fields by name, so a field they don't know is lost without an error. A new
field of ``model.completed`` fails here until each place either keeps it or names it as left out.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from cayu._event_schema import EVENT_PAYLOAD_POLICIES
from cayu.budgets.billing import BillingIdentity
from cayu.context.base import (
    ContextCompactionTelemetry,
    _durable_compaction_completion_evidence,
    sanitize_context_compaction_telemetry,
)
from cayu.evals.runtime_replay import _model_completion_fixture_payload
from cayu.events import Event, EventType

KNOWN = EVENT_PAYLOAD_POLICIES[EventType.MODEL_COMPLETED].owned_keys
USAGE = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
# What a call cost is read from these, so every place keeps them.
COST: dict[str, Any] = {
    "usage": USAGE,
    "usage_metrics": {"provider_name": "scripted", "model": "model", **USAGE},
    "billing_identity": BillingIdentity(provider_name="scripted", resource_id="model").model_dump(
        mode="json"
    ),
    "request_charge": {"amount": "0.0015", "currency": "USD"},
    "model": "model",
}
# The same for a call whose usage couldn't be read, which stands without the usage itself.
UNREAD: dict[str, Any] = {
    "usage_metrics_rejected": True,
    "rejected_usage_evidence": USAGE,
    "usage_normalization_failed": True,
    "usage_unavailable_reason": "invalid compaction usage telemetry",
}
# What the provider said of its answer. A place that tells the answer again keeps these.
ANSWER: dict[str, Any] = {
    "completion": {"status": "completed"},
    "end_turn": True,
    "finish_reason": "stop",
    "incomplete_details": {"reason": "none"},
    "reason": "stop",
    "status": "completed",
    "stop_reason": "end_turn",
}
# Whose call it was, and how it ended.
CALL: dict[str, Any] = {
    "compaction_outcome": "completed",
    "compactor": "compactor",
    "context_overflow": True,
    "echoed_request_controls": {"temperature": 0.5},
    "error_type": "ProviderError",
    "provider_name": "scripted",
    "purpose": "context_compaction",
    "requested_model": "model",
}
# About the run around the call. No place copies these; the runtime sets the ids it needs.
RUN_ONLY = frozenset(
    [
        "actor",
        "attempt",
        "attempt_id",
        "bedrock_usage",
        "budget_settlements",
        "completion_error",
        "completion_outcome",
        "context_pressure",
        "details",
        "error",
        "execution_profile_fingerprint",
        "id",
        "input_coverage",
        "instruction_digest",
        "instruction_present",
        "max_attempts",
        "metadata",
        "mode",
        "model_attempt_id",
        "model_step_id",
        "operation_id",
        "provider_debug",
        "provider_operation_progress",
        "request_controls_mismatch",
        "request_id",
        "source_run_epoch",
        "source_transcript_cursor",
        "state",
        "step",
        "step_classification",
        "stop_sequence",
        "stream_cleanup_failed",
        "tool_round_id",
        "transcript_cursor",
    ]
)


def stored_compaction(payload: dict[str, Any]) -> dict[str, Any]:
    telemetry = ContextCompactionTelemetry(event_type=EventType.MODEL_COMPLETED, payload=payload)
    return sanitize_context_compaction_telemetry(telemetry).payload


def rejected_compaction(payload: dict[str, Any]) -> dict[str, Any]:
    return _durable_compaction_completion_evidence(
        payload,
        provider_name="scripted",
        fallback_model="model",
        compactor="compactor",
        force_projection=True,
    )


def replayed(payload: dict[str, Any]) -> dict[str, Any]:
    return _model_completion_fixture_payload(
        Event(type=EventType.MODEL_COMPLETED, session_id="s", payload=payload)
    )


def test_every_known_field_is_sorted() -> None:
    groups = (COST, UNREAD, ANSWER, CALL, RUN_ONLY)
    assert sum(len(group) for group in groups) == len(frozenset().union(*groups))
    assert frozenset().union(*groups) == KNOWN, "sort the field, then see what each place needs"


@pytest.mark.parametrize(
    ("place", "kept"),
    [
        pytest.param(
            stored_compaction, {*COST, *UNREAD, *CALL, "finish_reason"}, id="stored-compaction"
        ),
        pytest.param(
            rejected_compaction,
            {*COST, *UNREAD, "compactor", "provider_name", "purpose", "requested_model"},
            id="rejected-compaction",
        ),
        # The replay's provider gives the billing identity itself, and a source whose usage
        # couldn't be read has nothing more to replay.
        pytest.param(replayed, {*COST, *ANSWER} - {"billing_identity"}, id="replay"),
    ],
)
def test_a_rebuilt_completion_keeps_what_it_should(
    place: Callable[[dict[str, Any]], dict[str, Any]], kept: set[str]
) -> None:
    whole = {**dict.fromkeys(RUN_ONLY, "text"), **COST, **ANSWER, **CALL}
    # Text is no valid id, and a rejected compaction puts valid ones back.
    del whole["model_step_id"], whole["model_attempt_id"]
    read = place(whole)
    unread = place({**whole, **UNREAD})
    assert (set(read) | set(unread)) & KNOWN == kept
    for field in kept - {"usage_metrics", *UNREAD}:
        assert read[field] == whole[field], field
    metrics = read["usage_metrics"]
    assert {key: metrics[key] for key in COST["usage_metrics"]} == COST["usage_metrics"]
    # A charge doesn't depend on the usage, so it stays where the usage couldn't be read.
    assert unread["request_charge"] == COST["request_charge"]
