"""Model-call usage and tool-call views of one session, shared by the CLI and the server.

`cayu session usage` and `cayu session tools` pair durable events by their private
execution identity (model step, attempt, tool round, tool call, reservation). The server's
public event API replaces that identity with record-scoped aliases, so a client can't pair
the events itself. These views run where the private records are: the CLI runs them over a
local store, and an Agent serves them at `GET /api/sessions/{id}/model-calls` and
`GET /api/sessions/{id}/tool-calls`, so a local store and a Cloud Agent report the same rows.

Every view reads only purpose-specific projections of the events it needs, in sequence
pages, and stops at 64 MiB or 100,000 retained records.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from functools import partial
from typing import Any, Protocol, cast

from cayu._command_summary import stored_command_summary
from cayu._validation import (
    collision_safe_json_object,
    compact_json_utf8_size,
    durable_json_object_from_pairs,
)
from cayu.budgets.aggregates import (
    hosted_tool_cost_metrics_from_event_payload,
    hosted_tool_is_free,
    summary_usage_metrics_from_event_payload,
)
from cayu.budgets.base import is_complete_budget_reconciliation_pricing
from cayu.budgets.pricing import (
    PriceBook,
    _combine_hosted_cost_metrics,
    _cost_usage_metrics_from_event_payload,
    _estimate_model_usage_cost,
)
from cayu.budgets.usage import (
    UsageMetrics,
    count_model_steps_with_usage,
    session_usage_summary,
    usage_metrics_from_event_payload,
)
from cayu.events import Event, EventType
from cayu.execution_units import ToolRoundIdentity
from cayu.providers.request_controls import (
    ECHOED_REQUEST_CONTROLS_KEY,
    REQUEST_CONTROL_FIELDS,
    REQUEST_CONTROLS_MISMATCH_KEY,
    REQUEST_CONTROLS_PAYLOAD_KEY,
    copy_echoed_request_controls,
    copy_request_controls_payload,
    request_controls_mismatch,
)
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.records import EventRecord
from cayu.tools.outcomes import tool_call_held
from cayu.tools.policy import ToolPolicyDecision
from cayu.vaults._credential_shapes import mask_credential_shapes


@dataclass(frozen=True)
class CallCost:
    """One model call priced from a price book: an amount in a currency, or why not."""

    priced: bool
    currency: str | None = None
    amount: Decimal = Decimal(0)
    reason: str | None = None


PRICED_EVENT_TYPES = frozenset(
    {
        EventType.MODEL_COMPLETED,
        EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED,
        EventType.MODEL_HOSTED_TOOL_CALL,
    }
)
# The most prices a posted price book may hold; Cayu's bundled book has a few dozen.
MAX_POSTED_PRICES = 1000


def bounded_price_book(value: PriceBook | None) -> PriceBook | None:
    """Reject a posted price book too large to resolve against every call of a read."""

    if value is not None and len(value.prices) > MAX_POSTED_PRICES:
        raise ValueError(f"A posted price book may hold at most {MAX_POSTED_PRICES} prices.")
    return value


class CallPricer:
    """Prices one session's usage events, read in sequence order, as Cayu's cost accounting does.

    It reads the same metrics as `estimate_session_cost` (a completion's usage plus its
    hosted-tool usage), folds hosted tool calls recorded as separate events into the model
    attempt they belong to, and prices each call on the date it completed. Hosted tool
    calls no completion claims are priced on their own by `unclaimed`.
    """

    def __init__(self, pricing: PriceBook) -> None:
        self.pricing = pricing
        self._hosted: dict[str, tuple[UsageMetrics, datetime]] = {}
        self._loose: list[tuple[UsageMetrics, datetime]] = []

    def observe(self, event: Event) -> CallCost | None:
        """A model call's cost, or None for an event that is folded into a later call."""

        if event.type == EventType.MODEL_HOSTED_TOOL_CALL:
            try:
                hosted = hosted_tool_cost_metrics_from_event_payload(event.payload)
            except (TypeError, ValueError):
                # Malformed hosted evidence is skipped, as the usage totals skip it.
                return None
            if hosted is None:
                return None
            attempt = _optional_string(event.payload.get("model_attempt_id"))
            if attempt is None:
                self._loose.append((hosted, event.timestamp))
            else:
                current = self._hosted.get(attempt)
                self._hosted[attempt] = (
                    (hosted, event.timestamp)
                    if current is None
                    else (_combine_hosted_cost_metrics(current[0], hosted), current[1])
                )
            return None
        attempt = _optional_string(event.payload.get("model_attempt_id"))
        claimed = None if attempt is None else self._hosted.pop(attempt, None)
        metrics = _cost_usage_metrics_from_event_payload(
            event.payload, None if claimed is None else claimed[0]
        )
        if metrics is None:
            return CallCost(priced=False, reason="no usage evidence")
        return self._price(metrics, event.timestamp, requests=1)

    def unclaimed(self) -> list[CallCost]:
        """Hosted tool calls no completion claimed, each priced on its own."""

        return [
            self._price(metrics, at, requests=0)
            for metrics, at in (*self._loose, *self._hosted.values())
            if not hosted_tool_is_free(metrics)
        ]

    def _price(self, metrics: UsageMetrics, at: datetime, *, requests: int) -> CallCost:
        estimate = _estimate_model_usage_cost(
            metrics=metrics,
            pricing=self.pricing,
            effective_on=at.astimezone(UTC).date(),
            requests=requests,
        )
        if not estimate.priced or estimate.currency is None:
            return CallCost(
                priced=False,
                reason=estimate.missing_pricing_reason or "no matching model pricing",
            )
        return CallCost(priced=True, currency=estimate.currency, amount=estimate.total_cost)


def currency_totals_text(totals: dict[str, Decimal]) -> dict[str, str]:
    """Per-currency totals as decimal strings, ordered by currency."""

    return {currency: decimal_text(totals[currency]) for currency in sorted(totals)}


def add_cost(totals: dict[str, Decimal], cost: CallCost) -> None:
    if cost.priced and cost.currency is not None:
        totals[cost.currency] = totals.get(cost.currency, Decimal(0)) + cost.amount


def decimal_text(value: Decimal) -> str:
    """A cost as a plain decimal string, without exponent or trailing zeros."""

    text = format(value.normalize(), "f")
    return text if text != "-0" else "0"


class InspectionTooLarge(ValueError):
    """A view would retain more than its safety limit; narrow the event window."""


class EventReader(Protocol):
    def query_events(self, query: EventQuery) -> Awaitable[list[EventRecord]]: ...


@dataclass(frozen=True)
class ArgumentDisclosure:
    """How tool-call rows show arguments.

    A local operator reads the store itself and sees bounded, redacted summaries of every
    argument the store holds. A server must not show more than its public event API, so it
    sets ``quarantine_pre_execution``: arguments on records written before the call ran (its
    start, approval request or input request) show as ``[quarantined]``, as
    `project_persisted_runtime_event` publishes them, and only a terminal record's arguments
    are summarized. ``redact`` (the application's secret redactor) runs on arguments before
    they are bounded, so a secret is never cut where the redactor can't recognize it.
    """

    quarantine_pre_execution: bool = False
    redact: Callable[[Any], Any] | None = None


# A local operator's view of their own store.
LOCAL_DISCLOSURE = ArgumentDisclosure()


@dataclass(frozen=True)
class InspectionWindow:
    """The events a view reads: a durable sequence window and, optionally, one interaction."""

    after_sequence: int | None = None
    before_sequence: int | None = None
    interaction_id: str | None = None


_MAX_COLLECTED_EVENT_BYTES = 64 * 1024 * 1024


_MAX_COLLECTED_EVENT_RECORDS = 100_000


_EVENT_QUERY_PAGE_SIZE = 200


_USAGE_INSPECTION_PRICING_STATE_KEY = "_cayu_pricing_state"


_TOOL_INSPECTION_IDENTITY_CONFLICT_KEY = "_cayu_tool_identity_conflict"


USAGE_INSPECTION_EVENT_TYPES = (
    # Read for the request controls each call sent; joined to its completion by attempt.
    EventType.MODEL_STARTED,
    EventType.MODEL_COMPLETED,
    # Read for cost only: they add to a priced view's estimated cost, not to its rows.
    EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED,
    EventType.MODEL_HOSTED_TOOL_CALL,
    EventType.TOOL_CALL_STARTED,
    EventType.BUDGET_RESERVED,
    EventType.BUDGET_RECONCILED,
    EventType.BUDGET_RESERVATION_RELEASED,
)


def model_call_usage(
    records: list[EventRecord],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    unmatched_ledger: list[dict[str, Any]] = []
    reservations: dict[str, dict[str, Any]] = {}
    settled_reservation_ids: set[str] = set()
    sent_controls: dict[str, dict[str, Any]] = {}
    started: dict[str, EventRecord] = {}
    for record in records:
        event = record.event
        if event.type == EventType.MODEL_STARTED:
            attempt_id = event.payload.get("model_attempt_id")
            controls = copy_request_controls_payload(
                event.payload.get(REQUEST_CONTROLS_PAYLOAD_KEY)
            )
            if type(attempt_id) is str and controls is not None:
                sent_controls[attempt_id] = controls
            if type(attempt_id) is str:
                started.setdefault(attempt_id, record)
            continue
        if event.type == EventType.BUDGET_RESERVED:
            reservation_id = event.payload.get("reservation_id")
            if type(reservation_id) is not str:
                continue
            reservations[reservation_id] = {
                "reservation_id": reservation_id,
                "reserved_amount": _optional_string(event.payload.get("requested")),
                "actual_amount": None,
                "currency": _optional_string(event.payload.get("currency")),
                "pricing_state": "unpriced",
            }
            continue
        if event.type == EventType.MODEL_COMPLETED:
            try:
                metrics = usage_metrics_from_event_payload(event.payload)
            except (TypeError, ValueError):
                metrics = None
            cache = None if metrics is None else metrics.cache
            attempt_id = event.payload.get("model_attempt_id")
            start = started.pop(attempt_id, None) if type(attempt_id) is str else None
            call = {
                "sequence": record.sequence,
                "timestamp": event.timestamp.isoformat(),
                **_call_timing(start, record, attempt_id),
                "provider": None if metrics is None else metrics.provider_name,
                "requested_model": None if metrics is None else metrics.requested_model,
                "resolved_model": None if metrics is None else metrics.model,
                **_finish_reasons(event.payload.get("completion")),
                "input_tokens": None if metrics is None else metrics.input_tokens,
                "output_tokens": None if metrics is None else metrics.output_tokens,
                "total_tokens": None if metrics is None else metrics.total_tokens,
                "reasoning_tokens": (None if metrics is None else metrics.reasoning_output_tokens),
                "cache_read_tokens": None if cache is None else cache.read_tokens,
                "cache_write_tokens": None if cache is None else cache.write_tokens,
                "cached_input_tokens": None if cache is None else cache.cached_input_tokens,
                "uncached_input_tokens": None if cache is None else cache.uncached_input_tokens,
                "transcript_cursor": _optional_nonnegative_int(
                    event.payload.get("transcript_cursor")
                ),
                "pricing_state": "unknown",
                "ledger": [],
                **_call_cost(event.payload.get(_COST_KEY)),
                **_call_request_controls(event.payload, sent_controls),
            }
            calls.append(call)
            continue
        if event.type not in {
            EventType.BUDGET_RECONCILED,
            EventType.BUDGET_RESERVATION_RELEASED,
        }:
            continue
        reservation_id = event.payload.get("reservation_id")
        if type(reservation_id) is not str:
            continue
        ledger = reservations.get(reservation_id)
        if ledger is None:
            ledger = {
                "reservation_id": reservation_id,
                "reserved_amount": _optional_string(event.payload.get("reserved_amount")),
                "actual_amount": None,
                "currency": None,
                "pricing_state": "unpriced",
            }
        if event.type == EventType.BUDGET_RECONCILED:
            ledger["actual_amount"] = _optional_string(event.payload.get("actual_amount"))
            pricing_state = event.payload.get(_USAGE_INSPECTION_PRICING_STATE_KEY)
            ledger["pricing_state"] = (
                pricing_state
                if type(pricing_state) is str and pricing_state in {"priced", "unpriced", "unknown"}
                else "unknown"
            )
        ledger["outcome"] = (
            "reconciled" if event.type == EventType.BUDGET_RECONCILED else "released"
        )
        unmatched_ledger.append(ledger)
        settled_reservation_ids.add(reservation_id)
    for reservation_id, ledger in reservations.items():
        if reservation_id in settled_reservation_ids:
            continue
        unmatched_ledger.append({**ledger, "outcome": "open"})
    return calls, unmatched_ledger


# Output events whose arrival marks a call's first streamed token.
_FIRST_OUTPUT_EVENT_TYPES = (EventType.MODEL_TEXT_DELTA, EventType.MODEL_THINKING_DELTA)
# Output events read past a call's start to find its own first one.
_FIRST_OUTPUT_SCAN = 20
_START_SEQUENCE_KEY = "_cayu_started_sequence"
_ATTEMPT_KEY = "_cayu_model_attempt_id"


def _call_timing(
    start: EventRecord | None, completed: EventRecord, attempt_id: object
) -> dict[str, Any]:
    """When a call started and how long it ran, from its `model.started` event."""

    if start is None:
        return {"started_at": None, "duration_ms": None, "first_output_ms": None}
    return {
        "started_at": start.event.timestamp.isoformat(),
        "duration_ms": _duration_ms(start, completed),
        "first_output_ms": None,
        _START_SEQUENCE_KEY: start.sequence,
        _ATTEMPT_KEY: attempt_id,
    }


async def _add_first_output(
    reader: EventReader, session_id: str, calls: list[dict[str, Any]]
) -> None:
    """Set each call's `first_output_ms`: from its start to its first streamed text or
    thinking delta, read from the events between its start and its completion."""

    for call in calls:
        started_sequence = call.pop(_START_SEQUENCE_KEY, None)
        attempt_id = call.pop(_ATTEMPT_KEY, None)
        if type(started_sequence) is not int or call.get("started_at") is None:
            continue
        page = await reader.query_events(
            EventQuery(
                session_id=session_id,
                event_types=_FIRST_OUTPUT_EVENT_TYPES,
                after_sequence=started_sequence,
                before_sequence=call["sequence"],
                limit=_FIRST_OUTPUT_SCAN,
                order_by=EventOrder.SEQUENCE_ASC,
            )
        )
        started_at = datetime.fromisoformat(call["started_at"])
        for record in page:
            if attempt_id is not None and record.event.payload.get("model_attempt_id") not in {
                None,
                attempt_id,
            }:
                continue
            elapsed = (record.event.timestamp - started_at).total_seconds()
            call["first_output_ms"] = max(round(elapsed * 1000), 0)
            break


def _call_request_controls(
    payload: dict[str, Any],
    sent_controls: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """The controls a call sent, those its provider echoed, and which of them differ.

    The sent controls come from the call's ``model.started`` event. The mismatch is
    the one recorded on the completion; a completion without one (a compaction call,
    or one recovered after a restart) is compared here instead. Without sent controls
    to compare against, the mismatch is None (not compared), never an empty match.
    """

    attempt_id = payload.get("model_attempt_id")
    sent = sent_controls.get(attempt_id) if type(attempt_id) is str else None
    echoed = copy_echoed_request_controls(payload.get(ECHOED_REQUEST_CONTROLS_KEY))
    mismatch: list[str] | None = None
    if echoed is not None:
        recorded = payload.get(REQUEST_CONTROLS_MISMATCH_KEY)
        if type(recorded) is list and all(
            type(field) is str and field in REQUEST_CONTROL_FIELDS for field in recorded
        ):
            mismatch = list(cast("list[str]", recorded))
        elif sent is not None:
            mismatch = request_controls_mismatch(sent, echoed)
    return {
        "request_controls": sent,
        "echoed_request_controls": echoed,
        "request_controls_mismatch": mismatch,
    }


TOOL_INSPECTION_EVENT_TYPES = (
    EventType.TOOL_CALL_STARTED,
    EventType.TOOL_CALL_COMPLETED,
    EventType.TOOL_CALL_FAILED,
    EventType.TOOL_CALL_BLOCKED,
    EventType.TOOL_CALL_APPROVAL_REQUESTED,
    EventType.TOOL_CALL_APPROVED,
    EventType.TOOL_CALL_APPROVAL_DENIED,
    EventType.TOOL_CALL_APPROVAL_EXPIRED,
    EventType.SESSION_AWAITING_USER_INPUT,
)


_TOOL_TERMINAL_TYPES = frozenset(
    {
        EventType.TOOL_CALL_COMPLETED,
        EventType.TOOL_CALL_FAILED,
        EventType.TOOL_CALL_BLOCKED,
    }
)


_TOOL_EXECUTION_TERMINAL_TYPES = frozenset(
    {
        EventType.TOOL_CALL_COMPLETED,
        EventType.TOOL_CALL_FAILED,
    }
)


# A tool call's runner commands come from these, joined to it by call identity
# and paired with each other by execution id.
RUNNER_INSPECTION_EVENT_TYPES = (EventType.RUNNER_EXEC_STARTED, EventType.RUNNER_EXEC_COMPLETED)


def tool_call_rows(
    records: list[EventRecord],
    runner_records: Sequence[EventRecord] = (),
) -> list[dict[str, Any]]:
    """Paired tool calls; ``runner_records`` (``runner.exec.started`` and ``.completed``)
    list each call's commands."""

    starts: dict[_ToolCallKey, EventRecord] = {}
    terminals: dict[_ToolCallKey, EventRecord] = {}
    approval_requests: dict[_ToolCallKey, EventRecord] = {}
    approval_calls: dict[_ToolCallKey, dict[str, Any]] = {}
    input_requests: dict[_ToolCallKey, EventRecord] = {}
    input_calls: dict[_ToolCallKey, dict[str, Any]] = {}
    decision_records: dict[_ToolCallKey, EventRecord] = {}
    approval_states: dict[_ToolCallKey, str] = {}
    approval_outcomes: dict[_ToolCallKey, str] = {}
    approval_completion_records: dict[_ToolCallKey, EventRecord] = {}
    unregistered_policy_calls: set[_ToolCallKey] = set()
    resolved_approval_keys: set[tuple[str, str, str, str]] = set()
    approval_request_calls: dict[
        tuple[str, str, str, str],
        set[_ToolCallKey],
    ] = {}
    approval_request_rounds: set[tuple[str, str, str]] = set()
    approval_gated_calls: set[_ToolCallKey] = set()
    evidence_conflicts: set[_ToolCallKey] = set()
    approval_decision_conflicts: set[_ToolCallKey] = set()
    execution_terminal_keys: set[_ToolCallKey] = set()
    tool_names: dict[_ToolCallKey, set[str]] = {}
    lifecycle_records: dict[_ToolCallKey, list[EventRecord]] = {}
    approval_scoped_keys: set[_ToolCallKey] = set()

    def retain_tool_name(call_key: _ToolCallKey, value: object) -> None:
        if type(value) is not str or not value or value.strip() != value:
            evidence_conflicts.add(call_key)
            return
        tool_names.setdefault(call_key, set()).add(value)

    def retain_lifecycle_record(call_key: _ToolCallKey, record: EventRecord) -> None:
        lifecycle_records.setdefault(call_key, []).append(record)

    def approval_resolution_key(
        record: EventRecord,
    ) -> tuple[str, str, str, str] | None:
        approval_id = record.event.payload.get("approval_id")
        identity = _tool_event_identity(record)
        if (
            type(approval_id) is not str
            or not approval_id
            or approval_id.strip() != approval_id
            or identity is None
        ):
            return None
        return (
            identity.model_step_id,
            identity.model_attempt_id,
            identity.tool_round_id,
            approval_id,
        )

    def retain_approval_decision_state(
        call_key: _ToolCallKey,
        record: EventRecord,
    ) -> None:
        if record.event.type == EventType.TOOL_CALL_APPROVED:
            approval_states[call_key] = "approved"
            return
        if record.event.type in {
            EventType.TOOL_CALL_APPROVAL_DENIED,
            EventType.TOOL_CALL_APPROVAL_EXPIRED,
        }:
            outcome = (
                "expired"
                if record.event.type == EventType.TOOL_CALL_APPROVAL_EXPIRED
                or record.event.payload.get("expired") is True
                else "denied"
            )
            approval_states[call_key] = outcome
            approval_outcomes[call_key] = outcome
            return
        if _is_ambiguous_approval_block(record):
            approval_states[call_key] = "blocked"

    for record in records:
        event = record.event
        if event.type == EventType.SESSION_AWAITING_USER_INPUT:
            nested_calls = event.payload.get("tool_calls")
            calls = (
                [item for item in nested_calls if type(item) is dict]
                if type(nested_calls) is list and nested_calls
                else [event.payload]
            )
            for call in calls:
                call_id = call.get("tool_call_id")
                if type(call_id) is not str:
                    continue
                call_key = _tool_call_key(record, call_id)
                if call_key in input_requests:
                    evidence_conflicts.add(call_key)
                input_requests.setdefault(call_key, record)
                input_calls.setdefault(call_key, call)
                retain_tool_name(call_key, call.get("tool_name"))
                if call_id == event.payload.get("tool_call_id"):
                    retain_tool_name(call_key, event.tool_name)
            continue
        if event.type == EventType.TOOL_CALL_APPROVAL_REQUESTED:
            approval = _tool_approval_payload(record)
            if approval is None:
                continue
            nested_calls = approval.get("tool_calls")
            has_nested_calls = type(nested_calls) is list and bool(nested_calls)
            calls = (
                [item for item in nested_calls if type(item) is dict]
                if has_nested_calls
                else [approval]
            )
            for call in calls:
                call_id = call.get("tool_call_id")
                if type(call_id) is not str:
                    continue
                call_key = _tool_call_key(record, call_id)
                if call_key in approval_requests:
                    evidence_conflicts.add(call_key)
                    approval_decision_conflicts.add(call_key)
                approval_requests.setdefault(call_key, record)
                approval_calls.setdefault(call_key, call)
                resolution_key = approval_resolution_key(record)
                if resolution_key is None:
                    evidence_conflicts.add(call_key)
                    approval_decision_conflicts.add(call_key)
                else:
                    approval_request_calls.setdefault(resolution_key, set()).add(call_key)
                    approval_request_rounds.add(resolution_key[:3])
                policy_decision = call.get("policy_decision")
                policy_evidence = call.get("policy_evidence")
                is_ambiguous_call = policy_evidence == "ambiguous" and policy_decision is None
                is_unregistered_call = policy_evidence == "unregistered" and policy_decision is None
                if is_unregistered_call:
                    unregistered_policy_calls.add(call_key)
                if (
                    not has_nested_calls
                    or policy_decision == ToolPolicyDecision.REQUIRE_APPROVAL.value
                    or (is_ambiguous_call and call_id == approval.get("tool_call_id"))
                ):
                    approval_states[call_key] = "requested"
                    approval_gated_calls.add(call_key)
                elif (
                    policy_decision
                    not in {
                        ToolPolicyDecision.ALLOW.value,
                        ToolPolicyDecision.DENY.value,
                    }
                    and not is_ambiguous_call
                    and not is_unregistered_call
                ):
                    evidence_conflicts.add(call_key)
                    approval_decision_conflicts.add(call_key)
                approval_scoped_keys.add(call_key)
                retain_lifecycle_record(call_key, record)
                retain_tool_name(call_key, call.get("tool_name"))
                if call_id == approval.get("tool_call_id"):
                    retain_tool_name(call_key, event.tool_name)
            continue
        call_id = _tool_event_call_id(record)
        if call_id is None:
            continue
        call_key = _tool_call_key(record, call_id)
        retain_lifecycle_record(call_key, record)
        retain_tool_name(call_key, event.tool_name)
        if event.type == EventType.TOOL_CALL_STARTED:
            if call_key in starts or call_key in terminals:
                evidence_conflicts.add(call_key)
            starts.setdefault(call_key, record)
        elif event.type in _TOOL_TERMINAL_TYPES:
            if event.type in _TOOL_EXECUTION_TERMINAL_TYPES:
                execution_terminal_keys.add(call_key)
            if call_key in terminals:
                evidence_conflicts.add(call_key)
            terminals.setdefault(call_key, record)
            if _is_ambiguous_approval_block_candidate(record):
                approval_scoped_keys.add(call_key)
                if call_key in decision_records:
                    evidence_conflicts.add(call_key)
                    approval_decision_conflicts.add(call_key)
                decision_records.setdefault(call_key, record)
        elif event.type == EventType.TOOL_CALL_APPROVED:
            approval_scoped_keys.add(call_key)
            if call_key in decision_records:
                evidence_conflicts.add(call_key)
                approval_decision_conflicts.add(call_key)
            decision_records.setdefault(call_key, record)
        elif event.type == EventType.TOOL_CALL_APPROVAL_DENIED:
            approval_scoped_keys.add(call_key)
            prior_decision = decision_records.get(call_key)
            if prior_decision is not None and not _approval_denial_completes_expiry(
                prior_decision, record
            ):
                evidence_conflicts.add(call_key)
                approval_decision_conflicts.add(call_key)
            decision_records.setdefault(call_key, record)
        elif event.type == EventType.TOOL_CALL_APPROVAL_EXPIRED:
            approval_scoped_keys.add(call_key)
            if call_key in decision_records:
                evidence_conflicts.add(call_key)
                approval_decision_conflicts.add(call_key)
            decision_records.setdefault(call_key, record)

    for call_key, decision_record in decision_records.items():
        resolution_key = approval_resolution_key(decision_record)
        if resolution_key is None:
            evidence_conflicts.add(call_key)
            approval_decision_conflicts.add(call_key)
            continue
        request_calls = approval_request_calls.get(resolution_key)
        if request_calls is None:
            if resolution_key[:3] in approval_request_rounds:
                evidence_conflicts.add(call_key)
                approval_decision_conflicts.add(call_key)
                continue
            if decision_record.event.type is EventType.TOOL_CALL_BLOCKED:
                # Every ambiguous sibling carries the round-level requested
                # decision. Without the request, the gating call cannot be
                # identified positively, so retain only the terminal block.
                continue
            # A bounded --after-sequence window may intentionally exclude the
            # request. Retain the decision's local state without inventing a
            # call-level join to evidence that is not present.
            retain_approval_decision_state(call_key, decision_record)
            resolved_approval_keys.add(resolution_key)
            continue
        if call_key not in request_calls:
            evidence_conflicts.add(call_key)
            approval_decision_conflicts.add(call_key)
            continue
        if call_key in approval_gated_calls:
            if decision_record.event.type is EventType.TOOL_CALL_BLOCKED:
                approval_call = approval_calls.get(call_key)
                if (
                    not _is_ambiguous_approval_block(decision_record)
                    or approval_call is None
                    or approval_call.get("policy_evidence") != "ambiguous"
                    or approval_call.get("policy_decision") is not None
                ):
                    evidence_conflicts.add(call_key)
                    approval_decision_conflicts.add(call_key)
                    continue
                retain_approval_decision_state(call_key, decision_record)
                resolved_approval_keys.add(resolution_key)
                continue
            if (
                decision_record.event.type == EventType.TOOL_CALL_APPROVAL_DENIED
                and decision_record.event.payload.get("approval_required") is not True
            ):
                evidence_conflicts.add(call_key)
                approval_decision_conflicts.add(call_key)
                continue
            retain_approval_decision_state(call_key, decision_record)
            resolved_approval_keys.add(resolution_key)
            continue

        approval_call = approval_calls.get(call_key)
        policy_decision = None if approval_call is None else approval_call.get("policy_decision")
        policy_evidence = None if approval_call is None else approval_call.get("policy_evidence")
        if (
            _is_ambiguous_approval_block(decision_record)
            and approval_call is not None
            and approval_call.get("policy_evidence") == "ambiguous"
            and policy_decision is None
        ):
            # The round-level acknowledgement belongs only to the gating call.
            # Ambiguous siblings still close as blocked terminal tool calls.
            continue
        if (
            decision_record.event.type == EventType.TOOL_CALL_APPROVAL_DENIED
            and (
                policy_decision == ToolPolicyDecision.ALLOW.value
                or (policy_evidence in {"ambiguous", "unregistered"} and policy_decision is None)
            )
            and decision_record.event.payload.get("approval_required") is False
        ):
            approval_outcomes[call_key] = (
                "expired" if decision_record.event.payload.get("expired") is True else "denied"
            )
            approval_completion_records[call_key] = decision_record
            continue
        evidence_conflicts.add(call_key)
        approval_decision_conflicts.add(call_key)

    for call_key in unregistered_policy_calls:
        started = starts.get(call_key)
        terminal = terminals.get(call_key)
        decision = decision_records.get(call_key)
        valid_failed_closure = (
            terminal is not None
            and terminal.event.type is EventType.TOOL_CALL_FAILED
            and terminal.event.payload.get("registration_state") == "unregistered_at_policy_plan"
        )
        valid_denied_closure = (
            decision is not None
            and decision.event.type is EventType.TOOL_CALL_APPROVAL_DENIED
            and decision.event.payload.get("approval_required") is False
        )
        if (
            started is not None
            or (terminal is not None and not valid_failed_closure)
            or (decision is not None and not valid_denied_closure)
            or (terminal is not None and decision is not None)
        ):
            evidence_conflicts.add(call_key)
            approval_decision_conflicts.add(call_key)

    for call_key in approval_outcomes.keys() & execution_terminal_keys:
        evidence_conflicts.add(call_key)
        approval_decision_conflicts.add(call_key)

    for call_key, names in tool_names.items():
        if len(names) != 1:
            evidence_conflicts.add(call_key)
    for call_key, evidence in lifecycle_records.items():
        if call_key not in approval_scoped_keys and not any(
            "approval_id" in record.event.payload for record in evidence
        ):
            continue
        approval_ids: set[str] = set()
        invalid_approval_identity = False
        for record in evidence:
            raw_approval_id = record.event.payload.get("approval_id")
            if (
                type(raw_approval_id) is not str
                or not raw_approval_id
                or raw_approval_id.strip() != raw_approval_id
            ):
                invalid_approval_identity = True
                continue
            approval_ids.add(raw_approval_id)
        if invalid_approval_identity or len(approval_ids) != 1:
            evidence_conflicts.add(call_key)
            approval_decision_conflicts.add(call_key)

    call_keys = (
        starts.keys()
        | terminals.keys()
        | approval_requests.keys()
        | input_requests.keys()
        | decision_records.keys()
    )
    evidence_conflicts.update(_contradictory_tool_call_keys(call_keys))
    anchors = {
        call_key: (
            starts.get(call_key)
            or approval_requests.get(call_key)
            or input_requests.get(call_key)
            or terminals.get(call_key)
            or decision_records[call_key]
        )
        for call_key in call_keys
    }
    round_widths: dict[tuple[str, str, str], int] = {}
    for model_step_id, model_attempt_id, round_id, _, invalid_event_id in call_keys:
        if round_id is None or invalid_event_id is not None:
            continue
        round_key = (model_step_id or "", model_attempt_id or "", round_id)
        round_widths[round_key] = round_widths.get(round_key, 0) + 1

    runner_commands: dict[_ToolCallKey, list[dict[str, Any]]] = {}
    # Starts still waiting for their completion, by execution id. A start recorded
    # without one (before execution ids existed) can't be paired, so it is skipped.
    unfinished_runner_commands: dict[_ToolCallKey, dict[str, dict[str, Any]]] = {}
    for record in runner_records:
        call_id = _tool_event_call_id(record)
        if call_id is None:
            continue
        call_key = _tool_call_key(record, call_id)
        execution_id = _optional_string(record.event.payload.get("execution_id"))
        if record.event.type is EventType.RUNNER_EXEC_STARTED:
            if execution_id is not None:
                unfinished_runner_commands.setdefault(call_key, {})[execution_id] = (
                    _runner_started_row(record)
                )
            continue
        started = (
            None
            if execution_id is None
            else unfinished_runner_commands.get(call_key, {}).pop(execution_id, None)
        )
        runner_commands.setdefault(call_key, []).append(
            _runner_command_row(record, summary=None if started is None else started["summary"])
        )

    rows: list[dict[str, Any]] = []
    ordered_call_keys = sorted(
        call_keys,
        key=lambda call_key: (
            anchors[call_key].sequence,
            call_key[3],
            anchors[call_key].event.id,
        ),
    )
    for call_key in ordered_call_keys:
        model_step_id, model_attempt_id, round_id, call_id, invalid_event_id = call_key
        started = starts.get(call_key)
        approval_request = approval_requests.get(call_key)
        approval_call = approval_calls.get(call_key)
        input_request = input_requests.get(call_key)
        input_call = input_calls.get(call_key)
        anchor = anchors[call_key]
        evidence_conflict = call_key in evidence_conflicts
        terminal = None if evidence_conflict else terminals.get(call_key)
        completion_record = (
            None if evidence_conflict else terminal or approval_completion_records.get(call_key)
        )
        approval_state = (
            "unavailable"
            if call_key in approval_decision_conflicts
            else approval_states.get(call_key, "none")
        )
        approval_outcome = approval_outcomes.get(call_key)
        approval_id = (
            None if approval_request is None else approval_request.event.payload.get("approval_id")
        )
        approval_key = (
            (
                model_step_id,
                model_attempt_id,
                round_id,
                approval_id,
            )
            if invalid_event_id is None
            and type(model_step_id) is str
            and type(model_attempt_id) is str
            and type(round_id) is str
            and type(approval_id) is str
            else None
        )
        awaiting_approval = approval_request is not None and (
            approval_key is None or approval_key not in resolved_approval_keys
        )
        round_key = (
            None
            if round_id is None or invalid_event_id is not None
            else (model_step_id or "", model_attempt_id or "", round_id)
        )
        result = None
        inspection_result = None
        if terminal is not None:
            raw_inspection_result = terminal.event.payload.get("_inspection_result")
            if type(raw_inspection_result) is dict:
                inspection_result = raw_inspection_result
            raw_result = terminal.event.payload.get("result")
            if type(raw_result) is dict:
                result = raw_result
        structured = None if result is None else result.get("structured")
        structured = structured if type(structured) is dict else None
        content = None if result is None else result.get("content")
        artifacts = None if result is None else result.get("artifacts")
        approval = _tool_approval_payload(approval_request)
        argument_summary = None
        arguments_state = None
        for candidate_state in (
            None if terminal is None else terminal.event.payload.get("_arguments_state"),
            None if started is None else started.event.payload.get("_arguments_state"),
            None if approval_call is None else approval_call.get("_arguments_state"),
            None if input_call is None else input_call.get("_arguments_state"),
        ):
            if candidate_state in {"finalized", "quarantined", "unavailable"}:
                arguments_state = candidate_state
                break
        for candidate_summary in (
            None if terminal is None else terminal.event.payload.get("_argument_summary"),
            None if started is None else started.event.payload.get("_argument_summary"),
            None if approval_call is None else approval_call.get("_argument_summary"),
            None if input_call is None else input_call.get("_argument_summary"),
        ):
            if type(candidate_summary) is str:
                argument_summary = candidate_summary
                break
        if type(argument_summary) is not str:
            argument_source = (
                terminal.event.payload
                if terminal is not None
                else started.event.payload
                if started is not None
                else approval_call
                if approval_call is not None
                else input_call
                if input_call is not None
                else approval
                if approval is not None
                else {}
            )
            arguments_state, argument_summary = _tool_argument_inspection_projection(
                argument_source
            )
        tool_name = (
            anchor.event.tool_name
            if approval_call is None and input_call is None
            else (approval_call or input_call or {}).get("tool_name", anchor.event.tool_name)
        )
        rows.append(
            {
                "sequence": anchor.sequence,
                "tool": tool_name,
                "tool_call_id": call_id,
                "model_step_id": model_step_id,
                "model_attempt_id": model_attempt_id,
                "tool_round_id": round_id,
                "parallel_round_width": 1 if round_key is None else round_widths[round_key],
                "arguments_state": arguments_state,
                "argument_summary": argument_summary,
                "started_at": (None if started is None else started.event.timestamp.isoformat()),
                "completed_at": (
                    None
                    if completion_record is None
                    else completion_record.event.timestamp.isoformat()
                ),
                "duration_ms": (None if evidence_conflict else _duration_ms(started, terminal)),
                "status": (
                    "unavailable"
                    if evidence_conflict
                    else _tool_status(
                        started,
                        terminal,
                        approval_state,
                        approval_outcome=approval_outcome,
                        awaiting_approval=awaiting_approval,
                        awaiting_input=input_request is not None,
                    )
                ),
                "approval_state": approval_state,
                "rendered_content_bytes": (
                    None
                    if evidence_conflict
                    else _optional_nonnegative_int(inspection_result.get("rendered_content_bytes"))
                    if inspection_result is not None
                    else len(content.encode("utf-8"))
                    if type(content) is str
                    else 0
                ),
                "structured_result_bytes": (
                    None
                    if evidence_conflict
                    else _optional_nonnegative_int(inspection_result.get("structured_result_bytes"))
                    if inspection_result is not None
                    else compact_json_utf8_size(structured)
                    if structured is not None
                    else 0
                ),
                "artifact_bytes": (
                    None
                    if evidence_conflict
                    else _optional_nonnegative_int(inspection_result.get("artifact_bytes"))
                    if inspection_result is not None
                    else compact_json_utf8_size(artifacts)
                    if type(artifacts) is list
                    else 0
                ),
                "returned": (
                    None
                    if evidence_conflict
                    else _optional_nonnegative_int(inspection_result.get("returned"))
                    if inspection_result is not None
                    else None
                    if structured is None
                    else _optional_nonnegative_int(structured.get("returned"))
                ),
                "truncated": (
                    None
                    if evidence_conflict
                    else inspection_result.get("truncated")
                    if inspection_result is not None
                    and type(inspection_result.get("truncated")) is bool
                    else structured.get("truncated")
                    if structured is not None and type(structured.get("truncated")) is bool
                    else None
                ),
                "runner_commands": [] if evidence_conflict else runner_commands.get(call_key, []),
                "unfinished_runner_commands": (
                    []
                    if evidence_conflict
                    else list(unfinished_runner_commands.get(call_key, {}).values())
                ),
            }
        )
    return rows


def _runner_started_row(record: EventRecord) -> dict[str, Any]:
    """A runner command's start: its runner and what it ran."""

    payload = record.event.payload
    return {
        "adapter": _optional_string(payload.get("adapter")),
        "summary": stored_command_summary(payload.get("command")),
    }


def _runner_command_row(record: EventRecord, *, summary: dict[str, Any] | None) -> dict[str, Any]:
    """One runner command of a call: the Runtime's time, and the backend's record if any."""

    payload = record.event.payload
    backend = payload.get("runner_command")
    backend = backend if type(backend) is dict else {}
    accepted_at, started_at, finished_at = (
        _optional_timestamp(backend.get(field))
        for field in ("accepted_at", "started_at", "finished_at")
    )
    return {
        "id": _optional_string(backend.get("id")),
        "adapter": _optional_string(payload.get("adapter")),
        "completed_at": record.event.timestamp.isoformat(),
        # What the Runtime waited, from dispatch to the runner's answer.
        "runtime_ms": _optional_nonnegative_int(payload.get("duration_ms")),
        "accepted_at": None if accepted_at is None else accepted_at.isoformat(),
        "started_at": None if started_at is None else started_at.isoformat(),
        "finished_at": None if finished_at is None else finished_at.isoformat(),
        # The backend's own times: accepted to finished, accepted to started
        # (waiting for the machine), started to finished (the command itself).
        "backend_ms": _elapsed_ms(accepted_at, finished_at),
        "queue_ms": _elapsed_ms(accepted_at, started_at),
        "run_ms": _elapsed_ms(started_at, finished_at),
        # What its start recorded the command ran (``runner.exec.started``).
        "summary": summary,
    }


def _optional_timestamp(value: object) -> datetime | None:
    if type(value) is not str:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def _elapsed_ms(start: datetime | None, end: datetime | None) -> int | None:
    if start is None or end is None:
        return None
    return max(round((end - start).total_seconds() * 1000), 0)


def runner_inspection_record(record: EventRecord) -> EventRecord:
    """A ``runner.exec`` record cut to what a tool call's command row shows."""

    event = record.event
    payload = {
        key: event.payload[key]
        for key in (
            "tool_call_id",
            "model_step_id",
            "model_attempt_id",
            "tool_round_id",
            "execution_id",
            "adapter",
            "duration_ms",
        )
        if key in event.payload
    }
    if event.type is EventType.RUNNER_EXEC_STARTED:
        summary = stored_command_summary(event.payload.get("command"))
        if summary is not None:
            payload["command"] = {"summary": summary}
    backend = event.payload.get("runner_command")
    if type(backend) is dict:
        payload["runner_command"] = {
            key: backend[key]
            for key in ("id", "accepted_at", "started_at", "finished_at")
            if key in backend
        }
    return EventRecord(
        sequence=record.sequence,
        event=event.model_copy(update={"payload": payload}),
    )


_ToolCallKey = tuple[str | None, str | None, str | None, str, str | None]


def _tool_call_key(record: EventRecord, call_id: str) -> _ToolCallKey:
    """Return an exact round/call join key, isolating malformed evidence."""

    if record.event.payload.get(_TOOL_INSPECTION_IDENTITY_CONFLICT_KEY) is True:
        return None, None, None, call_id, record.event.id
    identity = _tool_event_identity(record)
    if identity is None:
        return None, None, None, call_id, record.event.id
    return (
        identity.model_step_id,
        identity.model_attempt_id,
        identity.tool_round_id,
        call_id,
        None,
    )


def _contradictory_tool_call_keys(
    call_keys: set[_ToolCallKey],
) -> set[_ToolCallKey]:
    """Return rows whose execution-unit identity cannot be true simultaneously."""

    parents_by_round_id: dict[str, set[tuple[str, str]]] = {}
    rounds_by_attempt_id: dict[str, set[tuple[str, str]]] = {}
    conflicts = {call_key for call_key in call_keys if call_key[4] is not None}
    for model_step_id, model_attempt_id, round_id, _, invalid_event_id in call_keys:
        if (
            invalid_event_id is not None
            or model_step_id is None
            or model_attempt_id is None
            or round_id is None
        ):
            continue
        parents_by_round_id.setdefault(round_id, set()).add((model_step_id, model_attempt_id))
        rounds_by_attempt_id.setdefault(model_attempt_id, set()).add((model_step_id, round_id))

    conflicting_round_ids = {
        round_id for round_id, parents in parents_by_round_id.items() if len(parents) != 1
    }
    conflicting_attempt_ids = {
        model_attempt_id
        for model_attempt_id, step_rounds in rounds_by_attempt_id.items()
        if len(step_rounds) != 1
    }
    conflicts.update(
        call_key
        for call_key in call_keys
        if call_key[2] in conflicting_round_ids or call_key[1] in conflicting_attempt_ids
    )
    return conflicts


def _tool_event_identity(record: EventRecord) -> ToolRoundIdentity | None:
    payload = record.event.payload
    try:
        return ToolRoundIdentity.model_validate(
            {
                "model_step_id": payload.get("model_step_id"),
                "model_attempt_id": payload.get("model_attempt_id"),
                "tool_round_id": payload.get("tool_round_id"),
            }
        )
    except (TypeError, ValueError):
        return None


def _tool_event_call_id(record: EventRecord) -> str | None:
    call_id = record.event.payload.get("tool_call_id")
    if type(call_id) is str:
        return call_id
    approval = _tool_approval_payload(record)
    if approval is None:
        return None
    nested_call_id = approval.get("tool_call_id")
    return nested_call_id if type(nested_call_id) is str else None


def _tool_approval_payload(record: EventRecord | None) -> dict[str, Any] | None:
    if record is None:
        return None
    approval = record.event.payload.get("approval")
    return approval if type(approval) is dict else None


def _tool_approval_identity_matches_event(record: EventRecord) -> bool:
    """Validate the duplicated approval identity before bounded projection."""

    approval = _tool_approval_payload(record)
    if approval is None:
        return False
    identity_keys = (
        "approval_id",
        "tool_call_id",
        "model_step_id",
        "model_attempt_id",
        "tool_round_id",
    )
    for key in identity_keys:
        event_value = record.event.payload.get(key)
        approval_value = approval.get(key)
        if (
            type(event_value) is not str
            or type(approval_value) is not str
            or event_value != approval_value
        ):
            return False
    return True


def _approval_denial_completes_expiry(
    prior_decision: EventRecord,
    denial: EventRecord,
) -> bool:
    """Recognize the runtime's expected expiry marker followed by denial."""

    approval_id = prior_decision.event.payload.get("approval_id")
    return (
        prior_decision.event.type == EventType.TOOL_CALL_APPROVAL_EXPIRED
        and denial.event.type == EventType.TOOL_CALL_APPROVAL_DENIED
        and denial.event.payload.get("expired") is True
        and type(approval_id) is str
        and denial.event.payload.get("approval_id") == approval_id
    )


def _is_ambiguous_approval_block_candidate(record: EventRecord) -> bool:
    """Return whether a block claims to close an ambiguous approval."""

    payload = record.event.payload
    return record.event.type is EventType.TOOL_CALL_BLOCKED and (
        "requested_decision" in payload
        or payload.get("blocked_by") == "policy_evaluation_ambiguous"
        or payload.get("decision") == "ambiguous"
    )


def _is_ambiguous_approval_block(record: EventRecord) -> bool:
    """Recognize the runtime's exact non-authorizing approval resolution."""

    payload = record.event.payload
    return (
        record.event.type is EventType.TOOL_CALL_BLOCKED
        and payload.get("decision") == "ambiguous"
        and payload.get("blocked_by") == "policy_evaluation_ambiguous"
        and payload.get("requested_decision") == "approve"
    )


def _tool_status(
    started: EventRecord | None,
    terminal: EventRecord | None,
    approval_state: str,
    *,
    approval_outcome: str | None,
    awaiting_approval: bool,
    awaiting_input: bool,
) -> str:
    if terminal is None:
        if started is None and awaiting_input:
            return "awaiting_input"
        if started is None and approval_outcome in {"denied", "expired"}:
            return approval_outcome
        if started is None and approval_state in {"denied", "expired"}:
            return approval_state
        if started is None and (awaiting_approval or approval_state == "requested"):
            return "approval_pending"
        return "running"
    if terminal.event.type == EventType.TOOL_CALL_COMPLETED:
        return "success"
    if terminal.event.type == EventType.TOOL_CALL_BLOCKED:
        return "held" if tool_call_held(terminal.event.payload) else "blocked"
    return "error"


def _duration_ms(
    started: EventRecord | None,
    terminal: EventRecord | None,
) -> int | None:
    if started is None or terminal is None:
        return None
    return _elapsed_ms(started.event.timestamp, terminal.event.timestamp)


def bounded_json_summary(value: object, *, max_bytes: int) -> str:
    safe = redact_inspection_value(value)
    rendered = json.dumps(safe, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return truncate_utf8(rendered, max_bytes=max_bytes)


def truncate_utf8(value: str, *, max_bytes: int) -> str:
    encoded = value.encode("utf-8")
    if len(encoded) <= max_bytes:
        return value
    if max_bytes <= 0:
        return ""
    marker = "…"
    if max_bytes < len(marker.encode("utf-8")):
        return "." * max_bytes
    retained = encoded[: max_bytes - len(marker.encode("utf-8"))]
    while retained:
        try:
            return retained.decode("utf-8") + marker
        except UnicodeDecodeError:
            retained = retained[:-1]
    return marker


async def collect_inspection_records(
    reader: EventReader,
    session_id: str,
    *,
    event_types: tuple[EventType, ...] | None = None,
    project_record: Callable[[EventRecord], EventRecord] | None = None,
    after_sequence: int | None = None,
    before_sequence: int | None = None,
    interaction_id: str | None = None,
) -> list[EventRecord]:
    records: list[EventRecord] = []
    retained_bytes = 0
    cursor = 0 if after_sequence is None else after_sequence
    while True:
        page = await reader.query_events(
            EventQuery(
                session_id=session_id,
                interaction_id=interaction_id,
                event_types=() if event_types is None else event_types,
                after_sequence=cursor,
                before_sequence=before_sequence,
                limit=_EVENT_QUERY_PAGE_SIZE,
                order_by=EventOrder.SEQUENCE_ASC,
            )
        )
        if not page:
            return records
        for record in page:
            retained_record = record if project_record is None else project_record(record)
            retained_bytes += compact_json_utf8_size(retained_record.event.model_dump(mode="json"))
            if retained_bytes > _MAX_COLLECTED_EVENT_BYTES:
                raise InspectionTooLarge(
                    "Session inspection exceeds the 64 MiB retained-event safety limit."
                    " Narrow the event window with --after-sequence or --before-sequence."
                )
            records.append(retained_record)
            if len(records) > _MAX_COLLECTED_EVENT_RECORDS:
                raise InspectionTooLarge(
                    "Session inspection exceeds the "
                    f"{_MAX_COLLECTED_EVENT_RECORDS}-event safety limit. Narrow the event "
                    "window with --after-sequence or --before-sequence."
                )
        cursor = page[-1].sequence
        if len(page) < _EVENT_QUERY_PAGE_SIZE:
            return records


_COST_KEY = "_cayu_cost"


def usage_inspection_record(record: EventRecord, pricer: CallPricer | None = None) -> EventRecord:
    event = record.event
    payload: dict[str, Any] = {}
    cost = None if pricer is None or event.type not in PRICED_EVENT_TYPES else pricer.observe(event)
    if cost is not None:
        payload[_COST_KEY] = {
            "cost": decimal_text(cost.amount) if cost.priced else None,
            "cost_currency": cost.currency,
            "cost_state": "priced" if cost.priced else "unpriced",
        }
    if event.type == EventType.MODEL_STARTED:
        for key in ("model_attempt_id", REQUEST_CONTROLS_PAYLOAD_KEY):
            if key in event.payload:
                payload[key] = event.payload[key]
    if event.type == EventType.MODEL_COMPLETED:
        transcript_cursor = event.payload.get("transcript_cursor")
        if transcript_cursor is not None:
            payload["transcript_cursor"] = transcript_cursor
        for key in (
            "model_attempt_id",
            ECHOED_REQUEST_CONTROLS_KEY,
            REQUEST_CONTROLS_MISMATCH_KEY,
        ):
            if key in event.payload:
                payload[key] = event.payload[key]
        completion = event.payload.get("completion")
        if type(completion) is dict:
            payload["completion"] = {
                key: completion[key]
                for key in ("finish_reason", "raw_finish_reason")
                if key in completion
            }
        try:
            metrics = summary_usage_metrics_from_event_payload(event.payload)
        except (TypeError, ValueError):
            payload["usage_metrics"] = {"_invalid": True}
        else:
            if metrics is not None:
                payload["usage_metrics"] = metrics.model_dump(mode="json")
    elif event.type == EventType.BUDGET_RESERVED:
        for key in ("reservation_id", "currency", "requested"):
            if key in event.payload:
                payload[key] = event.payload[key]
    elif event.type == EventType.BUDGET_RECONCILED:
        for key in ("reservation_id", "reserved_amount", "actual_amount"):
            if key in event.payload:
                payload[key] = event.payload[key]
        pricing = event.payload.get("pricing")
        if pricing is None:
            payload[_USAGE_INSPECTION_PRICING_STATE_KEY] = "unpriced"
        elif is_complete_budget_reconciliation_pricing(pricing):
            payload[_USAGE_INSPECTION_PRICING_STATE_KEY] = "priced"
        else:
            payload[_USAGE_INSPECTION_PRICING_STATE_KEY] = "unknown"
    elif event.type == EventType.BUDGET_RESERVATION_RELEASED:
        if "reservation_id" in event.payload:
            payload["reservation_id"] = event.payload["reservation_id"]
    return EventRecord(
        sequence=record.sequence,
        event=event.model_copy(update={"payload": payload}),
    )


def tool_inspection_record(
    record: EventRecord, disclosure: ArgumentDisclosure = LOCAL_DISCLOSURE
) -> EventRecord:
    event = record.event
    payload: dict[str, Any] = {}
    for key in (
        "tool_call_id",
        "model_step_id",
        "model_attempt_id",
        "tool_round_id",
        "approval_id",
        "input_id",
        "approval_required",
        "registration_state",
    ):
        if key in event.payload:
            payload[key] = event.payload[key]
    if event.type == EventType.TOOL_CALL_STARTED:
        state, summary = _tool_argument_inspection_projection(
            event.payload, disclosure, pre_execution=True
        )
        payload["_arguments_state"] = state
        payload["_argument_summary"] = summary
    if event.type == EventType.TOOL_CALL_APPROVAL_REQUESTED:
        approval = _tool_approval_payload(record)
        if approval is not None:
            if not _tool_approval_identity_matches_event(record):
                payload[_TOOL_INSPECTION_IDENTITY_CONFLICT_KEY] = True
            compact_approval = {
                key: approval[key]
                for key in ("approval_id", "tool_call_id", "tool_name")
                if key in approval
            }
            state, summary = _tool_argument_inspection_projection(
                approval, disclosure, pre_execution=True
            )
            compact_approval["_arguments_state"] = state
            compact_approval["_argument_summary"] = summary
            nested_calls = approval.get("tool_calls")
            if type(nested_calls) is list:
                compact_approval["tool_calls"] = [
                    {
                        key: item[key]
                        for key in (
                            "tool_call_id",
                            "tool_name",
                            "policy_decision",
                            "policy_evidence",
                        )
                        if key in item
                    }
                    | _tool_argument_inspection_fields(item, disclosure)
                    for item in nested_calls
                    if type(item) is dict
                ]
            payload["approval"] = compact_approval
    if event.type == EventType.SESSION_AWAITING_USER_INPUT:
        payload["question"] = truncate_utf8(str(event.payload.get("question", "")), max_bytes=512)
        options = event.payload.get("options")
        if type(options) is list:
            payload["options"] = [
                truncate_utf8(str(option), max_bytes=256) for option in options[:100]
            ]
        nested_calls = event.payload.get("tool_calls")
        if type(nested_calls) is list:
            payload["tool_calls"] = [
                {
                    key: item[key]
                    for key in ("tool_call_id", "tool_name", "policy_decision")
                    if key in item
                }
                | _tool_argument_inspection_fields(item, disclosure)
                for item in nested_calls
                if type(item) is dict
            ]
    if (
        event.type == EventType.TOOL_CALL_APPROVAL_DENIED
        and type(event.payload.get("expired")) is bool
    ):
        payload["expired"] = event.payload["expired"]
    if event.type == EventType.TOOL_CALL_BLOCKED:
        for key in ("decision", "blocked_by", "requested_decision"):
            if key in event.payload:
                payload[key] = event.payload[key]
    if event.type in _TOOL_TERMINAL_TYPES:
        if "arguments_state" in event.payload or "arguments" in event.payload:
            state, summary = _tool_argument_inspection_projection(
                event.payload, disclosure, pre_execution=False
            )
            payload["_arguments_state"] = state
            payload["_argument_summary"] = summary
        result = event.payload.get("result")
        result = result if type(result) is dict else {}
        content = result.get("content")
        structured = result.get("structured")
        artifacts = result.get("artifacts")
        payload["_inspection_result"] = {
            "rendered_content_bytes": (len(content.encode("utf-8")) if type(content) is str else 0),
            "structured_result_bytes": (
                compact_json_utf8_size(structured) if type(structured) is dict else 0
            ),
            "artifact_bytes": (compact_json_utf8_size(artifacts) if type(artifacts) is list else 0),
            "returned": (
                _optional_nonnegative_int(structured.get("returned"))
                if type(structured) is dict
                else None
            ),
            "truncated": (
                structured.get("truncated")
                if type(structured) is dict and type(structured.get("truncated")) is bool
                else None
            ),
        }
    return EventRecord(
        sequence=record.sequence,
        event=event.model_copy(update={"payload": payload}),
    )


def _optional_string(value: object) -> str | None:
    return value if type(value) is str else None


def _finish_reasons(completion: object) -> dict[str, str | None]:
    """Why one model call ended: the normalized reason and the provider's own value."""

    fields = cast("dict[str, object]", completion) if type(completion) is dict else {}
    return {
        "finish_reason": _optional_string(fields.get("finish_reason")),
        "raw_finish_reason": _optional_string(fields.get("raw_finish_reason")),
    }


def _optional_nonnegative_int(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


_SENSITIVE_KEYS = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "auth",
        "aws_secret_access_key",
        "aws_access_key_id",
        "auth_token",
        "authorization",
        "cookie",
        "credential",
        "credentials",
        "encrypted_content",
        "password",
        "private_key",
        "provider_state",
        "refresh_token",
        "secret",
        "secret_key",
        "session_token",
        "signature",
        "signing_key",
        "token",
        "id_token",
    }
)


_SECRET_ASSIGNMENT_PATTERN = re.compile(
    r"(?i)\b(api[-_ ]?key|auth(?:orization)?|access[-_ ]?token|refresh[-_ ]?token|"
    r"password|secret|credential)\b(\s*[:=]\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|\[REDACTED\]|[^\s,;]+)"
)


# Stop at the authority boundary. Use the last @ so even an unescaped @ in
# a password cannot leave a suffix visible. The fixed prefix bounds the scan.
_URL_PASSWORD_PATTERN = re.compile(r'(?<=://)([^:/@?#\s"]*+:)[^/?#\s"]+(@)')


# PostgreSQL connection strings can also contain unescaped /, ? or # in
# the password. Keep the broader match specific to those schemes.
_POSTGRES_PASSWORD_PATTERN = re.compile(r"(?i)(postgres(?:ql)?://[^:/\s]+:)([^@\s]+)(@)")


_PEM_BOUNDARY = re.compile(r"-----(BEGIN|END) [^-\r\n]*PRIVATE KEY-----")


@dataclass
class _PrivateKeyMask:
    """Carry a PEM block across consecutive output lines in one list."""

    inside: bool = False

    def mask(self, text: str) -> str:
        if not self.inside and "-----BEGIN " not in text:
            return text
        pieces: list[str] = []
        start = 0
        for boundary in _PEM_BOUNDARY.finditer(text):
            if boundary[1] == "BEGIN" and not self.inside:
                pieces.append(text[start : boundary.start()])
                self.inside = True
            elif boundary[1] == "END" and self.inside:
                pieces.append("[REDACTED PRIVATE KEY]")
                start = boundary.end()
                self.inside = False
        pieces.append("[REDACTED PRIVATE KEY]" if self.inside else text[start:])
        return "".join(pieces)


def _mask_inspection_text(value: str, pem: _PrivateKeyMask) -> str:
    redacted = pem.mask(value)
    # Mask both words of an Authorization value before matching assignments.
    redacted = mask_credential_shapes(redacted, "[REDACTED]")
    redacted = _SECRET_ASSIGNMENT_PATTERN.sub(
        lambda match: f"{match.group(1)}{match.group(2)}[REDACTED]",
        redacted,
    )
    redacted = _URL_PASSWORD_PATTERN.sub(r"\1***\2", redacted)
    return _POSTGRES_PASSWORD_PATTERN.sub(r"\1***\3", redacted)


def redact_inspection_value(value: Any, *, key: str | None = None) -> Any:
    return _inspect_value(value, _PrivateKeyMask(), key=key)


def _inspect_value(value: Any, pem: _PrivateKeyMask, *, key: str | None = None) -> Any:
    normalized_key = "" if key is None else _normalize_sensitive_key(key)
    # Context pressure reports numeric ratios whose names also end in _token.
    if normalized_key in {
        "chars_per_token",
        "json_chars_per_token",
        "binary_bytes_per_token",
    } and type(value) in (int, float):
        return value
    if key is not None and (
        normalized_key in _SENSITIVE_KEYS
        or normalized_key.endswith(
            ("_api_key", "_password", "_secret", "_credential", "_token", "_authorization")
        )
    ):
        return "[REDACTED]"
    if isinstance(value, dict):
        provider_state = value.get("type") == "provider_state"
        items = [
            (
                _mask_inspection_text(item_key, _PrivateKeyMask())
                if isinstance(item_key, str)
                else item_key,
                "[REDACTED]"
                if provider_state and _normalize_sensitive_key(str(item_key)) == "state"
                else redact_inspection_value(item, key=str(item_key)),
            )
            for item_key, item in value.items()
        ]
        result = dict(items)
        if len(result) != len(items):
            return collision_safe_json_object(items, preserve_input_order=True)
        return result
    if isinstance(value, list | tuple):
        # Only strings in the same list share a PEM boundary. An incomplete
        # line in one output must not hide a sibling field or a later record.
        lines = _PrivateKeyMask()
        return [_inspect_value(item, lines) for item in value]
    if isinstance(value, str):
        # A tool can return the same answer as both a structured value and JSON
        # text. Apply the same key rules to both, including escaped JSON keys.
        if value.lstrip().startswith(("{", "[")):
            try:
                parsed = json.loads(
                    value,
                    object_pairs_hook=partial(
                        durable_json_object_from_pairs, field_name="inspection"
                    ),
                )
            except json.JSONDecodeError:
                pass  # Ordinary prose, or a partial preview, still gets text redaction.
            except (RecursionError, ValueError):
                return "[REDACTED]"
            else:
                try:
                    safe = redact_inspection_value(parsed)
                    if safe != parsed:
                        # Keep Unicode literal. Each enclosing JSON string otherwise
                        # doubles the backslashes added by ASCII escaping.
                        value = json.dumps(
                            safe, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                        )
                        value = value.encode("utf-8", "backslashreplace").decode("utf-8")
                    # The fields are already masked. A regex over the serialized
                    # document can swallow the quotes between adjacent fields.
                    return value
                except (RecursionError, ValueError):
                    return "[REDACTED]"
        return _mask_inspection_text(value, pem)
    return value


def _normalize_sensitive_key(key: str) -> str:
    separated = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", key)
    separated = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", separated)
    return re.sub(r"[^a-z0-9]+", "_", separated.casefold()).strip("_")


_PRE_EXECUTION_ARGUMENT_KEYS = ("arguments", "effective_arguments", "approved_arguments")


def _tool_argument_inspection_projection(
    value: Any,
    disclosure: ArgumentDisclosure = LOCAL_DISCLOSURE,
    *,
    pre_execution: bool = False,
) -> tuple[str | None, str]:
    if type(value) is not dict:
        return "unavailable", "[unavailable]"
    state = value.get("arguments_state")
    if (
        pre_execution
        and disclosure.quarantine_pre_execution
        and (state == "quarantined" or any(key in value for key in _PRE_EXECUTION_ARGUMENT_KEYS))
    ):
        return "quarantined", "[quarantined]"
    if state == "quarantined":
        return state, "[quarantined]"
    if state == "unavailable":
        return state, "[unavailable]"
    arguments = value.get("arguments")
    if state == "finalized":
        if type(arguments) is dict:
            return state, _bounded_argument_summary(arguments, disclosure)
        return "unavailable", "[unavailable]"
    if state is not None:
        return "unavailable", "[unavailable]"
    if type(arguments) is dict:
        return None, _bounded_argument_summary(arguments, disclosure)
    return "unavailable", "[unavailable]"


def _tool_argument_inspection_fields(
    value: Any, disclosure: ArgumentDisclosure = LOCAL_DISCLOSURE
) -> dict[str, str | None]:
    state, summary = _tool_argument_inspection_projection(value, disclosure, pre_execution=True)
    return {
        "_arguments_state": state,
        "_argument_summary": summary,
    }


def _bounded_argument_summary(value: Any, disclosure: ArgumentDisclosure = LOCAL_DISCLOSURE) -> str:
    """Render a bounded tool-argument summary after structural redaction."""
    if disclosure.redact is not None:
        value = disclosure.redact(value)
    return bounded_json_summary(redact_inspection_value(value), max_bytes=256)


def _call_cost(value: object) -> dict[str, str | None]:
    if not isinstance(value, dict):
        return dict.fromkeys(("cost", "cost_currency", "cost_state"))
    cost = cast("dict[str, Any]", value)
    return {key: cost.get(key) for key in ("cost", "cost_currency", "cost_state")}


def _cost_totals(records: list[EventRecord], pricer: CallPricer) -> tuple[dict[str, str], int]:
    """Estimated cost per currency over every priced event, and the model calls left unpriced.

    The total covers model calls, auxiliary attempts and unclaimed hosted tool calls, as
    `estimate_session_cost` does; the unpriced count covers model calls, auxiliary attempts
    and unclaimed hosted calls left unpriced, so a partial total never looks complete.
    """

    totals: dict[str, Decimal] = {}
    unpriced = 0
    for record in records:
        cost = record.event.payload.get(_COST_KEY)
        if not isinstance(cost, dict):
            continue
        if cost.get("cost_state") == "priced":
            currency = str(cost["cost_currency"])
            totals[currency] = totals.get(currency, Decimal(0)) + Decimal(str(cost["cost"]))
        elif record.event.type in {
            EventType.MODEL_COMPLETED,
            EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED,
        }:
            unpriced += 1
    for cost in pricer.unclaimed():
        add_cost(totals, cost)
        unpriced += not cost.priced
    return currency_totals_text(totals), unpriced


async def inspect_model_calls(
    reader: EventReader,
    session_id: str,
    window: InspectionWindow,
    *,
    offset: int,
    limit: int,
    pricing: PriceBook | None = None,
) -> dict[str, Any]:
    """Per-model-call usage, ledger reservations no call claims, and aggregate counters.

    `calls` and `unmatched_ledger` are pages of the same `offset` and `limit`. The aggregate
    usage is an `AggregateUsageMetrics` instance under `aggregate["usage"]`. With
    ``pricing``, every call is priced on its own date and the aggregate sums the priced
    calls per currency (`estimated_cost`) and counts the rest (`unpriced_calls`); without
    it the cost fields are `None`.
    """

    pricer = None if pricing is None else CallPricer(pricing)
    records = await collect_inspection_records(
        reader,
        session_id,
        event_types=USAGE_INSPECTION_EVENT_TYPES,
        project_record=lambda record: usage_inspection_record(record, pricer),
        after_sequence=window.after_sequence,
        before_sequence=window.before_sequence,
        interaction_id=window.interaction_id,
    )
    usage_events = [
        record.event
        for record in records
        if record.event.type in {EventType.MODEL_COMPLETED, EventType.TOOL_CALL_STARTED}
    ]
    aggregate = session_usage_summary(session_id, usage_events)
    calls, unmatched_ledger = model_call_usage(records)
    estimated_cost, unpriced_calls = ({}, 0) if pricer is None else _cost_totals(records, pricer)
    page = calls[offset : offset + limit]
    await _add_first_output(reader, session_id, page)
    ledger_page = unmatched_ledger[offset : offset + limit]
    next_offset = offset + len(page)
    ledger_next_offset = offset + len(ledger_page)
    has_more = next_offset < len(calls)
    ledger_has_more = ledger_next_offset < len(unmatched_ledger)
    return {
        "calls": page,
        "offset": offset,
        "next_offset": next_offset if has_more else None,
        "has_more": has_more,
        "total_calls": len(calls),
        "unmatched_ledger": ledger_page,
        "unmatched_ledger_total": len(unmatched_ledger),
        "unmatched_ledger_next_offset": ledger_next_offset if ledger_has_more else None,
        "unmatched_ledger_has_more": ledger_has_more,
        "aggregate": {
            "model_calls": aggregate.model_steps,
            "model_calls_with_usage": count_model_steps_with_usage(usage_events),
            "tool_calls": aggregate.tool_calls,
            "usage": aggregate.usage,
            "estimated_cost": None if pricing is None else estimated_cost,
            "unpriced_calls": None if pricing is None else unpriced_calls,
        },
        "price_book": None
        if pricing is None
        else {"version": pricing.price_book_version, "generated_at": pricing.generated_at},
    }


async def inspect_tool_calls(
    reader: EventReader,
    session_id: str,
    window: InspectionWindow,
    *,
    offset: int,
    limit: int,
    disclosure: ArgumentDisclosure = LOCAL_DISCLOSURE,
) -> dict[str, Any]:
    """Paired tool calls without result bodies, as one page of `offset` and `limit`."""

    records = await collect_inspection_records(
        reader,
        session_id,
        event_types=TOOL_INSPECTION_EVENT_TYPES,
        project_record=lambda record: tool_inspection_record(record, disclosure),
        after_sequence=window.after_sequence,
        before_sequence=window.before_sequence,
        interaction_id=window.interaction_id,
    )
    runner_records = await collect_inspection_records(
        reader,
        session_id,
        event_types=RUNNER_INSPECTION_EVENT_TYPES,
        project_record=runner_inspection_record,
        after_sequence=window.after_sequence,
        before_sequence=window.before_sequence,
        interaction_id=window.interaction_id,
    )
    calls = tool_call_rows(records, runner_records)
    page = calls[offset : offset + limit]
    next_offset = offset + len(page)
    has_more = next_offset < len(calls)
    return {
        "calls": page,
        "offset": offset,
        "next_offset": next_offset if has_more else None,
        "has_more": has_more,
        "total_calls": len(calls),
    }
