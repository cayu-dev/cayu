from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from bisect import bisect_right, insort
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import MAX_PREC, Decimal, DecimalException, Inexact, localcontext
from hashlib import sha256
from heapq import nsmallest
from itertools import chain
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

from cayu._clock import utc_clock, utc_duration_cutoff
from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    MIN_DURABLE_JSON_INTEGER,
    canonical_durable_json_bytes,
    copy_durable_json_object,
    require_durable_nonblank,
    require_execution_unit_id,
    revalidate_model_input,
)
from cayu._validation import (
    require_durable_clean_nonblank as require_clean_nonblank,
)
from cayu.budgets._managed_amounts import (
    ManagedAmount,
    ManagedAmountAnswer,
    holding_answer,
    kept_answers,
)
from cayu.budgets._pending_charges import (
    WITHOUT_AMOUNT,
    ChargeOutcome,
    KeptCharge,
    PendingCharge,
    correction,
    kept_correction,
)
from cayu.budgets._price_book_identity import price_book_for_identity
from cayu.budgets.amounts import StoredSetAmount
from cayu.budgets.billing import (
    UNRESOLVED_BILLING_IDENTITY,
    BillingIdentity,
    BillingIdentityState,
    PricingContext,
    ResolvedBillingIdentity,
    billing_identity_value,
    completed_billing_identity,
    copy_billing_identity,
)
from cayu.budgets.pricing import (
    _CALLS_PER_THOUSAND,
    CostLineItem,
    ModelPrice,
    PriceBook,
    Provenance,
    SessionCostSummary,
    SessionCostTotals,
    _normalize_provider,
    _resolve_price_book,
    _ResolvedPrice,
    default_price_book,
    estimate_session_cost,
    resolve_price_book,
    session_cost_totals,
)
from cayu.budgets.request_charges import (
    pending_request_charge,
    reported_amount,
    request_charge_from_payload,
)
from cayu.budgets.usage import ModelCompletionPurpose
from cayu.events import (
    Event,
    EventType,
    copy_event,
    event_with_runtime_envelope_authority,
    event_with_runtime_generated_id,
    event_with_runtime_payload_authority,
)
from cayu.execution_units import (
    BudgetLimitIdentity,
    ModelAttemptIdentity,
    copy_model_attempt_identity,
)
from cayu.runtime._cost_accounting import CostAccountingSnapshot

BudgetScope = Literal["app", "agent", "causal", "session", "run"]
if TYPE_CHECKING:
    from cayu.budgets._batch import BudgetBatchMember, BudgetBatchResult
    from cayu.budgets.request_charge_reads import (
        LateChargeQuery,
        LateChargeRow,
        LateChargeRows,
        LateRequestChargeCursor,
        LateRequestChargePage,
        RequestChargeSettlement,
    )
    from cayu.budgets.reservation_reads import (
        BudgetKeyTotal,
        BudgetReservationCursor,
        BudgetReservationPage,
        ReservationListQuery,
        ReservationRows,
    )
BudgetWindowKind = Literal["all_time", "rolling", "calendar"]
BudgetCalendarPeriod = Literal["day", "week", "month"]
BudgetAction = Literal["interrupt", "notify"]
BudgetReservationStatus = Literal["active", "reconciled", "released"]
BudgetSettlementKind = Literal["completed", "conservative", "released"]
_TOKENS_PER_MILLION = Decimal("1000000")
_MICROSECONDS_PER_SECOND = 1_000_000
_UNIX_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
DEFAULT_RESERVATION_TTL_SECONDS = 3600
MODEL_COMPLETION_BUDGET_SETTLEMENTS_KEY = "budget_settlements"
PUBLICATION_FALLBACK_BUDGET_REASON = (
    "model completion settlement evidence was not publishable; charged reserved amount"
)
_ALL_TIME_WINDOW = "all_time"
_ROLLING_PREFIX = "rolling:"
_ROLLING_SUFFIX = "s"
_CALENDAR_PREFIX = "calendar:"
_BUDGET_LEDGER_IDENTITY_STATE_ATTRIBUTE = "_cayu_runtime_budget_reservation_identity_state_v1"
_BUDGET_LEDGER_IDENTITY_STATE_INIT_LOCK = Lock()

_BUDGET_INSPECTION_EVENT_TYPES = frozenset(
    {
        EventType.BUDGET_CHECKED,
        EventType.BUDGET_LIMIT_REACHED,
        EventType.BUDGET_RESERVED,
        EventType.BUDGET_RECONCILED,
        EventType.BUDGET_RESERVATION_FAILED,
        EventType.BUDGET_RESERVATION_RELEASED,
    }
)
_MODEL_ATTEMPT_TERMINAL_EVENT_TYPES = frozenset(
    {
        EventType.MODEL_COMPLETED,
        EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED,
        EventType.MODEL_ERROR,
    }
)
_BUDGET_RECONCILIATION_PRICING_KEYS = frozenset(
    {
        "provider_name",
        "model",
        "match",
        "provenance",
        "effective_from",
        "effective_through",
        "tier_max_input_tokens",
    }
)
_BUDGET_INSPECTION_PRICING_STATE_KEY = "_cayu_pricing_state"
_BUDGET_INSPECTION_COMPLETED_SETTLEMENT_IDS_KEY = (
    "_cayu_completed_budget_settlement_reservation_ids"
)


class BudgetReservationIdentityConflict(RuntimeError):
    """A reservation identity was already linked to another durable event."""


class BudgetBindingRegistrationConflict(RuntimeError):
    """A binding id was already registered with different authority."""


class BudgetBindingAllowanceExhausted(RuntimeError):
    """A registered binding has no remaining dispatch allowance."""


class _BudgetLedgerReservationIdentityState:
    """Process-local fallback ownership registry for one ledger instance."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.claims: dict[str, tuple[str, str]] = {}


class _BudgetLedgerBindingRegistrationState:
    """Process-local fallback registry for an in-memory ledger."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.bindings: dict[str, tuple[str, int | None, set[str]]] = {}


def _budget_ledger_reservation_identity_state(
    ledger: BudgetLedger,
) -> _BudgetLedgerReservationIdentityState:
    """Return the runtime-owned fallback registry attached to ``ledger``."""

    with _BUDGET_LEDGER_IDENTITY_STATE_INIT_LOCK:
        attributes = object.__getattribute__(ledger, "__dict__")
        state = attributes.get(_BUDGET_LEDGER_IDENTITY_STATE_ATTRIBUTE)
        if state is None:
            state = _BudgetLedgerReservationIdentityState()
            attributes[_BUDGET_LEDGER_IDENTITY_STATE_ATTRIBUTE] = state
        elif type(state) is not _BudgetLedgerReservationIdentityState:
            raise RuntimeError("Budget ledger reservation identity state is invalid.")
        return state


def _budget_ledger_binding_registration_state(
    ledger: BudgetLedger,
) -> _BudgetLedgerBindingRegistrationState:
    """Return the fallback binding registry attached to ``ledger``."""

    attribute = "_cayu_runtime_budget_binding_registration_state_v1"
    with _BUDGET_LEDGER_IDENTITY_STATE_INIT_LOCK:
        attributes = object.__getattribute__(ledger, "__dict__")
        state = attributes.get(attribute)
        if state is None:
            state = _BudgetLedgerBindingRegistrationState()
            attributes[attribute] = state
        elif type(state) is not _BudgetLedgerBindingRegistrationState:
            raise RuntimeError("Budget ledger binding registration state is invalid.")
        return state


class SessionBudgetInspection(BaseModel):
    """Availability of durable budget and price-ledger evidence."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    event_count: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    reservation_count: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    reconciliation_count: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    pending_reservation_count: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    completed_unsettled_reservation_count: StrictInt = Field(
        ge=0,
        le=MAX_DURABLE_JSON_INTEGER,
    )
    reconciled_reservation_count: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    conservative_reconciliation_count: StrictInt = Field(
        ge=0,
        le=MAX_DURABLE_JSON_INTEGER,
    )
    released_reservation_count: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    cost_state: Literal["unknown", "unpriced", "partial", "mixed_currency", "priced"]
    amount: str | None = None
    currency: str | None = None


def session_budget_inspection(
    events: list[Event],
    *,
    model_attempt_terminal_events: Iterable[Event] | None = None,
) -> SessionBudgetInspection:
    """Project durable budget events into one honest session cost state.

    When bounded model terminal evidence is supplied, every reconciled
    reservation must join to a completion or error carrying the same exact
    model-step and model-attempt identity. Standalone callers that only have a
    budget-event projection may omit that evidence and retain the budget-local
    validation contract.
    """
    budget_events = [event for event in events if event.type in _BUDGET_INSPECTION_EVENT_TYPES]
    invalid_reservation_sequence = _has_out_of_order_reservation_terminal(budget_events)
    terminal_step_ids_by_attempt_id: dict[str, list[str]] = {}
    invalid_terminal_attempt_ids: set[str] = set()
    terminal_events_by_identity: dict[ModelAttemptIdentity, list[Event]] = {}
    if model_attempt_terminal_events is not None:
        for event in model_attempt_terminal_events:
            if event.type not in _MODEL_ATTEMPT_TERMINAL_EVENT_TYPES:
                continue
            model_attempt_id = _inspection_execution_unit_id(
                event.payload.get("model_attempt_id"),
                "model_attempt_id",
            )
            if model_attempt_id is None:
                continue
            identity = _inspection_model_attempt_identity(event.payload)
            if identity is None:
                invalid_terminal_attempt_ids.add(model_attempt_id)
                continue
            terminal_step_ids_by_attempt_id.setdefault(model_attempt_id, []).append(
                identity.model_step_id
            )
            terminal_events_by_identity.setdefault(identity, []).append(event)
    checks = [
        event
        for event in budget_events
        if event.type in {EventType.BUDGET_CHECKED, EventType.BUDGET_LIMIT_REACHED}
    ]
    reservations = [event for event in budget_events if event.type == EventType.BUDGET_RESERVED]
    reconciliations = [
        event for event in budget_events if event.type == EventType.BUDGET_RECONCILED
    ]
    releases = [
        event for event in budget_events if event.type == EventType.BUDGET_RESERVATION_RELEASED
    ]
    failures = [
        event for event in budget_events if event.type == EventType.BUDGET_RESERVATION_FAILED
    ]
    limit_descriptors: dict[str, tuple[str, str | None, str, str, str]] = {}
    contradictory_limit_identity = False
    for event in chain(checks, reservations, failures):
        budget_limit_id = _inspection_budget_limit_id(event.payload.get("budget_limit_id"))
        descriptor = _inspection_budget_limit_descriptor(event.payload)
        if budget_limit_id is None or descriptor is None:
            contradictory_limit_identity = True
            continue
        previous_descriptor = limit_descriptors.setdefault(budget_limit_id, descriptor)
        if previous_descriptor != descriptor:
            contradictory_limit_identity = True

    step_ids_by_attempt_id: dict[str, str] = {}
    failure_keys: set[tuple[str, ModelAttemptIdentity]] = set()
    failed_attempt_identities: set[ModelAttemptIdentity] = set()
    invalid_failure_identity = False
    for event in failures:
        budget_limit_id = _inspection_budget_limit_id(event.payload.get("budget_limit_id"))
        model_attempt_identity = _inspection_model_attempt_identity(event.payload)
        if budget_limit_id is None or model_attempt_identity is None:
            invalid_failure_identity = True
            continue
        failure_key = (budget_limit_id, model_attempt_identity)
        if failure_key in failure_keys:
            invalid_failure_identity = True
        failure_keys.add(failure_key)
        if model_attempt_identity in failed_attempt_identities:
            invalid_failure_identity = True
        failed_attempt_identities.add(model_attempt_identity)
        previous_step_id = step_ids_by_attempt_id.setdefault(
            model_attempt_identity.model_attempt_id,
            model_attempt_identity.model_step_id,
        )
        if previous_step_id != model_attempt_identity.model_step_id:
            invalid_failure_identity = True

    reservation_ids: set[str] = set()
    reservation_ids_by_attempt: dict[ModelAttemptIdentity, set[str]] = {}
    limit_ids_by_reservation: dict[str, str] = {}
    attempt_identities_by_reservation: dict[str, ModelAttemptIdentity] = {}
    reservation_ids_by_limit_attempt: dict[tuple[str, ModelAttemptIdentity], str] = {}
    currencies_by_reservation: dict[str, str] = {}
    invalid_reservation_limit_identity = False
    invalid_reservation_evidence = False
    for event in reservations:
        reservation_id = _inspection_reservation_id(event.payload.get("reservation_id"))
        budget_limit_id = _inspection_budget_limit_id(event.payload.get("budget_limit_id"))
        model_attempt_identity = _inspection_model_attempt_identity(event.payload)
        currency = event.payload.get("currency")
        if reservation_id is None:
            invalid_reservation_evidence = True
            continue
        if reservation_id in reservation_ids:
            invalid_reservation_evidence = True
        reservation_ids.add(reservation_id)
        scope = event.payload.get("scope")
        key = event.payload.get("key")
        window = event.payload.get("window")
        maximum = _inspection_decimal(event.payload.get("maximum"), positive=True)
        action = event.payload.get("action")
        if (
            budget_limit_id is not None
            and model_attempt_identity is not None
            and type(scope) is str
            and (key is None or type(key) is str)
            and type(window) is str
            and maximum is not None
            and type(action) is str
            and action in {"interrupt", "notify"}
            and type(currency) is str
            and bool(currency.strip())
        ):
            previous_limit_id = limit_ids_by_reservation.setdefault(
                reservation_id,
                budget_limit_id,
            )
            if previous_limit_id != budget_limit_id:
                invalid_reservation_evidence = True
            previous_attempt_identity = attempt_identities_by_reservation.setdefault(
                reservation_id,
                model_attempt_identity,
            )
            if previous_attempt_identity != model_attempt_identity:
                invalid_reservation_evidence = True
            previous_step_id = step_ids_by_attempt_id.setdefault(
                model_attempt_identity.model_attempt_id,
                model_attempt_identity.model_step_id,
            )
            if previous_step_id != model_attempt_identity.model_step_id:
                invalid_reservation_evidence = True
            reservation_ids_by_attempt.setdefault(
                model_attempt_identity,
                set(),
            ).add(reservation_id)
            limit_attempt_key = (
                budget_limit_id,
                model_attempt_identity,
            )
            previous_reservation_id = reservation_ids_by_limit_attempt.setdefault(
                limit_attempt_key,
                reservation_id,
            )
            if previous_reservation_id != reservation_id:
                invalid_reservation_evidence = True
        else:
            invalid_reservation_limit_identity = True
        if type(currency) is str:
            currencies_by_reservation[reservation_id] = currency.upper()

    priced_amount_by_reservation: dict[str, Decimal] = {}
    priced_reservation_ids: set[str] = set()
    reconciled_reservation_ids: set[str] = set()
    exactly_reconciled_reservation_ids: set[str] = set()
    conservatively_reconciled_reservation_ids: set[str] = set()
    terminal_count_by_reservation: dict[str, int] = {}
    for event in reconciliations:
        reservation_id = _inspection_reservation_id(event.payload.get("reservation_id"))
        budget_limit_id = _inspection_budget_limit_id(event.payload.get("budget_limit_id"))
        model_attempt_identity = _inspection_model_attempt_identity(event.payload)
        if (
            reservation_id is None
            or budget_limit_id is None
            or model_attempt_identity is None
            or limit_ids_by_reservation.get(reservation_id) != budget_limit_id
            or attempt_identities_by_reservation.get(reservation_id) != model_attempt_identity
        ):
            invalid_reservation_evidence = True
            continue
        settlement_kind = event.payload.get("settlement_kind")
        if settlement_kind == "completed":
            exactly_reconciled_reservation_ids.add(reservation_id)
        elif settlement_kind == "conservative":
            conservatively_reconciled_reservation_ids.add(reservation_id)
        else:
            invalid_reservation_evidence = True
            continue
        reconciled_reservation_ids.add(reservation_id)
        terminal_count_by_reservation[reservation_id] = (
            terminal_count_by_reservation.get(reservation_id, 0) + 1
        )
        amount = event.payload.get("actual_amount")
        pricing_state = _inspection_pricing_state(event.payload)
        parsed_amount = _inspection_decimal(amount)
        if parsed_amount is None:
            invalid_reservation_evidence = True
            continue
        if pricing_state == "unpriced":
            continue
        if pricing_state == "invalid":
            invalid_reservation_evidence = True
            continue
        currency = currencies_by_reservation.get(reservation_id)
        if currency is None:
            invalid_reservation_evidence = True
            continue
        priced_amount_by_reservation[reservation_id] = parsed_amount
        priced_reservation_ids.add(reservation_id)

    released_reservation_ids: set[str] = set()
    for event in releases:
        reservation_id = _inspection_reservation_id(event.payload.get("reservation_id"))
        budget_limit_id = _inspection_budget_limit_id(event.payload.get("budget_limit_id"))
        model_attempt_identity = _inspection_model_attempt_identity(event.payload)
        if (
            reservation_id is None
            or budget_limit_id is None
            or model_attempt_identity is None
            or event.payload.get("settlement_kind") != "released"
            or limit_ids_by_reservation.get(reservation_id) != budget_limit_id
            or attempt_identities_by_reservation.get(reservation_id) != model_attempt_identity
        ):
            invalid_reservation_evidence = True
            continue
        released_reservation_ids.add(reservation_id)
        terminal_count_by_reservation[reservation_id] = (
            terminal_count_by_reservation.get(reservation_id, 0) + 1
        )
    settled_reservation_ids = reconciled_reservation_ids | released_reservation_ids
    completed_reservation_ids: set[str] = set()
    invalid_completion_settlement_evidence = False
    for identity, terminal_events in terminal_events_by_identity.items():
        expected_attempt_reservation_ids = reservation_ids_by_attempt.get(identity, set())
        for event in terminal_events:
            raw_ids = event.payload.get(_BUDGET_INSPECTION_COMPLETED_SETTLEMENT_IDS_KEY)
            if raw_ids is None:
                continue
            if (
                type(raw_ids) is not list
                or any(type(reservation_id) is not str for reservation_id in raw_ids)
                or len(set(raw_ids)) != len(raw_ids)
                or set(raw_ids) != expected_attempt_reservation_ids
                or bool(completed_reservation_ids & set(raw_ids))
            ):
                invalid_completion_settlement_evidence = True
                continue
            completed_reservation_ids.update(raw_ids)
    complete_terminal_coverage = (
        bool(reservation_ids)
        and not invalid_reservation_limit_identity
        and not invalid_reservation_evidence
        and settled_reservation_ids == reservation_ids
        and all(
            terminal_count_by_reservation.get(reservation_id) == 1
            for reservation_id in reservation_ids
        )
    )
    contradictory_attempt_terminal_outcome = any(
        bool(attempt_reservation_ids & reconciled_reservation_ids)
        and bool(attempt_reservation_ids & released_reservation_ids)
        for attempt_reservation_ids in reservation_ids_by_attempt.values()
    )
    contradictory_failure_outcome = bool(
        failure_keys & reservation_ids_by_limit_attempt.keys()
    ) or any(
        bool(reservation_ids_by_attempt.get(attempt_identity, set()) & reconciled_reservation_ids)
        for attempt_identity in failed_attempt_identities
    )
    complete_priced_coverage = (
        complete_terminal_coverage and priced_reservation_ids == reconciled_reservation_ids
    )
    invalid_model_attempt_terminal_join = False
    if model_attempt_terminal_events is not None:
        reconciled_attempt_identities = {
            attempt_identities_by_reservation[reservation_id]
            for reservation_id in reconciled_reservation_ids
            if reservation_id in attempt_identities_by_reservation
        }
        invalid_model_attempt_terminal_join = any(
            identity.model_attempt_id in invalid_terminal_attempt_ids
            or terminal_step_ids_by_attempt_id.get(identity.model_attempt_id)
            != [identity.model_step_id]
            for identity in reconciled_attempt_identities
        )

    check_cost_state: Literal["unknown", "unpriced", "partial", "mixed_currency", "priced"]
    check_cost_state, check_amount, check_currency = (
        _inspection_latest_check_cost(checks) if not reservations else ("unknown", None, None)
    )
    cost_state: Literal["unknown", "unpriced", "partial", "mixed_currency", "priced"]
    amount: str | None = None
    currency: str | None = None
    if (
        contradictory_limit_identity
        or invalid_reservation_sequence
        or invalid_reservation_limit_identity
        or invalid_reservation_evidence
        or invalid_failure_identity
        or invalid_completion_settlement_evidence
        or contradictory_failure_outcome
        or invalid_model_attempt_terminal_join
        or (
            reservations
            and (not complete_terminal_coverage or contradictory_attempt_terminal_outcome)
        )
    ):
        cost_state = "partial"
    elif complete_priced_coverage:
        attempt_costs: list[tuple[Decimal, str]] = []
        mixed_currency = False
        contradictory_attempt_cost = False
        for attempt_reservation_ids in reservation_ids_by_attempt.values():
            attempt_reconciled_ids = attempt_reservation_ids & reconciled_reservation_ids
            attempt_released_ids = attempt_reservation_ids & released_reservation_ids
            currencies = {
                currencies_by_reservation[reservation_id]
                for reservation_id in attempt_reservation_ids
                if reservation_id in currencies_by_reservation
            }
            if len(currencies) != 1:
                mixed_currency = True
                continue
            attempt_currency = next(iter(currencies))
            if attempt_released_ids:
                attempt_costs.append((Decimal("0"), attempt_currency))
                continue
            priced_amounts = {
                priced_amount_by_reservation[reservation_id]
                for reservation_id in attempt_reconciled_ids
            }
            if len(priced_amounts) != 1:
                contradictory_attempt_cost = True
                continue
            attempt_costs.append((next(iter(priced_amounts)), attempt_currency))
        if contradictory_attempt_cost:
            cost_state = "partial"
        elif mixed_currency or len({item_currency for _, item_currency in attempt_costs}) > 1:
            cost_state = "mixed_currency"
        elif attempt_costs:
            total = _inspection_decimal_sum(item_amount for item_amount, _ in attempt_costs)
            if total is None:
                cost_state = "partial"
            else:
                cost_state = "priced"
                amount = str(total)
                currency = attempt_costs[0][1]
        else:
            cost_state = "partial"
    elif not reservations and checks and not (reconciliations or releases or failures):
        cost_state = check_cost_state
        amount = check_amount
        currency = check_currency
    elif not reservation_ids and failures:
        failure_currencies = {
            descriptor[4]
            for event in failures
            if (descriptor := _inspection_budget_limit_descriptor(event.payload)) is not None
        }
        if checks:
            if check_cost_state == "partial":
                cost_state = "partial"
            elif check_cost_state == "mixed_currency":
                cost_state = "mixed_currency"
            elif (
                check_cost_state == "priced"
                and check_currency is not None
                and failure_currencies == {check_currency}
            ):
                cost_state = "priced"
                amount = check_amount
                currency = check_currency
            elif (
                check_cost_state == "priced"
                and check_currency is not None
                and len(failure_currencies | {check_currency}) > 1
            ):
                cost_state = "mixed_currency"
            else:
                cost_state = check_cost_state
                amount = check_amount
                currency = check_currency
        elif len(failure_currencies) == 1:
            cost_state = "priced"
            amount = "0"
            currency = next(iter(failure_currencies))
        elif len(failure_currencies) > 1:
            cost_state = "mixed_currency"
        else:
            cost_state = "partial"
    elif priced_amount_by_reservation:
        cost_state = "partial"
    elif budget_events:
        cost_state = "unpriced"
    else:
        # No ledger evidence is unknown even when observed token counters are zero.
        # A zero-priced reconciliation is represented above as amount="0".
        cost_state = "unknown"

    return SessionBudgetInspection(
        event_count=len(budget_events),
        reservation_count=len(reservations),
        reconciliation_count=len(reconciliations),
        pending_reservation_count=len(
            reservation_ids - settled_reservation_ids - completed_reservation_ids
        ),
        completed_unsettled_reservation_count=len(
            completed_reservation_ids - settled_reservation_ids
        ),
        reconciled_reservation_count=len(exactly_reconciled_reservation_ids),
        conservative_reconciliation_count=len(conservatively_reconciled_reservation_ids),
        released_reservation_count=len(released_reservation_ids),
        cost_state=cost_state,
        amount=amount,
        currency=currency,
    )


def _inspection_latest_check_cost(
    checks: list[Event],
) -> tuple[
    Literal["unknown", "unpriced", "partial", "mixed_currency", "priced"],
    str | None,
    str | None,
]:
    """Return the agreed latest cumulative spend reported by budget checks."""

    if not checks:
        return "unknown", None, None
    latest_checks: dict[str, tuple[Decimal, str, int]] = {}
    invalid_check = False
    for event in checks:
        budget_limit_id = _inspection_budget_limit_id(event.payload.get("budget_limit_id"))
        descriptor = _inspection_budget_limit_descriptor(event.payload)
        actual = _inspection_decimal(event.payload.get("actual"))
        unpriced_steps = event.payload.get("unpriced_model_steps")
        unpriced_auxiliary = event.payload.get("unpriced_auxiliary_attempts", 0)
        cost_summary = event.payload.get("cost_summary")
        if (
            budget_limit_id is None
            or descriptor is None
            or actual is None
            or type(unpriced_steps) is not int
            or unpriced_steps < 0
            or type(unpriced_auxiliary) is not int
            or unpriced_auxiliary < 0
            or type(cost_summary) is not dict
        ):
            invalid_check = True
            continue
        latest_checks[budget_limit_id] = (
            actual,
            descriptor[4],
            unpriced_steps + unpriced_auxiliary,
        )

    if invalid_check:
        return "partial", None, None
    if any(unpriced_steps > 0 for _, _, unpriced_steps in latest_checks.values()):
        state = (
            "unpriced"
            if all(unpriced_steps > 0 for _, _, unpriced_steps in latest_checks.values())
            else "partial"
        )
        return state, None, None
    check_totals = {
        (actual, checked_currency) for actual, checked_currency, _ in latest_checks.values()
    }
    if len({checked_currency for _, checked_currency in check_totals}) > 1:
        return "mixed_currency", None, None
    if len(check_totals) != 1:
        return "partial", None, None
    checked_amount, checked_currency = next(iter(check_totals))
    return "priced", str(checked_amount), checked_currency


def _inspection_decimal(value: Any, *, positive: bool = False) -> Decimal | None:
    if type(value) is not str:
        return None
    try:
        parsed = Decimal(require_clean_nonblank(value, "budget decimal"))
    except (ArithmeticError, ValueError):
        return None
    if not parsed.is_finite() or parsed < 0 or (positive and parsed == 0):
        return None
    return parsed


def _inspection_decimal_sum(values: Iterable[Decimal]) -> Decimal | None:
    """Add inspected amounts without rounding or leaking Decimal failures."""

    try:
        with localcontext() as context:
            # Inspection must never manufacture a confident rounded cost. The
            # default context already traps invalid operations and overflow;
            # additionally reject an otherwise silent precision loss.
            context.traps[Inexact] = True
            total = Decimal("0")
            for value in values:
                total += value
    except DecimalException:
        return None
    return total if total.is_finite() and total >= 0 else None


def _inspection_budget_limit_id(value: Any) -> str | None:
    if type(value) is not str:
        return None
    try:
        return BudgetLimitIdentity(budget_limit_id=value).budget_limit_id
    except ValueError:
        return None


def _inspection_reservation_id(value: Any) -> str | None:
    if type(value) is not str:
        return None
    try:
        return require_clean_nonblank(value, "reservation_id")
    except ValueError:
        return None


def _has_out_of_order_reservation_terminal(events: Iterable[Event]) -> bool:
    """Whether a settlement appears before its matching reservation."""

    seen_reservation_ids: set[str] = set()
    invalid_sequence = False
    for event in events:
        reservation_id = _inspection_reservation_id(event.payload.get("reservation_id"))
        if event.type == EventType.BUDGET_RESERVED:
            if reservation_id is not None:
                seen_reservation_ids.add(reservation_id)
            continue
        if (
            event.type in {EventType.BUDGET_RECONCILED, EventType.BUDGET_RESERVATION_RELEASED}
            and reservation_id is not None
            and reservation_id not in seen_reservation_ids
        ):
            invalid_sequence = True
    return invalid_sequence


def is_complete_budget_reconciliation_pricing(value: Any) -> bool:
    """Whether a reconciliation carries complete runtime-owned pricing evidence."""

    if (
        type(value) is not dict
        or len(value) != len(_BUDGET_RECONCILIATION_PRICING_KEYS)
        or value.keys() != _BUDGET_RECONCILIATION_PRICING_KEYS
    ):
        return False
    try:
        require_clean_nonblank(value.get("provider_name"), "provider_name")
        require_clean_nonblank(value.get("model"), "model")
    except ValueError:
        return False
    match = value.get("match")
    if type(match) is not str or match not in {"exact", "prefix", "resource_mapping"}:
        return False

    provenance = value.get("provenance")
    if type(provenance) is not dict:
        return False
    try:
        Provenance.model_validate(provenance)
    except (TypeError, ValueError):
        return False

    parsed_dates: list[date | None] = []
    for field_name in ("effective_from", "effective_through"):
        raw_date = value.get(field_name)
        if raw_date is None:
            parsed_dates.append(None)
            continue
        if type(raw_date) is not str:
            return False
        try:
            parsed_date = date.fromisoformat(raw_date)
        except ValueError:
            return False
        if parsed_date.isoformat() != raw_date:
            return False
        parsed_dates.append(parsed_date)
    effective_from, effective_through = parsed_dates
    if (
        effective_from is not None
        and effective_through is not None
        and effective_from > effective_through
    ):
        return False

    tier_max_input_tokens = value.get("tier_max_input_tokens")
    return tier_max_input_tokens is None or (
        type(tier_max_input_tokens) is int and 0 < tier_max_input_tokens <= MAX_DURABLE_JSON_INTEGER
    )


def _inspection_pricing_state(
    payload: Mapping[str, Any],
) -> Literal["unpriced", "priced", "invalid"]:
    """Classify raw pricing evidence or the bounded projector's trusted state."""

    projected_state = payload.get(_BUDGET_INSPECTION_PRICING_STATE_KEY)
    if projected_state is not None:
        if (
            "pricing" in payload
            or type(projected_state) is not str
            or projected_state not in {"priced", "invalid"}
        ):
            return "invalid"
        return cast("Literal['priced', 'invalid']", projected_state)

    pricing = payload.get("pricing")
    if pricing is None:
        return "unpriced"
    return "priced" if is_complete_budget_reconciliation_pricing(pricing) else "invalid"


def _inspection_model_attempt_identity(
    payload: Mapping[str, Any],
) -> ModelAttemptIdentity | None:
    try:
        return ModelAttemptIdentity.model_validate(
            {
                "model_step_id": payload.get("model_step_id"),
                "model_attempt_id": payload.get("model_attempt_id"),
            }
        )
    except (TypeError, ValueError):
        return None


def _inspection_execution_unit_id(value: Any, field_name: str) -> str | None:
    try:
        return require_execution_unit_id(value, field_name)
    except (TypeError, ValueError):
        return None


def _inspection_budget_limit_descriptor(
    payload: Mapping[str, Any],
) -> tuple[str, str | None, str, str, str] | None:
    """What one limit's events must agree on. Its amount can change while it is in use."""

    scope = payload.get("scope")
    key = payload.get("key")
    window = payload.get("window")
    maximum = _inspection_decimal(payload.get("maximum"), positive=True)
    action = payload.get("action")
    currency = payload.get("currency")
    if (
        type(scope) is not str
        or scope not in {"app", "agent", "causal", "session", "run"}
        or (key is not None and (type(key) is not str or not key or key.strip() != key))
        or type(window) is not str
        or not window
        or window.strip() != window
        or maximum is None
        or type(action) is not str
        or action not in {"interrupt", "notify"}
        or type(currency) is not str
        or not currency
        or currency.strip() != currency
        or currency != currency.upper()
    ):
        return None
    if scope in {"app", "session", "run"} and key is not None:
        return None
    if scope in {"agent", "causal"} and key is None:
        return None
    try:
        parsed_window = _budget_window_from_string(window)
    except (TypeError, ValueError):
        return None
    if parsed_window.storage_key != window:
        return None
    return scope, key, window, action, currency


def is_budget_inspection_event(event: Event) -> bool:
    """Whether an event contributes to the session budget inspection projection."""
    return event.type in _BUDGET_INSPECTION_EVENT_TYPES


def is_budget_model_attempt_terminal_event(event: Event) -> bool:
    """Whether an event settles one model attempt for budget inspection.

    Automatic-compaction attempts always settle through their ``model.completed``
    accounting record; a paired compaction ``model.error`` is diagnostic only.
    """

    if event.type == EventType.MODEL_COMPLETED:
        return True
    return (
        event.type == EventType.MODEL_ERROR
        and event.payload.get("purpose") != ModelCompletionPurpose.CONTEXT_COMPACTION.value
    )


def project_budget_model_attempt_inspection_event(event: Event) -> Event:
    """Retain only bounded model-attempt identity used by budget inspection."""

    if event.type not in _MODEL_ATTEMPT_TERMINAL_EVENT_TYPES:
        raise ValueError("Budget model-attempt inspection requires a model terminal event.")
    payload: dict[str, Any] = {}
    for field_name in ("model_step_id", "model_attempt_id"):
        value = _inspection_execution_unit_id(event.payload.get(field_name), field_name)
        if value is not None:
            payload[field_name] = value
    if (
        event.type in {EventType.MODEL_COMPLETED, EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED}
        and MODEL_COMPLETION_BUDGET_SETTLEMENTS_KEY in event.payload
    ):
        try:
            settlements = tuple(
                budget_reconciliation_from_payload(raw)
                for raw in event.payload[MODEL_COMPLETION_BUDGET_SETTLEMENTS_KEY]
            )
            identity = _inspection_model_attempt_identity(payload)
            if (
                type(event.payload[MODEL_COMPLETION_BUDGET_SETTLEMENTS_KEY]) is not list
                or identity is None
                or len({item.reservation_id for item in settlements}) != len(settlements)
                or any(
                    item.status != "reconciled"
                    or item.settlement_kind == "released"
                    or item.model_step_id != identity.model_step_id
                    or item.model_attempt_id != identity.model_attempt_id
                    for item in settlements
                )
            ):
                raise ValueError("Invalid model completion budget settlements.")
            payload[_BUDGET_INSPECTION_COMPLETED_SETTLEMENT_IDS_KEY] = [
                item.reservation_id for item in settlements
            ]
        except (TypeError, ValueError):
            payload[_BUDGET_INSPECTION_COMPLETED_SETTLEMENT_IDS_KEY] = False
    return event.model_copy(update={"payload": payload})


def project_budget_inspection_event(event: Event) -> Event:
    """Retain only the durable fields consumed by budget inspection."""
    retained_keys: tuple[str, ...]
    if event.type in {EventType.BUDGET_CHECKED, EventType.BUDGET_LIMIT_REACHED}:
        retained_keys = (
            "budget_limit_id",
            "scope",
            "key",
            "window",
            "currency",
            "maximum",
            "actual",
            "action",
            "unpriced_model_steps",
            "unpriced_auxiliary_attempts",
        )
    elif event.type == EventType.BUDGET_RESERVED:
        retained_keys = (
            "reservation_id",
            "budget_limit_id",
            "model_step_id",
            "model_attempt_id",
            "scope",
            "key",
            "window",
            "currency",
            "maximum",
            "action",
        )
    elif event.type == EventType.BUDGET_RECONCILED:
        retained_keys = (
            "reservation_id",
            "settlement_kind",
            "budget_limit_id",
            "model_step_id",
            "model_attempt_id",
            "actual_amount",
        )
    elif event.type == EventType.BUDGET_RESERVATION_RELEASED:
        retained_keys = (
            "reservation_id",
            "settlement_kind",
            "budget_limit_id",
            "model_step_id",
            "model_attempt_id",
        )
    elif event.type == EventType.BUDGET_RESERVATION_FAILED:
        retained_keys = (
            "budget_limit_id",
            "model_step_id",
            "model_attempt_id",
            "scope",
            "key",
            "window",
            "currency",
            "maximum",
            "action",
        )
    else:
        retained_keys = ()

    payload = {key: event.payload[key] for key in retained_keys if key in event.payload}
    if "execution_profile_fingerprint" in event.payload:
        payload["execution_profile_fingerprint"] = event.payload["execution_profile_fingerprint"]
    if (
        event.type
        in {
            EventType.BUDGET_CHECKED,
            EventType.BUDGET_LIMIT_REACHED,
        }
        and type(event.payload.get("cost_summary")) is dict
    ):
        payload["cost_summary"] = {}
    if event.type == EventType.BUDGET_RECONCILED:
        actual_amount = event.payload.get("actual_amount")
        if type(actual_amount) is not str:
            # Retain a bounded invalid-shape marker instead of caller-controlled data.
            payload["actual_amount"] = False
        pricing = event.payload.get("pricing")
        if is_complete_budget_reconciliation_pricing(pricing):
            payload[_BUDGET_INSPECTION_PRICING_STATE_KEY] = "priced"
        elif pricing is not None:
            # Preserve only the fact that malformed pricing evidence was present.
            payload[_BUDGET_INSPECTION_PRICING_STATE_KEY] = "invalid"
    return event.model_copy(update={"payload": payload})


class BudgetWindow(BaseModel):
    """Time window used when selecting events for budget accounting."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    kind: BudgetWindowKind = "all_time"
    duration_seconds: StrictInt | None = Field(default=None, ge=1, le=MAX_DURABLE_JSON_INTEGER)
    period: BudgetCalendarPeriod | None = None
    timezone: str | None = None

    @classmethod
    def all_time(cls) -> BudgetWindow:
        return cls(kind="all_time")

    @classmethod
    def rolling(cls, *, seconds: int) -> BudgetWindow:
        return cls(kind="rolling", duration_seconds=seconds)

    @classmethod
    def calendar(
        cls,
        *,
        period: BudgetCalendarPeriod,
        timezone: str = "UTC",
    ) -> BudgetWindow:
        return cls(kind="calendar", period=period, timezone=timezone)

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        timezone = require_clean_nonblank(value, info.field_name)
        try:
            ZoneInfo(timezone)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unknown budget window timezone: {timezone}") from exc
        return timezone

    @model_validator(mode="after")
    def validate_window_fields(self) -> BudgetWindow:
        if self.kind == "all_time":
            if (
                self.duration_seconds is not None
                or self.period is not None
                or self.timezone is not None
            ):
                raise ValueError("All-time budget windows must not set window details.")
        elif self.kind == "rolling":
            if self.duration_seconds is None:
                raise ValueError("Rolling budget windows require duration_seconds.")
            if self.period is not None or self.timezone is not None:
                raise ValueError("Rolling budget windows must not set calendar details.")
        elif self.kind == "calendar":
            if self.duration_seconds is not None:
                raise ValueError("Calendar budget windows must not set duration_seconds.")
            if self.period is None:
                raise ValueError("Calendar budget windows require period.")
            if self.timezone is None:
                raise ValueError("Calendar budget windows require timezone.")
        return self

    @property
    def storage_key(self) -> str:
        if self.kind == "all_time":
            return "all_time"
        if self.kind == "rolling":
            return f"rolling:{self.duration_seconds}s"
        return f"calendar:{self.period}:{self.timezone}"

    def since(self, now: datetime | None = None) -> datetime | None:
        return self.bounds(now=now)[0]

    def until(self, now: datetime | None = None) -> datetime | None:
        return self.bounds(now=now)[1]

    def bounds(self, now: datetime | None = None) -> tuple[datetime | None, datetime | None]:
        reference = datetime.now(UTC) if now is None else _utc_datetime(now, "now")
        if self.kind == "all_time":
            return None, None
        if self.kind == "rolling":
            return reference - timedelta(seconds=self.duration_seconds or 0), reference
        return _calendar_window_bounds(
            reference,
            period=self.period or "day",
            timezone=self.timezone or "UTC",
        )


class BudgetReservation(BaseModel):
    """Conservative per-model-step reservation configured by the app.

    ``max_web_search_calls`` holds a provider's own hosted searches, at the price
    book's search price. A book without a search price for the model can't price
    such a reservation, so the step is refused.

    ``settle="reported"`` settles a call at what the provider says it charged, not at
    what the price book makes of its usage. A provider that isn't declared to report a
    charge in its answers (``ModelProvider.reports_request_charge``) is refused before
    the call, and an answer without a charge settles at the whole reservation.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    max_input_tokens: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    max_output_tokens: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    max_cache_read_input_tokens: StrictInt = Field(default=0, ge=0, le=MAX_DURABLE_JSON_INTEGER)
    max_cache_write_input_tokens: StrictInt = Field(default=0, ge=0, le=MAX_DURABLE_JSON_INTEGER)
    # Left out when zero, so a limit without searches keeps its stored form and identity.
    max_web_search_calls: StrictInt = Field(
        default=0,
        ge=0,
        le=MAX_DURABLE_JSON_INTEGER,
        exclude_if=lambda value: value == 0,
    )
    # Left out at its default for the same reason.
    settle: Literal["estimate", "reported"] = Field(
        default="estimate", exclude_if=lambda value: value == "estimate"
    )

    @model_validator(mode="after")
    def validate_nonzero_reservation(self) -> BudgetReservation:
        if (
            self.max_input_tokens
            + self.max_output_tokens
            + self.max_cache_read_input_tokens
            + self.max_cache_write_input_tokens
            + self.max_web_search_calls
            <= 0
        ):
            raise ValueError("Budget reservation must reserve at least one token or search.")
        return self


class BudgetLimit(BaseModel):
    """Estimated-cost budget that applies across one durable runtime scope."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    scope: BudgetScope = "session"
    max_estimated_cost: Decimal = Field(gt=0)
    pricing: PriceBook
    currency: str = "USD"
    window: BudgetWindow = Field(default_factory=BudgetWindow.all_time)
    key: str | None = None
    allow_unpriced: StrictBool = False
    reservation: BudgetReservation | None = None
    action: BudgetAction = "interrupt"

    @classmethod
    def usd(
        cls,
        amount: Decimal | int | str,
        *,
        scope: BudgetScope = "session",
        key: str | None = None,
        pricing: PriceBook | None = None,
        window: BudgetWindow | None = None,
        allow_unpriced: bool = False,
        reservation: BudgetReservation | None = None,
        action: BudgetAction = "interrupt",
    ) -> BudgetLimit:
        """Cap estimated spend at ``amount`` US dollars.

        ``BudgetLimit.usd(5)`` is a per-session cap priced with Cayu's bundled,
        dated ``default_price_book()``. Pass ``pricing=`` to use an
        application-owned book instead. Models the book does not price are
        refused before dispatch unless ``allow_unpriced=True``.
        """

        if isinstance(amount, bool) or not isinstance(amount, Decimal | int | str):
            raise TypeError("amount must be a Decimal, int, or decimal string, not a float.")
        try:
            max_estimated_cost = Decimal(amount)
        except DecimalException as exc:
            raise ValueError(f"amount is not a decimal number: {amount!r}") from exc
        return cls(
            scope=scope,
            key=key,
            max_estimated_cost=max_estimated_cost,
            pricing=default_price_book() if pricing is None else pricing,
            currency="USD",
            window=BudgetWindow.all_time() if window is None else window,
            allow_unpriced=allow_unpriced,
            reservation=reservation,
            action=action,
        )

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name).upper()

    @field_validator("key")
    @classmethod
    def validate_key(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, info.field_name)

    @field_validator("window", mode="before")
    @classmethod
    def copy_window(cls, value) -> BudgetWindow:
        return copy_budget_window(value)

    @field_validator("pricing", mode="before")
    @classmethod
    def copy_pricing(cls, value: object) -> object:
        return _detached_price_book(value)

    @field_validator("max_estimated_cost")
    @classmethod
    def validate_cost(cls, value: Decimal, info) -> Decimal:
        if not value.is_finite():
            raise ValueError(f"{info.field_name} must be finite.")
        return value

    @model_validator(mode="after")
    def validate_scope_key(self) -> BudgetLimit:
        if self.scope in ("app", "session", "run") and self.key is not None:
            raise ValueError(f"{self.scope.title()} budget limits must not set key.")
        if self.scope in ("agent", "causal") and self.key is None:
            raise ValueError(f"{self.scope.title()} budget limits require key.")
        if self.reservation is not None and self.allow_unpriced:
            raise ValueError("Budget reservations require priced model usage.")
        if self.reservation is not None and self.action != "interrupt":
            raise ValueError("Budget reservations require action='interrupt'.")
        return self

    @field_validator("reservation")
    @classmethod
    def copy_reservation(cls, value: BudgetReservation | None) -> BudgetReservation | None:
        if value is None:
            return None
        if type(value) is not BudgetReservation:
            raise TypeError("reservation must be a BudgetReservation.")
        return copy_budget_reservation(value)


_BUDGET_LIMIT_FIELDS = set(BudgetLimit.model_fields)
#: The identity namespace of an application's ``BudgetPolicy`` limits.
_APP_POLICY_NAMESPACE = "app_policy"
#: That of the spending ceilings an operator sets in Cayu Cloud. A ceiling is configured
#: without a reservation and gets one for each call, sized by that call.
_CEILING_NAMESPACE = "managed_ceiling"


class _BudgetLimitDigests(NamedTuple):
    """Hashes of a limit: the whole definition, and what its ledger entry counts by."""

    definition: str
    ledger: str


# Validated budget limits and their digests, by a hash of the limit's JSON form
# and how its book counts; see _budget_limit_digests.
_DEFINITION_DIGESTS: OrderedDict[
    tuple[str, bool, bool, int | None], tuple[_BudgetLimitDigests, BudgetLimit]
] = OrderedDict()
_DEFINITION_DIGESTS_LOCK = Lock()
_DEFINITION_DIGESTS_MAX = 64
# Validated price books by a hash of their JSON form; see _detached_price_book.
_PRICE_BOOK_TEMPLATES: OrderedDict[str, PriceBook] = OrderedDict()
_PRICE_BOOK_TEMPLATES_LOCK = Lock()
_PRICE_BOOK_TEMPLATES_MAX = 64


def _equals_validated(value: object, validated: object) -> bool:
    """Whether a caller's value equals one Cayu validated, so validating it gives the same.

    Callers find validated values by the JSON form, which an unvalidated value
    (one built with ``model_copy(update=...)``, say) can share with a valid one:
    a dimension of "ab" serializes like ("a", "b"). Such a value differs from the
    valid one under ``==``, as does a NaN rate or a list where a tuple belongs.
    """

    try:
        return bool(value == validated)
    except Exception:
        return False


def _detached_price_book(value: object) -> object:
    """Detach a price book from its caller, revalidated as ``revalidate_model_input`` does.

    A model step copies its budget limits many times, and revalidating a price
    book costs about twice a deep copy of one already validated. A book equal to
    one validated earlier gets a deep copy of that one instead.
    """

    if type(value) is not PriceBook:
        return revalidate_model_input(value, PriceBook)
    detached = _detached_price_book_value(value)
    # Equal books share one template, also when only one of them is the bundled one.
    detached._own_prices = value._own_prices
    return detached


def _detached_price_book_value(value: PriceBook) -> PriceBook:
    try:
        key = sha256(value.model_dump_json(warnings=False).encode()).hexdigest()
    except Exception:
        return revalidate_model_input(value, PriceBook)
    with _PRICE_BOOK_TEMPLATES_LOCK:
        template = _PRICE_BOOK_TEMPLATES.get(key)
        if template is not None:
            _PRICE_BOOK_TEMPLATES.move_to_end(key)
    if template is not None and _equals_validated(value, template):
        return template.model_copy(deep=True)
    detached = revalidate_model_input(value, PriceBook)
    with _PRICE_BOOK_TEMPLATES_LOCK:
        _PRICE_BOOK_TEMPLATES[key] = detached.model_copy(deep=True)
        while len(_PRICE_BOOK_TEMPLATES) > _PRICE_BOOK_TEMPLATES_MAX:
            _PRICE_BOOK_TEMPLATES.popitem(last=False)
    return detached


class _EffectiveBudgetLimit(BudgetLimit):
    """A configured limit after the runtime assigns its durable ledger identity."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    budget_limit_id: str
    # The identity of the exact definition, amount included.
    definition_id: str = Field(exclude=True, repr=False)
    identity_namespace: str = Field(exclude=True, repr=False)
    identity_definition_sha256: str = Field(exclude=True, repr=False)
    identity_occurrences: StrictInt = Field(ge=1, exclude=True, repr=False)
    identity_occurrence: StrictInt = Field(ge=0, exclude=True, repr=False)
    # What this process knows of the amount Cayu Cloud manages, for a ledger to compare.
    managed_amount: ManagedAmount | None = Field(default=None, exclude=True, repr=False)
    # Unique name of a reserving app-policy limit within its policy snapshot (e.g. "app-month").
    policy_limit_name: str | None = Field(default=None, exclude=True, repr=False)

    @field_validator("budget_limit_id", "definition_id")
    @classmethod
    def validate_budget_limit_id(cls, value: str) -> str:
        return BudgetLimitIdentity(budget_limit_id=value).budget_limit_id

    @field_validator("identity_namespace")
    @classmethod
    def validate_identity_namespace(cls, value: str) -> str:
        return require_clean_nonblank(value, "identity_namespace")

    @field_validator("identity_definition_sha256")
    @classmethod
    def validate_identity_definition_sha256(cls, value: str) -> str:
        if (
            type(value) is not str
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError("identity_definition_sha256 must be a lowercase SHA-256 digest.")
        return value

    @model_validator(mode="after")
    def validate_runtime_identity(self) -> _EffectiveBudgetLimit:
        if self.identity_occurrence >= self.identity_occurrences:
            raise ValueError("Budget limit identity occurrence is outside its duplicate set.")
        digests = _budget_limit_digests(self, namespace=self.identity_namespace)
        if digests.definition != self.identity_definition_sha256:
            raise ValueError("Budget limit identity does not match its configured definition.")
        expected_id = _budget_limit_ledger_id(
            namespace=self.identity_namespace,
            digests=digests,
            occurrences=self.identity_occurrences,
            occurrence=self.identity_occurrence,
        )
        if self.budget_limit_id != expected_id:
            raise ValueError("Budget limit identity does not match its runtime-owned material.")
        return self


class BudgetPolicy(BaseModel):
    """App-level budget policy applied automatically by the runtime."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    limits: tuple[BudgetLimit, ...] = Field(default_factory=tuple)

    @field_validator("limits", mode="before")
    @classmethod
    def copy_limits(
        cls, value: Iterable[BudgetLimit | Mapping[str, Any]] | None
    ) -> tuple[BudgetLimit, ...]:
        if value is None:
            return ()
        if isinstance(value, str | bytes):
            raise ValueError("Budget policy limits must be an iterable of BudgetLimit values.")
        return tuple(_coerce_budget_limit(limit) for limit in value)

    @model_validator(mode="after")
    def validate_policy_scopes(self) -> BudgetPolicy:
        for limit in self.limits:
            if limit.scope in {"session", "run"}:
                raise ValueError(
                    f"{limit.scope.title()} budget limits are request-scoped, "
                    "not app policy limits."
                )
        return self


class BudgetCheck(BaseModel):
    """Result of evaluating one budget limit."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    budget_limit_id: str
    scope: BudgetScope
    key: str | None = None
    window: BudgetWindow = Field(default_factory=BudgetWindow.all_time)
    currency: str
    maximum: Decimal = Field(gt=0)
    actual: Decimal = Field(ge=0)
    action: BudgetAction = "interrupt"
    model_steps: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    unpriced_model_steps: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    unpriced_auxiliary_attempts: StrictInt = Field(default=0, ge=0, le=MAX_DURABLE_JSON_INTEGER)
    limit_reached: StrictBool
    message: str
    cost_summary: SessionCostTotals

    @field_validator("key")
    @classmethod
    def validate_key(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, info.field_name)

    @field_validator("budget_limit_id")
    @classmethod
    def validate_budget_limit_id(cls, value: str) -> str:
        return BudgetLimitIdentity(budget_limit_id=value).budget_limit_id

    @field_validator("window", mode="before")
    @classmethod
    def copy_window(cls, value) -> BudgetWindow:
        return copy_budget_window(value)

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name).upper()

    @field_validator("maximum", "actual")
    @classmethod
    def validate_decimal(cls, value: Decimal, info) -> Decimal:
        if not value.is_finite():
            raise ValueError(f"{info.field_name} must be finite.")
        return value

    @field_validator("cost_summary", mode="before")
    @classmethod
    def copy_cost_summary(cls, value: object) -> object:
        if type(value) is SessionCostSummary or (isinstance(value, dict) and "line_items" in value):
            return session_cost_totals(revalidate_model_input(value, SessionCostSummary))
        return revalidate_model_input(value, SessionCostTotals)


class BudgetSettlementFallback(BaseModel):
    """Pre-dispatch authority for a publishable conservative terminal outcome."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    settled_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    reconciliation_reason: str = PUBLICATION_FALLBACK_BUDGET_REASON
    release_reason: str = "reservation released before provider dispatch"
    expiration_reason: str | None = None

    @field_validator("settled_at")
    @classmethod
    def validate_settled_at(cls, value: datetime) -> datetime:
        return _utc_datetime(value, "settled_at")

    @field_validator("reconciliation_reason", "release_reason")
    @classmethod
    def validate_required_reason(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("expiration_reason")
    @classmethod
    def validate_expiration_reason(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, "expiration_reason")


def copy_budget_settlement_fallback(
    fallback: BudgetSettlementFallback,
) -> BudgetSettlementFallback:
    if type(fallback) is not BudgetSettlementFallback:
        raise TypeError("settlement_fallback must be a BudgetSettlementFallback.")
    return BudgetSettlementFallback.model_validate(fallback.model_dump(mode="python"))


class BudgetReservationRecord(BaseModel):
    """One reserved budget amount for a model step."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    reservation_id: str = Field(default_factory=lambda: f"bres_{uuid4().hex}")
    budget_limit_id: str
    model_step_id: str
    model_attempt_id: str
    scope: BudgetScope
    key: str | None = None
    window: BudgetWindow = Field(default_factory=BudgetWindow.all_time)
    currency: str
    session_id: str
    agent_name: str
    environment_name: str | None = None
    provider_name: str
    model: str
    billing_identity: BillingIdentity | None = None
    settlement_event_payload: dict[str, Any] = Field(default_factory=dict)
    settlement_fallback: BudgetSettlementFallback = Field(default_factory=BudgetSettlementFallback)
    dispatch_id: str | None = None
    dispatched_at: datetime | None = None
    reserved_amount: Decimal = Field(ge=0)
    actual_amount: Decimal | None = Field(default=None, ge=0)
    status: BudgetReservationStatus = "active"
    reason: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator(
        "reservation_id",
        "budget_limit_id",
        "currency",
        "session_id",
        "agent_name",
        "provider_name",
        "model",
    )
    @classmethod
    def validate_nonblank_strings(cls, value: str, info) -> str:
        value = require_clean_nonblank(value, info.field_name)
        if info.field_name == "budget_limit_id":
            return BudgetLimitIdentity(budget_limit_id=value).budget_limit_id
        return value

    @field_validator("key", "reason", "environment_name", "dispatch_id")
    @classmethod
    def validate_optional_strings(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, info.field_name)

    @field_validator("settlement_event_payload", mode="before")
    @classmethod
    def copy_settlement_event_payload(cls, value: dict[str, Any]) -> dict[str, Any]:
        return copy_durable_json_object(value, "settlement_event_payload")

    @field_validator("settlement_fallback", mode="before")
    @classmethod
    def copy_settlement_fallback(
        cls,
        value: BudgetSettlementFallback | Mapping[str, Any],
    ) -> BudgetSettlementFallback:
        if type(value) is BudgetSettlementFallback:
            return copy_budget_settlement_fallback(value)
        return BudgetSettlementFallback.model_validate(value)

    @field_validator("window", mode="before")
    @classmethod
    def copy_window(cls, value) -> BudgetWindow:
        return copy_budget_window(value)

    @field_validator("currency")
    @classmethod
    def validate_record_currency(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name).upper()

    @field_validator("reserved_amount", "actual_amount")
    @classmethod
    def validate_record_decimal(cls, value: Decimal | None, info) -> Decimal | None:
        if value is None:
            return None
        if not value.is_finite():
            raise ValueError(f"{info.field_name} must be finite.")
        return value

    @field_validator("created_at", "updated_at", "dispatched_at")
    @classmethod
    def validate_record_timestamp(cls, value: datetime | None, info) -> datetime | None:
        if value is None:
            return None
        return _utc_datetime(value, info.field_name)

    @model_validator(mode="after")
    def validate_model_attempt_identity(self) -> BudgetReservationRecord:
        ModelAttemptIdentity(
            model_step_id=self.model_step_id,
            model_attempt_id=self.model_attempt_id,
        )
        if (self.dispatch_id is None) != (self.dispatched_at is None):
            raise ValueError("dispatch_id and dispatched_at must be set together.")
        return self


def budget_reservation_authority_sha256(record: BudgetReservationRecord) -> str:
    """Fingerprint the immutable request authority of one reservation record."""

    if type(record) is not BudgetReservationRecord:
        raise TypeError("record must be a BudgetReservationRecord.")
    material = record.model_dump(
        mode="json",
        include={
            "reservation_id",
            "budget_limit_id",
            "model_step_id",
            "model_attempt_id",
            "scope",
            "key",
            "window",
            "currency",
            "session_id",
            "agent_name",
            "environment_name",
            "provider_name",
            "model",
            "billing_identity",
            "settlement_event_payload",
            "settlement_fallback",
            "reserved_amount",
            "created_at",
        },
    )
    return sha256(
        canonical_durable_json_bytes(material, "budget_reservation_authority")
    ).hexdigest()


class BudgetReservationRecoveryContext(BaseModel):
    """Frozen pricing authority for one provider-operation reservation."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    reservation_id: str
    budget_limit_id: str
    limit: BudgetLimit | None = None
    reservation_authority_sha256: str

    @field_validator("reservation_id")
    @classmethod
    def validate_reservation_id(cls, value: str) -> str:
        return require_clean_nonblank(value, "reservation_id")

    @field_validator("budget_limit_id")
    @classmethod
    def validate_budget_limit_id(cls, value: str) -> str:
        return BudgetLimitIdentity(budget_limit_id=value).budget_limit_id

    @field_validator("limit", mode="before")
    @classmethod
    def copy_limit(cls, value: object) -> BudgetLimit | None:
        if value is None:
            return None
        if isinstance(value, BudgetLimit):
            value = {
                field_name: getattr(value, field_name) for field_name in BudgetLimit.model_fields
            }
        return BudgetLimit.model_validate(value)

    @field_validator("reservation_authority_sha256")
    @classmethod
    def validate_reservation_authority_sha256(cls, value: str) -> str:
        value = require_clean_nonblank(value, "reservation_authority_sha256")
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("reservation_authority_sha256 must be a lowercase SHA-256 digest.")
        return value

    @model_validator(mode="after")
    def require_reservation_pricing(self) -> BudgetReservationRecoveryContext:
        if self.limit is not None and self.limit.reservation is None:
            raise ValueError("Recovered provider-operation budget limits must reserve capacity.")
        return self


class BudgetReservationResult(BaseModel):
    """Result of attempting to reserve budget before a model step."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    accepted: StrictBool
    budget_limit_id: str
    model_step_id: str
    model_attempt_id: str
    scope: BudgetScope
    key: str | None = None
    window: BudgetWindow = Field(default_factory=BudgetWindow.all_time)
    currency: str
    maximum: Decimal = Field(gt=0)
    action: BudgetAction
    requested: Decimal = Field(ge=0)
    actual: Decimal = Field(ge=0)
    message: str
    record: BudgetReservationRecord | None = None

    @field_validator("key")
    @classmethod
    def validate_result_key(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, info.field_name)

    @field_validator("budget_limit_id")
    @classmethod
    def validate_budget_limit_id(cls, value: str) -> str:
        return BudgetLimitIdentity(budget_limit_id=value).budget_limit_id

    @field_validator("window", mode="before")
    @classmethod
    def copy_window(cls, value) -> BudgetWindow:
        return copy_budget_window(value)

    @field_validator("currency", "message")
    @classmethod
    def validate_result_strings(cls, value: str, info) -> str:
        value = require_clean_nonblank(value, info.field_name)
        return value.upper() if info.field_name == "currency" else value

    @field_validator("maximum", "requested", "actual")
    @classmethod
    def validate_result_decimal(cls, value: Decimal, info) -> Decimal:
        if not value.is_finite():
            raise ValueError(f"{info.field_name} must be finite.")
        return value

    @model_validator(mode="after")
    def validate_model_attempt_identity(self) -> BudgetReservationResult:
        identity = ModelAttemptIdentity(
            model_step_id=self.model_step_id,
            model_attempt_id=self.model_attempt_id,
        )
        if self.record is not None and (
            self.record.budget_limit_id != self.budget_limit_id
            or self.record.model_step_id != identity.model_step_id
            or self.record.model_attempt_id != identity.model_attempt_id
        ):
            raise ValueError(
                "Budget reservation result identity does not match its reservation record."
            )
        return self


class BudgetReconciliationPricing(BaseModel):
    """Bounded pricing provenance committed with one budget settlement."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    provider_name: str
    model: str
    match: Literal["exact", "prefix", "resource_mapping"]
    provenance: Provenance
    effective_from: date | None = None
    effective_through: date | None = None
    tier_max_input_tokens: StrictInt | None = Field(default=None, gt=0, le=MAX_DURABLE_JSON_INTEGER)
    billing_identity: BillingIdentity | None = Field(default=None, exclude=True)

    @field_validator("provenance", "billing_identity", mode="before")
    @classmethod
    def copy_nested_contracts(cls, value: object) -> object:
        return revalidate_model_input(value, Provenance, BillingIdentity)

    @field_validator("provider_name", "model")
    @classmethod
    def validate_strings(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @model_validator(mode="after")
    def validate_effective_window(self) -> BudgetReconciliationPricing:
        if (
            self.effective_from is not None
            and self.effective_through is not None
            and self.effective_from > self.effective_through
        ):
            raise ValueError("reconciliation pricing effective window is reversed")
        return self


class BudgetReconciliation(BaseModel):
    """Result of reconciling a reservation after the model step completes."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    reservation_id: str
    settlement_id: str
    settlement_kind: BudgetSettlementKind
    budget_limit_id: str
    model_step_id: str
    model_attempt_id: str
    execution_profile_fingerprint: str | None = None
    status: BudgetReservationStatus
    reserved_amount: Decimal = Field(ge=0)
    actual_amount: Decimal | None = Field(default=None, ge=0)
    released_amount: Decimal = Field(ge=0)
    reason: str | None = None
    settled_at: datetime
    billing_identity: BillingIdentity | None = None
    pricing_provider_name: str | None = None
    pricing_model: str | None = None
    pricing_match: Literal["exact", "prefix", "resource_mapping"] | None = None
    pricing_provenance: Provenance | None = None
    pricing_effective_from: date | None = None
    pricing_effective_through: date | None = None
    pricing_tier_max_input_tokens: StrictInt | None = Field(
        default=None, gt=0, le=MAX_DURABLE_JSON_INTEGER
    )

    @field_validator("billing_identity", "pricing_provenance", mode="before")
    @classmethod
    def copy_nested_contracts(cls, value: object) -> object:
        return revalidate_model_input(value, BillingIdentity, Provenance)

    @field_validator("reservation_id", "settlement_id")
    @classmethod
    def validate_reconciliation_id(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("budget_limit_id")
    @classmethod
    def validate_budget_limit_id(cls, value: str) -> str:
        return BudgetLimitIdentity(budget_limit_id=value).budget_limit_id

    @field_validator("execution_profile_fingerprint")
    @classmethod
    def validate_execution_profile_fingerprint(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("execution_profile_fingerprint must be a lowercase SHA-256 digest.")
        return value

    @field_validator("reason", "pricing_provider_name", "pricing_model")
    @classmethod
    def validate_reconciliation_reason(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, info.field_name)

    @model_validator(mode="after")
    def validate_pricing_evidence(self) -> BudgetReconciliation:
        ModelAttemptIdentity(
            model_step_id=self.model_step_id,
            model_attempt_id=self.model_attempt_id,
        )
        if self.settlement_id != budget_settlement_id(self.reservation_id):
            raise ValueError("reconciliation settlement identity is not canonical")
        if self.status == "released":
            if (
                self.settlement_kind != "released"
                or self.actual_amount is not None
                or self.released_amount != self.reserved_amount
            ):
                raise ValueError("released reconciliation has contradictory accounting")
        elif self.status == "reconciled":
            expected_released = (
                Decimal("0")
                if self.actual_amount is None or self.actual_amount >= self.reserved_amount
                else self.reserved_amount - self.actual_amount
            )
            if (
                self.settlement_kind == "released"
                or self.actual_amount is None
                or self.released_amount != expected_released
            ):
                raise ValueError("charged reconciliation has contradictory accounting")
        else:
            raise ValueError("budget reconciliation must be terminal")
        identity = (
            self.pricing_provider_name,
            self.pricing_model,
            self.pricing_match,
            self.pricing_provenance,
        )
        evidence = (
            *identity,
            self.pricing_effective_from,
            self.pricing_effective_through,
            self.pricing_tier_max_input_tokens,
        )
        if any(value is not None for value in evidence) and not all(
            value is not None for value in identity
        ):
            raise ValueError("reconciliation pricing identity and provenance must be complete")
        if (
            self.pricing_effective_from is not None
            and self.pricing_effective_through is not None
            and self.pricing_effective_from > self.pricing_effective_through
        ):
            raise ValueError("reconciliation pricing effective window is reversed")
        return self

    @field_validator("settled_at")
    @classmethod
    def validate_settled_at(cls, value: datetime) -> datetime:
        return _utc_datetime(value, "settled_at")

    @field_validator("reserved_amount", "actual_amount", "released_amount")
    @classmethod
    def validate_reconciliation_decimal(cls, value: Decimal | None, info) -> Decimal | None:
        if value is None:
            return None
        if not value.is_finite():
            raise ValueError(f"{info.field_name} must be finite.")
        return value


class BudgetSettlementRecord(BaseModel):
    """One ledger-committed terminal transition and its durable audit event."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    settlement_id: str
    reservation_id: str
    settlement_kind: BudgetSettlementKind
    session_id: str
    agent_name: str
    environment_name: str | None = None
    reconciliation: BudgetReconciliation
    event: Event
    event_published: StrictBool = False

    @field_validator("reconciliation", mode="before")
    @classmethod
    def copy_reconciliation(cls, value: object) -> object:
        return revalidate_model_input(value, BudgetReconciliation)

    @field_validator("event", mode="before")
    @classmethod
    def copy_audit_event(cls, value: object) -> object:
        if isinstance(value, Event):
            return copy_event(value)
        return value

    @field_validator("settlement_id", "reservation_id", "session_id", "agent_name")
    @classmethod
    def validate_required_text(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("environment_name")
    @classmethod
    def validate_optional_text(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, info.field_name)

    @model_validator(mode="after")
    def validate_event_binding(self) -> BudgetSettlementRecord:
        reconciliation = self.reconciliation
        expected_type = (
            EventType.BUDGET_RESERVATION_RELEASED
            if self.settlement_kind == "released"
            else EventType.BUDGET_RECONCILED
        )
        if (
            self.settlement_id != reconciliation.settlement_id
            or self.reservation_id != reconciliation.reservation_id
            or self.settlement_kind != reconciliation.settlement_kind
            or self.event.id != budget_settlement_event_id(self.settlement_id)
            or self.event.type != expected_type
            or self.event.session_id != self.session_id
            or self.event.agent_name != self.agent_name
            or self.event.environment_name != self.environment_name
            or self.event.timestamp != reconciliation.settled_at
        ):
            raise ValueError("Budget settlement audit event has conflicting identity.")
        expected_payload = budget_reconciliation_payload(reconciliation)
        if any(self.event.payload.get(key) != value for key, value in expected_payload.items()):
            raise ValueError("Budget settlement audit event conflicts with committed accounting.")
        profile_fingerprint = reconciliation.execution_profile_fingerprint
        if ("execution_profile_fingerprint" in self.event.payload) != (
            profile_fingerprint is not None
        ) or self.event.payload.get("execution_profile_fingerprint") != profile_fingerprint:
            raise ValueError("Budget settlement audit event conflicts with its execution profile.")
        return self


class BudgetSettlementCursor(BaseModel):
    """Stable keyset position in the ledger settlement outbox."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    settled_at: datetime
    settlement_id: str

    @field_validator("settled_at")
    @classmethod
    def validate_settled_at(cls, value: datetime) -> datetime:
        return _utc_datetime(value, "settled_at")

    @field_validator("settlement_id")
    @classmethod
    def validate_settlement_id(cls, value: str) -> str:
        return require_clean_nonblank(value, "settlement_id")


class BudgetStore(ABC):
    """Durable source for cross-session budget accounting."""

    @abstractmethod
    async def append_event(self, event: Event) -> None:
        """Observe one cost-bearing event, idempotently by session and event id.

        Runtime delivery is at-least-once across crashes. Implementations must
        return without adding a second charge when the same immutable event is
        retried, and reject a conflicting event with the same identity.
        """

    @abstractmethod
    async def load_events_for_budget(
        self,
        *,
        scope: BudgetScope,
        key: str | None,
        window: BudgetWindow,
    ) -> list[Event]:
        """Return events that contribute to the given budget scope."""

    async def read_cost_for_budget(
        self,
        *,
        scope: BudgetScope,
        key: str | None,
        window: BudgetWindow,
        pricing: PriceBook,
        currency: str = "USD",
        now: datetime | None = None,
        additional_events: tuple[Event, ...] = (),
        previous: CostAccountingSnapshot | None = None,
        reported_charges: bool = False,
    ) -> CostAccountingSnapshot:
        """Read exact budget totals with bounded memory; unsupported stores fail closed.

        ``reported_charges`` is only passed, as ``True``, for a limit that settles at the
        reported charge; ``SessionStore.read_cost_accounting`` says what it does.
        """
        raise NotImplementedError("This BudgetStore does not support bounded cost accounting.")


class BudgetLedger(ABC):
    """Atomic reservation ledger for strict budget enforcement.

    Durable reservation lease decisions use time owned by the ledger. Callers
    supply durations and transition identities, never an authoritative current
    time or expiry cutoff. PostgreSQL implementations use database time in the
    mutation transaction; local implementations expose the same semantics via
    a store-owned injectable clock.
    """

    _producer_budget_readback_version = 0
    # Set by a class whose own ``reserve`` admits by the latest answer any process gave it.
    _reads_managed_amounts = False
    # Set by a class that records monotonic opening spend for mid-window ceilings.
    _records_opening_spend = False

    def _keeps_managed_amounts(self) -> bool:
        """Whether this ledger may answer with another amount than the limit it was given.

        One that replaces a method of a bundled ledger is the application's own: it gets
        the amount its process read last, and has to answer with that.
        """

        return all(
            name not in vars(self)
            and next(owner for owner in type(self).__mro__ if name in owner.__dict__).__dict__.get(
                "_reads_managed_amounts"
            )
            is True
            for name in (
                "reserve",
                "reserve_batch",
                "_learn_managed_amounts",
                "_read_set_amount",
                "_write_set_amount",
            )
        )

    def _keeps_opening_spend(self) -> bool:
        """Whether this ledger records opening spend for mid-window spending ceilings."""

        methods = ("reserve", "reserve_batch", "_record_opening_spend", "_completed_settled_amount")
        return all(
            name not in vars(self)
            and next(owner for owner in type(self).__mro__ if name in owner.__dict__).__dict__.get(
                "_records_opening_spend"
            )
            is True
            for name in methods
        )

    async def _learn_managed_amounts(self, limits: tuple[_EffectiveBudgetLimit, ...]) -> None:
        """Keep each limit's ``managed_amount`` answer, unless it can't hold any more.

        ``reserve`` and ``reserve_batch`` only read what this kept.
        """

        raise NotImplementedError("This BudgetLedger does not keep managed amounts.")

    async def _read_set_amount(
        self, application_name: str, limit_name: str
    ) -> StoredSetAmount | None:
        """Read the stored self-hosted amount for ``(application_name, limit_name)``."""

        raise NotImplementedError("This BudgetLedger does not keep set budget amounts.")

    async def _write_set_amount(
        self,
        application_name: str,
        limit_name: str,
        amount: Decimal | None,
        *,
        expected_revision: int,
        set_by: str,
    ) -> tuple[bool, StoredSetAmount | None]:
        """Compare-and-swap one self-hosted amount row.

        Returns ``(True, stored)`` when ``expected_revision`` matched and the write
        committed, or ``(False, current)`` when another revision stands.
        """

        raise NotImplementedError("This BudgetLedger does not keep set budget amounts.")

    async def _record_opening_spend(
        self, *, limit: _EffectiveBudgetLimit, window_start: datetime, amount: Decimal
    ) -> Decimal:
        """Record or raise opening spend for ``limit`` in the window starting at ``window_start``."""

        raise NotImplementedError("This BudgetLedger does not record opening spend.")

    async def _completed_settled_amount(
        self, *, limit: _EffectiveBudgetLimit, since: datetime | None, until: datetime | None
    ) -> Decimal:
        """Sum settled amounts in ``[since, until)``, excluding conservative settlements."""

        raise NotImplementedError("This BudgetLedger does not report completed settled amounts.")

    def _supports_producer_budget_readback(self) -> bool:
        if (
            "_producer_budget_readback_version" in vars(self)
            or type(self._producer_budget_readback_version) is not int
            or self._producer_budget_readback_version != 1
        ):
            return False
        owners = type(self).__mro__
        capability = next(
            i
            for i, owner in enumerate(owners)
            if "_producer_budget_readback_version" in owner.__dict__
        )
        methods = (
            "register_budget_binding",
            "reserve",
            "reserve_batch",
            "mark_dispatched",
            "release_pre_provider_dispatch",
            "reconcile",
            "release",
            "heartbeat",
            "load_reservation",
            "load_settlement",
            "_scan_reservation_records",
            "_require_registered_budget_binding",
            "mark_settlement_event_published",
        )
        return all(
            name not in vars(self)
            and next(i for i, owner in enumerate(owners) if name in owner.__dict__) >= capability
            for name in methods
        )

    async def reserve_batch(
        self,
        *,
        members: tuple[BudgetBatchMember, ...],
        binding_id: str | None = None,
        binding_authority_digest: str | None = None,
        binding_allowance: int | None = None,
        binding_consumption_id: str | None = None,
    ) -> BudgetBatchResult:
        """Reserve every ceiling atomically; unsupported ledger wrappers refuse.

        Exact replay returns retained accounting evidence, never permission to
        redispatch. The runtime's durable dispatch owner still grants execution.
        """
        raise NotImplementedError("This ledger does not qualify atomic batch reservation.")

    # Set by a class whose own ``reserve`` counts a charge it was given later.
    _keeps_pending_charges = False

    async def _keep_pending_charge(
        self,
        *,
        reservation_id: str,
        request_id: str,
        provider_name: str,
        counted_amount: Decimal,
        estimated_amount: Decimal | None,
    ) -> None:
        """Remember a call whose charge is pending, before it settles at ``counted_amount``.

        Keeping one again changes nothing.
        """

        raise NotImplementedError("This BudgetLedger does not keep pending charges.")

    async def _pending_charges(self, limit: _EffectiveBudgetLimit) -> tuple[PendingCharge, ...]:
        """The settled calls in the limit's current window without a charge, oldest first."""

        raise NotImplementedError("This BudgetLedger does not keep pending charges.")

    async def _settle_pending_charge(
        self, *, reservation_id: str, request_id: str, amount: Decimal, outcome: ChargeOutcome
    ) -> RequestChargeSettlement:
        """Count a call at ``amount`` from now on, unless something settled it before."""

        raise NotImplementedError("This BudgetLedger does not keep pending charges.")

    async def list_late_request_charges(
        self,
        *,
        scope: BudgetScope,
        key: str | None,
        provider_name: str | None = None,
        request_id: str | None = None,
        include_settled: bool = False,
        after: LateRequestChargeCursor | None = None,
        limit: int = 100,
    ) -> LateRequestChargePage:
        """List the calls under a budget key whose charge didn't come with their answer.

        Without ``include_settled`` these are the calls that count in full because nobody
        has said what they were charged, the oldest first. Pass a page's ``next_cursor``
        as ``after`` for the next one.
        A custom ledger that doesn't implement this read raises ``NotImplementedError``.
        """

        from cayu.budgets.request_charge_reads import late_charge_page, late_charge_query

        query = late_charge_query(
            scope=scope,
            key=key,
            provider_name=provider_name,
            request_id=request_id,
            include_settled=include_settled,
            after=after,
            limit=limit,
        )
        return late_charge_page(await self._read_late_charges(query), limit=query.limit)

    async def _read_late_charges(self, query: LateChargeQuery) -> LateChargeRows:
        """Read a page's rows and, when there is a next page, that page's first row."""

        raise NotImplementedError("This BudgetLedger does not keep pending charges.")

    async def settle_request_charge(
        self,
        *,
        reservation_id: str,
        request_id: str,
        amount: Decimal | None,
        settled_by: str,
        reason: str,
    ) -> RequestChargeSettlement:
        """Say what a call was charged, in its limit's currency; ``None`` is its full hold.

        The first amount stays. When the provider or a person gave one before, this
        changes nothing and returns that one with ``changed`` false. ``KeyError`` when the
        ledger keeps no such request. The caller checks that ``settled_by`` may do this.
        """

        reservation_id = require_clean_nonblank(reservation_id, "reservation_id")
        request_id = require_durable_nonblank(request_id, "request_id")
        settled_by = require_clean_nonblank(settled_by, "settled_by")
        reason = require_clean_nonblank(reason, "reason")
        if amount is not None and (
            type(amount) is not Decimal or not amount.is_finite() or amount < 0
        ):
            raise ValueError("amount must be a finite Decimal of at least 0, or None.")
        return await self._settle_by_hand(
            reservation_id=reservation_id,
            request_id=request_id,
            amount=amount,
            settled_by=settled_by,
            reason=reason,
        )

    async def _settle_by_hand(
        self,
        *,
        reservation_id: str,
        request_id: str,
        amount: Decimal | None,
        settled_by: str,
        reason: str,
    ) -> RequestChargeSettlement:
        raise NotImplementedError("This BudgetLedger does not keep pending charges.")

    async def _estimate_correction(self, limit: _EffectiveBudgetLimit) -> Decimal:
        """What to add to a total of estimates over the limit's current window, so that each
        call counts there as in ``total_reservations`` once its charge is no longer pending.
        """

        raise NotImplementedError("This BudgetLedger does not keep pending charges.")

    async def register_budget_binding(
        self,
        *,
        binding_id: str,
        authority_digest: str,
        allowance: int,
    ) -> None:
        """Durably claim a binding id for one exact trusted authority.

        The ledger stores the exact authority digest and its bounded allowance;
        it never mints or resolves authority.
        Persistent backends override this with a transactional shared-store
        implementation. The default is the qualified in-process fallback.
        """

        binding_id = require_clean_nonblank(binding_id, "binding_id")
        authority_digest = require_clean_nonblank(authority_digest, "authority_digest")
        if type(allowance) is not int or not 0 < allowance <= MAX_DURABLE_JSON_INTEGER:
            raise ValueError("allowance must be a positive durable integer.")
        state = _budget_ledger_binding_registration_state(self)
        with state.lock:
            existing = state.bindings.get(binding_id)
            if existing is None:
                state.bindings[binding_id] = (authority_digest, allowance, set())
                return
            if existing[:2] != (authority_digest, allowance):
                raise BudgetBindingRegistrationConflict(
                    "Budget binding id is already registered with different authority."
                )

    async def _require_registered_budget_binding(
        self, *, binding_id: str, authority_digest: str, allowance: int
    ) -> None:
        """Verify retained registration without resolving or registering authority."""
        raise NotImplementedError("Original budget registration readback is not qualified.")

    def durable_state_paths(self) -> tuple[Path, ...]:
        """Return local files that hold this ledger's durable state."""

        return ()

    async def claim_reservation_identity(
        self,
        *,
        reservation_id: str,
        publication_session_id: str,
        publication_id: str,
    ) -> None:
        """Permanently bind one reservation id to its exact event publication.

        The default protects all apps sharing this ledger instance in one
        process. Durable multi-worker ledgers must override this method and
        enforce the same idempotent claim in their shared storage.
        """

        reservation_id = require_clean_nonblank(reservation_id, "reservation_id")
        publication_session_id = require_clean_nonblank(
            publication_session_id,
            "publication_session_id",
        )
        publication_id = require_clean_nonblank(publication_id, "publication_id")
        state = _budget_ledger_reservation_identity_state(self)
        publication = (publication_session_id, publication_id)
        with state.lock:
            existing = state.claims.setdefault(reservation_id, publication)
            if existing != publication:
                raise BudgetReservationIdentityConflict(
                    "Budget ledger reused a reservation identity."
                )

    @property
    def reservation_ttl_seconds(self) -> int | None:
        """Active-reservation lease duration, or ``None`` for non-expiring ledgers.

        Custom ledgers remain non-expiring by default. A ledger that advertises
        a finite TTL must also implement :meth:`heartbeat` so the runtime can
        keep live provider calls reserved.
        """

        return None

    async def heartbeat(self, *, reservation_id: str) -> bool:
        """Renew one active reservation lease.

        Return ``False`` when the reservation is terminal or its lease already
        expired. Unknown reservation ids raise ``KeyError``. The default is
        intentionally unsupported because the base ledger advertises no TTL.
        """

        raise NotImplementedError("This budget ledger does not use expiring reservations.")

    @abstractmethod
    async def mark_dispatched(
        self,
        *,
        reservation_ids: tuple[str, ...],
        dispatch_id: str,
        dispatched_at: datetime | None = None,
    ) -> tuple[BudgetReservationRecord, ...]:
        """Atomically fence one attempt's reservations before provider code.

        An identical retry is idempotent. Once this transition commits, TTL
        cleanup must retain every reservation because provider dispatch is no
        longer known not to have occurred. Implementations must update the
        complete set or none of it.
        """

    @abstractmethod
    async def release_pre_provider_dispatch(
        self,
        *,
        reservation_ids: tuple[str, ...],
        dispatch_id: str,
        reason: str,
        occurred_at: datetime | None = None,
    ) -> tuple[BudgetReconciliation, ...]:
        """Atomically release one attempt proven to have cost nothing.

        Either it never reached provider code, or the provider's HTTP answer refused
        it before any model work.

        Every reservation must either have no dispatch fence or carry the exact
        supplied dispatch identity. An identical retry is idempotent, while a
        conflicting dispatch or terminal outcome must fail the complete batch.
        This narrow transition is reserved for a runtime-owned provider barrier;
        ordinary callers must continue to use :meth:`release`, which rejects
        dispatch-fenced reservations.
        """

    @abstractmethod
    async def reserve(
        self,
        *,
        reservation_id: str | None = None,
        limit: BudgetLimit,
        session_id: str,
        agent_name: str,
        provider_name: str,
        model: str,
        model_attempt_identity: ModelAttemptIdentity,
        environment_name: str | None = None,
        settlement_event_payload: dict[str, Any] | None = None,
        settlement_fallback: BudgetSettlementFallback | None = None,
        requested_amount: Decimal | None = None,
        billing_identity: BillingIdentity | None = None,
        effective_at: datetime | None = None,
    ) -> BudgetReservationResult:
        """Reserve budget for one provider dispatch if capacity remains.

        ``reservation_id`` lets the runtime validate durable authority before
        asking the ledger to mutate. Direct ledger callers may omit it and let
        the ledger allocate one.
        ``effective_at`` fixes the pricing instant selected by the runtime.
        Direct ledger callers may omit it to use the ledger's current clock.
        ``settlement_fallback`` binds a publication-safe conservative outcome
        before provider dispatch. Direct callers may omit it when no workload
        secret publication policy applies.
        ``requested_amount`` lets the runtime supply the amount priced from
        transient request evidence before ``billing_identity`` is normalized
        for durable storage. Direct callers normally omit it and let the ledger
        price from ``billing_identity``.
        Implementations must reject a generated ``reservation_id`` that is
        already owned by another record before mutating the existing record.
        """

    @abstractmethod
    async def reconcile(
        self,
        *,
        reservation_id: str,
        actual_amount: Decimal,
        settlement_kind: Literal["completed", "conservative"] = "completed",
        reason: str | None = None,
        occurred_at: datetime | None = None,
        billing_identity: BillingIdentity | None = None,
        pricing: BudgetReconciliationPricing | None = None,
    ) -> BudgetReconciliation:
        """Replace a reservation with the charged amount.

        Implementations must return the existing result for an identical retry
        without changing its accounting timestamp, and reject a conflicting
        terminal outcome for the same reservation.
        """

    @abstractmethod
    async def release(
        self,
        *,
        reservation_id: str,
        reason: str,
        occurred_at: datetime | None = None,
    ) -> BudgetReconciliation:
        """Release an active reservation without charging it.

        Implementations must return the existing result for an identical retry
        and reject a conflicting terminal outcome for the same reservation.
        A reservation with a committed dispatch fence is not releasable.
        """

    async def load_reservation(
        self,
        reservation_id: str,
    ) -> BudgetReservationRecord | None:
        """Load one durable reservation for provider-operation reconstruction.

        Custom ledgers that do not implement this optional recovery seam remain
        usable for synchronous provider calls, but cannot resume a budgeted
        provider-owned operation after worker loss.
        """

        del reservation_id
        raise NotImplementedError(
            "This budget ledger does not support provider-operation reservation recovery."
        )

    async def _scan_reservation_records(
        self, *, session_id: str, after: str | None = None, limit: int = 128
    ) -> tuple[BudgetReservationRecord, ...]:
        """Read a session-scoped identity-ordered page, including unpublished work.

        This is not a quiescence proof: a registered owner must independently
        fence new dispatch before interpreting a completed scan. Cursor reuse
        while insertions remain possible cannot prove inventory completeness.
        Session filtering does not authenticate invocation or sponsor identity;
        the receiving owner must compare each record's original authority.
        """
        raise NotImplementedError("Budget reservation inventory is not qualified.")

    async def total_reservations(self, *, scope: BudgetScope, key: str | None) -> BudgetKeyTotal:
        """Total what is settled and still reserved under one budget key, per limit.

        Amounts are what the ledger itself counts when it admits a reservation, read
        from one consistent snapshot. The read changes nothing: a hold whose lease ran
        out before dispatch is reported as ``expired`` and left for the next reservation
        to release. ``key`` is ``None`` for the scopes whose limits have no key.
        A custom ledger that doesn't implement this read raises ``NotImplementedError``.
        """

        from cayu.budgets.reservation_reads import key_total, reservation_read_key

        scope, key = reservation_read_key(scope, key)
        return key_total(scope, key, await self._count_key_reservations(scope, key))

    async def _count_key_reservations(
        self, scope: BudgetScope, key: str | None
    ) -> dict[tuple[str, str, str], _CountedReservations]:
        """Count a key's reservations by limit id, stored window and currency."""

        raise NotImplementedError("This budget ledger does not total reservations by key.")

    async def list_reservations(
        self,
        *,
        scope: BudgetScope,
        key: str | None,
        agent_name: str | None = None,
        status: BudgetReservationStatus | None = None,
        after: BudgetReservationCursor | None = None,
        limit: int = 100,
    ) -> BudgetReservationPage:
        """List the reservations under one budget key, oldest first.

        Pass a page's ``next_cursor`` as ``after`` for the next one. A walk returns every
        reservation that existed when it began exactly once, whatever is reserved or
        settled meanwhile, and one added during the walk at most once. A ``status``
        filter reads each reservation's status as its page is read.
        A custom ledger that doesn't implement this read raises ``NotImplementedError``.
        """

        from cayu.budgets.reservation_reads import reservation_list_query, reservation_page

        query = reservation_list_query(
            scope=scope, key=key, agent_name=agent_name, status=status, after=after, limit=limit
        )
        return reservation_page(
            await self._read_key_reservations(query),
            limit=query.limit,
            ttl_seconds=self.reservation_ttl_seconds,
        )

    async def _read_key_reservations(self, query: ReservationListQuery) -> ReservationRows:
        """Read a page's rows and, when there is a next page, that page's first row."""

        raise NotImplementedError("This budget ledger does not list reservations by key.")

    @abstractmethod
    async def load_settlement(self, settlement_id: str) -> BudgetSettlementRecord | None:
        """Load one exact durable terminal transition by stable identity."""

    @abstractmethod
    async def list_pending_settlements(
        self,
        *,
        session_id: str | None = None,
        after: BudgetSettlementCursor | None = None,
        limit: int = 100,
    ) -> list[BudgetSettlementRecord]:
        """Return a bounded deterministic page of unpublished audit events.

        Omitting ``session_id`` returns a ledger-wide page so a reservation in
        one session can publish releases created while another session reaps
        its expired capacity. ``after`` advances through unavailable publication
        domains without acknowledging or starving their pending records.
        """

    @abstractmethod
    async def mark_settlement_event_published(
        self,
        *,
        settlement_id: str,
        event_id: str,
    ) -> BudgetSettlementRecord:
        """Acknowledge that the settlement's exact audit event is durable."""


class InMemoryBudgetStore(BudgetStore):
    """In-memory budget store for tests and local apps."""

    def __init__(self) -> None:
        from cayu.runtime._cost_accounting_refresh import (
            CostAccountingAuthority,
            CostBaselineCache,
        )

        self._cost_accounting_authority = CostAccountingAuthority()
        self._cost_baselines = CostBaselineCache()
        self._events: list[Event] = []
        self._events_by_id: dict[tuple[str, str], Event] = {}
        from cayu.runtime._cost_accounting_index import CostEventIndex

        self._cost_event_index = CostEventIndex()
        self._lock = asyncio.Lock()

    async def append_event(self, event: Event) -> None:
        copied = copy_event(event)
        async with self._lock:
            identity = (copied.session_id, copied.id)
            existing = self._events_by_id.get(identity)
            if existing is not None:
                if existing != copied:
                    raise ValueError(
                        "Budget event identity was reused with conflicting contents: "
                        f"{copied.session_id}/{copied.id}"
                    )
                return
            from cayu.sessions.records import EventRecord

            record = EventRecord(sequence=len(self._events) + 1, event=copied)
            self._cost_event_index.validate(record)
            self._events_by_id[identity] = copied
            self._events.append(copied)
            self._cost_event_index.append(record)

    async def load_events_for_budget(
        self,
        *,
        scope: BudgetScope,
        key: str | None,
        window: BudgetWindow,
    ) -> list[Event]:
        async with self._lock:
            events = [copy_event(event) for event in self._events]
        events = events_for_budget_window(events, window)
        if scope == "app":
            return events
        if scope == "agent":
            budget_key = require_clean_nonblank(key or "", "key")
            return [event for event in events if event.agent_name == budget_key]
        if scope == "causal":
            raise ValueError(
                "InMemoryBudgetStore cannot resolve causal budget scope. "
                "Use SessionBudgetStore for causal budgets."
            )
        raise ValueError(f"Unsupported budget scope: {scope}")

    async def read_cost_for_budget(
        self,
        *,
        scope: BudgetScope,
        key: str | None,
        window: BudgetWindow,
        pricing: PriceBook,
        currency: str = "USD",
        now: datetime | None = None,
        additional_events: tuple[Event, ...] = (),
        previous: CostAccountingSnapshot | None = None,
        reported_charges: bool = False,
    ) -> CostAccountingSnapshot:
        from cayu.runtime._cost_accounting import (
            COST_ACCOUNTING_PAGE_SIZE,
            COST_EVENT_TYPES,
            cost_accounting_query,
            cost_pending_events,
        )
        from cayu.runtime._cost_accounting_refresh import (
            CostAccountingRead,
            cost_accounting_cursor,
        )
        from cayu.sessions.event_queries import _event_record_matches

        if scope == "causal":
            raise ValueError(
                "InMemoryBudgetStore cannot resolve causal budget scope. Use SessionBudgetStore."
            )
        if previous is not None and type(previous) is not CostAccountingSnapshot:
            raise TypeError("previous must be a CostAccountingSnapshot.")
        copied_window = copy_budget_window(window)
        query = cost_accounting_query(
            _budget_cost_query(scope=scope, key=key, window=copied_window, now=now)
        )
        pending = cost_pending_events(query, additional_events)
        kinds = frozenset(str(kind) for kind in COST_EVENT_TYPES)
        pricing_snapshot, normalized_currency, base_cursor = cost_accounting_cursor(
            query, pricing, currency, reported_charges
        )
        window_key = copied_window.storage_key
        async with self._lock:
            pending = tuple(
                event
                for event in pending
                if (existing := self._events_by_id.get((event.session_id, event.id))) is None
                or not cost_pending_events(query, (existing,))
            )
            selected_previous = self._cost_baselines.select(
                query,
                cursor=base_cursor,
                authority=self._cost_accounting_authority,
                caller_previous=previous,
            )
            reducer = CostAccountingRead(
                query,
                pricing_snapshot,
                currency=normalized_currency,
                additional_events=pending,
                previous=selected_previous,
                reported_charges=reported_charges,
                authority=self._cost_accounting_authority,
                through_sequence=len(self._events),
                _pricing_is_snapshot=True,
            )
            scanned = 0
            for _group_key, records in self._cost_event_index.groups(reducer):
                for hosted_phase in (True, False):
                    for record in records:
                        sequence, event = record.sequence, record.event
                        scanned += 1
                        if scanned % COST_ACCOUNTING_PAGE_SIZE == 0:
                            await asyncio.sleep(0)
                        if (
                            event.type == EventType.MODEL_HOSTED_TOOL_CALL
                        ) == hosted_phase and _event_record_matches(
                            record,
                            reducer.source_query,
                            kinds,
                            frozenset(),
                        ):
                            reducer.add(sequence, event)
            snapshot = reducer.snapshot()
            self._cost_baselines.remember(snapshot, window_key=window_key)
            return snapshot


class SessionBudgetStore(BudgetStore):
    """Budget store backed by the existing durable session event stream."""

    def __init__(self, session_store: Any) -> None:
        from cayu.sessions.store import SessionStore

        if not isinstance(session_store, SessionStore):
            raise TypeError("session_store must be a SessionStore.")
        self._session_store = session_store

    async def append_event(self, event: Event) -> None:
        if type(event) is not Event:
            raise TypeError("event must be an Event.")

    async def load_events_for_budget(
        self,
        *,
        scope: BudgetScope,
        key: str | None,
        window: BudgetWindow,
    ) -> list[Event]:
        from cayu.sessions.event_queries import EventQuery

        window = copy_budget_window(window)
        since, until = window.bounds()
        agent_name: str | None = None
        causal_budget_id: str | None = None
        if scope == "agent":
            agent_name = require_clean_nonblank(key or "", "key")
        elif scope == "causal":
            causal_budget_id = require_clean_nonblank(key or "", "key")
        elif scope != "app":
            raise ValueError(f"Unsupported budget scope: {scope}")

        records = []
        after_sequence: int | None = None
        while True:
            page = await self._session_store.query_events(
                EventQuery(
                    event_types=(
                        EventType.MODEL_COMPLETED,
                        EventType.MODEL_ERROR,
                        EventType.MODEL_ATTEMPT_DISCARDED,
                        EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED,
                    ),
                    causal_budget_id=causal_budget_id,
                    agent_name=agent_name,
                    since=since,
                    until=until,
                    after_sequence=after_sequence,
                    limit=5000,
                )
            )
            if not page:
                break
            records.extend(page)
            after_sequence = page[-1].sequence
            if len(page) < 5000:
                break
        return [copy_event(record.event) for record in records]

    async def read_cost_for_budget(
        self,
        *,
        scope: BudgetScope,
        key: str | None,
        window: BudgetWindow,
        pricing: PriceBook,
        currency: str = "USD",
        now: datetime | None = None,
        additional_events: tuple[Event, ...] = (),
        previous: CostAccountingSnapshot | None = None,
        reported_charges: bool = False,
    ) -> CostAccountingSnapshot:
        from cayu.runtime._cost_accounting_refresh import budget_cost_window

        copied_window = copy_budget_window(window)
        query = _budget_cost_query(scope=scope, key=key, window=copied_window, now=now)
        with budget_cost_window(copied_window.storage_key):
            return await self._session_store.read_cost_accounting(
                query,
                pricing,
                currency=currency,
                additional_events=additional_events,
                previous=previous,
                **({"reported_charges": True} if reported_charges else {}),
            )


def _budget_cost_query(
    *, scope: BudgetScope, key: str | None, window: BudgetWindow, now: datetime | None
):
    from cayu.sessions.event_queries import EventQuery

    since, until = copy_budget_window(window).bounds(now)
    if scope not in {"app", "agent", "causal"}:
        raise ValueError(f"Unsupported budget scope: {scope}")
    if scope != "app":
        key = require_clean_nonblank(key or "", "key")
    return EventQuery(
        causal_budget_id=key if scope == "causal" else None,
        agent_name=key if scope == "agent" else None,
        since=since,
        until=until,
    )


class InMemoryBudgetLedger(BudgetLedger):
    """In-memory reservation ledger for single-process apps and tests."""

    _producer_budget_readback_version = 1
    _reads_managed_amounts = True
    _records_opening_spend = True
    _keeps_pending_charges = True

    def __init__(
        self,
        *,
        clock: Callable[[], datetime] | None = None,
        reservation_ttl_seconds: int | None = DEFAULT_RESERVATION_TTL_SECONDS,
    ) -> None:
        self._records: dict[str, BudgetReservationRecord] = {}
        self._reservation_ids_by_session: dict[str, list[str]] = {}
        # The latest amount given for a managed limit, by application and limit.
        self._managed_amounts: dict[tuple[str, str], tuple[ManagedAmountAnswer, ...]] = {}
        # Self-hosted amounts keyed by (application_name, limit_name).
        self._set_amounts: dict[tuple[str, str], StoredSetAmount] = {}
        self._settlements: dict[str, BudgetSettlementRecord] = {}
        # A settled call's requests whose charge came, or comes, after its answer.
        self._charges: dict[str, dict[str, KeptCharge]] = {}
        self._lock = asyncio.Lock()
        self._clock = utc_clock(clock)
        self._reservation_ttl_seconds = _validate_reservation_ttl(reservation_ttl_seconds)

    async def _require_registered_budget_binding(
        self, *, binding_id: str, authority_digest: str, allowance: int
    ) -> None:
        from cayu.budgets._reservation_scan import (
            binding_read_expectation,
            require_binding_readback,
        )

        binding_id, digest, allowance = binding_read_expectation(
            binding_id, authority_digest, allowance
        )
        state = _budget_ledger_binding_registration_state(self)
        with state.lock:
            found = state.bindings.get(binding_id)
            require_binding_readback(None if found is None else found[:2], (digest, allowance))

    async def reserve_batch(
        self,
        *,
        members: tuple[BudgetBatchMember, ...],
        binding_id: str | None = None,
        binding_authority_digest: str | None = None,
        binding_allowance: int | None = None,
        binding_consumption_id: str | None = None,
    ) -> BudgetBatchResult:
        from cayu.budgets._batch import (
            BudgetBatchResult,
            batch_failure,
            prepare_batch,
            replay_batch,
            stamp_batch,
        )

        members = prepare_batch(members)
        async with self._lock:
            now = self._clock()
            replay = replay_batch(
                members, tuple(self._records.get(m.record.reservation_id) for m in members)
            )
            if replay is not None:
                return replay
            pending_binding_consumption: tuple[str, set[str]] | None = None
            if binding_id is not None:
                if not all(
                    value is not None
                    for value in (
                        binding_authority_digest,
                        binding_allowance,
                        binding_consumption_id,
                    )
                ):
                    raise ValueError("Complete binding consumption identity is required.")
                assert type(binding_allowance) is int
                registration = _budget_ledger_binding_registration_state(self).bindings.get(
                    binding_id
                )
                if registration is None or registration[:2] != (
                    binding_authority_digest,
                    binding_allowance,
                ):
                    raise BudgetBindingRegistrationConflict(
                        "Budget binding is not registered exactly."
                    )
                consumed = registration[2]
                if binding_consumption_id not in consumed:
                    if len(consumed) >= binding_allowance:
                        raise BudgetBindingAllowanceExhausted(
                            "Budget binding allowance is exhausted."
                        )
                    pending_binding_consumption = (cast("str", binding_consumption_id), consumed)
            projected_usage: list[Decimal] = []
            members = tuple(
                replace(member, limit=self._at_stored_amount_unlocked(member.limit, now))
                for member in members
            )
            for member in members:
                self._reap_expired_unlocked(now, limit=member.limit)
                used = _ledger_used_amount(
                    self._records.values(),
                    limit=member.limit,
                    now=now,
                    kept_charges=self._charges,
                )
                failure = batch_failure(
                    member,
                    used,
                )
                if failure is not None:
                    return BudgetBatchResult((), failure=failure)
                projected_usage.append(used + member.record.reserved_amount)
            if pending_binding_consumption is not None:
                consumption_id, consumed = pending_binding_consumption
                consumed.add(consumption_id)
            result = stamp_batch(members, now, tuple(projected_usage))
            self._records.update(
                {r.reservation_id: r.model_copy(deep=True) for r in result.records}
            )
            for record in result.records:
                insort(
                    self._reservation_ids_by_session.setdefault(record.session_id, []),
                    record.reservation_id,
                )
            return result

    async def _record_opening_spend(
        self, *, limit: _EffectiveBudgetLimit, window_start: datetime, amount: Decimal
    ) -> Decimal:
        from cayu.budgets._opening_spend import (
            opening_spend_record,
            validate_existing_opening_spend,
        )

        record = opening_spend_record(limit, window_start=window_start, amount=amount)
        async with self._lock:
            existing = self._records.get(record.reservation_id)
            if existing is None:
                self._records[record.reservation_id] = record.model_copy(deep=True)
                insort(
                    self._reservation_ids_by_session.setdefault(record.session_id, []),
                    record.reservation_id,
                )
                return record.reserved_amount
            standing = validate_existing_opening_spend(existing, record)
            if record.reserved_amount > standing:
                self._records[record.reservation_id] = record.model_copy(deep=True)
                return record.reserved_amount
            return standing

    async def _completed_settled_amount(
        self, *, limit: _EffectiveBudgetLimit, since: datetime | None, until: datetime | None
    ) -> Decimal:
        since_utc = None if since is None else _utc_datetime(since, "since")
        until_utc = None if until is None else _utc_datetime(until, "until")
        async with self._lock:
            return _exact_sum(
                record.actual_amount or Decimal("0")
                for record in self._records.values()
                if record.budget_limit_id == limit.budget_limit_id
                and record.status == "reconciled"
                and (since_utc is None or record.updated_at >= since_utc)
                and (until_utc is None or record.updated_at < until_utc)
                and (
                    (settled := self._settlements.get(budget_settlement_id(record.reservation_id)))
                    is None
                    or settled.settlement_kind != "conservative"
                )
            )

    @property
    def reservation_ttl_seconds(self) -> int | None:
        return self._reservation_ttl_seconds

    async def reserve(
        self,
        *,
        reservation_id: str | None = None,
        limit: BudgetLimit,
        session_id: str,
        agent_name: str,
        provider_name: str,
        model: str,
        model_attempt_identity: ModelAttemptIdentity,
        environment_name: str | None = None,
        settlement_event_payload: dict[str, Any] | None = None,
        settlement_fallback: BudgetSettlementFallback | None = None,
        requested_amount: Decimal | None = None,
        billing_identity: BillingIdentity | None = None,
        effective_at: datetime | None = None,
    ) -> BudgetReservationResult:
        reservation_id = (
            new_budget_reservation_id()
            if reservation_id is None
            else require_clean_nonblank(reservation_id, "reservation_id")
        )
        limit = _ensure_effective_budget_limit(
            limit,
            identity_namespace="app_policy",
        )
        session_id = require_clean_nonblank(session_id, "session_id")
        agent_name = require_clean_nonblank(agent_name, "agent_name")
        provider_name = require_clean_nonblank(provider_name, "provider_name")
        model = require_clean_nonblank(model, "model")
        if environment_name is not None:
            environment_name = require_clean_nonblank(environment_name, "environment_name")
        durable_billing_identity = copy_billing_identity(billing_identity)
        durable_settlement_payload = copy_durable_json_object(
            settlement_event_payload or {},
            "settlement_event_payload",
        )
        model_attempt_identity = copy_model_attempt_identity(model_attempt_identity)
        async with self._lock:
            now = self._clock()
            durable_settlement_fallback = (
                BudgetSettlementFallback(
                    settled_at=now,
                    expiration_reason=(
                        None
                        if self._reservation_ttl_seconds is None
                        else _expired_reservation_reason(self._reservation_ttl_seconds)
                    ),
                )
                if settlement_fallback is None
                else copy_budget_settlement_fallback(settlement_fallback)
            )
            pricing_effective_at = (
                now if effective_at is None else _utc_datetime(effective_at, "effective_at")
            )
            request = (
                _budget_reservation_amount(
                    limit=limit,
                    provider_name=provider_name,
                    model=model,
                    effective_at=pricing_effective_at,
                    billing_identity=durable_billing_identity,
                )
                if requested_amount is None
                else _validate_amount(requested_amount, "requested_amount")
            )
            self._reap_expired_unlocked(now, limit=limit)
            current = _ledger_used_amount(
                self._records.values(),
                limit=limit,
                now=now,
                kept_charges=self._charges,
            )
            projected = current + request
            limit = self._at_stored_amount_unlocked(limit, now)
            if projected > limit.max_estimated_cost:
                return _reservation_result(
                    limit=limit,
                    model_attempt_identity=model_attempt_identity,
                    accepted=False,
                    requested=request,
                    actual=projected,
                    message=(
                        "Budget reservation failed: "
                        f"{projected} > {limit.max_estimated_cost} {limit.currency}."
                    ),
                )
            record = BudgetReservationRecord(
                reservation_id=reservation_id,
                budget_limit_id=limit.budget_limit_id,
                model_step_id=model_attempt_identity.model_step_id,
                model_attempt_id=model_attempt_identity.model_attempt_id,
                scope=limit.scope,
                key=limit.key,
                window=limit.window,
                currency=limit.currency,
                session_id=session_id,
                agent_name=agent_name,
                environment_name=environment_name,
                provider_name=provider_name,
                model=model,
                billing_identity=durable_billing_identity,
                settlement_event_payload=durable_settlement_payload,
                settlement_fallback=durable_settlement_fallback,
                reserved_amount=request,
                created_at=now,
                updated_at=now,
            )
            if record.reservation_id in self._records:
                raise BudgetReservationIdentityConflict(
                    "Budget ledger reused a reservation identity."
                )
            self._records[record.reservation_id] = record.model_copy(deep=True)
            insort(
                self._reservation_ids_by_session.setdefault(record.session_id, []),
                record.reservation_id,
            )
            return _reservation_result(
                limit=limit,
                model_attempt_identity=model_attempt_identity,
                accepted=True,
                requested=request,
                actual=projected,
                message=(
                    f"Budget reserved: {request} {limit.currency} for {provider_name}/{model}."
                ),
                record=record,
            )

    async def mark_dispatched(
        self,
        *,
        reservation_ids: tuple[str, ...],
        dispatch_id: str,
        dispatched_at: datetime | None = None,
    ) -> tuple[BudgetReservationRecord, ...]:
        reservation_ids = _validate_reservation_id_batch(reservation_ids)
        dispatch_id = require_clean_nonblank(dispatch_id, "dispatch_id")
        supplied_dispatched_at = (
            None if dispatched_at is None else _utc_datetime(dispatched_at, "dispatched_at")
        )
        async with self._lock:
            now = self._clock()
            marked_at = now if supplied_dispatched_at is None else supplied_dispatched_at
            records: list[BudgetReservationRecord] = []
            for reservation_id in reservation_ids:
                record = self._records.get(reservation_id)
                if record is None:
                    raise KeyError(f"Budget reservation not found: {reservation_id}")
                if record.dispatch_id is not None and record.dispatch_id != dispatch_id:
                    raise ValueError(
                        f"Budget reservation has a conflicting dispatch: {reservation_id}"
                    )
                if record.dispatch_id is None and record.status != "active":
                    raise ValueError(f"Budget reservation is not active: {reservation_id}")
                if record.dispatch_id is None and _reservation_is_expired(
                    record,
                    now=now,
                    ttl_seconds=self._reservation_ttl_seconds,
                ):
                    raise ValueError(f"Budget reservation has expired: {reservation_id}")
                records.append(record)
            dispatched_records = tuple(
                (
                    record
                    if record.dispatch_id is not None
                    else record.model_copy(
                        update={"dispatch_id": dispatch_id, "dispatched_at": marked_at},
                        deep=True,
                    )
                )
                for record in records
            )
            for record in dispatched_records:
                self._records[record.reservation_id] = record
            return tuple(record.model_copy(deep=True) for record in dispatched_records)

    async def release_pre_provider_dispatch(
        self,
        *,
        reservation_ids: tuple[str, ...],
        dispatch_id: str,
        reason: str,
        occurred_at: datetime | None = None,
    ) -> tuple[BudgetReconciliation, ...]:
        reservation_ids = _validate_reservation_id_batch(reservation_ids)
        dispatch_id = require_clean_nonblank(dispatch_id, "dispatch_id")
        reason = require_clean_nonblank(reason, "reason")
        released_at = (
            _utc_datetime(occurred_at, "occurred_at") if occurred_at is not None else self._clock()
        )
        async with self._lock:
            records = tuple(self._records.get(reservation_id) for reservation_id in reservation_ids)
            for reservation_id, record in zip(reservation_ids, records, strict=True):
                if record is None:
                    raise KeyError(f"Budget reservation not found: {reservation_id}")
                if record.dispatch_id not in {None, dispatch_id}:
                    raise ValueError(
                        f"Budget reservation has a conflicting dispatch: {reservation_id}"
                    )
                if record.status not in {"active", "released"}:
                    raise ValueError(f"Budget reservation is not active: {reservation_id}")
            released_records = tuple(
                _released_record(record, reason=reason, updated_at=released_at)
                for record in records
                if record is not None
            )
            reconciliations = tuple(
                _reconciliation_from_record(record, settlement_kind="released")
                for record in released_records
            )
            for original, released, reconciliation in zip(
                records,
                released_records,
                reconciliations,
                strict=True,
            ):
                if original is None:  # pragma: no cover - validated above
                    raise RuntimeError("Budget reservation disappeared during release.")
                self._store_settlement_unlocked(_budget_settlement_record(original, reconciliation))
                self._records[released.reservation_id] = released
            return tuple(item.model_copy(deep=True) for item in reconciliations)

    async def heartbeat(self, *, reservation_id: str) -> bool:
        reservation_id = require_clean_nonblank(reservation_id, "reservation_id")
        async with self._lock:
            now = self._clock()
            record = self._records.get(reservation_id)
            if record is None:
                raise KeyError(f"Budget reservation not found: {reservation_id}")
            if record.status != "active" or _reservation_is_expired(
                record,
                now=now,
                ttl_seconds=self._reservation_ttl_seconds,
            ):
                return False
            self._records[reservation_id] = record.model_copy(
                update={"updated_at": now},
                deep=True,
            )
            return True

    async def reconcile(
        self,
        *,
        reservation_id: str,
        actual_amount: Decimal,
        settlement_kind: Literal["completed", "conservative"] = "completed",
        reason: str | None = None,
        occurred_at: datetime | None = None,
        billing_identity: BillingIdentity | None = None,
        pricing: BudgetReconciliationPricing | None = None,
    ) -> BudgetReconciliation:
        reservation_id = require_clean_nonblank(reservation_id, "reservation_id")
        actual_amount = _validate_amount(actual_amount, "actual_amount")
        reconciled_at = _utc_datetime(occurred_at, "occurred_at") if occurred_at else self._clock()
        async with self._lock:
            record = self._reconcilable_record(reservation_id)
            reconciled = _reconciled_record(
                record,
                actual_amount=actual_amount,
                reason=reason,
                updated_at=reconciled_at,
                billing_identity=billing_identity,
            )
            reconciliation = _reconciliation_from_record(
                reconciled,
                settlement_kind=settlement_kind,
                pricing=pricing,
            )
            settlement = _budget_settlement_record(record, reconciliation)
            self._store_settlement_unlocked(settlement)
            self._records[reservation_id] = reconciled
            return reconciliation.model_copy(deep=True)

    async def release(
        self,
        *,
        reservation_id: str,
        reason: str,
        occurred_at: datetime | None = None,
    ) -> BudgetReconciliation:
        reservation_id = require_clean_nonblank(reservation_id, "reservation_id")
        reason = require_clean_nonblank(reason, "reason")
        released_at = (
            _utc_datetime(occurred_at, "occurred_at") if occurred_at is not None else self._clock()
        )
        async with self._lock:
            record = self._releasable_record(reservation_id)
            released = _released_record(
                record,
                reason=reason,
                updated_at=released_at,
            )
            reconciliation = _reconciliation_from_record(
                released,
                settlement_kind="released",
            )
            settlement = _budget_settlement_record(record, reconciliation)
            self._store_settlement_unlocked(settlement)
            self._records[reservation_id] = released
            return reconciliation.model_copy(deep=True)

    async def _keep_pending_charge(
        self,
        *,
        reservation_id: str,
        request_id: str,
        provider_name: str,
        counted_amount: Decimal,
        estimated_amount: Decimal | None,
    ) -> None:
        async with self._lock:
            if reservation_id in self._records:
                kept = self._charges.setdefault(reservation_id, {})
                kept.setdefault(
                    request_id, KeptCharge(provider_name, counted_amount, estimated_amount)
                )

    def _kept_charges_unlocked(
        self, limit: _EffectiveBudgetLimit
    ) -> Iterable[tuple[str, str, KeptCharge]]:
        """The kept charges in the limit's current window, the oldest call first."""

        since, until = limit.window.bounds(now=self._clock())
        records = sorted(
            (
                record
                for record in map(self._records.__getitem__, self._charges)
                if _reservation_matches_limit(record, limit)
                and _reservation_share(record, since=since, until=until, expired_before=None)[0]
                == "settled"
            ),
            key=lambda record: (record.created_at, record.reservation_id),
        )
        for record in records:
            for request_id, kept in sorted(self._charges[record.reservation_id].items()):
                yield record.reservation_id, request_id, kept

    async def _pending_charges(self, limit: _EffectiveBudgetLimit) -> tuple[PendingCharge, ...]:
        async with self._lock:
            return tuple(
                PendingCharge(reservation_id, request_id, kept.provider_name, kept.counted_amount)
                for reservation_id, request_id, kept in self._kept_charges_unlocked(limit)
                if kept.charged_amount is None
            )

    async def _estimate_correction(self, limit: _EffectiveBudgetLimit) -> Decimal:
        async with self._lock:
            return correction(
                (kept.estimated_amount, kept.charged_amount)
                for _, _, kept in self._kept_charges_unlocked(limit)
                if kept.estimated_amount is not None
            )

    async def _settle_pending_charge(
        self, *, reservation_id: str, request_id: str, amount: Decimal, outcome: ChargeOutcome
    ) -> RequestChargeSettlement:
        async with self._lock:
            kept = self._charges[reservation_id][request_id]
            changed = kept.outcome is None
            if changed:
                kept.charged_amount = amount
                kept.outcome = outcome
            return _standing(kept, changed=changed)

    async def _settle_by_hand(
        self,
        *,
        reservation_id: str,
        request_id: str,
        amount: Decimal | None,
        settled_by: str,
        reason: str,
    ) -> RequestChargeSettlement:
        async with self._lock:
            kept = self._charges.get(reservation_id, {})[request_id]
            changed = kept.outcome in (None, *WITHOUT_AMOUNT)
            if changed:
                kept.charged_amount = kept.counted_amount if amount is None else amount
                kept.outcome, kept.settled_by, kept.reason = "by_hand", settled_by, reason
            return _standing(kept, changed=changed)

    async def _read_late_charges(self, query: LateChargeQuery) -> LateChargeRows:
        from cayu.budgets.request_charge_reads import LateChargeRow, LateChargeRows

        after = None
        if query.after is not None:
            after = (query.after.created_at, query.after.reservation_id, query.after.request_id)
        async with self._lock:
            rows = nsmallest(
                query.limit + 1,
                (
                    LateChargeRow(
                        record,
                        request_id,
                        kept.provider_name,
                        kept.counted_amount,
                        kept.charged_amount,
                        kept.outcome,
                        kept.settled_by,
                        kept.reason,
                    )
                    for record in map(self._records.__getitem__, self._charges)
                    if record.status == "reconciled"
                    and (record.scope, record.key) == (query.scope, query.key)
                    for request_id, kept in self._charges[record.reservation_id].items()
                    if query.request_id in (None, request_id)
                    and query.provider_name in (None, kept.provider_name)
                    and (query.include_settled or kept.outcome in (None, *WITHOUT_AMOUNT))
                    and (
                        after is None
                        or (record.created_at, record.reservation_id, request_id) > after
                    )
                ),
                key=_late_charge_position,
            )
            rows = [row._replace(record=row.record.model_copy(deep=True)) for row in rows]
            return LateChargeRows(rows, self._clock())

    async def load_settlement(self, settlement_id: str) -> BudgetSettlementRecord | None:
        settlement_id = require_clean_nonblank(settlement_id, "settlement_id")
        async with self._lock:
            settlement = self._settlements.get(settlement_id)
            return None if settlement is None else settlement.model_copy(deep=True)

    async def load_reservation(
        self,
        reservation_id: str,
    ) -> BudgetReservationRecord | None:
        reservation_id = require_clean_nonblank(reservation_id, "reservation_id")
        async with self._lock:
            record = self._records.get(reservation_id)
            return None if record is None else record.model_copy(deep=True)

    async def _scan_reservation_records(
        self, *, session_id: str, after: str | None = None, limit: int = 128
    ) -> tuple[BudgetReservationRecord, ...]:
        from cayu.budgets._reservation_scan import reservation_scan_bounds

        session_id = require_clean_nonblank(session_id, "session_id")
        after, limit = reservation_scan_bounds(after, limit)
        async with self._lock:
            indexed = self._reservation_ids_by_session.get(session_id, [])
            start = 0 if after is None else bisect_right(indexed, after)
            keys = indexed[start : start + limit]
            return tuple(self._records[key].model_copy(deep=True) for key in keys)

    async def _count_key_reservations(
        self, scope: BudgetScope, key: str | None
    ) -> dict[tuple[str, str, str], _CountedReservations]:
        async with self._lock:
            now = self._clock()
            by_limit: dict[tuple[str, str, str], list[BudgetReservationRecord]] = {}
            for record in self._records.values():
                if record.scope == scope and record.key == key:
                    limit = (record.budget_limit_id, record.window.storage_key, record.currency)
                    by_limit.setdefault(limit, []).append(record)
            return {
                limit: _counted_reservations(
                    records,
                    window=records[0].window,
                    now=now,
                    expired_before=_expired_before(now, self._reservation_ttl_seconds),
                    kept_charges=self._charges,
                )
                for limit, records in by_limit.items()
            }

    async def _read_key_reservations(self, query: ReservationListQuery) -> ReservationRows:
        from cayu.budgets.reservation_reads import ReservationRows

        def position(record: BudgetReservationRecord) -> tuple[datetime, str]:
            return record.created_at, record.reservation_id

        async with self._lock:
            now = self._clock()
            records = nsmallest(
                query.limit + 1,
                (
                    record
                    for record in self._records.values()
                    if record.scope == query.scope
                    and record.key == query.key
                    and query.agent_name in (None, record.agent_name)
                    and query.status in (None, record.status)
                    and (
                        query.after is None
                        or position(record) > (query.after.created_at, query.after.reservation_id)
                    )
                ),
                key=position,
            )
            rows = []
            for record in records:
                settled = self._settlements.get(budget_settlement_id(record.reservation_id))
                kind = None if settled is None else settled.settlement_kind
                changed = kept_correction(self._charges.get(record.reservation_id))
                rows.append((record.model_copy(deep=True), kind, changed))
            return ReservationRows(rows, accounting_now=now, lease_now=now)

    async def list_pending_settlements(
        self,
        *,
        session_id: str | None = None,
        after: BudgetSettlementCursor | None = None,
        limit: int = 100,
    ) -> list[BudgetSettlementRecord]:
        if session_id is not None:
            session_id = require_clean_nonblank(session_id, "session_id")
        after = _copy_budget_settlement_cursor(after)
        limit = _validate_settlement_page_limit(limit)
        async with self._lock:
            settlements = sorted(
                (
                    settlement
                    for settlement in self._settlements.values()
                    if not settlement.event_published
                    and (session_id is None or settlement.session_id == session_id)
                    and (
                        after is None
                        or (
                            settlement.reconciliation.settled_at,
                            settlement.settlement_id,
                        )
                        > (after.settled_at, after.settlement_id)
                    )
                ),
                key=lambda settlement: (
                    settlement.reconciliation.settled_at,
                    settlement.settlement_id,
                ),
            )
            return [item.model_copy(deep=True) for item in settlements[:limit]]

    async def mark_settlement_event_published(
        self,
        *,
        settlement_id: str,
        event_id: str,
    ) -> BudgetSettlementRecord:
        settlement_id = require_clean_nonblank(settlement_id, "settlement_id")
        event_id = require_clean_nonblank(event_id, "event_id")
        async with self._lock:
            settlement = self._settlements.get(settlement_id)
            if settlement is None:
                raise KeyError(f"Budget settlement not found: {settlement_id}")
            if settlement.event.id != event_id:
                raise ValueError(
                    "Budget settlement event acknowledgement has conflicting identity."
                )
            if not settlement.event_published:
                settlement = settlement.model_copy(update={"event_published": True}, deep=True)
                self._settlements[settlement_id] = settlement
            return settlement.model_copy(deep=True)

    async def _learn_managed_amounts(self, limits: tuple[_EffectiveBudgetLimit, ...]) -> None:
        async with self._lock:
            now = self._clock()
            for limit in limits:
                managed = limit.managed_amount
                if managed is None or managed.answer is None:
                    continue
                key = (managed.application_id, limit.budget_limit_id)
                self._managed_amounts[key] = kept_answers(
                    self._managed_amounts.get(key, ()), managed.answer, now=now
                )

    async def _read_set_amount(
        self, application_name: str, limit_name: str
    ) -> StoredSetAmount | None:
        async with self._lock:
            return self._set_amounts.get((application_name, limit_name))

    async def _write_set_amount(
        self,
        application_name: str,
        limit_name: str,
        amount: Decimal | None,
        *,
        expected_revision: int,
        set_by: str,
    ) -> tuple[bool, StoredSetAmount | None]:
        key = (application_name, limit_name)
        async with self._lock:
            current = self._set_amounts.get(key)
            current_revision = 0 if current is None else current.revision
            if current_revision != expected_revision:
                return False, current
            stored = StoredSetAmount(
                amount=amount,
                revision=current_revision + 1,
                set_by=set_by,
                set_at=self._clock(),
            )
            self._set_amounts[key] = stored
            return True, stored

    def _at_stored_amount_unlocked(
        self, limit: _EffectiveBudgetLimit, now: datetime
    ) -> _EffectiveBudgetLimit:
        managed = limit.managed_amount
        if managed is None:
            return limit
        if managed.limit_name is not None:
            return _limit_at_set_amount(
                limit, self._set_amounts.get((managed.application_id, managed.limit_name))
            )
        key = (managed.application_id, limit.budget_limit_id)
        return _limit_at_stored_amount(limit, self._managed_amounts.get(key, ()), now=now)

    def _store_settlement_unlocked(self, settlement: BudgetSettlementRecord) -> None:
        existing = self._settlements.get(settlement.settlement_id)
        if existing is None:
            self._settlements[settlement.settlement_id] = settlement.model_copy(deep=True)
            return
        expected = existing.model_copy(update={"event_published": False}, deep=True)
        if expected != settlement:
            raise ValueError(
                f"Budget reservation has a conflicting settlement: {settlement.reservation_id}"
            )

    def _reap_expired_unlocked(
        self,
        now: datetime,
        *,
        limit: _EffectiveBudgetLimit,
    ) -> None:
        if self._reservation_ttl_seconds is None:
            return
        for reservation_id, record in self._records.items():
            if (
                record.status != "active"
                or record.dispatch_id is not None
                or not _reservation_matches_limit(record, limit)
                or not _reservation_is_expired(
                    record,
                    now=now,
                    ttl_seconds=self._reservation_ttl_seconds,
                )
            ):
                continue
            released = _released_record(
                record,
                reason=(
                    record.settlement_fallback.expiration_reason
                    or _expired_reservation_reason(self._reservation_ttl_seconds)
                ),
                updated_at=now,
            )
            reconciliation = _reconciliation_from_record(
                released,
                settlement_kind="released",
            )
            self._store_settlement_unlocked(_budget_settlement_record(record, reconciliation))
            self._records[reservation_id] = released

    def _active_record(self, reservation_id: str) -> BudgetReservationRecord:
        record = self._records.get(reservation_id)
        if record is None:
            raise KeyError(f"Budget reservation not found: {reservation_id}")
        if record.status != "active":
            raise ValueError(f"Budget reservation is not active: {reservation_id}")
        return record

    def _releasable_record(self, reservation_id: str) -> BudgetReservationRecord:
        record = self._records.get(reservation_id)
        if record is None:
            raise KeyError(f"Budget reservation not found: {reservation_id}")
        if record.status == "active" and record.dispatch_id is not None:
            raise ValueError(f"Dispatched budget reservation cannot be released: {reservation_id}")
        if record.status in {"active", "released"}:
            return record
        raise ValueError(f"Budget reservation is not active: {reservation_id}")

    def _reconcilable_record(self, reservation_id: str) -> BudgetReservationRecord:
        record = self._records.get(reservation_id)
        if record is None:
            raise KeyError(f"Budget reservation not found: {reservation_id}")
        if record.status in {"active", "reconciled"}:
            return record
        raise ValueError(f"Budget reservation is not active: {reservation_id}")


def copy_budget_reservation(reservation: BudgetReservation) -> BudgetReservation:
    if type(reservation) is not BudgetReservation:
        raise TypeError("reservation must be a BudgetReservation.")
    return BudgetReservation(
        max_input_tokens=reservation.max_input_tokens,
        max_output_tokens=reservation.max_output_tokens,
        max_cache_read_input_tokens=reservation.max_cache_read_input_tokens,
        max_cache_write_input_tokens=reservation.max_cache_write_input_tokens,
        max_web_search_calls=reservation.max_web_search_calls,
        settle=reservation.settle,
    )


def settles_at_reported_charge(limit: BudgetLimit) -> bool:
    return limit.reservation is not None and limit.reservation.settle == "reported"


def copy_budget_window(value: BudgetWindow | Mapping[str, Any] | str | None) -> BudgetWindow:
    if value is None:
        return BudgetWindow.all_time()
    if type(value) is BudgetWindow:
        return BudgetWindow.model_validate(value.model_dump(mode="python"))
    if isinstance(value, str):
        return _budget_window_from_string(value)
    if isinstance(value, Mapping):
        return BudgetWindow.model_validate(dict(value))
    raise TypeError("Budget window must be a BudgetWindow, mapping, string, or None.")


def events_for_budget_window(
    events: Iterable[Event],
    window: BudgetWindow | Mapping[str, Any] | str | None,
    *,
    now: datetime | None = None,
) -> list[Event]:
    window = copy_budget_window(window)
    since, until = window.bounds(now=now)
    copied = [copy_event(event) for event in events]
    if since is None and until is None:
        return copied
    return [event for event in copied if _event_in_window(event, since=since, until=until)]


def copy_budget_limit(limit: BudgetLimit) -> BudgetLimit:
    return _copy_budget_limit(limit)


def copy_budget_policy(policy: BudgetPolicy | None) -> BudgetPolicy | None:
    if policy is None:
        return None
    if type(policy) is not BudgetPolicy:
        raise TypeError("Budget policy must be a BudgetPolicy instance.")
    return BudgetPolicy(limits=tuple(_copy_budget_limit(limit) for limit in policy.limits))


def copy_budget_limits(
    limits: Iterable[BudgetLimit | Mapping[str, Any]] | None,
    *,
    field_name: str = "budget_limits",
) -> tuple[BudgetLimit, ...]:
    if limits is None:
        return ()
    if isinstance(limits, str | bytes):
        raise ValueError(f"{field_name} must be an iterable of BudgetLimit values.")
    return tuple(_coerce_budget_limit(limit) for limit in limits)


# Request-scoped budget limits one request may carry. Model completion recovery
# stores a run's limits with the same bound, so an admitted run cannot fail at
# its first model step.
MAX_REQUEST_BUDGET_LIMITS = 1024
# Model steps that may finish offline (background provider operations, tool
# completion, external waits) persist a 2 MiB recovery record. It copies the
# run's request limits, price books included, plus each reserving limit's own
# copy. This is the share of that record they may use, checked when a session's
# execution profile is resolved so the run fails there rather than at a step.
MODEL_COMPLETION_RECOVERY_BUDGET_LIMITS_MAX_BYTES = 1536 * 1024


def require_budget_limits_fit_model_completion_recovery(
    *,
    request_limits: Iterable[BudgetLimit | Mapping[str, Any]] | None,
    policy: BudgetPolicy | None,
    agent_name: str,
    causal_budget_id: str | None,
) -> None:
    """Reject run limits whose copies can't fit a model step's recovery record."""
    request = _effective_budget_limits(
        copy_request_budget_limits(request_limits),
        identity_namespace="request",
    )
    policy = copy_budget_policy(policy)
    reserving_policy = (
        ()
        if policy is None
        else tuple(
            limit
            for limit in _effective_budget_limits(policy.limits, identity_namespace="app_policy")
            if limit.reservation is not None
            and (
                limit.scope == "app"
                or (limit.scope == "agent" and limit.key == agent_name)
                or (limit.scope == "causal" and limit.key == causal_budget_id)
            )
        )
    )
    size = 0
    for limit, copies in chain(
        ((limit, 1 + (limit.reservation is not None)) for limit in request),
        ((limit, 1) for limit in reserving_policy),
    ):
        dumped = limit.model_dump(mode="json")
        size += copies * len(canonical_durable_json_bytes(dumped, "budget_limit"))
    if size > MODEL_COMPLETION_RECOVERY_BUDGET_LIMITS_MAX_BYTES:
        raise ValueError(
            f"Budget limits take {size} bytes in a model step's recovery record, over "
            f"the {MODEL_COMPLETION_RECOVERY_BUDGET_LIMITS_MAX_BYTES}-byte limit; "
            "use smaller price books."
        )


def copy_request_budget_limits(
    limits: Iterable[BudgetLimit | Mapping[str, Any]] | None,
) -> tuple[BudgetLimit, ...]:
    """Copy per-request budget limits, allowing reservations on shared scopes.

    Request limits scoped ``app``/``agent``/``causal`` may configure a
    reservation: those budgets are shared across sessions, so the runtime
    routes them through the atomic budget ledger before each model step,
    keeping concurrent sessions from jointly overshooting the limit.

    ``session``/``run`` scoped limits must not reserve. They are accounted
    from a single session's own event stream, and a session executes its
    model steps sequentially, so there is no cross-session race to close.
    Without a reservation the residual race for those scopes is only the
    usage of the one model step that is in flight when the read-then-act
    check passes.
    """
    if (
        type(limits) in (list, tuple)
        and len(cast("list | tuple", limits)) > MAX_REQUEST_BUDGET_LIMITS
    ):
        raise ValueError(
            f"budget_limits cannot contain more than {MAX_REQUEST_BUDGET_LIMITS} limits."
        )
    copied = copy_budget_limits(limits, field_name="budget_limits")
    if len(copied) > MAX_REQUEST_BUDGET_LIMITS:
        raise ValueError(
            f"budget_limits cannot contain more than {MAX_REQUEST_BUDGET_LIMITS} limits."
        )
    for limit in copied:
        if (
            limit.reservation is not None
            and limit.scope in ("session", "run")
            and not _is_reserved_session_cap(limit)
            and fork_controller_total_owner(limit) is None
        ):
            raise ValueError(
                "Request budget limits must not use reservations for "
                f"{limit.scope!r} scope; reservations require a shared "
                "budget scope (app, agent, or causal)."
            )
    return copied


#: The owners of the caps the runtime builds for one session and reserves against before
#: each model step: a fork controller's per-fork cap, a knowledge recheck's cap and a
#: knowledge maintenance run's cap.
_RESERVED_SESSION_CAP_PREFIXES = (
    "fork_controller:",
    "knowledge_recheck:",
    "knowledge_maintenance_run:",
)


def reserved_session_cap(
    limit: BudgetLimit, *, owner: str, session_id: str, instance_id: str
) -> _EffectiveBudgetLimit:
    """A hard cap on one session incarnation's spend, with that incarnation's own ledger
    identity.

    The budget ledger counts reservations by limit identity, so the identity names the
    ``owner`` (``"fork_controller:<name>"`` or ``"knowledge_recheck:<check id>"``), the
    currency and the session's id and instance id: its reservations count only against
    this cap, and each model step reserves the cap's ``reservation`` before it is sent,
    refused when that would pass the cap. The identity does not depend on the amount,
    price book or reservation. The runtime adds it to a session's steps through its host
    limits (``RunLimitController.fork_lineage_budget_limits``).
    """

    if not owner.startswith(_RESERVED_SESSION_CAP_PREFIXES):
        raise ValueError("owner must name a fork controller or a knowledge run.")
    session_id = require_clean_nonblank(session_id, "session_id")
    instance_id = require_clean_nonblank(instance_id, "instance_id")
    [cap] = _effective_budget_limits(
        (limit,),
        identity_namespace=(
            f"{owner}:currency:{limit.currency}:session:{session_id}:instance:{instance_id}"
        ),
    )
    return cap


def _is_reserved_session_cap(limit: BudgetLimit) -> bool:
    """Whether a limit is one ``reserved_session_cap`` built, the session limits that
    reserve.

    Only the runtime builds them, with an identity namespaced to one owner and one
    session, so a ledger entry counts that session's reservations alone. Callers'
    request limits are plain ``BudgetLimit`` values and never match.
    """

    return (
        type(limit) is _EffectiveBudgetLimit
        and limit.scope == "session"
        and _is_reserved_session_cap_namespace(limit.identity_namespace)
    )


def _is_reserved_session_cap_namespace(namespace: str) -> bool:
    return namespace.startswith(_RESERVED_SESSION_CAP_PREFIXES) and ":session:" in namespace


_FORK_CONTROLLER_TOTAL_NAMESPACE_PREFIX = "fork_controller_total:"


def fork_controller_total_namespace(
    controller: str, currency: str, epoch: str | None = None, *, monthly: bool = False
) -> str:
    """Name the one ledger identity a controller's total shares across its lineage.

    The controller, currency and optional epoch are JSON-encoded, so no name
    can make the namespace ambiguous. Every session of the lineage gets the
    same identity, so the ledger counts all of their reservations against one
    total. Without an epoch the identity is ``[controller, currency]``; each
    epoch names a separate ledger entry for the same controller.
    """

    controller = require_clean_nonblank(controller, "controller")
    currency = require_clean_nonblank(currency, "currency")
    parts = [controller, currency]
    if epoch is not None:
        parts.append(require_clean_nonblank(epoch, "epoch"))
    if monthly:
        # An explicit epoch named like a month is still a different grant.
        if epoch is None:
            raise ValueError("A monthly controller total needs its resolved month.")
        parts.append("month")
    return _FORK_CONTROLLER_TOTAL_NAMESPACE_PREFIX + json.dumps(parts, separators=(",", ":"))


def _fork_controller_total_identity(limit: BudgetLimit) -> tuple[str, str | None] | None:
    if type(limit) is not _EffectiveBudgetLimit or limit.scope != "session":
        return None
    namespace = limit.identity_namespace
    if not namespace.startswith(_FORK_CONTROLLER_TOTAL_NAMESPACE_PREFIX):
        return None
    controller, _currency, *epoch = json.loads(
        namespace.removeprefix(_FORK_CONTROLLER_TOTAL_NAMESPACE_PREFIX)
    )
    return controller, (epoch[0] if epoch else None)


def fork_controller_total_owner(limit: BudgetLimit) -> str | None:
    """The controller whose lineage total ``limit`` is, or ``None`` for any other limit.

    Only the runtime builds a total, so a caller's plain ``BudgetLimit`` never matches.
    The owner is the controller whatever the total's epoch.
    """

    identity = _fork_controller_total_identity(limit)
    return None if identity is None else identity[0]


def fork_controller_total_epoch(limit: BudgetLimit) -> str | None:
    """The epoch of a controller total built with one, or ``None``."""

    identity = _fork_controller_total_identity(limit)
    return None if identity is None else identity[1]


def budget_limits_for_session(
    *,
    policy: BudgetPolicy | None,
    agent_name: str,
    causal_budget_id: str,
) -> tuple[_EffectiveBudgetLimit, ...]:
    policy = copy_budget_policy(policy)
    if policy is None:
        return ()
    agent_name = require_clean_nonblank(agent_name, "agent_name")
    causal_budget_id = require_clean_nonblank(causal_budget_id, "causal_budget_id")
    effective_limits = _effective_budget_limits(
        policy.limits,
        identity_namespace=_APP_POLICY_NAMESPACE,
    )
    matched: list[_EffectiveBudgetLimit] = []
    from cayu.sessions.fork_overlays import FORK_CONTROLLER_AGENT_SEPARATOR

    host_agent_name = agent_name.split(FORK_CONTROLLER_AGENT_SEPARATOR, 1)[0]
    if host_agent_name != agent_name and any(
        limit.scope == "agent" and limit.key == host_agent_name for limit in effective_limits
    ):
        # Agent-scoped usage is accounted by exact agent name. Refuse rather
        # than let a fork-controller body run outside its host agent's budget.
        raise ValueError(
            f"Agent-scoped budgets for {host_agent_name!r} do not yet cover its "
            "fork-controller bodies; use app or causal budgets for overlay forks."
        )
    for limit in effective_limits:
        if (
            limit.scope == "app"
            or (limit.scope == "agent" and limit.key == agent_name)
            or (limit.scope == "causal" and limit.key == causal_budget_id)
        ):
            matched.append(_copy_effective_budget_limit(limit))
    return tuple(matched)


def request_budget_limits_for_session(
    *,
    limits: Iterable[BudgetLimit | Mapping[str, Any]] | None,
    agent_name: str,
    causal_budget_id: str,
) -> tuple[_EffectiveBudgetLimit, ...]:
    copied = copy_request_budget_limits(limits)
    agent_name = require_clean_nonblank(agent_name, "agent_name")
    causal_budget_id = require_clean_nonblank(causal_budget_id, "causal_budget_id")
    effective_limits = _effective_budget_limits(
        copied,
        identity_namespace="request",
    )
    _validate_budget_limit_session_keys(
        effective_limits,
        agent_name=agent_name,
        causal_budget_id=causal_budget_id,
    )
    return effective_limits


def app_budget_execution_profile_ids(
    *, policy: BudgetPolicy | None, agent_name: str, causal_budget_id: str
) -> tuple[str, ...]:
    """What an execution profile records of the application's limits.

    The amount of one that reserves is read at each reservation, so it is left out: a
    paused session resumes under the amount the limit has then. Limits that differ in
    amount alone count here in the policy's order. The ledger's order goes by amount.
    """

    ids: list[str] = []
    earlier: Counter[str] = Counter()
    for limit in budget_limits_for_session(
        policy=policy, agent_name=agent_name, causal_budget_id=causal_budget_id
    ):
        if limit.reservation is None:
            ids.append(limit.definition_id)
            continue
        digests = _budget_limit_digests(limit, namespace=limit.identity_namespace)
        ids.append(
            _budget_limit_ledger_id(
                namespace=limit.identity_namespace,
                digests=digests,
                occurrences=limit.identity_occurrences,
                occurrence=earlier[digests.ledger],
            )
        )
        earlier[digests.ledger] += 1
    return tuple(ids)


def request_budget_execution_profile_ids(
    *,
    limits: Iterable[BudgetLimit | Mapping[str, Any]] | None,
    agent_name: str,
    causal_budget_id: str,
) -> tuple[str, ...]:
    """Bind policy semantics after validating runtime-owned causal membership.

    Ledger identities retain the exact causal key. Only profile material uses
    a structural current-scope key: a different session allocation must not
    change otherwise identical execution behavior. Foreign keys still fail
    before normalization, including during continuation and recovery.
    """

    effective = request_budget_limits_for_session(
        limits=limits,
        agent_name=agent_name,
        causal_budget_id=causal_budget_id,
    )
    normalized = tuple(
        _copy_budget_limit_definition(limit).model_copy(
            update={"key": "cayu:execution-profile:current-causal-scope"}
        )
        if limit.scope == "causal"
        else _copy_budget_limit_definition(limit)
        for limit in effective
    )
    return tuple(
        limit.budget_limit_id
        for limit in _effective_budget_limits(normalized, identity_namespace="request")
    )


def _operation_budget_limits_for_session(
    *,
    limits: Iterable[BudgetLimit | Mapping[str, Any]] | None,
    agent_name: str,
    causal_budget_id: str,
) -> tuple[_EffectiveBudgetLimit, ...]:
    """Verify resolved identities while assigning raw internal operation limits."""

    copied = copy_request_budget_limits(limits)
    agent_name = require_clean_nonblank(agent_name, "agent_name")
    causal_budget_id = require_clean_nonblank(causal_budget_id, "causal_budget_id")
    effective_limits = _effective_budget_limits(
        copied,
        identity_namespace="operation",
        preserve_effective=True,
    )
    _validate_budget_limit_session_keys(
        effective_limits,
        agent_name=agent_name,
        causal_budget_id=causal_budget_id,
    )
    return effective_limits


def _validate_budget_limit_session_keys(
    limits: Iterable[_EffectiveBudgetLimit],
    *,
    agent_name: str,
    causal_budget_id: str,
) -> None:
    """Ensure keyed limits cannot be applied to a different runtime scope."""

    agent_name = require_clean_nonblank(agent_name, "agent_name")
    causal_budget_id = require_clean_nonblank(causal_budget_id, "causal_budget_id")
    for limit in limits:
        if limit.scope == "agent" and limit.key != agent_name:
            raise ValueError(
                f"Request agent budget limit key {limit.key!r} does not match "
                f"session agent {agent_name!r}."
            )
        if limit.scope == "causal" and limit.key != causal_budget_id:
            raise ValueError(
                f"Request causal budget limit key {limit.key!r} does not match "
                f"session causal_budget_id {causal_budget_id!r}."
            )


def budget_check_from_events(
    *,
    limit: BudgetLimit,
    events: list[Event],
    provider_name: str | None = None,
    model: str | None = None,
    billing_identity_state: BillingIdentityState = UNRESOLVED_BILLING_IDENTITY,
    effective_at: datetime | None = None,
) -> BudgetCheck:
    if type(limit) not in {BudgetLimit, _EffectiveBudgetLimit}:
        raise TypeError("limit must be a BudgetLimit.")
    limit = _ensure_effective_budget_limit(
        limit,
        identity_namespace="app_policy",
    )
    summary = estimate_session_cost(
        session_id=_budget_summary_id(limit),
        events=events,
        pricing=limit.pricing,
        currency=limit.currency,
    )
    return budget_check_from_totals(
        limit=limit,
        summary=session_cost_totals(summary),
        provider_name=provider_name,
        model=model,
        billing_identity_state=billing_identity_state,
        effective_at=effective_at,
    )


class _UnpricedCost(NamedTuple):
    """Cost evidence a budget cannot verify, counted by cause."""

    model_steps: int
    missing_usage_model_steps: int
    interrupted_model_steps: int
    missing_pricing_model_steps: int
    unsupported_pricing_model_steps: int
    auxiliary_attempts: int

    def any_unpriced(self) -> bool:
        return self.model_steps + self.auxiliary_attempts > 0

    def reasons(self) -> str:
        """Name each cause with its count, so the fix it needs is clear."""

        reasons = [
            f"{count} model step(s) {description}"
            for count, description in (
                (self.interrupted_model_steps, "broke off before reporting usage"),
                (self.missing_usage_model_steps, "have missing or invalid completion usage"),
                (self.missing_pricing_model_steps, "have no matching pricing"),
                (self.unsupported_pricing_model_steps, "have unsupported pricing inputs"),
            )
            if count
        ]
        # Totals recorded before the categories existed carry only the overall count.
        uncategorized = self.model_steps - (
            self.missing_usage_model_steps
            + self.interrupted_model_steps
            + self.missing_pricing_model_steps
            + self.unsupported_pricing_model_steps
        )
        if uncategorized > 0:
            reasons.append(f"{uncategorized} model step(s) have unavailable cost evidence")
        if self.auxiliary_attempts:
            reasons.append(
                f"{self.auxiliary_attempts} auxiliary attempt(s) have unavailable cost evidence"
            )
        return "; ".join(reasons)


def _unpriced_cost(
    summary: SessionCostTotals,
    *,
    since: SessionCostTotals | None = None,
    reserved: bool = False,
) -> _UnpricedCost:
    """Count ``summary``'s unpriced evidence, less what ``since`` already held."""

    def counts(totals: SessionCostTotals) -> _UnpricedCost:
        return _UnpricedCost(
            # An interrupted dispatch keeps its full reservation in the
            # ledger. Do not also stop that limit for an unpriced call.
            model_steps=totals.unpriced_model_steps
            - (totals.interrupted_model_steps if reserved else 0),
            missing_usage_model_steps=totals.missing_usage_model_steps
            - totals.interrupted_model_steps,
            interrupted_model_steps=0 if reserved else totals.interrupted_model_steps,
            missing_pricing_model_steps=totals.missing_pricing_model_steps,
            unsupported_pricing_model_steps=totals.unsupported_pricing_model_steps,
            auxiliary_attempts=totals.unpriced_auxiliary_attempts,
        )

    current = counts(summary)
    if since is None:
        return current
    return _UnpricedCost(
        *(max(count - before, 0) for count, before in zip(current, counts(since), strict=True))
    )


def budget_check_from_totals(
    *,
    limit: BudgetLimit,
    summary: SessionCostTotals,
    provider_name: str | None = None,
    model: str | None = None,
    billing_identity_state: BillingIdentityState = UNRESOLVED_BILLING_IDENTITY,
    effective_at: datetime | None = None,
    pricing: PriceBook | None = None,
) -> BudgetCheck:
    """Evaluate exact store totals without retaining historical pricing line items.

    ``pricing`` replaces the limit's own prices for the next step, when the totals were
    priced with more than those.
    """
    if type(limit) not in {BudgetLimit, _EffectiveBudgetLimit}:
        raise TypeError("limit must be a BudgetLimit.")
    limit = _ensure_effective_budget_limit(limit, identity_namespace="app_policy")
    summary = session_cost_totals(summary)
    if summary.currency != limit.currency:
        raise ValueError("Cost accounting currency does not match the budget limit.")
    summary.session_id = _budget_summary_id(limit)
    limit_reached = False
    unpriced = _unpriced_cost(summary, reserved=limit.reservation is not None)
    if unpriced.any_unpriced() and not limit.allow_unpriced:
        limit_reached = True
        message = f"Budget cannot be verified because {unpriced.reasons()}."
    elif summary.total_cost >= limit.max_estimated_cost:
        limit_reached = True
        message = (
            f"Budget reached: {summary.total_cost} >= {limit.max_estimated_cost} {limit.currency}."
        )
    elif (
        not limit.allow_unpriced
        and (
            preflight_error := _budget_preflight_error(
                limit,
                provider_name,
                model,
                billing_identity_state=billing_identity_state,
                effective_at=effective_at,
                pricing=pricing,
            )
        )
        is not None
    ):
        limit_reached = True
        message = preflight_error
    else:
        message = (
            f"Budget checked: {summary.total_cost} < {limit.max_estimated_cost} {limit.currency}."
        )
    return BudgetCheck(
        budget_limit_id=limit.budget_limit_id,
        scope=limit.scope,
        key=limit.key,
        window=limit.window,
        currency=limit.currency,
        maximum=limit.max_estimated_cost,
        actual=summary.total_cost,
        action=limit.action,
        model_steps=summary.model_steps,
        unpriced_model_steps=summary.unpriced_model_steps,
        unpriced_auxiliary_attempts=summary.unpriced_auxiliary_attempts,
        limit_reached=limit_reached,
        message=message,
        cost_summary=summary,
    )


def budget_check_payload(check: BudgetCheck) -> dict[str, Any]:
    if type(check) is not BudgetCheck:
        raise TypeError("check must be a BudgetCheck.")
    return {
        "budget_limit_id": check.budget_limit_id,
        "scope": check.scope,
        "key": check.key,
        "window": check.window.storage_key,
        "window_details": check.window.model_dump(mode="json"),
        "currency": check.currency,
        "maximum": str(check.maximum),
        "actual": str(check.actual),
        "action": check.action,
        "model_steps": check.model_steps,
        "unpriced_model_steps": check.unpriced_model_steps,
        "unpriced_auxiliary_attempts": check.unpriced_auxiliary_attempts,
        "limit_reached": check.limit_reached,
        "message": check.message,
        "cost_summary": check.cost_summary.model_dump(mode="json"),
    }


def _copy_budget_limit(limit: BudgetLimit) -> BudgetLimit:
    if type(limit) is _EffectiveBudgetLimit:
        return _copy_effective_budget_limit(limit)
    if type(limit) is not BudgetLimit:
        raise TypeError("Budget limits must be BudgetLimit instances.")
    return BudgetLimit(
        scope=limit.scope,
        max_estimated_cost=limit.max_estimated_cost,
        pricing=limit.pricing.model_copy(deep=True),
        currency=limit.currency,
        window=limit.window,
        key=limit.key,
        allow_unpriced=limit.allow_unpriced,
        action=limit.action,
        reservation=(
            None if limit.reservation is None else copy_budget_reservation(limit.reservation)
        ),
    )


def _copy_budget_limit_definition(limit: BudgetLimit) -> BudgetLimit:
    """Copy configured semantics while removing a Runtime-assigned identity."""

    if type(limit) not in {BudgetLimit, _EffectiveBudgetLimit}:
        raise TypeError("Budget limits must be BudgetLimit instances.")
    return BudgetLimit(**_copy_budget_limit_fields(limit))


def inherited_causal_budget_limits(
    limits: Iterable[BudgetLimit], causal_budget_id: str
) -> tuple[BudgetLimit, ...]:
    """The limits a session's child runs inherit: its run's ``scope="causal"`` limits on
    its own causal budget, copied without their runtime identities. A tool's child
    sessions (``ctx.agents``) and a knowledge recheck charged to the session take them."""

    return tuple(
        _copy_budget_limit_definition(limit)
        for limit in limits
        if limit.scope == "causal" and limit.key == causal_budget_id
    )


def _budget_limit_name(limit: BudgetLimit) -> str:
    """A budget limit's canonical name from its scope, optional key, and window."""

    parts: list[str] = [limit.scope] if limit.key is None else [limit.scope, limit.key]
    window = limit.window
    if window.kind == "calendar":
        parts.append(str(window.period))
    elif window.kind == "rolling":
        parts.append(f"{window.duration_seconds}s")
    return "-".join(parts)


def _copy_effective_budget_limit(limit: _EffectiveBudgetLimit) -> _EffectiveBudgetLimit:
    if type(limit) is not _EffectiveBudgetLimit:
        raise TypeError("Effective budget limits must be runtime-owned limit instances.")
    copied = _copy_budget_limit_fields(limit)
    return _EffectiveBudgetLimit(
        **copied,
        budget_limit_id=limit.budget_limit_id,
        definition_id=limit.definition_id,
        identity_namespace=limit.identity_namespace,
        identity_definition_sha256=limit.identity_definition_sha256,
        identity_occurrences=limit.identity_occurrences,
        identity_occurrence=limit.identity_occurrence,
        managed_amount=limit.managed_amount,
        policy_limit_name=limit.policy_limit_name,
    )


def _with_managed_amount(
    limit: _EffectiveBudgetLimit, managed: ManagedAmount | None, amount: Decimal
) -> _EffectiveBudgetLimit:
    """``limit`` at ``amount``, in the same ledger entry, which leaves the amount out."""

    fields = _copy_budget_limit_fields(limit)
    fields["max_estimated_cost"] = amount
    namespace = limit.identity_namespace
    digests = _budget_limit_digests(BudgetLimit(**fields), namespace=namespace)
    return _EffectiveBudgetLimit(
        **fields,
        budget_limit_id=limit.budget_limit_id,
        definition_id=_budget_limit_id_from_material(
            namespace=namespace, digest=digests.definition, occurrences=1, occurrence=0
        ),
        identity_namespace=namespace,
        identity_definition_sha256=digests.definition,
        identity_occurrences=limit.identity_occurrences,
        identity_occurrence=limit.identity_occurrence,
        managed_amount=managed,
        policy_limit_name=limit.policy_limit_name,
    )


def _is_ceiling(limit: BudgetLimit) -> bool:
    return type(limit) is _EffectiveBudgetLimit and limit.identity_namespace == _CEILING_NAMESPACE


def _ceiling_for_call(
    ceiling: _EffectiveBudgetLimit, reservation: BudgetReservation
) -> _EffectiveBudgetLimit:
    """A ceiling that reserves what one call can use, in the same ledger entry as every call."""

    return ceiling.model_copy(update={"reservation": copy_budget_reservation(reservation)})


def _limit_at_stored_amount(
    limit: _EffectiveBudgetLimit, stored: tuple[ManagedAmountAnswer, ...], *, now: datetime
) -> _EffectiveBudgetLimit:
    """The limit at the amount that holds in its ledger, or else at the one its process knows."""

    managed = limit.managed_amount
    if managed is None:
        return limit
    amount = managed.amount(holding_answer(stored, now=now) or managed.answer)
    return (
        limit
        if amount == limit.max_estimated_cost
        else _with_managed_amount(limit, managed, amount)
    )


def _limit_at_set_amount(
    limit: _EffectiveBudgetLimit, stored: StoredSetAmount | None
) -> _EffectiveBudgetLimit:
    """The limit at its self-hosted stored amount, or else its code amount."""

    managed = limit.managed_amount
    if managed is None:
        return limit
    amount = managed.code_amount if stored is None or stored.amount is None else stored.amount
    return (
        limit
        if amount == limit.max_estimated_cost
        else _with_managed_amount(limit, managed, amount)
    )


def _budget_limit_with_pricing(limit: BudgetLimit, pricing: PriceBook) -> BudgetLimit:
    """``limit``'s definition as a plain limit priced with ``pricing``."""

    fields = _copy_budget_limit_fields(limit)
    fields["pricing"] = pricing
    return BudgetLimit(**fields)


def _copy_budget_limit_fields(limit: BudgetLimit) -> dict[str, Any]:
    return {
        "scope": limit.scope,
        "max_estimated_cost": limit.max_estimated_cost,
        # BudgetLimit's pricing validator detaches the price book.
        "pricing": limit.pricing,
        "currency": limit.currency,
        "window": limit.window,
        "key": limit.key,
        "allow_unpriced": limit.allow_unpriced,
        "action": limit.action,
        "reservation": (
            None if limit.reservation is None else copy_budget_reservation(limit.reservation)
        ),
    }


def _effective_budget_limits(
    limits: Iterable[BudgetLimit],
    *,
    identity_namespace: str,
    preserve_effective: bool = False,
) -> tuple[_EffectiveBudgetLimit, ...]:
    """Assign stable opaque identities while keeping identical entries distinct."""

    namespace = require_clean_nonblank(identity_namespace, "identity_namespace")
    prepared: list[tuple[BudgetLimit, _BudgetLimitDigests | None]] = []
    siblings: dict[str, list[int]] = {}
    for limit in limits:
        if type(limit) is _EffectiveBudgetLimit and preserve_effective:
            prepared.append((_copy_effective_budget_limit(limit), None))
            continue
        copied_limit = (
            _copy_budget_limit_definition(limit)
            if type(limit) is _EffectiveBudgetLimit
            else _copy_budget_limit(limit)
        )
        digests = _budget_limit_digests(copied_limit, namespace=namespace)
        siblings.setdefault(digests.ledger, []).append(len(prepared))
        prepared.append((copied_limit, digests))
    for indexes in siblings.values():
        # Siblings can differ in amount alone. The lowest comes first, so it keeps the
        # entry with the longest history when another is added or removed.
        indexes.sort(key=lambda index: prepared[index][0].max_estimated_cost)

    definitions = Counter(digests.definition for _, digests in prepared if digests is not None)
    definitions_seen: Counter[str] = Counter()
    policy_names = (
        [_budget_limit_name(item) for item, _ in prepared]
        if namespace == _APP_POLICY_NAMESPACE
        else []
    )
    policy_name_counts = Counter(policy_names)
    effective: list[_EffectiveBudgetLimit] = []
    seen_ids: set[str] = set()
    for index, (limit, digests) in enumerate(prepared):
        if type(limit) is _EffectiveBudgetLimit:
            copied = _copy_effective_budget_limit(limit)
        else:
            if digests is None:  # pragma: no cover - prepared above
                raise AssertionError("Configured budget limit is missing its digests.")
            indexes = siblings[digests.ledger]
            occurrence = indexes.index(index)
            policy_limit_name = (
                policy_names[index]
                if (
                    namespace == _APP_POLICY_NAMESPACE
                    and limit.reservation is not None
                    and policy_name_counts[policy_names[index]] == 1
                )
                else None
            )
            copied = _EffectiveBudgetLimit(
                **_copy_budget_limit_fields(limit),
                budget_limit_id=_budget_limit_ledger_id(
                    namespace=namespace,
                    digests=digests,
                    occurrences=len(indexes),
                    occurrence=occurrence,
                ),
                definition_id=_budget_limit_id_from_material(
                    namespace=namespace,
                    digest=digests.definition,
                    occurrences=definitions[digests.definition],
                    occurrence=definitions_seen[digests.definition],
                ),
                identity_namespace=namespace,
                identity_definition_sha256=digests.definition,
                identity_occurrences=len(indexes),
                identity_occurrence=occurrence,
                policy_limit_name=policy_limit_name,
            )
            definitions_seen[digests.definition] += 1
        if copied.budget_limit_id in seen_ids:
            raise ValueError("Effective budget limits must have distinct identities.")
        seen_ids.add(copied.budget_limit_id)
        effective.append(copied)
    return tuple(effective)


def _budget_limit_digests(limit: BudgetLimit, *, namespace: str) -> _BudgetLimitDigests:
    """Hash budget semantics independently of Decimal input spelling.

    An application's policy is built again from code by every release, so the bundled
    price book counts there as that book, not as the prices in it. Any other limit
    keeps the exact book its run or operation recorded. The amount of a policy's cap
    that reserves stays out of its ledger digest: whoever changes it still means the
    same budget, and what that budget has used counts against the new amount.
    A ceiling leaves out its amount and what each call reserves under it.
    """

    ceiling = namespace == _CEILING_NAMESPACE
    if ceiling and limit.reservation is not None:
        fields = _copy_budget_limit_fields(limit)
        fields["reservation"] = None
        limit = BudgetLimit(**fields)
    app_policy = ceiling or namespace == _APP_POLICY_NAMESPACE
    # Recomputing the digest revalidates and walks the whole price book, and a
    # model step copies its limits many times. A limit equal to one validated
    # earlier has that one's digest.
    try:
        content = sha256(
            limit.model_dump_json(include=_BUDGET_LIMIT_FIELDS, warnings=False).encode()
        ).hexdigest()
    except Exception:
        return _computed_budget_limit_digests(limit, app_policy=app_policy, ceiling=ceiling)[0]
    # The same limit counts differently in a policy, and there the same prices do in
    # a book built on the bundled one.
    key = (content, app_policy, ceiling, limit.pricing._own_prices if app_policy else None)
    with _DEFINITION_DIGESTS_LOCK:
        cached = _DEFINITION_DIGESTS.get(key)
        if cached is not None:
            _DEFINITION_DIGESTS.move_to_end(key)
    if cached is not None and all(
        _equals_validated(getattr(limit, name), getattr(cached[1], name))
        for name in _BUDGET_LIMIT_FIELDS
    ):
        return cached[0]
    digests, configured = _computed_budget_limit_digests(
        limit, app_policy=app_policy, ceiling=ceiling
    )
    with _DEFINITION_DIGESTS_LOCK:
        _DEFINITION_DIGESTS[key] = (digests, configured)
        while len(_DEFINITION_DIGESTS) > _DEFINITION_DIGESTS_MAX:
            _DEFINITION_DIGESTS.popitem(last=False)
    return digests


def _computed_budget_limit_digests(
    limit: BudgetLimit, *, app_policy: bool, ceiling: bool = False
) -> tuple[_BudgetLimitDigests, BudgetLimit]:
    configured = BudgetLimit(**_copy_budget_limit_fields(limit))
    identified = (
        configured.model_copy(update={"pricing": price_book_for_identity(configured.pricing)})
        if app_policy
        else configured
    )
    python_value = identified.model_dump(mode="python")
    json_value = identified.model_dump(mode="json")
    semantic_value = _semantic_budget_identity_value(python_value, json_value)
    definition = _budget_limit_digest(semantic_value)
    ledger = definition
    if ceiling or (app_policy and configured.reservation is not None):
        del semantic_value["max_estimated_cost"]
        ledger = _budget_limit_digest(semantic_value)
    return _BudgetLimitDigests(definition=definition, ledger=ledger), configured


def _budget_limit_digest(semantic_value: Any) -> str:
    return sha256(canonical_durable_json_bytes(semantic_value, "budget_limit")).hexdigest()


def _semantic_budget_identity_value(python_value: Any, json_value: Any) -> Any:
    if type(python_value) is Decimal:
        return {"decimal": _canonical_decimal_identity(python_value)}
    if type(python_value) is dict and type(json_value) is dict:
        if python_value.keys() != json_value.keys():
            raise RuntimeError("Budget identity serialization changed object fields.")
        return {
            key: _semantic_budget_identity_value(python_value[key], json_value[key])
            for key in python_value
        }
    if isinstance(python_value, list | tuple) and type(json_value) is list:
        if len(python_value) != len(json_value):
            raise RuntimeError("Budget identity serialization changed collection length.")
        return [
            _semantic_budget_identity_value(item, serialized)
            for item, serialized in zip(python_value, json_value, strict=True)
        ]
    return json_value


def _canonical_decimal_identity(value: Decimal) -> str:
    if not value.is_finite():
        raise ValueError("Budget identity decimals must be finite.")
    sign, raw_digits, raw_exponent = value.as_tuple()
    if not isinstance(raw_exponent, int):
        raise ValueError("Budget identity decimal exponent must be finite.")
    digits = list(raw_digits)
    exponent = raw_exponent
    while digits and digits[-1] == 0:
        digits.pop()
        exponent += 1
    if not digits:
        return "0"
    coefficient = "".join(str(digit) for digit in digits)
    return f"{'-' if sign else ''}{coefficient}e{exponent}"


def _budget_limit_ledger_id(
    *,
    namespace: str,
    digests: _BudgetLimitDigests,
    occurrences: int,
    occurrence: int,
) -> str:
    """The identity a limit's reservations are recorded and counted under."""

    ledger_digest = digests.ledger
    if _is_reserved_session_cap_namespace(namespace) or namespace.startswith(
        _FORK_CONTROLLER_TOTAL_NAMESPACE_PREFIX
    ):
        # A host's per-fork cap and controller total keep one ledger identity
        # while the host changes the amount, price book or reservation, so
        # charges for unfinished requests still count against the new limit.
        # A knowledge recheck's cap is built the same way.
        ledger_digest = "fork-controller-cap"
    return _budget_limit_id_from_material(
        namespace=namespace,
        digest=ledger_digest,
        # Policy limits that differ in amount alone reserve the same for the same calls,
        # so a survivor's entry holds its own history, whoever joins or leaves.
        occurrences=None if digests.ledger != digests.definition else occurrences,
        occurrence=occurrence,
    )


def _budget_limit_id_from_material(
    *,
    namespace: str,
    digest: str,
    occurrences: int | None,
    occurrence: int,
) -> str:
    material: dict[str, Any] = {
        "namespace": namespace,
        "definition_sha256": digest,
        "occurrence": occurrence,
    }
    if occurrences is not None:
        # Membership is part of an indistinguishable duplicate set's
        # identity. Adding or removing one duplicate therefore creates a
        # new set instead of letting a survivor inherit a sibling's ledger.
        material["definition_occurrences"] = occurrences
    identity_material = canonical_durable_json_bytes(material, "budget_limit_identity")
    return f"blim_{sha256(identity_material).hexdigest()}"


def _ensure_effective_budget_limit(
    limit: BudgetLimit,
    *,
    identity_namespace: str,
) -> _EffectiveBudgetLimit:
    if type(limit) is _EffectiveBudgetLimit:
        return _copy_effective_budget_limit(limit)
    return _effective_budget_limits(
        (limit,),
        identity_namespace=identity_namespace,
    )[0]


def _effective_budget_limit_id(limit: BudgetLimit) -> str:
    if type(limit) is not _EffectiveBudgetLimit:
        raise TypeError("Budget limit has not been resolved to an effective identity.")
    return limit.budget_limit_id


def _coerce_budget_limit(limit: BudgetLimit | Mapping[str, Any]) -> BudgetLimit:
    if type(limit) is BudgetLimit:
        return _copy_budget_limit(limit)
    if type(limit) is _EffectiveBudgetLimit:
        return _copy_effective_budget_limit(limit)
    if isinstance(limit, Mapping):
        return BudgetLimit.model_validate(dict(limit))
    raise TypeError("Budget limits must be BudgetLimit instances or mappings.")


def _budget_summary_id(limit: BudgetLimit) -> str:
    if type(limit) is _EffectiveBudgetLimit:
        return f"budget:{limit.budget_limit_id}"
    key = "all" if limit.key is None else limit.key
    return f"budget:{limit.scope}:{limit.window.storage_key}:{key}"


def _budget_preflight_error(
    limit: BudgetLimit,
    provider_name: str | None,
    model: str | None,
    *,
    billing_identity_state: BillingIdentityState,
    effective_at: datetime | None,
    pricing: PriceBook | None = None,
) -> str | None:
    return _budget_pricing_preflight_error(
        pricing=limit.pricing if pricing is None else pricing,
        currency=limit.currency,
        provider_name=provider_name,
        model=model,
        billing_identity_state=billing_identity_state,
        effective_at=effective_at,
        web_search_calls=(
            0 if limit.reservation is None else limit.reservation.max_web_search_calls
        ),
    )


def _budget_pricing_preflight_error(
    *,
    pricing: PriceBook,
    currency: str,
    provider_name: str | None,
    model: str | None,
    billing_identity_state: BillingIdentityState,
    effective_at: datetime | None,
    web_search_calls: int = 0,
) -> str | None:
    billing_identity = billing_identity_value(billing_identity_state)
    reference = (
        datetime.now(UTC) if effective_at is None else _utc_datetime(effective_at, "effective_at")
    )
    for pricing_context in _budget_pricing_contexts(billing_identity):
        resolution = _resolve_price_book(
            pricing,
            provider_name=provider_name,
            model=model,
            input_tokens=0,
            effective_on=reference.astimezone(UTC).date(),
            billing_identity=billing_identity,
            pricing_context=pricing_context,
        )
        price = resolution.resolved
        if price is None:
            # Contextual dimensions are request-specific. The run loop repeats
            # preflight with the provider-resolved identity immediately before
            # reserving and dispatching.
            if not isinstance(billing_identity_state, ResolvedBillingIdentity):
                deferred_prices = _deferred_contextual_prices(
                    pricing,
                    provider_name=provider_name,
                    model=model,
                )
                if deferred_prices:
                    schedules = tuple(
                        price.schedule_on(reference.astimezone(UTC).date())
                        for price in deferred_prices
                    )
                    if any(schedule is None for schedule in schedules):
                        return (
                            "Budget cannot be verified because "
                            f"{provider_name}/{model} has contextual pricing without an "
                            "applicable schedule."
                        )
                    currencies = {
                        schedule.pricing.currency.upper()
                        for schedule in schedules
                        if schedule is not None
                    }
                    if currencies == {currency.upper()}:
                        return None
                    available = ", ".join(sorted(currencies))
                    return (
                        "Budget cannot be verified because "
                        f"{provider_name}/{model} contextual pricing currencies "
                        f"{available} do not uniquely match requested {currency}."
                    )
            reason = resolution.missing_reason or "no matching model pricing"
            return f"Budget cannot be verified because {provider_name}/{model}: {reason}."
        if price.currency.upper() != currency.upper():
            return (
                "Budget cannot be verified because "
                f"{provider_name}/{model} pricing currency {price.currency} "
                f"does not match requested {currency}."
            )
        if web_search_calls and price.web_search_per_thousand is None:
            return (
                "Budget cannot be verified because "
                f"{provider_name}/{model}: no hosted web-search price."
            )
    return None


def budget_pricing_preflight_error(
    pricing: PriceBook,
    *,
    provider_name: str | None,
    model: str | None,
    currency: str,
    effective_at: datetime | None = None,
) -> str | None:
    """Validate target pricing without dispatching a provider or mutating runtime state."""

    if type(pricing) is not PriceBook:
        raise TypeError("pricing must be an exact PriceBook.")
    currency = require_clean_nonblank(currency, "currency").upper()
    return _budget_pricing_preflight_error(
        pricing=pricing,
        currency=currency,
        provider_name=provider_name,
        model=model,
        billing_identity_state=UNRESOLVED_BILLING_IDENTITY,
        effective_at=effective_at,
    )


def _deferred_contextual_prices(
    pricing: PriceBook,
    *,
    provider_name: str | None,
    model: str | None,
) -> tuple[ModelPrice, ...]:
    if provider_name is None or model is None:
        return ()
    # A directly matching context-free price belongs to the declared provider and
    # does not need deferred resolution. This also prevents an unrelated contextual
    # row with the same model identifier from shadowing it.
    if (
        pricing._resolve_match(
            provider_name=provider_name,
            model=model,
            billing_identity=None,
        )
        is not None
    ):
        return ()
    pricing_model = next(
        (
            mapping.pricing_model
            for mapping in pricing.resource_mappings
            if _normalize_provider(mapping.provider_name) == _normalize_provider(provider_name)
            and mapping.resource_id == model
        ),
        model,
    )
    return tuple(
        price
        for price in pricing.prices
        if _normalize_provider(price.provider_name) == _normalize_provider(provider_name)
        and price.model == pricing_model
        and price.pricing_context is not None
    )


def has_deferred_contextual_price(
    pricing: PriceBook,
    *,
    provider_name: str | None,
    model: str | None,
) -> bool:
    return bool(
        _deferred_contextual_prices(
            pricing,
            provider_name=provider_name,
            model=model,
        )
    )


def budget_reservation_payload(result: BudgetReservationResult) -> dict[str, Any]:
    if type(result) is not BudgetReservationResult:
        raise TypeError("result must be a BudgetReservationResult.")
    payload: dict[str, Any] = {
        "accepted": result.accepted,
        "budget_limit_id": result.budget_limit_id,
        "model_step_id": result.model_step_id,
        "model_attempt_id": result.model_attempt_id,
        "scope": result.scope,
        "key": result.key,
        "window": result.window.storage_key,
        "window_details": result.window.model_dump(mode="json"),
        "currency": result.currency,
        "maximum": str(result.maximum),
        "action": result.action,
        "requested": str(result.requested),
        "actual": str(result.actual),
        "message": result.message,
    }
    if result.record is not None:
        payload["reservation_id"] = result.record.reservation_id
        payload["session_id"] = result.record.session_id
        payload["agent_name"] = result.record.agent_name
        payload["provider_name"] = result.record.provider_name
        payload["model"] = result.record.model
        if result.record.billing_identity is not None:
            payload["billing_identity"] = result.record.billing_identity.model_dump(mode="json")
    return payload


def budget_reconciliation_payload(reconciliation: BudgetReconciliation) -> dict[str, Any]:
    if type(reconciliation) is not BudgetReconciliation:
        raise TypeError("reconciliation must be a BudgetReconciliation.")
    pricing = None
    if reconciliation.pricing_provider_name is not None:
        pricing = {
            "provider_name": reconciliation.pricing_provider_name,
            "model": reconciliation.pricing_model,
            "match": reconciliation.pricing_match,
            "provenance": reconciliation.pricing_provenance.model_dump(mode="json")
            if reconciliation.pricing_provenance is not None
            else None,
            "effective_from": (
                None
                if reconciliation.pricing_effective_from is None
                else reconciliation.pricing_effective_from.isoformat()
            ),
            "effective_through": (
                None
                if reconciliation.pricing_effective_through is None
                else reconciliation.pricing_effective_through.isoformat()
            ),
            "tier_max_input_tokens": reconciliation.pricing_tier_max_input_tokens,
        }
    return {
        "reservation_id": reconciliation.reservation_id,
        "settlement_id": reconciliation.settlement_id,
        "settlement_kind": reconciliation.settlement_kind,
        "budget_limit_id": reconciliation.budget_limit_id,
        "model_step_id": reconciliation.model_step_id,
        "model_attempt_id": reconciliation.model_attempt_id,
        "status": reconciliation.status,
        "reserved_amount": str(reconciliation.reserved_amount),
        "actual_amount": (
            None if reconciliation.actual_amount is None else str(reconciliation.actual_amount)
        ),
        "released_amount": str(reconciliation.released_amount),
        "reason": reconciliation.reason,
        # This is runtime-owned accounting authority, not descriptive provider
        # text. Keep it numeric so value-based workload redaction cannot turn a
        # valid completion timestamp into an invalid durable reconciliation.
        "settled_at_unix_us": _budget_settlement_timestamp(reconciliation.settled_at),
        "pricing": pricing,
        "billing_identity": (
            None
            if reconciliation.billing_identity is None
            else reconciliation.billing_identity.model_dump(mode="json")
        ),
    }


def budget_reconciliation_from_payload(payload: object) -> BudgetReconciliation:
    """Parse the exact bounded payload emitted for one committed settlement."""

    if type(payload) is not dict:
        raise ValueError("Budget settlement evidence must be an object.")
    payload = cast("dict[str, Any]", payload)
    expected_keys = {
        "reservation_id",
        "settlement_id",
        "settlement_kind",
        "budget_limit_id",
        "model_step_id",
        "model_attempt_id",
        "status",
        "reserved_amount",
        "actual_amount",
        "released_amount",
        "reason",
        "settled_at_unix_us",
        "pricing",
        "billing_identity",
    }
    if set(payload) != expected_keys:
        raise ValueError("Budget settlement evidence has unexpected fields.")
    pricing_value = payload["pricing"]
    pricing = (
        None if pricing_value is None else BudgetReconciliationPricing.model_validate(pricing_value)
    )
    billing_value = payload["billing_identity"]
    billing_identity = (
        None if billing_value is None else BillingIdentity.model_validate(billing_value)
    )
    if pricing is not None:
        pricing = pricing.model_copy(
            update={"billing_identity": billing_identity},
            deep=True,
        )
    values: dict[str, Any] = {
        key: value
        for key, value in payload.items()
        if key not in {"pricing", "billing_identity", "settled_at_unix_us"}
    }
    values["settled_at"] = _budget_settlement_datetime(payload["settled_at_unix_us"])
    values["billing_identity"] = billing_identity
    if pricing is not None:
        values.update(
            {
                "pricing_provider_name": pricing.provider_name,
                "pricing_model": pricing.model,
                "pricing_match": pricing.match,
                "pricing_provenance": pricing.provenance,
                "pricing_effective_from": pricing.effective_from,
                "pricing_effective_through": pricing.effective_through,
                "pricing_tier_max_input_tokens": pricing.tier_max_input_tokens,
            }
        )
    return BudgetReconciliation.model_validate(values)


def model_completion_budget_settlements(
    event: Event,
    *,
    reservation_ids: Iterable[str],
) -> tuple[BudgetReconciliation, ...]:
    """Parse and bind one model completion's exact reservation settlements."""

    if type(event) is not Event or event.type not in {
        EventType.MODEL_COMPLETED,
        EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED,
    }:
        raise ValueError("Budget settlement recovery requires one model accounting terminal event.")
    expected_ids = tuple(
        require_clean_nonblank(reservation_id, "reservation_id")
        for reservation_id in reservation_ids
    )
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError("Model completion stage contains duplicate reservation ids.")
    raw_settlements = event.payload.get(MODEL_COMPLETION_BUDGET_SETTLEMENTS_KEY)
    if type(raw_settlements) is not list:
        raise ValueError("Model completion has no durable budget settlement evidence.")
    if len(raw_settlements) != len(expected_ids):
        raise ValueError("Model completion budget settlement count conflicts with its stage.")
    profile_fingerprint = event.payload.get("execution_profile_fingerprint")
    if profile_fingerprint is not None and (
        type(profile_fingerprint) is not str
        or len(profile_fingerprint) != 64
        or any(character not in "0123456789abcdef" for character in profile_fingerprint)
    ):
        raise ValueError("Model completion has an invalid execution-profile fingerprint.")
    parsed = tuple(
        budget_reconciliation_from_payload(value).model_copy(
            update={"execution_profile_fingerprint": profile_fingerprint},
            deep=True,
        )
        for value in raw_settlements
    )
    parsed_ids = tuple(item.reservation_id for item in parsed)
    if (
        len(set(parsed_ids)) != len(parsed_ids)
        or set(parsed_ids) != set(expected_ids)
        or any(item.status != "reconciled" for item in parsed)
        or any(item.settlement_kind == "released" for item in parsed)
        or any(item.actual_amount is None for item in parsed)
        or any(
            item.model_step_id != event.payload.get("model_step_id")
            or item.model_attempt_id != event.payload.get("model_attempt_id")
            for item in parsed
        )
    ):
        raise ValueError("Model completion budget settlement identity is contradictory.")
    by_id = {item.reservation_id: item for item in parsed}
    return tuple(by_id[reservation_id] for reservation_id in expected_ids)


def budget_settlement_id(reservation_id: str) -> str:
    """Return the stable terminal-settlement identity for one reservation."""

    reservation_id = require_clean_nonblank(reservation_id, "reservation_id")
    digest = sha256(
        canonical_durable_json_bytes(
            {
                "kind": "budget-settlement",
                "reservation_id": reservation_id,
                "schema_version": 1,
            },
            "budget_settlement_identity",
        )
    ).hexdigest()
    return f"bset_{digest}"


def new_budget_reservation_id() -> str:
    """Allocate one opaque runtime-owned reservation authority."""

    return f"bres_{uuid4().hex}"


def budget_settlement_event_id(settlement_id: str) -> str:
    """Return the stable session-event identity for one settlement outbox row."""

    settlement_id = require_clean_nonblank(settlement_id, "settlement_id")
    digest = sha256(
        canonical_durable_json_bytes(
            {
                "kind": "budget-settlement-event",
                "settlement_id": settlement_id,
                "schema_version": 1,
            },
            "budget_settlement_event_identity",
        )
    ).hexdigest()
    return f"budget-settlement:{digest}"


def budget_reconciliation_pricing(
    line_item: CostLineItem,
) -> BudgetReconciliationPricing:
    """Project a priced cost line into bounded durable settlement provenance."""

    if type(line_item) is not CostLineItem or not line_item.priced:
        raise TypeError("line_item must be a priced CostLineItem.")
    if (
        line_item.pricing_provider_name is None
        or line_item.pricing_model is None
        or line_item.pricing_match is None
        or line_item.pricing_provenance is None
    ):
        raise ValueError("Priced line item has incomplete pricing provenance.")
    return BudgetReconciliationPricing(
        provider_name=line_item.pricing_provider_name,
        model=line_item.pricing_model,
        match=line_item.pricing_match,
        provenance=line_item.pricing_provenance,
        effective_from=line_item.pricing_effective_from,
        effective_through=line_item.pricing_effective_through,
        tier_max_input_tokens=line_item.pricing_tier_max_input_tokens,
        billing_identity=line_item.billing_identity,
    )


class RequestChargeMissing(ValueError):
    """A limit settles at the reported charge, and the call's answer has none it can use."""


class _BudgetActualCost(NamedTuple):
    amount: Decimal
    # None for a reported charge: no price of the book made that amount.
    line_item: CostLineItem | None

    @property
    def pricing(self) -> BudgetReconciliationPricing | None:
        return None if self.line_item is None else budget_reconciliation_pricing(self.line_item)

    @property
    def billing_identity(self) -> BillingIdentity | None:
        return None if self.line_item is None else self.line_item.billing_identity


def budget_actual_cost_for_event(
    *, limit: BudgetLimit, event: Event, pricing: PriceBook | None = None
) -> _BudgetActualCost:
    """What ``event`` cost against ``limit``, at ``pricing`` when given (the book its
    reservation was priced with) and else at the limit's own. A limit that settles at the
    reported charge takes that, and never falls back to a price."""

    if type(limit) not in {BudgetLimit, _EffectiveBudgetLimit}:
        raise TypeError("limit must be a BudgetLimit.")
    if type(event) is not Event:
        raise TypeError("event must be an Event.")
    if settles_at_reported_charge(limit):
        amount = reported_amount(event.payload, limit.currency)
        if amount is None:
            if request_charge_from_payload(event.payload) is not None:
                why = "the reported charge is in another currency"
            elif pending_request_charge(event.payload) is not None:
                why = "the request charge is still pending"
            else:
                why = "no request charge was reported"
            raise RequestChargeMissing(f"{why}; charged reserved amount")
        return _BudgetActualCost(amount, None)
    summary = estimate_session_cost(
        session_id=_budget_summary_id(limit),
        events=[event],
        pricing=limit.pricing if pricing is None else pricing,
        currency=limit.currency,
    )
    if summary.unpriced_model_steps + summary.unpriced_auxiliary_attempts > 0:
        raise ValueError("Cannot reconcile budget reservation from unpriced model usage.")
    if len(summary.line_items) != 1:
        raise ValueError("Budget reconciliation requires exactly one priced model step.")
    return _BudgetActualCost(summary.total_cost, summary.line_items[0])


def budget_reconciliation_with_pricing(
    reconciliation: BudgetReconciliation,
    line_item: CostLineItem,
) -> BudgetReconciliation:
    if type(reconciliation) is not BudgetReconciliation:
        raise TypeError("reconciliation must be a BudgetReconciliation.")
    if type(line_item) is not CostLineItem or not line_item.priced:
        raise TypeError("line_item must be a priced CostLineItem.")
    pricing = budget_reconciliation_pricing(line_item)
    return budget_reconciliation_with_pricing_evidence(
        reconciliation,
        pricing,
        billing_identity=line_item.billing_identity,
    )


def budget_reconciliation_with_pricing_evidence(
    reconciliation: BudgetReconciliation,
    pricing: BudgetReconciliationPricing,
    *,
    billing_identity: BillingIdentity | None = None,
) -> BudgetReconciliation:
    """Attach already-validated durable pricing evidence to a settlement."""

    if type(reconciliation) is not BudgetReconciliation:
        raise TypeError("reconciliation must be a BudgetReconciliation.")
    if type(pricing) is not BudgetReconciliationPricing:
        raise TypeError("pricing must be a BudgetReconciliationPricing.")
    return BudgetReconciliation.model_validate(
        {
            **reconciliation.model_dump(mode="python"),
            "pricing_provider_name": pricing.provider_name,
            "pricing_model": pricing.model,
            "pricing_match": pricing.match,
            "pricing_provenance": pricing.provenance.model_copy(deep=True),
            "pricing_effective_from": pricing.effective_from,
            "pricing_effective_through": pricing.effective_through,
            "pricing_tier_max_input_tokens": pricing.tier_max_input_tokens,
            "billing_identity": (
                billing_identity or pricing.billing_identity or reconciliation.billing_identity
            ),
        }
    )


def _budget_reservation_amount(
    *,
    limit: BudgetLimit,
    provider_name: str,
    model: str,
    effective_at: datetime,
    billing_identity: BillingIdentity | None = None,
    allowance: BudgetReservation | None = None,
    may_repeat_requests: bool = False,
    reports_request_charge: bool | None = None,
) -> Decimal:
    """Price one worst case by the limit's book: ``allowance``, or the limit's own reservation.

    ``may_repeat_requests`` is the provider's own: one attempt may then be several billed
    requests, so a price with a fee per request bounds nothing and is refused.
    ``reports_request_charge`` is too, and ``None`` where no provider sends the call.
    """

    reservation = limit.reservation if allowance is None else allowance
    if reservation is None:
        raise ValueError("Budget limit does not define a reservation policy.")
    if reports_request_charge is False and settles_at_reported_charge(limit):
        raise ValueError(
            f"Budget limit settles at the provider's reported charge, and {provider_name} is "
            "not declared to report one. Declare it on the provider: request_charge=... on "
            "ChatCompletionsProvider, reports_request_charge=True on GatewayProvider or on "
            "a provider of your own. Declare it only where every answer carries its charge, "
            "or the charge can be read later: each call without one is charged its whole "
            "reservation."
        )
    reserved_input_tokens = (
        reservation.max_input_tokens
        + reservation.max_cache_read_input_tokens
        + reservation.max_cache_write_input_tokens
    )
    amounts: list[Decimal] = []
    for pricing_context in _budget_pricing_contexts(billing_identity):
        price = budget_price(
            limit,
            provider_name=provider_name,
            model=model,
            input_tokens=reserved_input_tokens,
            effective_at=effective_at,
            billing_identity=billing_identity,
            pricing_context=pricing_context,
        )
        if price is None:
            raise ValueError(f"Budget reservation cannot be priced for {provider_name}/{model}.")
        if price.currency.upper() != limit.currency.upper():
            raise ValueError(
                f"Budget reservation currency {price.currency} does not match {limit.currency}."
            )
        if may_repeat_requests and price.per_request:
            raise ValueError(
                f"Budget reservation cannot be priced for {provider_name}/{model}: its price "
                "has a fee per request, and the provider's client may send one request more "
                "than once. Configure the client not to repeat requests and set "
                "may_repeat_requests = False on the provider, or use a limit without a "
                "reservation."
            )
        cache_read_price = (
            price.input_per_million
            if price.cache_read_input_per_million is None
            else price.cache_read_input_per_million
        )
        if not price.requires_cache_write_ttls:
            cache_write_price = (
                price.cache_write_input_per_million
                if price.cache_write_input_per_million is not None
                else price.input_per_million
            )
        else:
            supported_rates = {
                "5m": price.cache_write_5m_per_million,
                "1h": price.cache_write_1h_per_million,
            }
            cache_write_rates = [supported_rates[ttl] for ttl in price.price.cache_write_ttls]
            if reservation.max_cache_write_input_tokens and (
                not cache_write_rates or any(rate is None for rate in cache_write_rates)
            ):
                raise ValueError("Budget reservation cannot price the declared cache-write TTLs.")
            cache_write_price = max(
                (rate for rate in cache_write_rates if rate is not None),
                default=Decimal("0"),
            )
        amounts.append(
            _token_cost(reservation.max_input_tokens, price.input_per_million)
            + _token_cost(reservation.max_output_tokens, price.output_per_million)
            + _token_cost(reservation.max_cache_read_input_tokens, cache_read_price)
            + _token_cost(reservation.max_cache_write_input_tokens, cache_write_price)
            + _web_search_cost(reservation.max_web_search_calls, price.web_search_per_thousand)
            # A reservation covers one model attempt, which is one request.
            + price.per_request
        )
    return max(amounts)


def _budget_pricing_contexts(
    billing_identity: BillingIdentity | None,
) -> tuple[PricingContext | None, ...]:
    """Return every pricing outcome established before provider dispatch."""

    if billing_identity is None:
        return (None,)
    return billing_identity.pricing_contexts or (None,)


def _web_search_cost(calls: int, price_per_thousand: Decimal | None) -> Decimal:
    if not calls:
        return Decimal("0")
    if price_per_thousand is None:
        raise ValueError("Budget reservation cannot price hosted web searches for this model.")
    return Decimal(calls) * price_per_thousand / _CALLS_PER_THOUSAND


def _token_cost(tokens: int, price_per_million: Decimal) -> Decimal:
    return Decimal(tokens) * price_per_million / _TOKENS_PER_MILLION


def budget_price(
    limit: BudgetLimit,
    *,
    provider_name: str | None,
    model: str | None,
    input_tokens: int = 0,
    effective_at: datetime | None = None,
    billing_identity: BillingIdentity | None = None,
    pricing_context: PricingContext | None = None,
) -> _ResolvedPrice | None:
    effective_at = (
        datetime.now(UTC) if effective_at is None else _utc_datetime(effective_at, "effective_at")
    )
    return resolve_price_book(
        limit.pricing,
        provider_name=provider_name,
        model=model,
        input_tokens=input_tokens,
        effective_on=effective_at.astimezone(UTC).date(),
        billing_identity=billing_identity,
        pricing_context=pricing_context,
    )


class _CountedReservations(NamedTuple):
    """What a limit's reservations come to, by how each one counts."""

    settled: Decimal
    reserved: Decimal
    expired: Decimal

    @property
    def used(self) -> Decimal:
        """What counts against the limit."""

        return _exact_sum((self.settled, self.reserved))


def _exact_sum(amounts: Iterable[Decimal]) -> Decimal:
    """Add amounts without rounding to the caller's Decimal precision."""

    with localcontext(prec=MAX_PREC):
        return sum(amounts, Decimal("0"))


def _reservation_share(
    record: BudgetReservationRecord,
    *,
    since: datetime | None,
    until: datetime | None,
    expired_before: datetime | None,
    correction: Decimal = Decimal("0"),
) -> tuple[Literal["settled", "reserved", "expired", "none"], Decimal]:
    """How one reservation counts against its limit, and for how much.

    ``correction`` is what charges read since its settlement change in that amount.

    The SQL ledgers apply the same rule in ``_counted_reservations``. ``expired_before``
    is ``None`` where expired holds were already released, as admission does first.
    """

    if record.status == "active":
        if (
            expired_before is not None
            and record.dispatch_id is None
            and record.updated_at <= expired_before
        ):
            return "expired", record.reserved_amount
        return "reserved", record.reserved_amount
    if (
        record.status != "reconciled"
        or (since is not None and record.updated_at < since)
        or (until is not None and record.updated_at >= until)
    ):
        return "none", Decimal("0")
    return "settled", _exact_sum((record.actual_amount or Decimal("0"), correction))


def _counted_reservations(
    records: Iterable[BudgetReservationRecord],
    *,
    window: BudgetWindow,
    now: datetime | None,
    expired_before: datetime | None = None,
    kept_charges: Mapping[str, Mapping[str, KeptCharge]] | None = None,
) -> _CountedReservations:
    since, until = window.bounds(now=now)
    totals = dict.fromkeys(("settled", "reserved", "expired", "none"), Decimal("0"))
    with localcontext(prec=MAX_PREC):
        for record in records:
            share, amount = _reservation_share(
                record,
                since=since,
                until=until,
                expired_before=expired_before,
                correction=kept_correction((kept_charges or {}).get(record.reservation_id)),
            )
            totals[share] += amount
    return _CountedReservations(totals["settled"], totals["reserved"], totals["expired"])


def _require_limit_identities(unidentified: bool) -> None:
    if unidentified:
        raise RuntimeError(
            "Budget ledger contains pre-identity reservations for this key; "
            "exact totals cannot be verified."
        )


def _expired_before(now: datetime, ttl_seconds: int | None) -> datetime | None:
    return None if ttl_seconds is None else utc_duration_cutoff(now, ttl_seconds)


def _late_charge_position(row: LateChargeRow) -> tuple[datetime, str, str]:
    return row.record.created_at, row.record.reservation_id, row.request_id


def _standing(kept: KeptCharge, *, changed: bool) -> RequestChargeSettlement:
    from cayu.budgets.request_charge_reads import RequestChargeSettlement

    assert kept.charged_amount is not None and kept.outcome is not None
    return RequestChargeSettlement(
        changed=changed,
        amount=kept.charged_amount,
        outcome=kept.outcome,
        settled_by=kept.settled_by,
        reason=kept.reason,
    )


def _ledger_used_amount(
    records: Iterable[BudgetReservationRecord],
    *,
    limit: _EffectiveBudgetLimit,
    now: datetime | None = None,
    kept_charges: Mapping[str, Mapping[str, KeptCharge]] | None = None,
) -> Decimal:
    return _counted_reservations(
        (record for record in records if _reservation_matches_limit(record, limit)),
        window=limit.window,
        now=now,
        kept_charges=kept_charges,
    ).used


def _reservation_matches_limit(record: BudgetReservationRecord, limit: BudgetLimit) -> bool:
    if type(limit) is not _EffectiveBudgetLimit:
        raise TypeError("Reservation matching requires an effective budget limit.")
    return record.budget_limit_id == limit.budget_limit_id


def _validate_reservation_ttl(value: int | None) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 1:
        raise ValueError("reservation_ttl_seconds must be a positive integer or None.")
    return value


def _validate_reservation_id_batch(values: tuple[str, ...]) -> tuple[str, ...]:
    if type(values) is not tuple:
        raise TypeError("reservation_ids must be a tuple.")
    reservation_ids = tuple(require_clean_nonblank(value, "reservation_id") for value in values)
    if len(set(reservation_ids)) != len(reservation_ids):
        raise ValueError("reservation_ids must be distinct.")
    return reservation_ids


def _validate_settlement_page_limit(value: int) -> int:
    if type(value) is not int or not 1 <= value <= 1000:
        raise ValueError("limit must be between 1 and 1000.")
    return value


def _copy_budget_settlement_cursor(
    value: BudgetSettlementCursor | None,
) -> BudgetSettlementCursor | None:
    if value is None:
        return None
    if type(value) is not BudgetSettlementCursor:
        raise TypeError("after must be a BudgetSettlementCursor.")
    return BudgetSettlementCursor.model_validate(value.model_dump(mode="python"))


def _reservation_is_expired(
    record: BudgetReservationRecord,
    *,
    now: datetime,
    ttl_seconds: int | None,
) -> bool:
    if ttl_seconds is None:
        return False
    cutoff = utc_duration_cutoff(now, ttl_seconds)
    return cutoff is not None and record.updated_at <= cutoff


_EXPIRED_RESERVATION_REASON_PREFIX = "Reservation expired:"


def _expired_reservation_reason(ttl_seconds: int) -> str:
    return f"{_EXPIRED_RESERVATION_REASON_PREFIX} not reconciled within {ttl_seconds}s."


def _is_expired_reservation_reason(reason: str | None) -> bool:
    """True when a released reservation was reaped by the TTL (vs. explicitly released)."""
    return reason is not None and reason.startswith(_EXPIRED_RESERVATION_REASON_PREFIX)


def _reservation_result(
    *,
    limit: _EffectiveBudgetLimit,
    model_attempt_identity: ModelAttemptIdentity,
    accepted: bool,
    requested: Decimal,
    actual: Decimal,
    message: str,
    record: BudgetReservationRecord | None = None,
) -> BudgetReservationResult:
    model_attempt_identity = copy_model_attempt_identity(model_attempt_identity)
    return BudgetReservationResult(
        accepted=accepted,
        budget_limit_id=limit.budget_limit_id,
        model_step_id=model_attempt_identity.model_step_id,
        model_attempt_id=model_attempt_identity.model_attempt_id,
        scope=limit.scope,
        key=limit.key,
        window=limit.window,
        currency=limit.currency,
        maximum=limit.max_estimated_cost,
        action=limit.action,
        requested=requested,
        actual=actual,
        message=message,
        record=record,
    )


def _reconciled_record(
    record: BudgetReservationRecord,
    *,
    actual_amount: Decimal,
    reason: str | None,
    updated_at: datetime | None = None,
    billing_identity: BillingIdentity | None = None,
) -> BudgetReservationRecord:
    resolved_identity = _reconciled_billing_identity(record.billing_identity, billing_identity)
    if record.status == "reconciled":
        if (
            record.actual_amount == actual_amount
            and record.reason == reason
            and record.billing_identity == resolved_identity
        ):
            return record
        raise ValueError(
            f"Budget reservation has a conflicting reconciliation: {record.reservation_id}"
        )
    if record.status != "active":
        raise ValueError(f"Budget reservation is not active: {record.reservation_id}")
    reconciled_at = (
        _utc_datetime(updated_at, "updated_at") if updated_at is not None else datetime.now(UTC)
    )
    return record.model_copy(
        update={
            "actual_amount": actual_amount,
            "status": "reconciled",
            "reason": reason,
            "updated_at": reconciled_at,
            "billing_identity": resolved_identity,
        },
        deep=True,
    )


def _released_record(
    record: BudgetReservationRecord,
    *,
    reason: str,
    updated_at: datetime | None = None,
) -> BudgetReservationRecord:
    if record.status == "released":
        if record.reason == reason or _is_expired_reservation_reason(record.reason):
            return record
        raise ValueError(f"Budget reservation has a conflicting release: {record.reservation_id}")
    if record.status != "active":
        raise ValueError(f"Budget reservation is not active: {record.reservation_id}")
    released_at = (
        _utc_datetime(updated_at, "updated_at") if updated_at is not None else datetime.now(UTC)
    )
    return record.model_copy(
        update={
            "status": "released",
            "reason": reason,
            "updated_at": released_at,
        },
        deep=True,
    )


def _reconciliation_from_record(
    record: BudgetReservationRecord,
    *,
    settlement_kind: BudgetSettlementKind,
    pricing: BudgetReconciliationPricing | None = None,
) -> BudgetReconciliation:
    if record.status == "active":
        raise ValueError("Cannot construct a settlement from an active reservation.")
    if settlement_kind == "released" and record.status != "released":
        raise ValueError("Released settlement kind requires a released reservation.")
    if settlement_kind != "released" and record.status != "reconciled":
        raise ValueError("Reconciliation settlement kind requires a reconciled reservation.")
    actual_amount = record.actual_amount
    released_amount = Decimal("0")
    if record.status == "released":
        released_amount = record.reserved_amount
    elif actual_amount is not None and record.reserved_amount > actual_amount:
        released_amount = record.reserved_amount - actual_amount
    reconciliation = BudgetReconciliation(
        reservation_id=record.reservation_id,
        settlement_id=budget_settlement_id(record.reservation_id),
        settlement_kind=settlement_kind,
        budget_limit_id=record.budget_limit_id,
        model_step_id=record.model_step_id,
        model_attempt_id=record.model_attempt_id,
        execution_profile_fingerprint=record.settlement_event_payload.get(
            "execution_profile_fingerprint"
        ),
        status=record.status,
        reserved_amount=record.reserved_amount,
        actual_amount=actual_amount,
        released_amount=released_amount,
        reason=record.reason,
        settled_at=record.updated_at,
        billing_identity=record.billing_identity,
    )
    if pricing is None:
        return reconciliation
    return budget_reconciliation_with_pricing_evidence(reconciliation, pricing)


def budget_reconciliation_preview(
    record: BudgetReservationRecord,
    *,
    actual_amount: Decimal,
    settlement_kind: Literal["completed", "conservative"],
    reason: str | None,
    occurred_at: datetime,
    billing_identity: BillingIdentity | None = None,
    pricing: BudgetReconciliationPricing | None = None,
) -> BudgetReconciliation:
    """Construct the exact reconciliation that a ledger commit must persist."""

    if type(record) is not BudgetReservationRecord:
        raise TypeError("record must be a BudgetReservationRecord.")
    reconciled = _reconciled_record(
        record,
        actual_amount=_validate_amount(actual_amount, "actual_amount"),
        reason=reason,
        updated_at=_utc_datetime(occurred_at, "occurred_at"),
        billing_identity=billing_identity,
    )
    return _reconciliation_from_record(
        reconciled,
        settlement_kind=settlement_kind,
        pricing=pricing,
    )


def budget_release_preview(
    record: BudgetReservationRecord,
    *,
    reason: str,
    occurred_at: datetime,
) -> BudgetReconciliation:
    """Construct the exact release that a ledger commit must persist."""

    if type(record) is not BudgetReservationRecord:
        raise TypeError("record must be a BudgetReservationRecord.")
    released = _released_record(
        record,
        reason=require_clean_nonblank(reason, "reason"),
        updated_at=_utc_datetime(occurred_at, "occurred_at"),
    )
    return _reconciliation_from_record(
        released,
        settlement_kind="released",
    )


def _budget_settlement_record(
    reservation: BudgetReservationRecord,
    reconciliation: BudgetReconciliation,
    *,
    event_published: bool = False,
) -> BudgetSettlementRecord:
    if type(reservation) is not BudgetReservationRecord:
        raise TypeError("reservation must be a BudgetReservationRecord.")
    if type(reconciliation) is not BudgetReconciliation:
        raise TypeError("reconciliation must be a BudgetReconciliation.")
    if reservation.reservation_id != reconciliation.reservation_id:
        raise ValueError("Budget settlement belongs to a different reservation.")
    payload = {
        **reservation.settlement_event_payload,
        **budget_reconciliation_payload(reconciliation),
    }
    event = Event(
        type=(
            EventType.BUDGET_RESERVATION_RELEASED
            if reconciliation.settlement_kind == "released"
            else EventType.BUDGET_RECONCILED
        ),
        id=budget_settlement_event_id(reconciliation.settlement_id),
        timestamp=reconciliation.settled_at,
        session_id=reservation.session_id,
        interaction_id=reservation.settlement_event_payload.get("interaction_id"),
        agent_name=reservation.agent_name,
        environment_name=reservation.environment_name,
        payload=payload,
    )
    envelope_fields = ["session_id"]
    payload_fields = [
        "reservation_id",
        "settlement_id",
        "budget_limit_id",
        "model_step_id",
        "model_attempt_id",
    ]
    if "execution_profile_fingerprint" in event.payload:
        payload_fields.append("execution_profile_fingerprint")
    if "session_instance_id" in event.payload:
        payload_fields.append("session_instance_id")
    if event.interaction_id is not None:
        if event.payload.get("interaction_id") != event.interaction_id:
            raise RuntimeError("Budget settlement event changed its interaction identity.")
        envelope_fields.append("interaction_id")
        payload_fields.append("interaction_id")
    event = event_with_runtime_payload_authority(
        event_with_runtime_envelope_authority(
            event_with_runtime_generated_id(event),
            *envelope_fields,
        ),
        *payload_fields,
    )
    return BudgetSettlementRecord(
        settlement_id=reconciliation.settlement_id,
        reservation_id=reservation.reservation_id,
        settlement_kind=reconciliation.settlement_kind,
        session_id=reservation.session_id,
        agent_name=reservation.agent_name,
        environment_name=reservation.environment_name,
        reconciliation=reconciliation,
        event=event,
        event_published=event_published,
    )


def _reconciled_billing_identity(
    requested: BillingIdentity | None,
    completed: BillingIdentity | None,
) -> BillingIdentity | None:
    if completed is None:
        return requested
    return completed_billing_identity(requested, completed)


def _budget_settlement_timestamp(value: datetime) -> int:
    """Encode one UTC accounting instant as exact portable Unix microseconds."""

    normalized = _utc_datetime(value, "settled_at")
    delta = normalized - _UNIX_EPOCH
    timestamp = (
        delta.days * 86_400 + delta.seconds
    ) * _MICROSECONDS_PER_SECOND + delta.microseconds
    if not MIN_DURABLE_JSON_INTEGER <= timestamp <= MAX_DURABLE_JSON_INTEGER:
        raise ValueError("settled_at exceeds the portable timestamp range.")
    return timestamp


def _budget_settlement_datetime(value: object) -> datetime:
    """Decode exact portable Unix microseconds without float conversion."""

    if type(value) is not int or not MIN_DURABLE_JSON_INTEGER <= value <= MAX_DURABLE_JSON_INTEGER:
        raise ValueError("settled_at_unix_us must be a signed 64-bit integer.")
    try:
        return _UNIX_EPOCH + timedelta(microseconds=value)
    except OverflowError:
        raise ValueError("settled_at_unix_us is outside the supported datetime range.") from None


def _validate_amount(value: Decimal, field_name: str) -> Decimal:
    if type(value) is not Decimal:
        value = Decimal(str(value))
    if not value.is_finite() or value < 0:
        raise ValueError(f"{field_name} must be a finite non-negative Decimal.")
    return value


def _budget_window_from_string(value: str) -> BudgetWindow:
    text = require_clean_nonblank(value, "window")
    if text == _ALL_TIME_WINDOW:
        return BudgetWindow.all_time()
    if text.startswith(_ROLLING_PREFIX) and text.endswith(_ROLLING_SUFFIX):
        raw_seconds = text[len(_ROLLING_PREFIX) : -len(_ROLLING_SUFFIX)]
        try:
            seconds = int(raw_seconds)
        except ValueError as exc:
            raise ValueError(f"Invalid rolling budget window: {text}") from exc
        return BudgetWindow.rolling(seconds=seconds)
    if text.startswith(_CALENDAR_PREFIX):
        parts = text.split(":", 2)
        if len(parts) != 3:
            raise ValueError(f"Invalid calendar budget window: {text}")
        return BudgetWindow.calendar(
            period=_calendar_period(parts[1]),
            timezone=parts[2],
        )
    raise ValueError(f"Unsupported budget window: {text}")


def _utc_datetime(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware.")
    return value.astimezone(UTC)


def _event_in_window(
    event: Event,
    *,
    since: datetime | None,
    until: datetime | None,
) -> bool:
    timestamp = _utc_datetime(event.timestamp, "event.timestamp")
    if since is not None and timestamp < since:
        return False
    return not (until is not None and timestamp >= until)


def _calendar_period(value: str) -> BudgetCalendarPeriod:
    if value in {"day", "week", "month"}:
        return cast("BudgetCalendarPeriod", value)
    raise ValueError(f"Unsupported calendar budget period: {value}")


def _calendar_window_bounds(
    now: datetime,
    *,
    period: BudgetCalendarPeriod,
    timezone: str,
) -> tuple[datetime, datetime]:
    zone = ZoneInfo(timezone)
    local_now = now.astimezone(zone)
    if period == "day":
        local_start = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
        local_end = local_start + timedelta(days=1)
    elif period == "week":
        local_day_start = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
        local_start = local_day_start - timedelta(days=local_now.weekday())
        local_end = local_start + timedelta(days=7)
    elif period == "month":
        local_start = local_now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        if local_start.month == 12:
            local_end = local_start.replace(year=local_start.year + 1, month=1)
        else:
            local_end = local_start.replace(month=local_start.month + 1)
    else:
        raise ValueError(f"Unsupported calendar budget period: {period}")
    return local_start.astimezone(UTC), local_end.astimezone(UTC)
