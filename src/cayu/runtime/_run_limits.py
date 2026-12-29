from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import OrderedDict
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
)
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal
from functools import partial
from hashlib import sha256
from typing import Any, Generic, Literal, TypeVar, cast

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from cayu._exception_groups import add_exception_note_safely, exception_cause
from cayu._exception_state import exception_state, set_exception_state
from cayu._fork_controller_errors import ForkControllerDenied
from cayu._policy_prices import PolicyPrices, PricedCost
from cayu._task_wait import (
    await_shielded_task_outcome,
    cancel_and_join,
    unexpected_child_cancellation_error,
)
from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    copy_durable_json_object,
    copy_json_value,
    require_clean_nonblank,
)
from cayu.budgets._managed_amounts import ManagedAmount, ManagedAmountAnswer
from cayu.budgets._pending_charges import PendingCharge
from cayu.budgets._run_limit_accounting import RunBudgetAccountingAuthority
from cayu.budgets.base import (
    MODEL_COMPLETION_BUDGET_SETTLEMENTS_KEY,
    BudgetCheck,
    BudgetLedger,
    BudgetLimit,
    BudgetPolicy,
    BudgetReconciliation,
    BudgetReconciliationPricing,
    BudgetReservation,
    BudgetReservationIdentityConflict,
    BudgetReservationRecord,
    BudgetReservationRecoveryContext,
    BudgetReservationResult,
    BudgetSettlementCursor,
    BudgetSettlementFallback,
    BudgetSettlementRecord,
    BudgetStore,
    InMemoryBudgetLedger,
    RequestChargeMissing,
    SessionBudgetStore,
    _budget_cost_query,
    _budget_limit_with_pricing,
    _budget_reservation_amount,
    _budget_settlement_record,
    _ceiling_for_call,
    _copy_effective_budget_limit,
    _effective_budget_limit_id,
    _effective_budget_limits,
    _EffectiveBudgetLimit,
    _expired_reservation_reason,
    _is_ceiling,
    _is_expired_reservation_reason,
    _is_reserved_session_cap,
    _operation_budget_limits_for_session,
    _reservation_result,
    _unpriced_cost,
    _UnpricedCost,
    _with_managed_amount,
    budget_actual_cost_for_event,
    budget_check_from_events,
    budget_check_payload,
    budget_limits_for_session,
    budget_price,
    budget_reconciliation_from_payload,
    budget_reconciliation_payload,
    budget_reconciliation_preview,
    budget_release_preview,
    budget_reservation_authority_sha256,
    budget_reservation_payload,
    budget_settlement_event_id,
    budget_settlement_id,
    events_for_budget_window,
    fork_controller_total_epoch,
    fork_controller_total_owner,
    has_deferred_contextual_price,
    model_completion_budget_settlements,
    new_budget_reservation_id,
    request_budget_limits_for_session,
    settles_at_reported_charge,
)
from cayu.budgets.billing import (
    UNRESOLVED_BILLING_IDENTITY,
    BillingIdentity,
    BillingIdentityState,
    ResolvedBillingIdentity,
    completed_billing_identity,
    copy_billing_identity,
    resolved_billing_identity,
)
from cayu.budgets.binding import BudgetBinding, BudgetBindingReceiver, copy_budget_binding
from cayu.budgets.pricing import (
    PriceBook,
    SessionCostSummary,
    SessionCostTotals,
    _estimate_session_cost,
    session_cost_totals,
)
from cayu.budgets.run_limits import RunLimits, has_run_limits
from cayu.budgets.usage import (
    USAGE_BEARING_EVENT_TYPES,
    SessionUsageSummary,
    build_aggregate_usage_metrics,
    combine_session_usage_summaries,
    session_usage_summary,
)
from cayu.deadlines import current_execution_deadline
from cayu.events import (
    Event,
    EventType,
    event_with_runtime_envelope_authority,
    event_with_runtime_generated_id,
    event_with_runtime_nested_payload_authority,
    event_with_runtime_payload_authority,
)
from cayu.execution_profiles import (
    event_with_execution_profile_fingerprint_authority,
)
from cayu.execution_units import (
    ModelAttemptIdentity,
    ModelStepIdentity,
    copy_model_attempt_identity,
    copy_model_step_identity,
)
from cayu.providers import ModelProviderError
from cayu.providers._credential_boundary import provider_cancellation_failures
from cayu.providers.base import ModelProvider
from cayu.providers.hosted import HostedTool
from cayu.runtime._cost_accounting import CostAccountingSnapshot
from cayu.runtime._environment_exit_ownership import session_store_survives_restart
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._fork_cap_requests import CallSizeUnknown
from cayu.runtime._pending_request_charges import PendingRequestCharges
from cayu.runtime._usage_accounting import UsageAccountingSnapshot
from cayu.runtime.stop_policy import (
    StopDecision,
    StopLimit,
    approaching_cost_limit,
    approaching_run_limit,
    auxiliary_token_admission,
    first_reached_limit,
)
from cayu.sessions._model_stage import ModelCompletionStage
from cayu.sessions._operation_records import SessionOperationPublication
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.fork_overlays import resolve_fork_lineage, resolve_fork_lineage_async
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.store import SessionStore
from cayu.tools.inference import InferenceLimits

_TRUSTED_BINDING_PROVENANCE = object()
# A trusted binding that ``_binding_for_dispatch`` resolved for this same dispatch
# a moment ago, so its service-budget constraint is not read again.
_DISPATCH_RESOLVED_BINDING_PROVENANCE = object()


def _binding_refuses_dispatch(
    binding: BudgetBinding,
    *,
    provider_name: str | None,
    model: str | None,
    environment_name: str | None,
    runtime_tool_step: bool,
) -> bool:
    """Whether a dispatch falls outside what ``binding`` is pinned to."""

    if binding.environment_name is not None and binding.environment_name != environment_name:
        return True
    if runtime_tool_step:
        return False
    return (binding.provider_name is not None and binding.provider_name != provider_name) or (
        binding.model is not None and binding.model != model
    )


def _event_with_budget_authority(
    event: Event,
    *,
    execution_identity: ModelStepIdentity | ModelAttemptIdentity | None = None,
    execution_profile_fingerprint: str | None = None,
    additional_fields: Collection[str] = (),
) -> Event:
    """Attest runtime-owned accounting linkage at the budget control boundary."""

    fields = [field_name for field_name in additional_fields if field_name in event.payload]
    if type(execution_identity) is ModelAttemptIdentity:
        identity_payload = copy_model_attempt_identity(execution_identity).payload()
    elif type(execution_identity) is ModelStepIdentity:
        identity_payload = copy_model_step_identity(execution_identity).payload()
    elif execution_identity is None:
        identity_payload = {}
    else:
        raise TypeError("Budget execution identity has an unsupported type.")
    fields.extend(
        field_name
        for field_name, value in identity_payload.items()
        if event.payload.get(field_name) == value
    )
    attributed = (
        event_with_runtime_payload_authority(event, *dict.fromkeys(fields)) if fields else event
    )
    return event_with_execution_profile_fingerprint_authority(
        attributed,
        execution_profile_fingerprint,
    )


UNKNOWN_POST_DISPATCH_BUDGET_REASON = (
    "provider usage unknown after dispatch; charged reserved amount"
)
AUTOMATIC_CONTEXT_COMPACTION_UNCERTAIN_USAGE_BUDGET_REASON = (
    "automatic context compaction dispatch has uncertain usage; charged reserved amount"
)
REFUSED_REQUEST_BUDGET_RELEASE_REASON = "provider refused the request before any model work"
PRE_PROVIDER_DISPATCH_BUDGET_RELEASE_REASON = "model completion abandoned before provider dispatch"
_BORROWED_AUTOMATIC_COMPACTION_BUDGET_OPERATION_PREFIX = (
    "cayu:borrowed-automatic-compaction-budget:v1:"
)

_OperationResultT = TypeVar("_OperationResultT")
_StreamResultT = TypeVar("_StreamResultT")

logger = logging.getLogger(__name__)


def _merge_events_by_id(*groups: list[Event]) -> list[Event]:
    """Merge durable and in-flight views without double-counting one event."""

    merged: list[Event] = []
    seen: set[str] = set()
    for group in groups:
        for event in group:
            if event.id in seen:
                continue
            seen.add(event.id)
            merged.append(event)
    return merged


def _borrowed_automatic_compaction_budget_operation_key(stage_id: str) -> str:
    stage_id = require_clean_nonblank(stage_id, "stage_id")
    return (
        _BORROWED_AUTOMATIC_COMPACTION_BUDGET_OPERATION_PREFIX
        + sha256(stage_id.encode("utf-8")).hexdigest()
    )


class _BorrowedAutomaticCompactionBudgetAuthority(BaseModel):
    """Durable reservation owner for compaction under an assistant stage."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    record_type: Literal["cayu.borrowed-automatic-compaction-budget"] = (
        "cayu.borrowed-automatic-compaction-budget"
    )
    schema_version: Literal[1] = 1
    status: Literal["pending", "settled"]
    session_id: str
    stage_id: str
    stage_preparation_digest: str
    provider_name: str
    pricing_provider_name: str
    requested_model: str
    model_step_id: str
    model_attempt_id: str
    reservation_ids: tuple[str, ...]
    recovery_contexts: tuple[BudgetReservationRecoveryContext, ...]

    @field_validator(
        "session_id",
        "stage_id",
        "provider_name",
        "pricing_provider_name",
        "requested_model",
        "model_step_id",
        "model_attempt_id",
    )
    @classmethod
    def validate_identity(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("stage_preparation_digest")
    @classmethod
    def validate_stage_preparation_digest(cls, value: str) -> str:
        value = require_clean_nonblank(value, "stage_preparation_digest")
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("stage_preparation_digest must be a lowercase SHA-256 digest.")
        return value

    @field_validator("reservation_ids", mode="before")
    @classmethod
    def validate_reservation_ids(cls, value: object) -> tuple[str, ...]:
        if type(value) not in {list, tuple}:
            raise TypeError("reservation_ids must be a list or tuple.")
        values = cast("list[object] | tuple[object, ...]", value)
        if any(type(reservation_id) is not str for reservation_id in values):
            raise TypeError("reservation_ids items must be strings.")
        copied = tuple(
            require_clean_nonblank(
                cast("str", reservation_id),
                "reservation_ids item",
            )
            for reservation_id in values
        )
        if not copied:
            raise ValueError("Borrowed compaction budget authority requires reservations.")
        if len(copied) > 32:
            raise ValueError("reservation_ids cannot contain more than 32 ids.")
        if len(set(copied)) != len(copied):
            raise ValueError("reservation_ids must be distinct.")
        return copied

    @field_validator("recovery_contexts", mode="before")
    @classmethod
    def copy_recovery_contexts(
        cls,
        value: object,
    ) -> tuple[BudgetReservationRecoveryContext, ...]:
        if type(value) not in {list, tuple}:
            raise TypeError("recovery_contexts must be a list or tuple.")
        values = cast("list[object] | tuple[object, ...]", value)
        return tuple(
            BudgetReservationRecoveryContext.model_validate(
                item.model_dump(mode="python")
                if isinstance(item, BudgetReservationRecoveryContext)
                else item
            )
            for item in values
        )

    @model_validator(mode="after")
    def validate_recovery_authority(self) -> _BorrowedAutomaticCompactionBudgetAuthority:
        if tuple(context.reservation_id for context in self.recovery_contexts) != (
            self.reservation_ids
        ):
            raise ValueError("Borrowed compaction recovery contexts changed reservation order.")
        return self


def _borrowed_automatic_compaction_budget_record_matches(
    current: _BorrowedAutomaticCompactionBudgetAuthority,
    expected: _BorrowedAutomaticCompactionBudgetAuthority,
    *,
    ignore_status: bool = False,
) -> bool:
    if not ignore_status:
        return current == expected
    return current.model_copy(update={"status": expected.status}) == expected


def _execution_identity_payload(
    identity: ModelStepIdentity | ModelAttemptIdentity | None,
) -> dict[str, str]:
    if identity is None:
        return {}
    if type(identity) is ModelAttemptIdentity:
        return copy_model_attempt_identity(identity).payload()
    if type(identity) is ModelStepIdentity:
        return copy_model_step_identity(identity).payload()
    raise TypeError("Execution identity must be a ModelStepIdentity or ModelAttemptIdentity.")


@dataclass(frozen=True)
class _PublishableBudgetReservationAuthority:
    reservation_id: str
    record: BudgetReservationRecord


def _new_publishable_budget_reservation_authority(
    event_writer: RuntimeEventWriter,
    *,
    limit: _EffectiveBudgetLimit,
    model_attempt_identity: ModelAttemptIdentity,
    session_id: str,
    agent_name: str,
    environment_name: str | None,
    provider_name: str,
    model: str,
    settlement_event_payload: dict[str, object],
    billing_identity: BillingIdentity | None,
    reserved_amount: Decimal,
    fallback_settled_at: datetime,
    reservation_ttl_seconds: int | None,
    binding: BudgetBinding | None = None,
) -> _PublishableBudgetReservationAuthority:
    """Allocate authority only after its terminal fallback is publishable."""

    reservation_id = new_budget_reservation_id()
    raw_expiration_reason = (
        None
        if reservation_ttl_seconds is None
        else _expired_reservation_reason(reservation_ttl_seconds)
    )
    raw_fallback = BudgetSettlementFallback(
        settled_at=fallback_settled_at,
        expiration_reason=raw_expiration_reason,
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
        billing_identity=copy_billing_identity(billing_identity),
        settlement_event_payload=copy_durable_json_object(
            settlement_event_payload,
            "settlement_event_payload",
        ),
        settlement_fallback=raw_fallback,
        reserved_amount=reserved_amount,
        created_at=fallback_settled_at,
        updated_at=fallback_settled_at,
    )
    reservation = BudgetStepReservation(
        limit=limit,
        record=record,
        request_billing_identity=copy_billing_identity(billing_identity),
    )
    conservative = _publication_safe_reconciliation(
        event_writer.prepare,
        reservation=reservation,
        reconciliation=budget_reconciliation_preview(
            record,
            actual_amount=reserved_amount,
            settlement_kind="conservative",
            reason=raw_fallback.reconciliation_reason,
            occurred_at=raw_fallback.settled_at,
        ),
    )
    release = _publication_safe_reconciliation(
        event_writer.prepare,
        reservation=reservation,
        reconciliation=budget_release_preview(
            record,
            reason=raw_fallback.release_reason,
            occurred_at=raw_fallback.settled_at,
        ),
    )
    expiration = (
        None
        if raw_expiration_reason is None
        else _publication_safe_reconciliation(
            event_writer.prepare,
            reservation=reservation,
            reconciliation=budget_release_preview(
                record,
                reason=raw_expiration_reason,
                occurred_at=raw_fallback.settled_at,
            ),
        )
    )
    if conservative.actual_amount != reserved_amount:
        raise RuntimeError("Budget publication changed conservative fallback accounting.")
    if release.billing_identity != conservative.billing_identity or (
        expiration is not None and expiration.billing_identity != conservative.billing_identity
    ):
        raise RuntimeError("Budget publication changed fallback billing authority.")
    settlement_fallback = BudgetSettlementFallback(
        settled_at=conservative.settled_at,
        reconciliation_reason=conservative.reason or raw_fallback.reconciliation_reason,
        release_reason=release.reason or raw_fallback.release_reason,
        expiration_reason=(None if expiration is None else expiration.reason),
    )
    ledger_billing_identity = copy_billing_identity(conservative.billing_identity)
    return _PublishableBudgetReservationAuthority(
        reservation_id=reservation_id,
        record=record.model_copy(
            update={
                "settlement_fallback": settlement_fallback,
                "billing_identity": ledger_billing_identity,
            }
        ),
    )


def _interaction_bound_settlement_event_payload(
    event_writer: RuntimeEventWriter,
    *,
    session_id: str,
    agent_name: str,
    environment_name: str | None,
    payload: dict[str, object] | None = None,
) -> dict[str, object]:
    """Bind future ledger-owned settlement evidence to its current interaction."""

    copied = copy_durable_json_object(payload or {}, "settlement_event_payload")
    attribution_probe = event_writer.prepare_budget_settlement_template(
        Event(
            type=EventType.BUDGET_RECONCILED,
            session_id=session_id,
            agent_name=agent_name,
            environment_name=environment_name,
            payload={},
        )
    )
    copied["interaction_id"] = attribution_probe.interaction_id
    return copied


def _validate_ledger_reservation_result(
    result: BudgetReservationResult,
    *,
    expected_reservation_id: str,
    limit: _EffectiveBudgetLimit,
    model_attempt_identity: ModelAttemptIdentity,
    session_id: str,
    agent_name: str,
    provider_name: str,
    model: str,
    environment_name: str | None,
    settlement_event_payload: dict[str, object],
    settlement_fallback: BudgetSettlementFallback,
    billing_identity: BillingIdentity | None,
    expected_requested_amount: Decimal,
) -> BudgetReservationResult:
    """Detach and validate one untrusted custom-ledger reservation response."""

    if type(result) is not BudgetReservationResult:
        raise TypeError("Budget ledger reserve() must return a BudgetReservationResult.")
    if result.record is not None and type(result.record) is not BudgetReservationRecord:
        raise TypeError(
            "Budget ledger reservation records must be BudgetReservationRecord instances."
        )
    result = BudgetReservationResult.model_validate(result.model_dump(mode="python"))
    expected_identity = copy_model_attempt_identity(model_attempt_identity)
    if (
        result.budget_limit_id != limit.budget_limit_id
        or result.model_step_id != expected_identity.model_step_id
        or result.model_attempt_id != expected_identity.model_attempt_id
        or result.scope != limit.scope
        or result.key != limit.key
        or result.window != limit.window
        or result.currency != limit.currency
        # A ledger that knows a later answer of Cayu Cloud's admits by that amount.
        or (limit.managed_amount is None and result.maximum != limit.max_estimated_cost)
        or result.action != limit.action
    ):
        raise RuntimeError("Budget ledger reservation result changed its requested identity.")
    if result.requested != expected_requested_amount:
        raise RuntimeError("Budget ledger reservation result changed its requested amount.")
    if not result.accepted:
        if result.record is not None:
            raise RuntimeError("Rejected budget reservation unexpectedly returned a record.")
        if result.actual <= result.maximum:
            raise RuntimeError("Rejected budget reservation did not exceed its configured maximum.")
        return result
    if result.actual < result.requested or result.actual > result.maximum:
        raise RuntimeError("Accepted budget reservation violated its configured maximum.")
    record = result.record
    if record is None:
        raise RuntimeError("Accepted budget reservation did not return a record.")
    if record.reservation_id != expected_reservation_id:
        raise RuntimeError("Budget ledger reused a reservation identity.")
    if (
        record.budget_limit_id != limit.budget_limit_id
        or record.model_step_id != expected_identity.model_step_id
        or record.model_attempt_id != expected_identity.model_attempt_id
        or record.scope != limit.scope
        or record.key != limit.key
        or record.window != limit.window
        or record.currency != limit.currency
        or record.session_id != session_id
        or record.agent_name != agent_name
        or record.environment_name != environment_name
        or record.provider_name != provider_name
        or record.model != model
        or record.billing_identity != billing_identity
        or record.settlement_event_payload != settlement_event_payload
        or record.settlement_fallback != settlement_fallback
        or record.dispatch_id is not None
        or record.dispatched_at is not None
        or record.reserved_amount != result.requested
        or record.status != "active"
        or record.actual_amount is not None
        or record.reason is not None
    ):
        raise RuntimeError("Budget ledger reservation record changed its requested identity.")
    return result


def _validate_ledger_settlement_record(
    settlement: BudgetSettlementRecord,
) -> BudgetSettlementRecord:
    """Detach and revalidate one untrusted custom-ledger outbox value."""

    if type(settlement) is not BudgetSettlementRecord:
        raise TypeError("Budget ledger settlements must be BudgetSettlementRecord instances.")
    if type(settlement.reconciliation) is not BudgetReconciliation:
        raise TypeError(
            "Budget ledger settlement reconciliations must be BudgetReconciliation instances."
        )
    if type(settlement.event) is not Event:
        raise TypeError("Budget ledger settlement events must be Event instances.")
    validated = BudgetSettlementRecord.model_validate(settlement.model_dump(mode="python"))
    # Deserialization deliberately strips in-process provenance. The record's
    # model validator has now positively bound the deterministic event and its
    # accounting identities to the settlement record. Re-attest only that
    # validated copy before handing it to the event writer.
    event = event_with_runtime_generated_id(validated.event)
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
    # The incarnation is optional reservation metadata, not a field bound by
    # BudgetSettlementRecord. Only the session-store publication boundary can
    # authenticate it; an outbox value alone must not acquire that provenance.
    if event.interaction_id is not None:
        if event.payload.get("interaction_id") != event.interaction_id:
            raise RuntimeError("Budget ledger settlement event changed its interaction identity.")
        envelope_fields.append("interaction_id")
        payload_fields.append("interaction_id")
    event = event_with_runtime_payload_authority(
        event_with_runtime_envelope_authority(event, *envelope_fields),
        *payload_fields,
    )
    return validated.model_copy(
        update={"event": event},
        deep=True,
    )


def _validate_ledger_settlement_page(
    page: list[BudgetSettlementRecord],
    *,
    session_id: str | None,
    after: BudgetSettlementCursor | None,
    limit: int,
) -> list[BudgetSettlementRecord]:
    """Validate bounded ordering and ownership before traversing an outbox page."""

    if type(page) is not list:
        raise TypeError("Budget ledger pending settlements must be returned as a list.")
    if len(page) > limit:
        raise RuntimeError("Budget ledger returned an oversized settlement page.")
    validated: list[BudgetSettlementRecord] = []
    previous_key = None if after is None else (after.settled_at, after.settlement_id)
    for raw_settlement in page:
        settlement = _validate_ledger_settlement_record(raw_settlement)
        key = (settlement.reconciliation.settled_at, settlement.settlement_id)
        if settlement.event_published:
            raise RuntimeError("Budget ledger returned a published settlement as pending.")
        if session_id is not None and settlement.session_id != session_id:
            raise RuntimeError("Budget ledger returned a settlement for another session.")
        if previous_key is not None and key <= previous_key:
            raise RuntimeError("Budget ledger returned a non-monotonic settlement page.")
        validated.append(settlement)
        previous_key = key
    return validated


def _validate_ledger_limit_unchanged(
    limit: _EffectiveBudgetLimit,
    *,
    expected: _EffectiveBudgetLimit,
) -> None:
    """Fail closed if a custom ledger mutates its detached limit argument."""

    try:
        detached = _copy_effective_budget_limit(limit)
    except Exception:
        raise RuntimeError(
            "Budget ledger reservation result changed its requested identity."
        ) from None
    if detached != expected:
        raise RuntimeError("Budget ledger reservation result changed its requested identity.")


def _validate_ledger_reconciliation(
    reconciliation: BudgetReconciliation,
    *,
    reservation: BudgetStepReservation,
    expected_status: Literal["reconciled", "released"],
    expected_settlement_kind: Literal["completed", "conservative", "released"],
    expected_actual_amount: Decimal | None,
    expected_reason: str | None,
    expected_billing_identity: BillingIdentity | None,
    expected_pricing: BudgetReconciliationPricing | None = None,
) -> BudgetReconciliation:
    """Detach and validate one untrusted custom-ledger settlement response."""

    return _validate_ledger_reconciliation_against_reservation_record(
        reconciliation,
        record=reservation.record,
        expected_status=expected_status,
        expected_settlement_kind=expected_settlement_kind,
        expected_actual_amount=expected_actual_amount,
        expected_reason=expected_reason,
        expected_billing_identity=expected_billing_identity,
        expected_pricing=expected_pricing,
    )


def _validate_ledger_reconciliation_against_reservation_record(
    reconciliation: BudgetReconciliation,
    *,
    record: BudgetReservationRecord,
    expected_status: Literal["reconciled", "released"],
    expected_settlement_kind: Literal["completed", "conservative", "released"],
    expected_actual_amount: Decimal | None,
    expected_reason: str | None,
    expected_billing_identity: BillingIdentity | None,
    expected_pricing: BudgetReconciliationPricing | None = None,
) -> BudgetReconciliation:
    """Validate an untrusted settlement against its original durable reservation."""

    if type(reconciliation) is not BudgetReconciliation:
        raise TypeError("Budget ledger settlement must return a BudgetReconciliation.")
    try:
        reconciliation = BudgetReconciliation.model_validate(
            reconciliation.model_dump(mode="python")
        )
    except Exception:
        raise RuntimeError("Budget ledger settlement changed its requested outcome.") from None
    actual_pricing = _reconciliation_pricing_evidence(reconciliation)
    if actual_pricing != expected_pricing:
        raise RuntimeError("Budget ledger settlement changed its requested pricing evidence.")
    expected_released_amount = (
        record.reserved_amount
        if expected_status == "released"
        else max(record.reserved_amount - (expected_actual_amount or Decimal("0")), Decimal("0"))
    )
    reason_matches = reconciliation.reason == expected_reason or (
        expected_status == "released" and _is_expired_reservation_reason(reconciliation.reason)
    )
    if (
        reconciliation.reservation_id != record.reservation_id
        or reconciliation.settlement_id != budget_settlement_id(record.reservation_id)
        or reconciliation.settlement_kind != expected_settlement_kind
        or reconciliation.budget_limit_id != record.budget_limit_id
        or reconciliation.model_step_id != record.model_step_id
        or reconciliation.model_attempt_id != record.model_attempt_id
        or reconciliation.execution_profile_fingerprint
        != record.settlement_event_payload.get("execution_profile_fingerprint")
        or reconciliation.reserved_amount != record.reserved_amount
        or reconciliation.status != expected_status
        or reconciliation.actual_amount != expected_actual_amount
        or reconciliation.released_amount != expected_released_amount
        or not reason_matches
        or reconciliation.billing_identity != expected_billing_identity
    ):
        raise RuntimeError("Budget ledger settlement changed its requested outcome.")
    return reconciliation


def _released_before_dispatch_under_another_reason(record: BudgetReservationRecord) -> bool:
    """Whether a reservation was released, charging nothing, before any dispatch fence.

    Only the runtime's pre-dispatch barrier may release a fenced reservation,
    and it uses the shared reason; an expired release already replays.
    Releases under the shared reason or an expiry reason stay on the ledger's
    replay path, which writes and so also restores a missing settlement row.
    """

    return (
        record.status == "released"
        and record.dispatch_id is None
        and record.actual_amount is None
        and record.reason != PRE_PROVIDER_DISPATCH_BUDGET_RELEASE_REASON
        and not _is_expired_reservation_reason(record.reason)
    )


async def _reserved_billing_identity(
    session_store: SessionStore,
    record: BudgetReservationRecord,
) -> BillingIdentity:
    """Check the reconciled identity against its pre-dispatch reservation event."""

    after: int | None = None
    while True:
        query = EventQuery(
            session_id=record.session_id,
            event_type=EventType.BUDGET_RESERVED,
            model_step_id=record.model_step_id,
            budget_limit_id=record.budget_limit_id,
            after_sequence=after,
        )
        rows = await _session_store_call(session_store.query_events(query))
        for row in rows:
            payload = row.event.payload
            if (
                payload.get("reservation_id") == record.reservation_id
                and payload.get("model_attempt_id") == record.model_attempt_id
                and payload.get("accepted") is True
            ):
                try:
                    reserved = BillingIdentity.model_validate(payload.get("billing_identity"))
                    completed_billing_identity(reserved, record.billing_identity)
                except (TypeError, ValueError):
                    raise RuntimeError("Budget ledger changed its reservation authority.") from None
                return reserved
        if len(rows) < query.limit:
            raise RuntimeError("Budget ledger changed its reservation authority.")
        after = rows[-1].sequence


async def _validate_ledger_reservation_against_recovery_context(
    record: BudgetReservationRecord,
    *,
    session_store: SessionStore,
    context: BudgetReservationRecoveryContext,
    dispatch_id: str,
) -> BudgetReservationRecord:
    """Validate mutable ledger state against its frozen pre-dispatch authority."""

    if type(record) is not BudgetReservationRecord:
        raise TypeError("Budget ledger reservations must be BudgetReservationRecord instances.")
    try:
        record = BudgetReservationRecord.model_validate(record.model_dump(mode="python"))
    except Exception:
        raise RuntimeError("Budget ledger changed its reservation authority.") from None
    if record.dispatch_id not in {None, dispatch_id}:
        raise RuntimeError("Budget ledger changed its reservation authority.")
    if budget_reservation_authority_sha256(record) == context.reservation_authority_sha256:
        return record
    if record.status != "reconciled" or record.billing_identity is None:
        raise RuntimeError("Budget ledger changed its reservation authority.")

    # Reconciliation may add completion evidence and narrow pricing contexts.
    # Keep the ledger's request fields in the digest: JSON true and 1 compare
    # equal in Python but are distinct reservation authority.
    reserved = await _reserved_billing_identity(session_store, record)
    request_identity = record.billing_identity.model_copy(
        update={
            "completion_evidence": reserved.completion_evidence,
            "pricing_contexts": reserved.pricing_contexts,
        }
    )
    original = record.model_copy(update={"billing_identity": request_identity})
    if budget_reservation_authority_sha256(original) != context.reservation_authority_sha256:
        raise RuntimeError("Budget ledger changed its reservation authority.")
    return record


def _publication_safe_reconciliation(
    prepare_event: Callable[[Event], Event],
    *,
    reservation: BudgetStepReservation,
    reconciliation: BudgetReconciliation,
) -> BudgetReconciliation:
    """Normalize dynamic settlement evidence before it becomes ledger authority."""

    return _publication_safe_reconciliation_for_record(
        prepare_event,
        record=reservation.record,
        reconciliation=reconciliation,
    )


def _publication_safe_reconciliation_for_record(
    prepare_event: Callable[[Event], Event],
    *,
    record: BudgetReservationRecord,
    reconciliation: BudgetReconciliation,
) -> BudgetReconciliation:
    """Normalize settlement evidence using only durable reservation authority."""

    if type(reconciliation) is not BudgetReconciliation:
        raise TypeError("reconciliation must be a BudgetReconciliation.")
    raw_settlement = _budget_settlement_record(
        record,
        reconciliation,
    )
    prepared_event = prepare_event(raw_settlement.event)
    reconciliation_payload = budget_reconciliation_payload(reconciliation)
    prepared_payload = {key: prepared_event.payload[key] for key in reconciliation_payload}
    prepared_profile_fingerprint = prepared_event.payload.get("execution_profile_fingerprint")
    if prepared_profile_fingerprint != reconciliation.execution_profile_fingerprint:
        raise RuntimeError("Budget settlement publication changed its execution profile.")
    prepared_reconciliation = budget_reconciliation_from_payload(prepared_payload).model_copy(
        update={"execution_profile_fingerprint": prepared_profile_fingerprint},
        deep=True,
    )
    prepared_settlement = _budget_settlement_record(
        record,
        prepared_reconciliation,
    )
    if prepared_settlement.event != prepared_event:
        raise RuntimeError("Budget settlement publication changed immutable reservation authority.")
    return prepared_reconciliation


class BudgetReservationLeaseLost(RuntimeError):
    """Raised when a live model step can no longer prove its budget reservation."""


class BudgetReservationLeaseLostBeforeModelDispatch(BudgetReservationLeaseLost):
    """Raised when lease loss is detected before any provider attempt starts."""


class ModelCompletionBudgetSettlementPending(RuntimeError):
    """Raised while a model stage still owns reservations without durable settlement."""

    def __init__(self, message: str, *, reason: str = "unsettled") -> None:
        super().__init__(message)
        self.reason = reason
        # Whether ``recovered_call_settlement`` has logged it.
        self.reported = False


_SESSION_STORE_FAILURES: ContextVar[list[Exception] | None] = ContextVar(
    "session_store_failures", default=None
)


async def _session_store_call(call: Awaitable[_OperationResultT]) -> _OperationResultT:
    """Await a session-store call; ``recovered_call_settlement`` leaves its failure as it is."""

    try:
        return await call
    except Exception as exc:
        failures = _SESSION_STORE_FAILURES.get()
        if failures is not None:
            failures.append(exc)
        raise


# A sweep meets a call that the ledger can never settle on every pass.
_REPORTED_UNSETTLED_CALLS: set[tuple[str, str, str]] = set()


def _report_unsettled_call(session_id: str, cause: str, reason: str) -> None:
    """Warn once in this process about each session and cause; repeat it for debugging only."""

    call = (session_id, cause, reason)
    repeated = call in _REPORTED_UNSETTLED_CALLS
    if not repeated:
        if len(_REPORTED_UNSETTLED_CALLS) >= 10_000:
            _REPORTED_UNSETTLED_CALLS.clear()
        _REPORTED_UNSETTLED_CALLS.add(call)
    logger.log(
        logging.DEBUG if repeated else logging.WARNING,
        "Budget of an unanswered model call is unsettled session=%s cause=%s reason=%s",
        *call,
    )


@contextlib.contextmanager
def recovered_call_settlement(session_id: str) -> Iterator[None]:
    """Report a budget ledger that cannot settle a lost worker's model call as one error.

    It covers the ledger's failures and what the ledger holds for the call. A failure of the
    session store is not about this one call, so it propagates unchanged.
    """

    failures: list[Exception] = []
    token = _SESSION_STORE_FAILURES.set(failures)
    try:
        yield
    except Exception as exc:
        if any(failure is exc for failure in failures):
            raise
        if isinstance(exc, ModelCompletionBudgetSettlementPending):
            reason = exc.reason
        else:
            reason = "reservation_missing" if isinstance(exc, KeyError) else "ledger_error"
        _report_unsettled_call(session_id, type(exc).__name__, reason)
        if isinstance(exc, ModelCompletionBudgetSettlementPending):
            exc.reported = True
            raise
        unsettled = ModelCompletionBudgetSettlementPending(
            "The budget of the model call that a lost worker left open could not be "
            f"settled: {type(exc).__name__}.",
            reason=reason,
        )
        unsettled.reported = True
        raise unsettled from exc
    finally:
        _SESSION_STORE_FAILURES.reset(token)


class ProviderIteratorCleanupError(RuntimeError):
    """Credential-free evidence that a cancelled provider iterator did not stop cleanly."""


class BorrowedAutomaticCompactionOutcomeUnknown(RuntimeError):
    """Raised when restart finds a compactor dispatch without a captured outcome."""


_PROVIDER_CLEANUP_FAILURE_ATTRIBUTE = "_cayu_budget_provider_cleanup_failure"
_PROVIDER_CLEANUP_FAILURE_TOKEN = object()


@dataclass(frozen=True, slots=True)
class _ProviderCleanupFailureHandoff:
    failure: BaseException
    token: object


def _record_provider_cleanup_failure(
    authoritative_failure: BaseException,
    provider_failure: BaseException,
) -> None:
    """Carry a secondary provider failure to the redacting terminal boundary."""

    handoff = _ProviderCleanupFailureHandoff(
        failure=provider_failure,
        token=_PROVIDER_CLEANUP_FAILURE_TOKEN,
    )
    set_exception_state(
        authoritative_failure,
        _PROVIDER_CLEANUP_FAILURE_ATTRIBUTE,
        handoff,
    )
    add_exception_note_safely(
        authoritative_failure,
        "Provider iterator cleanup also failed while budget lease loss was handled.",
    )


def budget_provider_cleanup_failure(
    authoritative_failure: BaseException,
) -> BaseException | None:
    """Return only provider cleanup evidence attached by this runtime boundary."""

    handoff = exception_state(
        authoritative_failure,
        _PROVIDER_CLEANUP_FAILURE_ATTRIBUTE,
    )
    if (
        type(handoff) is not _ProviderCleanupFailureHandoff
        or handoff.token is not _PROVIDER_CLEANUP_FAILURE_TOKEN
        or not isinstance(handoff.failure, BaseException)
    ):
        return None
    return handoff.failure


def _safe_provider_stream_cleanup_failure(
    cancellation: asyncio.CancelledError,
) -> ProviderIteratorCleanupError | None:
    """Reconstruct only authenticated, credential-free cleanup evidence."""

    failures = provider_cancellation_failures(cancellation)
    if not failures:
        return None
    return ProviderIteratorCleanupError(failures[0]["error"])


class BudgetDispatchReservationFailed(RuntimeError):
    def __init__(self, result: BudgetReservationResult) -> None:
        self.result = result
        super().__init__(result.message)


def add_budget_failure_note(
    authoritative_failure: BaseException,
    *,
    operation: str,
    accounting_failure: BaseException,
) -> None:
    note = (
        f"Budget {operation} also failed: {type(accounting_failure).__name__}: {accounting_failure}"
    )
    if note not in getattr(authoritative_failure, "__notes__", ()):
        authoritative_failure.add_note(note)


def budget_heartbeat_task_failure(task: asyncio.Task[None]) -> BaseException:
    if task.cancelled():
        return BudgetReservationLeaseLost(
            "Budget reservation heartbeat was cancelled unexpectedly."
        )
    failure = task.exception()
    if failure is None:
        return BudgetReservationLeaseLost("Budget reservation heartbeat stopped unexpectedly.")
    return failure


def _preserve_completed_metadata(
    source: BaseException,
    target: BaseException,
) -> None:
    """Copy trustworthy completion evidence without replacing the primary signal."""

    completed_metadata = getattr(source, "completed_metadata", None)
    if type(completed_metadata) is not dict:
        return
    try:
        copied_metadata = copy_json_value(completed_metadata, "completed_metadata")
    except Exception as exc:
        target.add_note(
            "Budgeted operation completion evidence could not be preserved: "
            f"{type(exc).__name__}: {exc}"
        )
        return
    target.__dict__["completed_metadata"] = copied_metadata


async def _next_model_step_item(
    iterator: AsyncIterator[tuple[Event | None, _StreamResultT | None]],
) -> tuple[Event | None, _StreamResultT | None]:
    return await anext(iterator)


@dataclass(frozen=True)
class BudgetStepReservation:
    limit: _EffectiveBudgetLimit
    record: BudgetReservationRecord
    request_billing_identity: BillingIdentity | None = field(default=None, repr=False)
    #: The book the reservation was priced with and settles at, when it isn't the
    #: limit's own: a Gateway's prices beside a limit that takes them (``PolicyPrices``).
    pricing: PriceBook | None = field(default=None, repr=False)
    #: The name of the registered provider that gets the call. The record's name is the one
    #: its prices go by, which can be another provider's.
    registered_provider: str | None = None

    @property
    def priced_limit(self) -> BudgetLimit:
        """The limit with the prices its reservation settles at, for a recovery record."""

        if self.pricing is None:
            return self.limit
        return _budget_limit_with_pricing(self.limit, self.pricing)


def _accounting_reservation_record(
    reservation: BudgetStepReservation,
) -> BudgetReservationRecord:
    """Restore transient request evidence while calculating an exact settlement."""

    return reservation.record.model_copy(
        update={"billing_identity": copy_billing_identity(reservation.request_billing_identity)},
        deep=True,
    )


@dataclass
class BudgetProviderDispatch:
    model_attempt_identity: ModelAttemptIdentity
    reservations: tuple[BudgetStepReservation, ...]
    completion: Event | None = None
    # The provider answered the request with an HTTP refusal, so it cost nothing.
    refused: bool = False
    settled_reservation_ids: set[str] = field(default_factory=set)

    @property
    def settled(self) -> bool:
        return self.settled_reservation_ids == {
            reservation.record.reservation_id for reservation in self.reservations
        }


@dataclass
class BudgetModelStepLifecycle:
    dispatches: list[BudgetProviderDispatch] = field(default_factory=list)
    pending_reservations: tuple[BudgetStepReservation, ...] | None = None
    pending_model_attempt_identity: ModelAttemptIdentity | None = None
    observed_reservation_ids: set[str] = field(default_factory=set)
    reservation_transition_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def provider_dispatch_may_have_occurred(self) -> bool:
        return bool(self.dispatches)

    def prepare_provider_dispatch(
        self,
        model_attempt_identity: ModelAttemptIdentity,
        reservations: list[BudgetStepReservation],
    ) -> None:
        model_attempt_identity = copy_model_attempt_identity(model_attempt_identity)
        if self.pending_reservations is not None or self.pending_model_attempt_identity is not None:
            raise RuntimeError("Provider dispatch already has prepared budget reservations.")
        reservation_ids = {reservation.record.reservation_id for reservation in reservations}
        if len(reservation_ids) != len(reservations) or (
            reservation_ids & self.observed_reservation_ids
        ):
            raise RuntimeError("Budget ledger reused a reservation identity.")
        for reservation in reservations:
            if (
                reservation.record.model_step_id != model_attempt_identity.model_step_id
                or reservation.record.model_attempt_id != model_attempt_identity.model_attempt_id
            ):
                raise ValueError(
                    "Prepared budget reservation belongs to a different model attempt."
                )
        self.observed_reservation_ids.update(reservation_ids)
        self.pending_reservations = tuple(reservations)
        self.pending_model_attempt_identity = model_attempt_identity

    def mark_provider_dispatch(
        self,
        model_attempt_identity: ModelAttemptIdentity,
    ) -> None:
        model_attempt_identity = copy_model_attempt_identity(model_attempt_identity)
        if self.pending_reservations is None or self.pending_model_attempt_identity is None:
            raise RuntimeError("Provider dispatch has no prepared budget reservations.")
        if self.pending_model_attempt_identity != model_attempt_identity:
            raise ValueError("Provider dispatch identity differs from its budget reservations.")
        self.dispatches.append(
            BudgetProviderDispatch(
                model_attempt_identity=model_attempt_identity,
                reservations=self.pending_reservations,
            )
        )
        self.pending_reservations = None
        self.pending_model_attempt_identity = None

    def record_refusal(self, model_attempt_identity: ModelAttemptIdentity) -> None:
        """Note that the provider refused an attempt before any model work.

        An attempt can also fail before its dispatch, on a token count for example.
        """

        for dispatch in self.dispatches:
            if (
                dispatch.model_attempt_identity == model_attempt_identity
                and dispatch.completion is None
            ):
                dispatch.refused = True

    def record_model_completion(
        self,
        event: Event,
        *,
        prepare_event: Callable[[Event], Event],
        settled_at: datetime,
    ) -> Event:
        if not self.dispatches:
            raise RuntimeError("Model completed before provider dispatch was recorded.")
        if self.dispatches[-1].completion is not None:
            raise RuntimeError("Provider dispatch produced more than one model completion.")
        identity = self.dispatches[-1].model_attempt_identity
        if (
            event.payload.get("model_step_id") != identity.model_step_id
            or event.payload.get("model_attempt_id") != identity.model_attempt_id
        ):
            raise ValueError("Model completion identity differs from its provider dispatch.")
        completion = _model_completion_with_budget_settlement_evidence(
            event,
            self.dispatches[-1].reservations,
            prepare_event=prepare_event,
            settled_at=settled_at,
        )
        self.dispatches[-1].completion = completion
        return completion.model_copy(deep=True)


def _settled_reason(reason: str, limit: BudgetLimit) -> str:
    if settles_at_reported_charge(limit):
        return f"{reason}; settled at the provider's reported charge"
    return reason


def _model_completion_reconciliation(
    event: Event,
    reservation: BudgetStepReservation,
    *,
    settled_at: datetime,
) -> BudgetReconciliation:
    terminal_description = (
        "auxiliary attempt settled"
        if event.type is EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED
        else "model completed"
    )
    raw_identity = event.payload.get("billing_identity")
    completed_billing_identity = (
        BillingIdentity.model_validate(raw_identity) if type(raw_identity) is dict else None
    )
    pricing: BudgetReconciliationPricing | None = None
    try:
        priced_actual = budget_actual_cost_for_event(
            limit=reservation.limit,
            event=event,
            pricing=reservation.pricing,
        )
    except ValueError as exc:
        actual_amount = reservation.record.reserved_amount
        settlement_kind: Literal["completed", "conservative"] = "conservative"
        reason = (
            f"{terminal_description}; {exc}"
            if isinstance(exc, RequestChargeMissing)
            else f"{terminal_description} without priced usage; charged reserved amount"
        )
    else:
        actual_amount = priced_actual.amount
        settlement_kind = "completed"
        reason = _settled_reason(terminal_description, reservation.limit)
        completed_billing_identity = priced_actual.billing_identity or completed_billing_identity
        pricing = priced_actual.pricing
    return budget_reconciliation_preview(
        _accounting_reservation_record(reservation),
        actual_amount=actual_amount,
        settlement_kind=settlement_kind,
        reason=reason,
        occurred_at=settled_at,
        billing_identity=completed_billing_identity,
        pricing=pricing,
    )


def _reconciliation_pricing_evidence(
    reconciliation: BudgetReconciliation,
) -> BudgetReconciliationPricing | None:
    if reconciliation.pricing_provider_name is None:
        return None
    if (
        reconciliation.pricing_model is None
        or reconciliation.pricing_match is None
        or reconciliation.pricing_provenance is None
    ):
        raise ValueError("Budget reconciliation has incomplete pricing evidence.")
    return BudgetReconciliationPricing(
        provider_name=reconciliation.pricing_provider_name,
        model=reconciliation.pricing_model,
        match=reconciliation.pricing_match,
        provenance=reconciliation.pricing_provenance,
        effective_from=reconciliation.pricing_effective_from,
        effective_through=reconciliation.pricing_effective_through,
        tier_max_input_tokens=reconciliation.pricing_tier_max_input_tokens,
        billing_identity=reconciliation.billing_identity,
    )


def _publication_safe_model_completion_reconciliation(
    event: Event,
    reservation: BudgetStepReservation,
    *,
    prepare_event: Callable[[Event], Event],
    settled_at: datetime,
) -> BudgetReconciliation:
    exact = _model_completion_reconciliation(
        event,
        reservation,
        settled_at=settled_at,
    )
    try:
        return _publication_safe_reconciliation(
            prepare_event,
            reservation=reservation,
            reconciliation=exact,
        )
    except ValueError as exact_error:
        fallback = budget_reconciliation_preview(
            _accounting_reservation_record(reservation),
            actual_amount=reservation.record.reserved_amount,
            settlement_kind="conservative",
            reason=reservation.record.settlement_fallback.reconciliation_reason,
            occurred_at=settled_at,
            billing_identity=exact.billing_identity,
        )
        try:
            return _publication_safe_reconciliation(
                prepare_event,
                reservation=reservation,
                reconciliation=fallback,
            )
        except Exception as fallback_error:
            add_exception_note_safely(
                exact_error,
                "The prevalidated conservative model-budget publication fallback "
                f"also failed: {type(fallback_error).__name__}.",
            )
            raise exact_error from fallback_error


def _model_completion_with_budget_settlement_evidence(
    event: Event,
    reservations: tuple[BudgetStepReservation, ...],
    *,
    prepare_event: Callable[[Event], Event],
    settled_at: datetime,
) -> Event:
    if type(event) is not Event or event.type not in {
        EventType.MODEL_COMPLETED,
        EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED,
    }:
        raise ValueError("Budget settlement evidence requires one model accounting terminal event.")
    if MODEL_COMPLETION_BUDGET_SETTLEMENTS_KEY in event.payload:
        raise ValueError("Model completion already contains budget settlement evidence.")
    prepared_event = prepare_event(event)
    if type(prepared_event) is not Event:
        raise TypeError("Model completion preparation must return an Event.")
    if not reservations and event.type == EventType.MODEL_COMPLETED:
        return prepared_event

    reconciliations = tuple(
        _publication_safe_model_completion_reconciliation(
            event,
            reservation,
            prepare_event=prepare_event,
            settled_at=settled_at,
        )
        for reservation in reservations
    )

    return _model_completion_with_reconciliation_evidence(
        prepared_event,
        reconciliations=reconciliations,
        reservation_ids=tuple(reservation.record.reservation_id for reservation in reservations),
        prepare_event=prepare_event,
    )


def _model_completion_with_reconciliation_evidence(
    prepared_event: Event,
    *,
    reconciliations: tuple[BudgetReconciliation, ...],
    reservation_ids: tuple[str, ...],
    prepare_event: Callable[[Event], Event],
) -> Event:
    payload = copy_json_value(prepared_event.payload, "model_completion_payload")
    payload[MODEL_COMPLETION_BUDGET_SETTLEMENTS_KEY] = [
        budget_reconciliation_payload(reconciliation) for reconciliation in reconciliations
    ]
    completion = event_with_runtime_nested_payload_authority(
        prepared_event.model_copy(update={"payload": payload}, deep=True),
        ("budget_settlements", "*", "reservation_id"),
        ("budget_settlements", "*", "settlement_id"),
        ("budget_settlements", "*", "budget_limit_id"),
        ("budget_settlements", "*", "model_step_id"),
        ("budget_settlements", "*", "model_attempt_id"),
    )
    completion = prepare_event(completion)
    if type(completion) is not Event:
        raise TypeError("Model completion preparation must return an Event.")
    parsed = model_completion_budget_settlements(
        completion,
        reservation_ids=reservation_ids,
    )
    if parsed != tuple(reconciliations):
        raise RuntimeError("Model completion publication changed budget settlement evidence.")
    return completion


@dataclass(frozen=True)
class LimitEvaluation:
    decision: StopDecision | None
    usage_summary: SessionUsageSummary
    cost_summary: SessionCostTotals | None
    events: tuple[Event, ...] = ()
    finish: StopDecision | None = None


@dataclass(frozen=True)
class _CeilingObservation:
    since: datetime | None
    revision: int | None
    spent: Decimal
    settled_before_read: Decimal | None


_ObservedCeilingSpend = Mapping[str, _CeilingObservation]


@dataclass(frozen=True)
class BudgetEvaluation:
    check: BudgetCheck | None
    events: tuple[Event, ...] = ()
    finish: StopDecision | None = None
    #: The book each reserving limit was admitted at when it isn't the limit's own (a
    #: Gateway's prices beside it), by limit id: the step reserves and settles at it.
    admitted_pricing: Mapping[str, PriceBook] = field(default_factory=dict)
    #: What this check observed spent under each spending ceiling.
    observed_ceiling_spend: _ObservedCeilingSpend = field(default_factory=dict)


@dataclass(frozen=True)
class OperationAllowance:
    """The most one operation can use, stated by the operation itself."""

    reservation: BudgetReservation
    #: The provider takes no bound on the operation's hosted searches.
    unbounded_web_search: bool = False


#: Works out the most one call can use, when a ceiling needs to know.
CallSize = Callable[[], Awaitable[BudgetReservation]]


class OperationAllowanceRefused(ValueError):
    """A limit that must price an operation's allowance can't."""


def _require_priced_allowance(
    allowance: OperationAllowance,
    limits: Iterable[_EffectiveBudgetLimit],
    *,
    provider_name: str | None,
    model: str | None,
    price: Callable[[_EffectiveBudgetLimit, str, str], object],
) -> None:
    """Refuse the allowance unless every limit that stops work can price it.

    ``price`` is how the reservation itself prices it, so a limit that takes a
    Gateway's prices is checked with the same book it would reserve at.
    """

    for limit in limits:
        if limit.action != "interrupt" or limit.allow_unpriced:
            continue
        if allowance.unbounded_web_search:
            raise OperationAllowanceRefused(
                "Budget cannot be verified because the provider gives no bound on the "
                "call's web searches."
            )
        if provider_name is None or model is None:
            raise OperationAllowanceRefused(
                "Budget cannot be verified without the call's provider and model."
            )
        try:
            price(limit, provider_name, model)
        except ValueError as exc:
            raise OperationAllowanceRefused(str(exc)) from exc


#: The least a call can use, priced to learn whether its price says what a call can cost.
_ONE_TOKEN_EACH = BudgetReservation(max_input_tokens=1, max_output_tokens=1)


def _ceiling_revision(limit: BudgetLimit) -> int | None:
    if not isinstance(limit, _EffectiveBudgetLimit):
        return None
    managed = limit.managed_amount
    return None if managed is None or managed.answer is None else managed.answer.revision


def _is_missing_without_reservation_arg(exc: TypeError) -> bool:
    message = str(exc)
    return "unexpected keyword argument" in message and "without_reservation_for" in message


def _dearest(
    reservation: BudgetReservation, price: Callable[[BudgetReservation], Decimal]
) -> BudgetReservation:
    """``reservation``, with its input held as cache writes where those cost more."""

    if reservation.max_cache_read_input_tokens or reservation.max_cache_write_input_tokens:
        return reservation
    amount = price(reservation)
    writes = reservation.model_copy(
        update={
            "max_input_tokens": 0,
            "max_cache_write_input_tokens": reservation.max_input_tokens,
        }
    )
    try:
        return writes if price(writes) > amount else reservation
    except ValueError:
        # The price has no rate for cache writes, so none can be counted for the call.
        return reservation


def _with_web_searches(limit: BudgetLimit, calls: int) -> BudgetReservation | None:
    """The limit's own reservation, holding at least ``calls`` provider searches."""

    reservation = limit.reservation
    if reservation is None or calls <= reservation.max_web_search_calls:
        return reservation
    return reservation.model_copy(update={"max_web_search_calls": calls})


@dataclass(frozen=True)
class BudgetReservationSetup:
    reservations: tuple[BudgetStepReservation, ...]
    failure: BudgetReservationResult | None
    events: tuple[Event, ...]
    error: BaseException | None


@dataclass(frozen=True)
class OperationReservationSetup:
    reservations: tuple[BudgetStepReservation, ...]
    results: tuple[BudgetReservationResult, ...]
    events: tuple[Event, ...]
    releases: tuple[BudgetReconciliation, ...]
    failure: BudgetReservationResult | None
    error: BaseException | None


@dataclass(frozen=True)
class OperationBudgetCheck:
    limit: BudgetLimit
    check: BudgetCheck


@dataclass(frozen=True)
class BudgetedOperationSucceeded(Generic[_OperationResultT]):
    result: _OperationResultT
    events: tuple[Event, ...]


@dataclass(frozen=True)
class BudgetedOperationRejected:
    failure: BudgetReservationResult
    events: tuple[Event, ...]


@dataclass(frozen=True)
class BudgetedOperationFailed:
    error: BaseException
    cause: BaseException | None
    events: tuple[Event, ...]


@dataclass
class _BudgetedOperationLifecycle:
    reservations: list[BudgetStepReservation] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    reservation_dispatch_id: str | None = None
    provider_dispatch_started: bool = False
    settled: bool = False
    predispatch_release_reason: str = "context compaction reservation lost before provider dispatch"


@dataclass(frozen=True)
class _BudgetLimitOutcome:
    decision: StopDecision
    check: BudgetCheck


class SessionUsageTracker:
    """Incrementally accumulate usage with one ordered tail query per refresh."""

    def __init__(self, session_store: SessionStore, *, session_id: str) -> None:
        self._session_store = session_store
        self._session_id = require_clean_nonblank(session_id, "session_id")
        self._summary = SessionUsageSummary(session_id=self._session_id)
        self._summary_after_sequence = 0
        self._summary_start_sequence = 0
        self._summary_generation: int | None = None
        self._summary_lock = asyncio.Lock()
        self._cost_lock = asyncio.Lock()
        self._cost_snapshots: dict[tuple[str, str], CostAccountingSnapshot] = {}
        self._cost_scope_ids: dict[str, set[str]] = {}

    async def mark_current_position(self) -> None:
        async with self._summary_lock:
            snapshot = await self._session_store.read_usage_accounting(
                EventQuery(session_id=self._session_id)
            )
            self._summary_after_sequence = snapshot.through_sequence
            self._summary_start_sequence = snapshot.through_sequence
            self._summary_generation = snapshot.generation

    async def usage_summary(self) -> SessionUsageSummary:
        return (await self.usage_snapshot()).summary.model_copy(deep=True)

    async def usage_snapshot(self) -> UsageAccountingSnapshot:
        async with self._summary_lock:
            snapshot = await self._session_store.read_usage_accounting(
                EventQuery(session_id=self._session_id, after_sequence=self._summary_after_sequence)
            )
            if snapshot.through_sequence < self._summary_after_sequence:
                raise ValueError("Usage accounting watermark moved backwards.")
            if (
                self._summary_generation is not None
                and snapshot.generation != self._summary_generation
            ):
                snapshot = await self._session_store.read_usage_accounting(
                    EventQuery(
                        session_id=self._session_id, after_sequence=self._summary_start_sequence
                    )
                )
                self._summary = snapshot.summary
            else:
                self._summary = combine_session_usage_summaries(
                    self._session_id, (self._summary, snapshot.summary)
                )
            self._summary_after_sequence = max(
                self._summary_after_sequence, snapshot.through_sequence
            )
            self._summary_generation = snapshot.generation
            return UsageAccountingSnapshot(
                through_sequence=self._summary_after_sequence,
                generation=snapshot.generation,
                summary=self._summary.model_copy(deep=True),
            )

    async def retain_cost_scopes(self, namespace: str, identities: set[str]) -> None:
        """Retain only currently configured scopes, never past policy generations."""
        async with self._cost_lock:
            self._cost_scope_ids[namespace] = identities.copy()
            self._cost_snapshots = {
                key: value
                for key, value in self._cost_snapshots.items()
                if key[0] != namespace or key[1] in identities
            }

    async def cost_snapshot(
        self,
        namespace: str,
        identity: str,
        read: Callable[[CostAccountingSnapshot | None], Awaitable[CostAccountingSnapshot]],
    ) -> CostAccountingSnapshot:
        async with self._cost_lock:
            key = (namespace, identity)
            snapshot = await read(self._cost_snapshots.get(key))
            if snapshot.details is not None or snapshot.session_details or snapshot.session_totals:
                raise ValueError("Routine cost accounting must return totals only.")
            if snapshot.durable_totals is None:
                raise NotImplementedError("Active cost accounting requires exact durable totals.")
            if snapshot.cursor is None:
                # Some stores can prove exact totals but cannot safely use a
                # sequence cursor for this scope. Do not cache that baseline.
                self._cost_snapshots.pop(key, None)
                return snapshot
            if identity in self._cost_scope_ids.get(namespace, set()):
                self._cost_snapshots[key] = snapshot.model_copy(deep=True)
            return snapshot


class BudgetReservationIdentityGuard:
    """Atomically bind reservation identities in both shared durability domains."""

    def __init__(self, session_store: SessionStore, budget_ledger: BudgetLedger) -> None:
        self._session_store = session_store
        self._budget_ledger = budget_ledger

    async def claim(
        self,
        reservation_id: str,
        *,
        publication_session_id: str,
        publication_id: str,
    ) -> None:
        """Claim one id before adding it to cleanup or provider-dispatch state."""
        reservation_id = require_clean_nonblank(reservation_id, "reservation_id")
        publication_session_id = require_clean_nonblank(
            publication_session_id,
            "publication_session_id",
        )
        publication_id = require_clean_nonblank(publication_id, "publication_id")
        claim = {
            "reservation_id": reservation_id,
            "publication_session_id": publication_session_id,
            "publication_id": publication_id,
        }
        # Claim the publication store first so a stale session owner cannot
        # poison the shared ledger registry. The ledger-domain claim then
        # closes split-store topologies before provider-controlled work starts.
        await self._session_store.claim_budget_reservation_identity(**claim)
        await self._budget_ledger.claim_reservation_identity(**claim)


_UNRESOLVED_FORK_LINEAGE = object()
# Enough for a few unreserved cost lines; a larger output proves there are some.
_UNRESERVED_SPEND_DETAIL_BYTES = 64 * 1024
_FORK_LINEAGE_OWNER_CACHE_SIZE = 4096


class RunLimitController:
    """Evaluate run limits and own durable budget-accounting lifecycle."""

    def __init__(
        self,
        *,
        session_store: SessionStore,
        budget_store: BudgetStore,
        budget_ledger: BudgetLedger,
        event_writer: RuntimeEventWriter,
        clock: Callable[[], datetime],
        budget_binding_receiver: BudgetBindingReceiver | None = None,
        common_root_budget_binding_enabled: bool = False,
        fork_lineage_tools: Callable[[str, Session], None] | None = None,
        fork_caps: Callable[[str | None, str, str], tuple[_EffectiveBudgetLimit, ...]]
        | None = None,
        fork_cap_pricing: Callable[[str], Awaitable[None]] | None = None,
        session_caps: Callable[[Session], tuple[_EffectiveBudgetLimit, ...]] | None = None,
        session_cap_pricing: Callable[[Session], Awaitable[None]] | None = None,
        fork_tool_call_limits: Callable[[], Mapping[str, int]] | None = None,
        policy_prices: PolicyPrices | None = None,
        managed_amount: Callable[[_EffectiveBudgetLimit], ManagedAmount | None] | None = None,
        ceilings: Callable[[], tuple[_EffectiveBudgetLimit, ...]] = tuple,
        provider: Callable[[str], ModelProvider | None] | None = None,
    ) -> None:
        self._session_store = session_store
        self._pending_charges = PendingRequestCharges(budget_ledger, provider)
        # The spending ceilings set in Cayu Cloud now. They are no part of a run's budget
        # policy, and every model call reserves the most it can use against each.
        self.ceilings = ceilings
        self._warned_of_ceilings: set[str] = set()
        # What the last check of each ceiling saw spent, and the start of its window then.
        self._ceiling_spend: dict[str, tuple[datetime | None, Decimal]] = {}
        # Window start and settings revision last synced for each ceiling's opening spend.
        self._ceiling_opening_synced: dict[str, tuple[datetime, int | None]] = {}
        # Remember if a custom session store does not implement without_reservation_for.
        self._opening_spend_filter_unsupported = False
        # What the application knows now of a policy limit's managed amount.
        self._managed_amount = managed_amount
        # The Gateways' prices, for the application limits that take them.
        self._policy_prices = policy_prices
        # Each enrolled controller's tool-call limit, by name; outside every profile, like the caps.
        self._fork_tool_call_limits = fork_tool_call_limits
        # Other caps the host builds for one session, such as a knowledge recheck's.
        self._session_caps = session_caps
        # Prices those caps before ``session_caps`` reads them on the async path.
        self._session_cap_pricing = session_cap_pricing
        # The gate and per-fork cap for a session's lineage owner, id and instance id.
        self._fork_lineage_budget_limits = fork_caps
        # Prices an owner's caps before ``fork_caps`` reads them on the async path.
        self._fork_cap_pricing = fork_cap_pricing
        # Refuses a lineage session holding a tool its controller's allowance no longer does.
        self._fork_lineage_tools = fork_lineage_tools
        # Lineage owners of unmarked sessions, settled through their parents, by
        # session id and instance id, so each incarnation walks its parents once.
        self._fork_lineage_owners: OrderedDict[tuple[str, str], str | None] = OrderedDict()
        self._budget_store = budget_store
        self._budget_ledger = budget_ledger
        # The managed amounts this process told its ledger, by application and limit.
        self._managed_amounts_told: dict[tuple[str, str], ManagedAmountAnswer] = {}
        self._event_writer = event_writer
        self._clock = clock
        self._budget_binding_receiver = budget_binding_receiver
        self._common_root_budget_binding_enabled = common_root_budget_binding_enabled
        self._reservation_identity_guard = BudgetReservationIdentityGuard(
            session_store,
            budget_ledger,
        )
        self._global_settlement_recovery_lock = asyncio.Lock()
        self._global_settlement_recovery_after: BudgetSettlementCursor | None = None

    async def fork_lineage_budget_limits(
        self, session: Session, *, price_session_caps: bool = True
    ) -> tuple[_EffectiveBudgetLimit, ...]:
        """Host limits for a session in a fork controller's lineage; raises when it may not run.

        They are app-owned like policy limits but session-scoped, so they are
        evaluated with the policy limits before every model step and operation,
        and kept out of execution-profile identity: the host can change a cap
        without making existing forks fail profile checks. A session without a
        lineage marker settles its owner through its parents; a malformed or
        unsettled lineage fails closed. The owner's caps are priced first, so
        a controller whose caps follow live prices is checked, and its total's
        unreserved spend counted, at the current prices. Any other cap the host
        builds for this one session (``session_caps``, a knowledge recheck's) comes
        after them, and is applied and reserved the same way; it is priced first too
        (``session_cap_pricing``), except when ``price_session_caps`` is false: a caller
        that only settles the lineage before the run's protected, time-bounded checks
        leaves the price to them, so a failed price refuses the step that needed it.
        """

        if price_session_caps and self._session_cap_pricing is not None:
            await self._session_cap_pricing(session)
        caps = () if self._session_caps is None else self._session_caps(session)
        if self._fork_lineage_budget_limits is None:
            return caps
        owner = await self._fork_lineage_owner(session)
        if owner is not None and self._fork_cap_pricing is not None:
            await self._fork_cap_pricing(owner)
        limits = self._fork_lineage_budget_limits(owner, session.id, session.instance_id)
        if owner is not None and self._fork_lineage_tools is not None:
            # The host-tool allowance is read from the current enrollment too,
            # so a fork that holds a tool it no longer may stops here.
            self._fork_lineage_tools(owner, session)
        for limit in limits:
            if (
                lineage_owner := fork_controller_total_owner(limit)
            ) is not None and fork_controller_total_epoch(limit) is None:
                # An epoch's total counts only what reserved against its own
                # ledger entry, so spend outside it is another period's, never
                # this one's: there is nothing for the ledger to miss.
                await self._require_total_holds_lineage_spend(lineage_owner, limit)
            elif owner is not None and _is_reserved_session_cap(limit):
                await self._require_fork_cap_holds_session_spend(session, limit)
        return (*limits, *caps)

    async def _fork_lineage_owner(self, session: Session) -> str | None:
        """The controller that owns the session's fork lineage, or ``None`` outside one.

        A malformed or unsettled lineage fails closed.
        """

        try:
            owner = self._own_row_fork_lineage_owner(session)
            if owner is _UNRESOLVED_FORK_LINEAGE:
                key = (session.id, session.instance_id)
                owner = self._fork_lineage_owners.get(key, _UNRESOLVED_FORK_LINEAGE)
                if owner is _UNRESOLVED_FORK_LINEAGE:
                    lineage = await resolve_fork_lineage_async(session, self._session_store.load)
                    owner = lineage.owner()
                    self._remember_fork_lineage_owner(key, owner)
        except ValueError:
            raise ForkControllerDenied(
                "The session's fork lineage cannot be resolved; it cannot run."
            ) from None
        return cast("str | None", owner)

    async def fork_tool_call_limit(self, session: Session) -> int | None:
        """The host's limit on the tool calls this session may run for real, or ``None``.

        Set for each session of a fork controller's lineage whose controller is
        enrolled with ``max_tool_calls_per_fork``, and read from the current
        enrollment before each round is planned, so it is kept out of
        execution-profile identity like the caps.
        """

        limits = {} if self._fork_tool_call_limits is None else self._fork_tool_call_limits()
        if not limits:
            # No controller sets one, so no session's lineage is even read.
            return None
        owner = await self._fork_lineage_owner(session)
        return None if owner is None else limits.get(owner)

    async def _require_total_holds_lineage_spend(
        self, owner: str, limit: _EffectiveBudgetLimit
    ) -> None:
        """Refuse a total whose ledger entry does not hold all of the lineage's spend.

        Concurrent forks are bounded by the total's ledger entry, which holds
        only model attempts that reserved against it. Spend from before the
        host set the total, or from a process running without it, would let
        forks jointly pass the total, so the lineage fails closed instead.
        """

        if await self._spent_without_reserving(limit, EventQuery(), fork_lineage_owner=owner):
            raise ForkControllerDenied(
                "The controller's forks spent before its total_budget_limit was set, so the "
                "budget ledger cannot hold that spend against the total; they cannot run "
                "under it. Give the total an epoch, or enroll the controller under a new "
                "name, to start a new total."
            )

    async def _require_fork_cap_holds_session_spend(
        self, session: Session, limit: _EffectiveBudgetLimit
    ) -> None:
        """Refuse a per-fork cap whose ledger entry does not hold all of the fork's spend.

        A cap is optional, so a fork may have run uncapped, or under a total alone,
        before the host set a per-fork cap. The ledger entry holds only attempts
        that reserved against the cap, so that spend would go uncounted and the
        fork could pass the cap by it. It is read before every step, never
        remembered: another process serving the same fork without the cap, such
        as one still on the previous enrollment during a rollout, can add such
        spend between two steps here. One step of a capped fork reads this
        session's cost lines that have no accepted reservation for the cap; an
        uncapped fork reads nothing.
        """

        if await self._spent_without_reserving(limit, EventQuery(session_id=session.id)):
            raise ForkControllerDenied(
                "The fork spent before its controller's fork_budget_limit was set, so the "
                "budget ledger cannot hold that spend against the cap; it cannot run under "
                "it. Fork again from the source to run under the cap."
            )

    async def _spent_without_reserving(
        self,
        limit: _EffectiveBudgetLimit,
        query: EventQuery,
        *,
        fork_lineage_owner: str | None = None,
    ) -> bool:
        """Whether any cost line the query reads did not reserve against ``limit``."""

        from cayu.runtime._cost_accounting import CostAccountingOutputTooLarge

        # Any cost line counts, priced or not: provider-hosted evidence without
        # a completion is a line that neither step counter records.
        try:
            snapshot = await self._session_store.read_cost_accounting(
                query,
                limit.pricing,
                currency=limit.currency,
                details=True,
                max_detail_bytes=_UNRESERVED_SPEND_DETAIL_BYTES,
                fork_lineage_owner=fork_lineage_owner,
                without_reservation_for=limit.budget_limit_id,
            )
        except CostAccountingOutputTooLarge:
            return True
        return snapshot.details is None or bool(snapshot.details.line_items)

    def known_fork_lineage_budget_limits(
        self, session: Session
    ) -> tuple[_EffectiveBudgetLimit, ...]:
        """The limits ``fork_lineage_budget_limits`` admitted for this session, without I/O.

        For synchronous configuration such as provider pricing selection. It
        never refuses: the asynchronous check before each step does. Caps that
        follow live prices are read as that check last priced them.
        """

        try:
            caps = () if self._session_caps is None else self._session_caps(session)
        except (ValueError, ForkControllerDenied):
            caps = ()
        if self._fork_lineage_budget_limits is None:
            return caps
        try:
            owner = self._own_row_fork_lineage_owner(session)
            if owner is _UNRESOLVED_FORK_LINEAGE:
                owner = self._fork_lineage_owners.get(
                    (session.id, session.instance_id), _UNRESOLVED_FORK_LINEAGE
                )
            if owner is _UNRESOLVED_FORK_LINEAGE:
                return caps
            return (
                *self._fork_lineage_budget_limits(
                    cast("str | None", owner), session.id, session.instance_id
                ),
                *caps,
            )
        except (ValueError, ForkControllerDenied):
            return caps

    @staticmethod
    def _own_row_fork_lineage_owner(session: Session) -> object:
        """The owner a session's own row settles, or ``_UNRESOLVED_FORK_LINEAGE``.

        A row with an overlay record, a lineage marker, or no parent at all is
        never read from the cache, so a new session that reuses a deleted
        session's id is judged by its own durable metadata.
        """

        lineage = resolve_fork_lineage(session, None)
        if not lineage.settled:
            return _UNRESOLVED_FORK_LINEAGE
        return lineage.owner()

    def _remember_fork_lineage_owner(self, key: tuple[str, str], owner: str | None) -> None:
        # Keyed by the session incarnation: a session recreated under a deleted
        # session's id has a new instance id and walks its own parents again.
        self._fork_lineage_owners[key] = owner
        self._fork_lineage_owners.move_to_end(key)
        while len(self._fork_lineage_owners) > _FORK_LINEAGE_OWNER_CACHE_SIZE:
            self._fork_lineage_owners.popitem(last=False)

    async def _verify_retained_budget_binding(self, binding: BudgetBinding) -> None:
        """Cleanup-only read through the original frozen runtime ledger.

        Never call the receiver: revocation or configuration changes must not
        manufacture a new sponsor or make historical accounting look settled.
        """
        binding = copy_budget_binding(binding)
        await self._budget_ledger._require_registered_budget_binding(
            binding_id=binding.binding_id,
            authority_digest=binding.authority_digest,
            allowance=binding.allowance,
        )

    def _supports_producer_budget_readback(self) -> bool:
        return self._budget_ledger._supports_producer_budget_readback()

    async def _read_producer_budget_settlement(self, command):
        from cayu.runtime._producer_budget import read_producer_budget_settlement

        return await read_producer_budget_settlement(self, command)

    async def inspect_budget_binding(self, *, request: object) -> BudgetBinding:
        """Resolve configured authority without consuming/registering ledger capacity.

        Receiving coordinators use the same frozen runtime receiver as actual
        dispatch. A mutable facade field cannot silently select another root.
        The trusted receiver retains its existing resolve/register contract;
        this method itself performs no budget-ledger mutation.
        """

        receiver = self._budget_binding_receiver
        resolver = None if receiver is None else getattr(receiver, "register", None)
        if resolver is None and receiver is not None:
            resolver = getattr(receiver, "resolve_budget_binding", None)
        if resolver is None:
            raise RuntimeError("No trusted common-root budget binding receiver is configured.")
        binding = await resolver(request=request)
        if type(binding) is not BudgetBinding:
            raise TypeError("Budget binding receivers must return BudgetBinding instances.")
        return copy_budget_binding(binding)

    async def resolve_budget_binding(self, *, request: object) -> BudgetBinding:
        """Resolve a trusted binding or fail closed for bound dispatch."""
        binding = await self.inspect_budget_binding(request=request)
        await self._budget_ledger.register_budget_binding(
            binding_id=binding.binding_id,
            authority_digest=binding.authority_digest,
            allowance=binding.allowance,
        )
        return binding

    async def _binding_for_dispatch(
        self,
        *,
        request: dict[str, object],
        binding: BudgetBinding | None,
        trusted_binding: bool = False,
        constraint_checked: bool = False,
    ) -> BudgetBinding | None:
        """Resolve configured authority; never silently downgrade a bound app.

        ``constraint_checked`` skips reading the service-budget constraint, for a
        binding this method resolved for the same dispatch just before.
        """
        from cayu.runtime._temporary_service_budget import (
            admitted_service_budget_constraint,
            require_service_budget_binding,
        )

        session_id = request.get("session_id")
        if type(session_id) is not str:
            raise ValueError("Budget dispatch requires its receiving session identity.")
        if constraint_checked and not trusted_binding:
            raise ValueError("Only a trusted budget binding can skip its constraint check.")
        constraint = (
            None
            if constraint_checked
            else await admitted_service_budget_constraint(
                self._session_store, session_id=session_id
            )
        )
        if binding is not None:
            if trusted_binding:
                binding = copy_budget_binding(binding)
            else:
                resolved = await self.inspect_budget_binding(request=request)
                supplied = copy_budget_binding(binding)
                if not supplied.exact_match(resolved):
                    raise ValueError(
                        "Supplied budget binding conflicts with trusted receiver authority."
                    )
                binding = resolved
        elif self._common_root_budget_binding_enabled:
            binding = await self.inspect_budget_binding(request=request)
        require_service_budget_binding(constraint, binding)
        if binding is not None:
            await self._budget_ledger.register_budget_binding(
                binding_id=binding.binding_id,
                authority_digest=binding.authority_digest,
                allowance=binding.allowance,
            )
        return binding

    def usage_tracker(self, session_id: str) -> SessionUsageTracker:
        return SessionUsageTracker(self._session_store, session_id=session_id)

    def reservation_identity_guard(self) -> BudgetReservationIdentityGuard:
        """Return the controller's store-wide live identity guard."""

        return self._reservation_identity_guard

    @property
    def reservation_ttl_seconds(self) -> int | None:
        return self._budget_ledger.reservation_ttl_seconds

    async def prepare_borrowed_automatic_compaction_budget_authority(
        self,
        *,
        session: Session,
        stage: ModelCompletionStage,
        provider_name: str,
        pricing_provider_name: str,
        model: str,
        model_attempt_identity: ModelAttemptIdentity,
        reservations: tuple[BudgetStepReservation, ...],
    ) -> BaseException | None:
        """Own compactor reservations that cannot be attached to a borrowed stage."""

        if not reservations:
            return None
        if type(session) is not Session or type(stage) is not ModelCompletionStage:
            raise TypeError("Borrowed compaction authority requires an exact session and stage.")
        if (
            stage.session_id != session.id
            or stage.purpose != "assistant-turn"
            or stage.state != "in_flight"
        ):
            raise RuntimeError(
                "Borrowed compaction budget authority requires an active assistant stage."
            )
        provider_name = require_clean_nonblank(provider_name, "provider_name")
        pricing_provider_name = require_clean_nonblank(
            pricing_provider_name,
            "pricing_provider_name",
        )
        model = require_clean_nonblank(model, "model")
        model_attempt_identity = copy_model_attempt_identity(model_attempt_identity)
        reservation_ids = tuple(reservation.record.reservation_id for reservation in reservations)
        recovery_contexts = tuple(
            BudgetReservationRecoveryContext(
                reservation_id=reservation.record.reservation_id,
                budget_limit_id=reservation.record.budget_limit_id,
                reservation_authority_sha256=budget_reservation_authority_sha256(
                    reservation.record
                ),
            )
            for reservation in reservations
        )
        for reservation in reservations:
            record = reservation.record
            if (
                record.session_id != session.id
                or record.agent_name != session.agent_name
                or record.environment_name != session.environment_name
                or record.provider_name != pricing_provider_name
                or record.model != model
                or record.model_step_id != model_attempt_identity.model_step_id
                or record.model_attempt_id != model_attempt_identity.model_attempt_id
                or record.dispatch_id is not None
                or record.status != "active"
            ):
                raise RuntimeError(
                    "Borrowed compaction reservation conflicts with its dispatch authority."
                )
        candidate = _BorrowedAutomaticCompactionBudgetAuthority(
            status="pending",
            session_id=session.id,
            stage_id=stage.stage_id,
            stage_preparation_digest=stage.preparation_digest,
            provider_name=provider_name,
            pricing_provider_name=pricing_provider_name,
            requested_model=model,
            model_step_id=model_attempt_identity.model_step_id,
            model_attempt_id=model_attempt_identity.model_attempt_id,
            reservation_ids=reservation_ids,
            recovery_contexts=recovery_contexts,
        )
        storage_key = _borrowed_automatic_compaction_budget_operation_key(stage.stage_id)

        def prepare_operation(
            current_session: Session,
            checkpoint: dict[str, Any] | None,
            current_record: dict[str, Any] | None,
        ) -> SessionOperationPublication:
            if current_session.id != session.id:
                raise SessionRunFenced(
                    "Borrowed compaction budget authority changed session identity."
                )
            selected = candidate
            if current_record is not None:
                try:
                    current = _BorrowedAutomaticCompactionBudgetAuthority.model_validate(
                        current_record
                    )
                except Exception:
                    raise RuntimeError(
                        "Borrowed compaction budget authority is malformed."
                    ) from None
                if (
                    current.session_id != candidate.session_id
                    or current.stage_id != candidate.stage_id
                    or current.stage_preparation_digest != candidate.stage_preparation_digest
                ):
                    raise RuntimeError(
                        "Borrowed compaction budget authority changed stage ownership."
                    )
                if current == candidate:
                    selected = current
                elif _borrowed_automatic_compaction_budget_record_matches(
                    current,
                    candidate,
                    ignore_status=True,
                ):
                    raise RuntimeError("Borrowed compaction budget attempt is already settled.")
                elif current.status != "settled":
                    raise RuntimeError(
                        "Borrowed compaction stage retains another unsettled budget attempt."
                    )
            return SessionOperationPublication(
                checkpoint={} if checkpoint is None else checkpoint,
                operation_records={storage_key: selected.model_dump(mode="json")},
            )

        async def load_prepared() -> _BorrowedAutomaticCompactionBudgetAuthority | None:
            raw = await self._session_store.load_session_operation(session.id, storage_key)
            if raw is None:
                return None
            try:
                return _BorrowedAutomaticCompactionBudgetAuthority.model_validate(raw)
            except Exception:
                raise RuntimeError("Borrowed compaction budget authority is malformed.") from None

        try:
            await self._session_store.publish_session_operation(
                session.id,
                idempotency_key=storage_key,
                operation_transform=prepare_operation,
                events=[],
                expected_statuses={SessionStatus.RUNNING},
                expected_run_epoch=session.run_epoch,
                expected_transcript_cursor=stage.source_transcript_cursor,
            )
        except BaseException as publication_failure:
            try:
                persisted = await load_prepared()
            except BaseException as reconciliation_failure:
                add_exception_note_safely(
                    publication_failure,
                    "Borrowed compaction budget-authority reconciliation also failed: "
                    f"{type(reconciliation_failure).__name__}: {reconciliation_failure}",
                )
                raise publication_failure from reconciliation_failure
            if persisted == candidate:
                add_exception_note_safely(
                    publication_failure,
                    "Borrowed compaction budget authority is durable; provider dispatch was "
                    "suppressed after acknowledgement failure.",
                )
                return publication_failure
            raise
        persisted = await load_prepared()
        if persisted != candidate:
            raise RuntimeError("Borrowed compaction budget authority changed after publication.")
        return None

    async def reconcile_borrowed_automatic_compaction_budget_authority(
        self,
        *,
        session: Session,
        stage: ModelCompletionStage,
        allow_outcome_unknown: bool = False,
        inspect_only: bool = False,
    ) -> list[Event]:
        """Settle every reservation owned by the borrowed-stage companion record.

        With ``inspect_only``, only check that the ledger still holds each of them, and
        every charge that the session records for what settling them would publish.
        """

        if type(session) is not Session or type(stage) is not ModelCompletionStage:
            raise TypeError("Borrowed compaction reconciliation requires a session and stage.")
        if stage.session_id != session.id:
            raise RuntimeError("Borrowed compaction stage belongs to another session.")
        if type(allow_outcome_unknown) is not bool:
            raise TypeError("allow_outcome_unknown must be a bool.")
        if stage.purpose != "assistant-turn":
            return []
        storage_key = _borrowed_automatic_compaction_budget_operation_key(stage.stage_id)
        raw = await _session_store_call(
            self._session_store.load_session_operation(session.id, storage_key)
        )
        if raw is None:
            return []
        try:
            authority = _BorrowedAutomaticCompactionBudgetAuthority.model_validate(raw)
        except Exception:
            raise RuntimeError("Borrowed compaction budget authority is malformed.") from None
        if (
            authority.session_id != session.id
            or authority.stage_id != stage.stage_id
            or authority.stage_preparation_digest != stage.preparation_digest
        ):
            raise RuntimeError("Borrowed compaction budget authority changed stage ownership.")
        model_attempt_identity = ModelAttemptIdentity(
            model_step_id=authority.model_step_id,
            model_attempt_id=authority.model_attempt_id,
        )
        records: list[BudgetReservationRecord] = []
        for reservation_id, context in zip(
            authority.reservation_ids,
            authority.recovery_contexts,
            strict=True,
        ):
            raw_record = await self._budget_ledger.load_reservation(reservation_id)
            if raw_record is None:
                raise KeyError(f"Budget reservation not found: {reservation_id}")
            record = await _validate_ledger_reservation_against_recovery_context(
                raw_record,
                session_store=self._session_store,
                context=context,
                dispatch_id=authority.model_attempt_id,
            )
            if (
                record.budget_limit_id != context.budget_limit_id
                or record.session_id != session.id
                or record.agent_name != session.agent_name
                or record.environment_name != session.environment_name
                or record.provider_name != authority.pricing_provider_name
                or record.model != authority.requested_model
                or record.model_step_id != authority.model_step_id
                or record.model_attempt_id != authority.model_attempt_id
                or record.status not in {"active", "reconciled", "released"}
            ):
                raise RuntimeError(
                    "Borrowed compaction recovery found conflicting reservation authority."
                )
            records.append(record)
        if inspect_only:
            for record in records:
                await self._require_recorded_charge_held(session, record.reservation_id)
            await self._require_pending_charges_held(session)
            return []
        provider_dispatch_possible = any(record.dispatch_id is not None for record in records)

        events = await self.recover_pending_budget_settlements(session_id=session.id)
        if authority.status == "pending":
            for record, context in zip(records, authority.recovery_contexts, strict=True):
                if record.status == "active" and record.dispatch_id is None:
                    events = _merge_events_by_id(
                        events,
                        await self.release_pre_provider_dispatch_reservations(
                            reservation_ids=(record.reservation_id,),
                            recovery_contexts=(context,),
                            dispatch_id=authority.model_attempt_id,
                        ),
                    )
                elif record.status == "active":
                    events = _merge_events_by_id(
                        events,
                        await self.reconcile_manual_model_completion_reservations(
                            reservation_ids=(record.reservation_id,),
                            recovery_contexts=(context,),
                            session=session,
                            provider_name=authority.pricing_provider_name,
                            model=authority.requested_model,
                            model_attempt_identity=model_attempt_identity,
                            dispatch_id=authority.model_attempt_id,
                            is_automatic_context_compaction=True,
                        ),
                    )
                else:
                    await self.require_model_completion_reservation_settlements(
                        reservation_ids=(record.reservation_id,),
                        recovery_contexts=(context,),
                        dispatch_id=authority.model_attempt_id,
                    )
            events = _merge_events_by_id(
                events,
                await self.recover_pending_budget_settlements(session_id=session.id),
            )
        await self.require_model_completion_reservation_settlements(
            reservation_ids=authority.reservation_ids,
            recovery_contexts=authority.recovery_contexts,
            dispatch_id=authority.model_attempt_id,
        )

        if authority.status == "settled":
            return events
        if provider_dispatch_possible and not allow_outcome_unknown:
            raise BorrowedAutomaticCompactionOutcomeUnknown(
                "The borrowed assistant stage retains an automatic-compaction dispatch "
                "without a durably captured outcome. Explicit model-stage settlement is "
                f"required before retrying: {stage.stage_id}"
            )
        settled = authority.model_copy(update={"status": "settled"})

        def settle_operation(
            current_session: Session,
            checkpoint: dict[str, Any] | None,
            current_record: dict[str, Any] | None,
        ) -> SessionOperationPublication:
            if current_session.id != session.id or current_record is None:
                raise SessionRunFenced(
                    "Borrowed compaction budget authority disappeared during settlement."
                )
            try:
                current = _BorrowedAutomaticCompactionBudgetAuthority.model_validate(current_record)
            except Exception:
                raise RuntimeError("Borrowed compaction budget authority is malformed.") from None
            if current != authority and current != settled:
                raise RuntimeError(
                    "Borrowed compaction budget authority changed during settlement."
                )
            return SessionOperationPublication(
                checkpoint={} if checkpoint is None else checkpoint,
                operation_records={storage_key: settled.model_dump(mode="json")},
            )

        try:
            await _session_store_call(
                self._session_store.publish_session_operation(
                    session.id,
                    idempotency_key=storage_key,
                    operation_transform=settle_operation,
                    events=[],
                    expected_run_epoch=session.run_epoch,
                )
            )
        except BaseException as publication_failure:
            try:
                persisted_raw = await self._session_store.load_session_operation(
                    session.id,
                    storage_key,
                )
                persisted = (
                    None
                    if persisted_raw is None
                    else _BorrowedAutomaticCompactionBudgetAuthority.model_validate(persisted_raw)
                )
            except BaseException as reconciliation_failure:
                add_exception_note_safely(
                    publication_failure,
                    "Borrowed compaction settlement reconciliation also failed: "
                    f"{type(reconciliation_failure).__name__}: {reconciliation_failure}",
                )
                raise publication_failure from reconciliation_failure
            if persisted == settled:
                add_exception_note_safely(
                    publication_failure,
                    "Borrowed compaction budget settlement is durable despite acknowledgement "
                    "failure.",
                )
            raise
        persisted_raw = await _session_store_call(
            self._session_store.load_session_operation(session.id, storage_key)
        )
        if (
            persisted_raw is None
            or _BorrowedAutomaticCompactionBudgetAuthority.model_validate(persisted_raw) != settled
        ):
            raise RuntimeError("Borrowed compaction budget settlement changed after publication.")
        return events

    async def reconcile_completed_automatic_compaction_reservations(
        self,
        *,
        session: Session,
        stage: ModelCompletionStage,
        recovery_contexts: tuple[BudgetReservationRecoveryContext, ...],
        pricing_provider_name: str,
        model: str,
        model_attempt_identity: ModelAttemptIdentity,
    ) -> list[Event]:
        """Settle active reservations before a completed compaction is promoted."""

        if type(session) is not Session or type(stage) is not ModelCompletionStage:
            raise TypeError("Completed compaction recovery requires a session and stage.")
        if (
            stage.session_id != session.id
            or stage.purpose != "context-compaction"
            or stage.state != "completed"
        ):
            raise RuntimeError("Completed compaction recovery requires its active terminal stage.")
        pricing_provider_name = require_clean_nonblank(
            pricing_provider_name,
            "pricing_provider_name",
        )
        model = require_clean_nonblank(model, "model")
        model_attempt_identity = copy_model_attempt_identity(model_attempt_identity)
        if (
            stage.logical_step_id != model_attempt_identity.model_step_id
            or stage.intent.get("model_attempt_id") != model_attempt_identity.model_attempt_id
        ):
            raise RuntimeError("Completed compaction recovery changed its model-attempt authority.")
        reservation_ids = stage.reservation_ids
        if tuple(context.reservation_id for context in recovery_contexts) != reservation_ids:
            raise ValueError("Completed compaction recovery lost its reservation authority.")
        if not reservation_ids:
            return []

        # Validate the complete batch before mutating any member. A prior live
        # settlement may have committed only a prefix/suffix around one failed
        # reservation; those exact terminal records remain authoritative while
        # active members use the established conservative recovery policy.
        records: list[BudgetReservationRecord] = []
        for reservation_id, context in zip(
            reservation_ids,
            recovery_contexts,
            strict=True,
        ):
            raw_record = await self._budget_ledger.load_reservation(reservation_id)
            if raw_record is None:
                raise KeyError(f"Budget reservation not found: {reservation_id}")
            record = await _validate_ledger_reservation_against_recovery_context(
                raw_record,
                session_store=self._session_store,
                context=context,
                dispatch_id=model_attempt_identity.model_attempt_id,
            )
            if (
                record.session_id != session.id
                or record.agent_name != session.agent_name
                or record.environment_name != session.environment_name
                or record.provider_name != pricing_provider_name
                or record.model != model
                or record.model_step_id != model_attempt_identity.model_step_id
                or record.model_attempt_id != model_attempt_identity.model_attempt_id
                or record.dispatch_id != model_attempt_identity.model_attempt_id
                or record.status not in {"active", "reconciled"}
            ):
                raise RuntimeError(
                    "Completed compaction recovery found conflicting reservation authority."
                )
            records.append(record)

        events = await self.recover_pending_budget_settlements(session_id=session.id)
        for record, context in zip(records, recovery_contexts, strict=True):
            if record.status == "active":
                events = _merge_events_by_id(
                    events,
                    await self.reconcile_manual_model_completion_reservations(
                        reservation_ids=(record.reservation_id,),
                        recovery_contexts=(context,),
                        session=session,
                        provider_name=pricing_provider_name,
                        model=model,
                        model_attempt_identity=model_attempt_identity,
                        dispatch_id=model_attempt_identity.model_attempt_id,
                        is_automatic_context_compaction=True,
                    ),
                )
            else:
                await self.require_model_completion_reservation_settlements(
                    reservation_ids=(record.reservation_id,),
                    recovery_contexts=(context,),
                    dispatch_id=model_attempt_identity.model_attempt_id,
                )
        events = _merge_events_by_id(
            events,
            await self.recover_pending_budget_settlements(session_id=session.id),
        )
        await self.require_model_completion_reservation_settlements(
            reservation_ids=reservation_ids,
            recovery_contexts=recovery_contexts,
            dispatch_id=model_attempt_identity.model_attempt_id,
        )
        return events

    def budget_settlement_time(self) -> datetime:
        """Return the accounting clock used by the configured budget ledger."""

        return self._clock()

    async def session_usage_summary(self, session_id: str) -> SessionUsageSummary:
        return (
            await self._session_store.read_usage_accounting(EventQuery(session_id=session_id))
        ).summary

    async def _usage_with_additional_events(
        self, snapshot: UsageAccountingSnapshot, additional_events: list[Event]
    ) -> SessionUsageSummary:
        pending: list[Event] = []
        for event in _merge_events_by_id(additional_events):
            # A later append is outside the snapshot and must still count as
            # in-flight usage. Only evidence inside the captured boundary is
            # already represented by the durable totals.
            if snapshot.through_sequence and await self._session_store.event_exists(
                EventQuery(
                    session_id=snapshot.summary.session_id,
                    event_id=event.id,
                    event_types=USAGE_BEARING_EVENT_TYPES,
                    before_sequence=(
                        snapshot.through_sequence + 1
                        if snapshot.through_sequence < MAX_DURABLE_JSON_INTEGER
                        else None
                    ),
                )
            ):
                continue
            pending.append(event)
        return combine_session_usage_summaries(
            snapshot.summary.session_id,
            (snapshot.summary, session_usage_summary(snapshot.summary.session_id, pending)),
        )

    def elapsed_seconds(self, *, session: Session, limits: RunLimits, started_at: float) -> float:
        """Time counted against ``max_elapsed_seconds`` on the clock ``limits.scope`` selects.

        Session scope is wall time since the session was created, on the injected
        clock. Run scope is monotonic time since ``started_at``, which continuations
        have already shifted past recorded human waits.
        """

        if limits.scope == "session":
            created_at = session.created_at
            if created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=UTC)
            return max(0.0, (self._clock() - created_at.astimezone(UTC)).total_seconds())
        return max(0.0, time.monotonic() - started_at)

    async def evaluate_operation_run_limit(
        self,
        *,
        session: Session,
        limits: RunLimits,
        operation_events: list[Event],
        operation_started_at: float,
    ) -> StopDecision | None:
        """Evaluate limits for a bounded operation such as explicit compaction."""

        if not has_run_limits(limits):
            return None
        usage_events = _merge_events_by_id(operation_events)
        if limits.scope == "session":
            usage = await self._usage_with_additional_events(
                await self._session_store.read_usage_accounting(EventQuery(session_id=session.id)),
                usage_events,
            )
        else:
            usage = session_usage_summary(session.id, usage_events)
        return first_reached_limit(
            limits=limits,
            usage=usage,
            elapsed_seconds=int(
                self.elapsed_seconds(
                    session=session, limits=limits, started_at=operation_started_at
                )
            ),
        )

    async def _cost_for_budget(
        self,
        *,
        session_id: str,
        limit: BudgetLimit,
        additional_events: list[Event],
        now: datetime,
        started_at: datetime | None = None,
        operation_only: bool = False,
        operation_model_step_id: str | None = None,
        operation_attempt_id: str | None = None,
        operation_parent_model_step_id: str | None = None,
        tracker: SessionUsageTracker | None = None,
        cache_namespace: str = "request",
        pricing: PriceBook | None = None,
    ) -> SessionCostTotals:
        """Total a limit's window, with ``pricing`` in place of the limit's own prices."""

        from cayu.runtime._cost_accounting import (
            COST_ACCOUNTING_MAX_PENDING_EVENTS,
            COST_EVENT_TYPES,
        )

        # The caller may retain replay/telemetry history. Only unresolved cost
        # evidence belongs in the bounded pending overlay passed to the store.
        unresolved: dict[tuple[str, str], Event] = {}
        for event in additional_events:
            if event.type not in COST_EVENT_TYPES:
                continue
            if await self._session_store.event_exists(
                EventQuery(session_id=event.session_id, event_id=event.id)
            ):
                continue
            unresolved[(event.session_id, event.id)] = event
            if len(unresolved) > COST_ACCOUNTING_MAX_PENDING_EVENTS:
                raise ValueError(
                    "Cost accounting unresolved evidence exceeds the working-set bound."
                )
        pending = tuple(unresolved.values())

        lineage_owner = fork_controller_total_owner(limit)
        prices = limit.pricing if pricing is None else pricing

        # Passed only where it matters, so a store written before it keeps working.
        basis: dict[str, Any] = (
            {"reported_charges": True} if settles_at_reported_charge(limit) else {}
        )

        async def read(previous: CostAccountingSnapshot | None) -> CostAccountingSnapshot:
            if lineage_owner is not None and fork_controller_total_epoch(limit) is not None:
                # An epoch's total counts the lineage's model attempts that
                # reserved against its own ledger entry, so another epoch's
                # spend, even a fork's still settling, never counts here. The
                # in-flight attempt is held by its reservation in the ledger.
                since, until = limit.window.bounds(now)
                snapshot = await self._session_store.read_cost_accounting(
                    EventQuery(since=since, until=until),
                    prices,
                    currency=limit.currency,
                    **basis,
                    fork_lineage_owner=lineage_owner,
                    reserved_for=_effective_budget_limit_id(limit),
                )
            elif lineage_owner is not None:
                # A controller's total counts every session its fork lineage
                # owns, so a session-scoped read would see only this one.
                since, until = limit.window.bounds(now)
                snapshot = await self._session_store.read_cost_accounting(
                    EventQuery(since=since, until=until),
                    prices,
                    currency=limit.currency,
                    **basis,
                    additional_events=pending,
                    fork_lineage_owner=lineage_owner,
                )
            elif limit.scope in {"app", "agent", "causal"}:
                snapshot = await self._budget_store.read_cost_for_budget(
                    scope=limit.scope,
                    key=limit.key,
                    window=limit.window,
                    pricing=prices,
                    currency=limit.currency,
                    **basis,
                    now=now,
                    additional_events=pending,
                    previous=previous,
                )
            elif limit.scope in {"session", "run"}:
                since, until = limit.window.bounds(now)
                if started_at is not None:
                    since = max(since, started_at) if since is not None else started_at
                query = EventQuery(session_id=session_id, since=since, until=until)
                if operation_only and operation_parent_model_step_id is not None:
                    query = query.model_copy(
                        update={"parent_model_step_id": operation_parent_model_step_id}
                    )
                elif operation_only:
                    if operation_model_step_id is None:
                        raise ValueError(
                            "Operation budget accounting requires its model-step identity."
                        )
                    query = query.model_copy(
                        update={
                            "model_step_id": operation_model_step_id,
                            "operation_attempt_id": operation_attempt_id,
                        }
                    )
                snapshot = await self._session_store.read_cost_accounting(
                    query,
                    prices,
                    currency=limit.currency,
                    **basis,
                    additional_events=pending,
                    previous=previous,
                )
            else:
                raise ValueError(f"Unsupported budget scope: {limit.scope}")
            return snapshot

        snapshot = (
            await tracker.cost_snapshot(cache_namespace, _effective_budget_limit_id(limit), read)
            if tracker is not None and not operation_only
            else await read(None)
        )
        total = snapshot.totals.total_cost
        # An operation's own total has only its calls, which the ledger can't tell apart.
        if not operation_only:
            total = await self._pending_charges.corrected(limit, total)
        return snapshot.totals.model_copy(
            update={"session_id": session_id, "total_cost": total}, deep=True
        )

    async def _cost_at(self, pricing: PriceBook, **scope: Any) -> SessionCostTotals:
        return await self._cost_for_budget(pricing=pricing, **scope)

    async def _priced_cost(
        self,
        limit: BudgetLimit,
        read_cost: Callable[[PriceBook], Awaitable[SessionCostTotals]],
        *,
        provider_name: str | None,
        model: str | None,
        billing_identity_state: BillingIdentityState,
        effective_at: datetime,
    ) -> PricedCost:
        """Total an application limit, with a Gateway's prices where it takes and needs them."""

        if self._policy_prices is None:
            cost = PricedCost(await read_cost(limit.pricing))
        else:
            cost = await self._policy_prices.cost(
                limit,
                read_cost,
                provider_name=provider_name,
                model=model,
                billing_identity_state=billing_identity_state,
                effective_at=effective_at,
            )
        if _is_ceiling(limit):
            limit_id = _effective_budget_limit_id(limit)
            since = limit.window.bounds(effective_at)[0]
            spent = cost.summary.total_cost
            existing = self._ceiling_spend.get(limit_id)
            if existing is not None:
                if existing[0] is not None and since is not None and existing[0] > since:
                    return cost
                if existing[0] == since:
                    spent = max(existing[1], spent)
            self._ceiling_spend[limit_id] = (since, spent)
        return cost

    async def evaluate_operation_budgets(
        self,
        *,
        session: Session,
        budget_limits: tuple[BudgetLimit, ...],
        operation_events: list[Event],
        operation_model_step_id: str,
        operation_attempt_id: str | None = None,
        operation_parent_model_step_id: str | None = None,
        provider_name: str | None,
        model: str | None,
        billing_identity_state: BillingIdentityState = UNRESOLVED_BILLING_IDENTITY,
    ) -> tuple[OperationBudgetCheck, ...]:
        """Evaluate scopes while including an operation's uncommitted events."""

        budget_limits = _operation_budget_limits_for_session(
            limits=budget_limits,
            agent_name=session.agent_name,
            causal_budget_id=session.causal_budget_id,
        )
        checks: list[OperationBudgetCheck] = []
        for limit in await self._at_managed_amounts(budget_limits):
            event_provider_name, event_model = _latest_model_event_identity(operation_events)
            effective_provider_name = event_provider_name or provider_name
            effective_model = event_model or model
            now = self._clock()
            cost = await self._priced_cost(
                limit,
                partial(
                    self._cost_at,
                    session_id=session.id,
                    limit=limit,
                    additional_events=operation_events,
                    now=now,
                    operation_only=limit.scope == "run",
                    operation_model_step_id=operation_model_step_id,
                    operation_attempt_id=operation_attempt_id,
                    operation_parent_model_step_id=operation_parent_model_step_id,
                ),
                provider_name=effective_provider_name,
                model=effective_model,
                billing_identity_state=billing_identity_state,
                effective_at=now,
            )
            summary = cost.summary
            if (
                (effective_provider_name is None or effective_model is None)
                and summary.unpriced_model_steps == 0
                and summary.unpriced_auxiliary_attempts == 0
                and summary.total_cost < limit.max_estimated_cost
            ):
                continue
            check = cost.check(
                limit,
                provider_name=effective_provider_name,
                model=effective_model,
                billing_identity_state=billing_identity_state,
                effective_at=self._clock(),
            )
            checks.append(OperationBudgetCheck(limit=limit, check=check))
        return tuple(checks)

    async def evaluate_request_limits(
        self,
        *,
        session: Session,
        agent_name: str,
        environment_name: str | None,
        limits: RunLimits,
        budget_limits: tuple[BudgetLimit, ...],
        run_started_at: float,
        run_baseline: SessionUsageSummary | None = None,
        budget_baseline_events: list[Event] | None = None,
        run_budget_authorities: Mapping[str, RunBudgetAccountingAuthority] | None = None,
        pending_tool_calls: int = 0,
        budget_notify_events: list[Event] | None = None,
        usage_tracker: SessionUsageTracker | None = None,
        billing_identity_state: BillingIdentityState = UNRESOLVED_BILLING_IDENTITY,
        pricing_provider_name: str | None = None,
        model: str | None = None,
        additional_usage_events: list[Event] | None = None,
        execution_identity: ModelStepIdentity | ModelAttemptIdentity | None = None,
        execution_profile_fingerprint: str | None = None,
        auxiliary_request_limits: InferenceLimits | None = None,
        now: datetime | None = None,
    ) -> LimitEvaluation:
        """``now`` is the moment whose budget windows are read, by default that of each read."""

        budget_limits = request_budget_limits_for_session(
            limits=budget_limits,
            agent_name=agent_name,
            causal_budget_id=session.causal_budget_id,
        )
        if usage_tracker is not None:
            await usage_tracker.retain_cost_scopes(
                "request", {_effective_budget_limit_id(limit) for limit in budget_limits}
            )
        if not has_run_limits(limits) and not budget_limits:
            return LimitEvaluation(
                decision=None,
                usage_summary=SessionUsageSummary(session_id=session.id),
                cost_summary=None,
            )
        additional_events = [
            event.model_copy(deep=True) for event in (additional_usage_events or [])
        ]
        snapshot = (
            await usage_tracker.usage_snapshot()
            if usage_tracker is not None
            else await self._session_store.read_usage_accounting(EventQuery(session_id=session.id))
        )
        usage_summary = await self._usage_with_additional_events(snapshot, additional_events)
        usage_for_limits = usage_summary
        if limits.scope == "run" and run_baseline is not None:
            current, baseline = usage_summary.usage, run_baseline.usage
            usage_for_limits = SessionUsageSummary(
                session_id=session.id,
                tool_calls=max(0, usage_summary.tool_calls - run_baseline.tool_calls),
                unmeasured_model_attempts=max(
                    0,
                    usage_summary.unmeasured_model_attempts
                    - run_baseline.unmeasured_model_attempts,
                ),
                usage=build_aggregate_usage_metrics(
                    input_tokens=max(0, current.input_tokens - baseline.input_tokens),
                    output_tokens=max(0, current.output_tokens - baseline.output_tokens),
                    total_tokens=max(0, current.total_tokens - baseline.total_tokens),
                ),
            )
        elapsed_seconds = int(
            self.elapsed_seconds(session=session, limits=limits, started_at=run_started_at)
        )
        decision = first_reached_limit(
            limits=limits,
            usage=usage_for_limits,
            elapsed_seconds=elapsed_seconds,
            pending_tool_calls=pending_tool_calls,
        )
        if decision is None and auxiliary_request_limits is not None:
            decision = auxiliary_token_admission(
                limits=limits, usage=usage_for_limits, request_limits=auxiliary_request_limits
            )
        if decision is not None:
            return LimitEvaluation(
                decision=decision,
                usage_summary=usage_summary,
                cost_summary=None,
            )

        finish = approaching_run_limit(
            limits=limits, usage=usage_for_limits, elapsed_seconds=elapsed_seconds
        )
        expected_run_budgets = {
            _effective_budget_limit_id(limit): limit
            for limit in budget_limits
            if limit.scope == "run"
        }
        if (
            run_budget_authorities is not None
            and set(run_budget_authorities) != expected_run_budgets.keys()
        ):
            raise ValueError("Run budget authorities do not match the effective budget limits.")
        if run_budget_authorities is not None:
            for budget_limit_id, authority in run_budget_authorities.items():
                if (
                    type(authority) is not RunBudgetAccountingAuthority
                    or authority.budget_limit_id != budget_limit_id
                    or authority.currency != expected_run_budgets[budget_limit_id].currency
                ):
                    raise ValueError(
                        "Run budget authority does not match its effective budget limit."
                    )

        cost_summary: SessionCostTotals | None = None
        emitted_events: list[Event] = []
        for budget_limit in budget_limits:
            budget_baseline: SessionCostTotals | None = None
            budget_window_now = self._clock() if now is None else now
            started_at = None
            if budget_limit.scope == "run":
                if run_budget_authorities is not None:
                    started_at = run_budget_authorities[
                        _effective_budget_limit_id(budget_limit)
                    ].started_at
                elif budget_baseline_events:
                    budget_baseline = session_cost_totals(
                        _estimate_session_cost(
                            session_id=session.id,
                            events=events_for_budget_window(
                                budget_baseline_events, budget_limit.window, now=budget_window_now
                            ),
                            pricing=budget_limit.pricing,
                            currency=budget_limit.currency,
                            reported_charges=settles_at_reported_charge(budget_limit),
                        )
                    )
            cost_summary = await self._cost_for_budget(
                session_id=session.id,
                limit=budget_limit,
                additional_events=additional_events,
                now=budget_window_now,
                started_at=started_at,
                tracker=usage_tracker,
            )
            budget_outcome = _first_budget_limit_outcome(
                session=session,
                limit=budget_limit,
                cost_summary=cost_summary,
                cost_baseline=budget_baseline,
                effective_at=budget_window_now,
                billing_identity_state=billing_identity_state,
                pricing_provider_name=pricing_provider_name,
                model=model,
            )
            if (
                finish is None
                and limits.on_limit == "finish"
                and budget_limit.action == "interrupt"
            ):
                actual_cost = _budget_actual_cost(budget_limit, cost_summary, budget_baseline)
                finish = approaching_cost_limit(
                    maximum=budget_limit.max_estimated_cost, actual=actual_cost
                )
            if budget_outcome is None:
                continue
            if budget_limit.action == "notify":
                if not _budget_notify_already_emitted_in_invocation(
                    budget_notify_events or [],
                    check=budget_outcome.check,
                ):
                    event = await self._emit_budget_limit_reached(
                        session=session,
                        agent_name=agent_name,
                        environment_name=environment_name,
                        check=budget_outcome.check,
                        execution_identity=execution_identity,
                        execution_profile_fingerprint=execution_profile_fingerprint,
                    )
                    emitted_events.append(event)
                    if budget_notify_events is not None:
                        budget_notify_events.append(event)
                continue
            return LimitEvaluation(
                decision=budget_outcome.decision,
                usage_summary=usage_summary,
                cost_summary=cost_summary,
                events=tuple(emitted_events),
            )
        return LimitEvaluation(
            decision=None,
            usage_summary=usage_summary,
            cost_summary=cost_summary,
            events=tuple(emitted_events),
            finish=finish,
        )

    async def check_policy_limit(
        self,
        limit: _EffectiveBudgetLimit,
        *,
        session_id: str,
        provider_name: str,
        model: str,
        billing_identity_state: BillingIdentityState,
        additional_events: list[Event] | None = None,
        usage_tracker: SessionUsageTracker | None = None,
        now: datetime | None = None,
    ) -> tuple[PricedCost, BudgetCheck]:
        """What an application limit's window cost so far, and whether that reaches it.
        A read: the caller decides what a reached limit does and which events say so.
        The window is the one at ``now``, by default the moment of the call."""

        now = self._clock() if now is None else now
        cost = await self._priced_cost(
            limit,
            partial(
                self._cost_at,
                session_id=session_id,
                limit=limit,
                additional_events=additional_events or [],
                now=now,
                tracker=usage_tracker,
                cache_namespace="policy",
            ),
            provider_name=provider_name,
            model=model,
            billing_identity_state=billing_identity_state,
            effective_at=now,
        )
        return cost, cost.check(
            limit,
            provider_name=provider_name,
            model=model,
            billing_identity_state=billing_identity_state,
            effective_at=self._clock(),
        )

    async def held_against(self, limit: _EffectiveBudgetLimit, amount: Decimal) -> Decimal | None:
        """What the ledger adds the next reservation against ``limit`` to, without
        reserving; ``None`` from a ledger that can't total its reservations. When ``amount``
        has no room beside it, pending charges are read first, as for a reservation."""

        async def counted() -> Decimal:
            total = await self._budget_ledger.total_reservations(scope=limit.scope, key=limit.key)
            return sum(
                (
                    one.counted
                    for one in total.limits
                    if one.budget_limit_id == _effective_budget_limit_id(limit)
                    and one.window == limit.window
                    and one.currency == limit.currency
                ),
                Decimal("0"),
            )

        try:
            return await self._pending_charges.held(limit, amount, counted)
        except NotImplementedError:
            return None

    async def evaluate_policy_budgets(
        self,
        *,
        session: Session,
        agent_name: str,
        environment_name: str | None,
        budget_policy: BudgetPolicy | None,
        billing_identity_state: BillingIdentityState = UNRESOLVED_BILLING_IDENTITY,
        pricing_provider_name: str | None = None,
        model: str | None = None,
        additional_usage_events: list[Event] | None = None,
        execution_identity: ModelStepIdentity | ModelAttemptIdentity | None = None,
        execution_profile_fingerprint: str | None = None,
        usage_tracker: SessionUsageTracker | None = None,
    ) -> BudgetEvaluation:
        limits = (
            *await self._at_managed_amounts(
                budget_limits_for_session(
                    policy=budget_policy,
                    agent_name=agent_name,
                    causal_budget_id=session.causal_budget_id,
                )
            ),
            *await self.fork_lineage_budget_limits(session),
            *await self._at_managed_amounts(self.ceilings()),
        )
        if usage_tracker is not None:
            await usage_tracker.retain_cost_scopes(
                "policy", {_effective_budget_limit_id(limit) for limit in limits}
            )
        if not limits:
            return BudgetEvaluation(check=None)
        emitted_events: list[Event] = []
        finish: StopDecision | None = None
        admitted_pricing: dict[str, PriceBook] = {}
        observed_ceiling_spend: dict[str, _CeilingObservation] = {}
        effective_provider_name = pricing_provider_name or session.provider_name
        effective_model = model or session.model
        additional_events = [
            event.model_copy(deep=True) for event in (additional_usage_events or [])
        ]
        for limit in limits:
            asked_at = self._clock()
            # A settlement that lands after the cost read can hide an earlier
            # unreserved charge. Only compare against what had already settled
            # before this particular read, never a later total from another call.
            settled = None
            if (
                isinstance(limit, _EffectiveBudgetLimit)
                and _is_ceiling(limit)
                and not self._opening_spend_filter_unsupported
                and isinstance(self._budget_store, SessionBudgetStore)
                and self._budget_ledger._keeps_opening_spend()
            ):
                since, until = limit.window.bounds(asked_at)
                if since is not None and self._ceiling_opening_synced.get(
                    limit.budget_limit_id
                ) == (since, _ceiling_revision(limit)):
                    settled = await self._budget_ledger._completed_settled_amount(
                        limit=limit, since=since, until=until
                    )
            cost, check = await self.check_policy_limit(
                limit,
                session_id=session.id,
                provider_name=effective_provider_name,
                model=effective_model,
                billing_identity_state=billing_identity_state,
                additional_events=additional_events,
                usage_tracker=usage_tracker,
                now=asked_at,
            )
            if _is_ceiling(limit):
                observed_ceiling_spend[_effective_budget_limit_id(limit)] = _CeilingObservation(
                    since=limit.window.bounds(asked_at)[0],
                    revision=_ceiling_revision(limit),
                    spent=cost.summary.total_cost,
                    settled_before_read=settled,
                )
            if (limit.reservation is not None or _is_ceiling(limit)) and cost.pricing not in (
                None,
                limit.pricing,
            ):
                admitted_pricing[_effective_budget_limit_id(limit)] = cost.pricing
            summary = cost.summary
            deferred_contextual_check = (
                not isinstance(billing_identity_state, ResolvedBillingIdentity)
                and not check.limit_reached
                and has_deferred_contextual_price(
                    limit.pricing,
                    provider_name=effective_provider_name,
                    model=effective_model,
                )
            )
            if not deferred_contextual_check:
                emitted_events.append(
                    await self._event_writer.emit(
                        _event_with_budget_authority(
                            Event(
                                type=EventType.BUDGET_CHECKED,
                                session_id=session.id,
                                agent_name=agent_name,
                                environment_name=environment_name,
                                payload={
                                    **budget_check_payload(check),
                                    **_execution_identity_payload(execution_identity),
                                },
                            ),
                            execution_identity=execution_identity,
                            execution_profile_fingerprint=execution_profile_fingerprint,
                            additional_fields=("budget_limit_id",),
                        )
                    )
                )
            if finish is None and limit.action == "interrupt":
                finish = approaching_cost_limit(
                    maximum=limit.max_estimated_cost, actual=summary.total_cost
                )
            if not check.limit_reached:
                continue
            if limit.action == "notify":
                if not await self._budget_notify_already_emitted(limit=limit, check=check):
                    emitted_events.append(
                        await self._emit_budget_limit_reached(
                            session=session,
                            agent_name=agent_name,
                            environment_name=environment_name,
                            check=check,
                            execution_identity=execution_identity,
                            execution_profile_fingerprint=execution_profile_fingerprint,
                        )
                    )
                continue
            return BudgetEvaluation(check=check, events=tuple(emitted_events))
        return BudgetEvaluation(
            check=None,
            events=tuple(emitted_events),
            finish=finish,
            admitted_pricing=admitted_pricing,
            observed_ceiling_spend=observed_ceiling_spend,
        )

    async def _budget_notify_already_emitted(
        self,
        *,
        limit: BudgetLimit,
        check: BudgetCheck,
    ) -> bool:
        if type(limit) not in {BudgetLimit, _EffectiveBudgetLimit}:
            raise TypeError("limit must be a BudgetLimit instance.")
        if type(check) is not BudgetCheck:
            raise TypeError("check must be a BudgetCheck instance.")
        if limit.action != "notify":
            return False

        since, until = limit.window.bounds()
        agent_name: str | None = None
        causal_budget_id: str | None = None
        if limit.scope == "agent":
            agent_name = require_clean_nonblank(limit.key or "", "key")
        elif limit.scope == "causal":
            causal_budget_id = require_clean_nonblank(limit.key or "", "key")
        elif limit.scope != "app":
            return False

        return await self._session_store.event_exists(
            EventQuery(
                causal_budget_id=causal_budget_id,
                event_type=EventType.BUDGET_LIMIT_REACHED,
                budget_limit_id=check.budget_limit_id,
                agent_name=agent_name,
                since=since,
                until=until,
                limit=1,
            ),
        )

    async def _emit_budget_limit_reached(
        self,
        *,
        session: Session,
        agent_name: str,
        environment_name: str | None,
        check: BudgetCheck,
        execution_identity: ModelStepIdentity | ModelAttemptIdentity | None = None,
        execution_profile_fingerprint: str | None = None,
    ) -> Event:
        return await self._event_writer.emit(
            _event_with_budget_authority(
                Event(
                    type=EventType.BUDGET_LIMIT_REACHED,
                    session_id=session.id,
                    agent_name=agent_name,
                    environment_name=environment_name,
                    payload={
                        **budget_limit_reached_payload(check),
                        **_execution_identity_payload(execution_identity),
                    },
                ),
                execution_identity=execution_identity,
                execution_profile_fingerprint=execution_profile_fingerprint,
                additional_fields=("budget_limit_id",),
            )
        )

    async def _at_managed_amounts(
        self, limits: Iterable[_EffectiveBudgetLimit], *, renew: bool = True
    ) -> tuple[_EffectiveBudgetLimit, ...]:
        """``limits`` at the amounts this process knows now, for a check or a reservation.

        A run keeps the policy it started with, so its limits hold the amounts of then.
        The ledger learns every answer it wasn't told yet here, before anything can refuse
        the call: a worker the new amount stops makes no reservation that could carry it.
        Without ``renew`` it isn't told that an amount it was told is still the same.
        """

        lookup = self._managed_amount
        if lookup is None:
            return tuple(limits)
        shared = self._budget_ledger._keeps_managed_amounts()
        current: list[_EffectiveBudgetLimit] = []
        news: dict[tuple[str, str], ManagedAmountAnswer] = {}
        untold: list[_EffectiveBudgetLimit] = []
        for limit in limits:
            managed = lookup(limit)
            if managed is not None:
                if managed.limit_name is not None:
                    if shared:
                        stored = await self._budget_ledger._read_set_amount(
                            managed.application_id, managed.limit_name
                        )
                        amount = (
                            managed.code_amount
                            if stored is None or stored.amount is None
                            else stored.amount
                        )
                        limit = _with_managed_amount(limit, managed, amount)
                else:
                    limit = _with_managed_amount(
                        limit, managed if shared else None, managed.amount(managed.answer)
                    )
                    key = (managed.application_id, limit.budget_limit_id)
                    answer = managed.answer
                    told = self._managed_amounts_told.get(key)
                    same = (
                        answer is not None
                        and told is not None
                        and (told.revision, told.amount) == (answer.revision, answer.amount)
                    )
                    if shared and answer is not None and told != answer and (renew or not same):
                        news[key] = answer
                        untold.append(limit)
            current.append(limit)
        if untold:
            await self._budget_ledger._learn_managed_amounts(tuple(untold))
            self._managed_amounts_told.update(news)
        return tuple(current)

    def _reservation_amount(
        self,
        limit: _EffectiveBudgetLimit,
        *,
        provider_name: str,
        model: str,
        effective_at: datetime,
        billing_identity: BillingIdentity | None,
        admitted_pricing: Mapping[str, PriceBook] | None,
        seen: PriceBook | None,
        allowance: BudgetReservation | None = None,
        may_repeat_requests: bool = False,
        reports_request_charge: bool | None = None,
    ) -> tuple[Decimal, PriceBook | None]:
        """What ``limit`` reserves for one step, and the book it was priced with when that
        isn't the limit's own.

        A limit that takes a Gateway's prices (``PolicyPrices``) and whose own book can't
        price the step reserves at the book its check before the step admitted it at
        (``admitted_pricing``, from ``BudgetEvaluation``), so a catalog read by another
        run in between changes nothing. A reservation with no such check, a compaction's
        or an auxiliary call's, uses its book with ``seen``, the prices the process had
        read when the reservation began, the same for every limit it reserves. It reads
        nothing itself. The settlement uses the same book (``BudgetStepReservation.pricing``).
        """

        book = (
            None
            if admitted_pricing is None
            else admitted_pricing.get(_effective_budget_limit_id(limit))
        )
        if book is None:
            try:
                amount = _budget_reservation_amount(
                    limit=limit,
                    provider_name=provider_name,
                    model=model,
                    effective_at=effective_at,
                    billing_identity=billing_identity,
                    allowance=allowance,
                    may_repeat_requests=may_repeat_requests,
                    reports_request_charge=reports_request_charge,
                )
            except ValueError:
                book = (
                    None
                    if self._policy_prices is None
                    else self._policy_prices.supplied(limit, seen)
                )
                if book is None:
                    raise
            else:
                return amount, None
        amount = _budget_reservation_amount(
            limit=_budget_limit_with_pricing(limit, book),
            provider_name=provider_name,
            model=model,
            effective_at=effective_at,
            billing_identity=billing_identity,
            allowance=allowance,
            may_repeat_requests=may_repeat_requests,
            reports_request_charge=reports_request_charge,
        )
        return amount, book

    async def _ceilings_for_call(
        self,
        ceilings: tuple[_EffectiveBudgetLimit, ...],
        size: CallSize | BudgetReservation | None,
        *,
        price: Callable[[_EffectiveBudgetLimit, BudgetReservation], Decimal],
        model_attempt_identity: ModelAttemptIdentity,
        renew: bool = True,
        provider_name: str | None = None,
        model: str | None = None,
        billing_identity: BillingIdentity | None = None,
        effective_at: datetime | None = None,
        observed_ceiling_spend: _ObservedCeilingSpend | None = None,
    ) -> tuple[tuple[_EffectiveBudgetLimit, ...], BudgetReservationResult | None]:
        """Each ceiling with the reservation of this call, or the refusal of the call.

        A call without a known price is refused, never counted as free. So is one that could
        cost more than its last check left. Before built-in ledgers reserve, any unreserved
        spend already in the window is recorded as a monotonic opening entry so concurrent
        calls cannot overshoot the ceiling together. Nothing is held for a call whose size
        nothing bounds, or by a ledger that forgets its reservations while the sessions stay:
        the ceiling is only checked then, and a warning says so once.
        """

        if not ceilings:
            return (), None
        if size is None:
            raise RuntimeError(
                "A model call under a spending ceiling must say how much it can use."
            )
        ceilings = await self._at_managed_amounts(ceilings, renew=renew)

        def refusal(
            ceiling: _EffectiveBudgetLimit, message: str, *, requested: Decimal, actual: Decimal
        ) -> BudgetReservationResult:
            return BudgetReservationResult(
                accepted=False,
                budget_limit_id=ceiling.budget_limit_id,
                model_step_id=model_attempt_identity.model_step_id,
                model_attempt_id=model_attempt_identity.model_attempt_id,
                scope=ceiling.scope,
                key=ceiling.key,
                window=ceiling.window,
                currency=ceiling.currency,
                maximum=ceiling.max_estimated_cost,
                action=ceiling.action,
                requested=requested,
                actual=actual,
                message=message,
            )

        reservation: BudgetReservation | None = None
        if type(self._budget_ledger) is InMemoryBudgetLedger and session_store_survives_restart(
            self._session_store
        ):
            self._warn_only_checked(
                "The session store is durable and the budget ledger is kept in memory. Pass "
                "CayuApp(budget_ledger=...) a durable one."
            )
        else:
            try:
                reservation = size if isinstance(size, BudgetReservation) else await size()
            except CallSizeUnknown as unknown:
                self._warn_only_checked(str(unknown))
        now = self._clock() if effective_at is None else effective_at
        held: list[_EffectiveBudgetLimit] = []
        for ceiling in ceilings:
            try:
                # Also a call that is only checked needs a price that says what it can cost.
                dearest = _dearest(reservation or _ONE_TOKEN_EACH, partial(price, ceiling))
                amount = price(ceiling, dearest)
            except ValueError as exc:
                return (), refusal(
                    ceiling,
                    f"The spending ceiling can't hold what this call may cost. {exc}",
                    requested=Decimal("0"),
                    actual=Decimal("0"),
                )
            if reservation is None:
                continue
            window_start = ceiling.window.bounds(now)[0]
            spent: Decimal | None = None
            per_call = (
                None
                if observed_ceiling_spend is None
                else observed_ceiling_spend.get(ceiling.budget_limit_id)
            )
            if per_call is not None and per_call.since == window_start:
                spent = per_call.spent
            shared = self._ceiling_spend.get(ceiling.budget_limit_id)
            if shared is not None and shared[0] == window_start:
                spent = shared[1] if spent is None else max(spent, shared[1])
            if spent is not None and spent + amount > ceiling.max_estimated_cost:
                return (), refusal(
                    ceiling,
                    f"This call may cost {amount} {ceiling.currency}, and {spent} of the spending "
                    f"ceiling of {ceiling.max_estimated_cost} is spent.",
                    requested=amount,
                    actual=spent,
                )
            held.append(_ceiling_for_call(ceiling, dearest))
        if (
            renew
            and held
            and self._budget_ledger._keeps_opening_spend()
            and isinstance(self._budget_store, SessionBudgetStore)
        ):
            for ceiling in held:
                unpriced = await self._sync_ceiling_opening_spend(
                    ceiling,
                    now=now,
                    provider_name=provider_name,
                    model=model,
                    billing_identity=billing_identity,
                    observed_ceiling_spend=observed_ceiling_spend,
                )
                if unpriced is not None:
                    message, actual = unpriced
                    return (), refusal(ceiling, message, requested=Decimal("0"), actual=actual)
        return tuple(held), None

    async def _sync_ceiling_opening_spend(
        self,
        ceiling: _EffectiveBudgetLimit,
        *,
        now: datetime,
        provider_name: str | None,
        model: str | None,
        billing_identity: BillingIdentity | None,
        observed_ceiling_spend: _ObservedCeilingSpend | None = None,
    ) -> tuple[str, Decimal] | None:
        if self._opening_spend_filter_unsupported or not isinstance(
            self._budget_store, SessionBudgetStore
        ):
            return None
        since, _ = ceiling.window.bounds(now)
        if since is None:
            return None
        limit_id, rev = ceiling.budget_limit_id, _ceiling_revision(ceiling)
        per_call = None if observed_ceiling_spend is None else observed_ceiling_spend.get(limit_id)
        if per_call is not None and (per_call.since, per_call.revision) == (since, rev):
            observed = per_call.spent
            shared = self._ceiling_spend.get(limit_id)
            if shared is not None and shared[0] == since:
                observed = max(observed, shared[1])
            if observed == 0:
                self._ceiling_opening_synced[limit_id] = (since, rev)
                return None
            if (
                per_call.settled_before_read is not None
                and observed <= per_call.settled_before_read
                and self._ceiling_opening_synced.get(limit_id) == (since, rev)
            ):
                return None

        session_store = self._budget_store._session_store
        query = _budget_cost_query(
            scope=ceiling.scope, key=ceiling.key, window=ceiling.window, now=now
        )
        unsupported = False

        async def read_unreserved(pricing: PriceBook) -> SessionCostTotals:
            nonlocal unsupported
            try:
                snapshot = await session_store.read_cost_accounting(
                    query, pricing, currency=ceiling.currency, without_reservation_for=limit_id
                )
            except (NotImplementedError, TypeError) as exc:
                if isinstance(exc, TypeError) and not _is_missing_without_reservation_arg(exc):
                    raise
                unsupported = True
                return SessionCostTotals(
                    session_id="app",
                    currency=ceiling.currency,
                    model_steps=0,
                    priced_model_steps=0,
                    unpriced_model_steps=0,
                    total_cost=Decimal("0"),
                )
            return snapshot.totals

        billing_state = (
            UNRESOLVED_BILLING_IDENTITY
            if billing_identity is None
            else resolved_billing_identity(billing_identity)
        )
        cost = (
            PricedCost(await read_unreserved(ceiling.pricing))
            if self._policy_prices is None
            else await self._policy_prices.cost(
                ceiling,
                read_unreserved,
                provider_name=provider_name,
                model=model,
                billing_identity_state=billing_state,
                effective_at=now,
            )
        )
        if unsupported:
            self._opening_spend_filter_unsupported = True
            return None
        summary = cost.summary
        if not ceiling.allow_unpriced and (
            summary.unpriced_model_steps > 0 or summary.unpriced_auxiliary_attempts > 0
        ):
            check = cost.check(
                ceiling,
                provider_name=provider_name,
                model=model,
                billing_identity_state=billing_state,
                effective_at=now,
            )
            return check.message, summary.total_cost
        if summary.total_cost > 0:
            await self._budget_ledger._record_opening_spend(
                limit=ceiling, window_start=since, amount=summary.total_cost
            )
        self._ceiling_opening_synced[limit_id] = (since, rev)
        return None

    def with_current_ceilings(self, limits: Iterable[BudgetLimit]) -> tuple[BudgetLimit, ...]:
        """``limits`` with the ceilings set now, for work that collected them when it began."""

        return (*(limit for limit in limits if not _is_ceiling(limit)), *self.ceilings())

    def _warn_only_checked(self, why: str) -> None:
        if why not in self._warned_of_ceilings:
            self._warned_of_ceilings.add(why)
            logger.warning(
                "A spending ceiling is only checked before a model call, so calls that run at "
                "once can pass it together. %s",
                why,
            )

    def _seen_prices(self) -> PriceBook | None:
        return None if self._policy_prices is None else self._policy_prices.seen

    async def reserve_for_model_step(
        self,
        *,
        session: Session,
        agent_name: str,
        provider_name: str,
        environment_name: str | None,
        model_attempt_identity: ModelAttemptIdentity,
        budget_policy: BudgetPolicy | None,
        request_budget_limits: tuple[BudgetLimit, ...] = (),
        billing_identity: BillingIdentity | None = None,
        execution_profile_fingerprint: str | None = None,
        existing_reservation_ids: Collection[str] = (),
        reservation_identity_guard: BudgetReservationIdentityGuard | None = None,
        model: str | None = None,
        binding: BudgetBinding | None = None,
        _binding_provenance: object | None = None,
        admitted_pricing: Mapping[str, PriceBook] | None = None,
        observed_ceiling_spend: _ObservedCeilingSpend | None = None,
        runtime_tool_step: bool = False,
        hosted_tools: tuple[HostedTool, ...] = (),
        may_repeat_requests: bool = False,
        reports_request_charge: bool | None = None,
        size: CallSize | None = None,
    ) -> BudgetReservationSetup:
        """Reserve one model step against every limit that applies to it.

        ``runtime_tool_step`` marks a step of the runtime's own, which raises a tool
        call without a model. A binding's provider and model say which model may spend
        from its budget, so they don't apply to it; the environment still does.

        ``hosted_tools`` are the request's own. The searches they can bill are held on
        top of each limit's reservation, and every limit that stops work must be able
        to price them, whether or not it reserves.

        ``size`` is the most the step can use, held against the spending ceilings.
        """

        effective_model = require_clean_nonblank(session.model if model is None else model, "model")
        # One book of the prices read so far for every limit this step reserves.
        seen_prices = self._seen_prices()
        binding = await self._binding_for_dispatch(
            request={"session_id": session.id, "agent_name": agent_name, "kind": "model"},
            binding=binding,
            trusted_binding=_binding_provenance is _TRUSTED_BINDING_PROVENANCE
            or _binding_provenance is _DISPATCH_RESOLVED_BINDING_PROVENANCE,
            constraint_checked=_binding_provenance is _DISPATCH_RESOLVED_BINDING_PROVENANCE,
        )
        if binding is not None and _binding_refuses_dispatch(
            binding,
            provider_name=provider_name,
            model=effective_model,
            environment_name=environment_name,
            runtime_tool_step=runtime_tool_step,
        ):
            raise ValueError("Budget binding conflicts with the model dispatch identity.")
        model_attempt_identity = copy_model_attempt_identity(model_attempt_identity)
        limits = await self.provider_reservation_limits(
            session=session,
            agent_name=agent_name,
            budget_policy=budget_policy,
            request_budget_limits=request_budget_limits,
        )
        base_limits = limits
        if binding is not None:
            limits = (
                *limits,
                *(
                    limit
                    for limit in _effective_budget_limits(
                        binding.limits,
                        identity_namespace="model_binding",
                    )
                    if limit.reservation is not None
                ),
            )
        web_search_calls = 0
        if hosted_tools:
            ceilings = [tool.billed_search_ceiling for tool in hosted_tools]
            web_search_calls = sum(ceiling or 0 for ceiling in ceilings)
            checked_at = self._clock()
            searches = BudgetReservation(
                max_input_tokens=0,
                max_output_tokens=0,
                max_web_search_calls=max(web_search_calls, 1),
            )
            _require_priced_allowance(
                OperationAllowance(searches, unbounded_web_search=None in ceilings),
                (
                    *budget_limits_for_session(
                        policy=budget_policy,
                        agent_name=agent_name,
                        causal_budget_id=session.causal_budget_id,
                    ),
                    *_effective_budget_limits(
                        request_budget_limits,
                        identity_namespace="request",
                        preserve_effective=True,
                    ),
                    *limits,
                    *self.ceilings(),
                ),
                provider_name=provider_name,
                model=effective_model,
                price=lambda limit, provider, model: self._reservation_amount(
                    limit,
                    provider_name=provider,
                    model=model,
                    effective_at=checked_at,
                    billing_identity=billing_identity,
                    admitted_pricing=admitted_pricing,
                    seen=seen_prices,
                    may_repeat_requests=may_repeat_requests,
                    reports_request_charge=reports_request_charge,
                    allowance=searches,
                ),
            )
        if not runtime_tool_step:
            held_at = self._clock()
            ceilings, refusal = await self._ceilings_for_call(
                self.ceilings(),
                size,
                price=lambda limit, reservation: self._reservation_amount(
                    limit,
                    provider_name=provider_name,
                    model=effective_model,
                    effective_at=held_at,
                    billing_identity=billing_identity,
                    admitted_pricing=admitted_pricing,
                    seen=seen_prices,
                    allowance=_with_web_searches(
                        _ceiling_for_call(limit, reservation), web_search_calls
                    )
                    or reservation,
                    may_repeat_requests=may_repeat_requests,
                    reports_request_charge=reports_request_charge,
                )[0],
                model_attempt_identity=model_attempt_identity,
                provider_name=provider_name,
                model=effective_model,
                billing_identity=billing_identity,
                effective_at=held_at,
                observed_ceiling_spend=observed_ceiling_spend,
            )
            if refusal is not None:
                event = await self._event_writer.emit(
                    _event_with_budget_authority(
                        Event(
                            type=EventType.BUDGET_RESERVATION_FAILED,
                            session_id=session.id,
                            agent_name=agent_name,
                            environment_name=environment_name,
                            payload=budget_reservation_payload(refusal),
                        ),
                        execution_identity=model_attempt_identity,
                        execution_profile_fingerprint=execution_profile_fingerprint,
                        additional_fields=("budget_limit_id",),
                    )
                )
                return BudgetReservationSetup((), refusal, (event,), None)
            limits = (*limits, *ceilings)
            base_limits = (*base_limits, *ceilings)
        if not limits:
            return BudgetReservationSetup((), None, (), None)
        if binding is not None:
            operation = await self.reserve_operation_budgets(
                budget_limits=tuple(base_limits),
                session_id=session.id,
                session_instance_id=session.instance_id,
                agent_name=agent_name,
                provider_name=provider_name,
                model=effective_model,
                model_attempt_identity=model_attempt_identity,
                environment_name=environment_name,
                execution_profile_fingerprint=execution_profile_fingerprint,
                rejection_release_reason="model reservation setup failed",
                accepted_record_error="Atomic model reservation did not produce a record.",
                billing_identity=billing_identity,
                reservation_identity_guard=reservation_identity_guard,
                binding=binding,
                _binding_provenance=_DISPATCH_RESOLVED_BINDING_PROVENANCE,
                admitted_pricing=admitted_pricing,
                runtime_tool_step=runtime_tool_step,
                web_search_calls=web_search_calls,
                may_repeat_requests=may_repeat_requests,
                reports_request_charge=reports_request_charge,
                registered_provider=provider_name,
            )
            try:
                emitted_events = tuple(
                    [await self._event_writer.emit(event) for event in operation.events]
                )
                if operation.error is None:
                    await self.recover_pending_budget_settlements()
            except BaseException as publication_error:
                cleanup_errors: list[BaseException] = []
                remaining = list(operation.reservations)
                try:
                    async for _ in self.release_operation_reservations(
                        remaining,
                        reason="model reservation publication failed",
                    ):
                        pass
                except BaseException as cleanup_error:
                    cleanup_errors.append(cleanup_error)
                if cleanup_errors:
                    if isinstance(publication_error, asyncio.CancelledError):
                        publication_error.add_note(
                            f"model reservation cleanup failed: {cleanup_errors[0]!r}"
                        )
                        raise publication_error from cleanup_errors[0]
                    raise BaseExceptionGroup(
                        "Model reservation publication and cleanup failed",
                        [publication_error, *cleanup_errors],
                    ) from None
                raise
            if operation.error is not None and operation.reservations:
                remaining = list(operation.reservations)
                try:
                    async for _ in self.release_operation_reservations(
                        remaining,
                        reason="model reservation setup failed",
                    ):
                        pass
                except BaseException as cleanup_error:
                    if isinstance(operation.error, asyncio.CancelledError):
                        operation.error.add_note(f"reservation cleanup failed: {cleanup_error!r}")
                    else:
                        operation = OperationReservationSetup(
                            reservations=tuple(remaining),
                            results=operation.results,
                            events=operation.events,
                            releases=operation.releases,
                            failure=operation.failure,
                            error=BaseExceptionGroup(
                                "Model reservation setup and cleanup failed",
                                [operation.error, cleanup_error],
                            ),
                        )
                operation = OperationReservationSetup(
                    reservations=tuple(remaining),
                    results=operation.results,
                    events=operation.events,
                    releases=operation.releases,
                    failure=operation.failure,
                    error=operation.error,
                )
            return BudgetReservationSetup(
                reservations=operation.reservations,
                failure=operation.failure,
                events=emitted_events,
                error=operation.error,
            )

        reservations: list[BudgetStepReservation] = []
        reservation_ids = set(existing_reservation_ids)
        emitted_events: list[Event] = []
        reservation_failure: BudgetReservationResult | None = None
        release_reason = "reservation setup failed"
        expected_billing_identity = copy_billing_identity(billing_identity)
        settlement_event_payload = _interaction_bound_settlement_event_payload(
            self._event_writer,
            session_id=session.id,
            agent_name=agent_name,
            environment_name=environment_name,
            payload={
                "session_instance_id": session.instance_id,
                **(
                    {}
                    if execution_profile_fingerprint is None
                    else {"execution_profile_fingerprint": execution_profile_fingerprint}
                ),
            },
        )
        if binding is not None:
            settlement_event_payload.update(
                {
                    "budget_binding_id": binding.binding_id,
                    "budget_binding_authority_sha256": binding.authority_digest,
                    "budget_root_id": binding.root_budget_id,
                }
            )
        identity_guard = reservation_identity_guard or self.reservation_identity_guard()
        try:
            for limit in await self._at_managed_amounts(limits):
                expected_limit = _copy_effective_budget_limit(limit)
                ledger_limit = _copy_effective_budget_limit(limit)
                ledger_model_attempt_identity = copy_model_attempt_identity(model_attempt_identity)
                reservation_effective_at = self._clock()
                expected_requested_amount, reservation_pricing = self._reservation_amount(
                    expected_limit,
                    provider_name=provider_name,
                    model=effective_model,
                    effective_at=reservation_effective_at,
                    billing_identity=expected_billing_identity,
                    admitted_pricing=admitted_pricing,
                    seen=seen_prices,
                    may_repeat_requests=may_repeat_requests,
                    reports_request_charge=reports_request_charge,
                    allowance=_with_web_searches(expected_limit, web_search_calls),
                )
                authority = _new_publishable_budget_reservation_authority(
                    self._event_writer,
                    limit=expected_limit,
                    model_attempt_identity=model_attempt_identity,
                    session_id=session.id,
                    agent_name=agent_name,
                    environment_name=environment_name,
                    provider_name=provider_name,
                    model=effective_model,
                    settlement_event_payload=settlement_event_payload,
                    billing_identity=expected_billing_identity,
                    reserved_amount=expected_requested_amount,
                    fallback_settled_at=reservation_effective_at,
                    reservation_ttl_seconds=self.reservation_ttl_seconds,
                    binding=binding,
                )
                ledger_billing_identity = copy_billing_identity(authority.record.billing_identity)
                try:
                    plain = (
                        web_search_calls == 0
                        and expected_billing_identity is None
                        and ledger_billing_identity is None
                        and reservation_pricing is None
                    )
                    result = await self._pending_charges.reserve(
                        expected_limit,
                        partial(
                            self._budget_ledger.reserve,
                            reservation_id=authority.reservation_id,
                            limit=ledger_limit,
                            session_id=session.id,
                            agent_name=agent_name,
                            provider_name=provider_name,
                            model=effective_model,
                            model_attempt_identity=ledger_model_attempt_identity,
                            environment_name=environment_name,
                            settlement_event_payload=copy_durable_json_object(
                                settlement_event_payload,
                                "settlement_event_payload",
                            ),
                            settlement_fallback=authority.record.settlement_fallback,
                            effective_at=reservation_effective_at,
                            **(
                                {}
                                if plain
                                else {
                                    "requested_amount": expected_requested_amount,
                                    "billing_identity": ledger_billing_identity,
                                }
                            ),
                        ),
                        renew=partial(self.renew_reservations, reservations),
                    )
                finally:
                    _validate_ledger_limit_unchanged(
                        ledger_limit,
                        expected=expected_limit,
                    )
                result = _validate_ledger_reservation_result(
                    result,
                    expected_reservation_id=authority.reservation_id,
                    limit=expected_limit,
                    model_attempt_identity=model_attempt_identity,
                    session_id=session.id,
                    agent_name=agent_name,
                    provider_name=provider_name,
                    model=effective_model,
                    environment_name=environment_name,
                    settlement_event_payload=settlement_event_payload,
                    settlement_fallback=authority.record.settlement_fallback,
                    billing_identity=authority.record.billing_identity,
                    expected_requested_amount=expected_requested_amount,
                )
                reservation: BudgetStepReservation | None = None
                if result.accepted:
                    accepted_record = result.record
                    if accepted_record is None:  # pragma: no cover - validated above
                        raise RuntimeError("Accepted budget reservation has no record.")
                    if accepted_record.reservation_id in reservation_ids:
                        raise RuntimeError("Budget ledger reused a reservation identity.")
                    reservation = BudgetStepReservation(
                        limit=expected_limit,
                        record=accepted_record,
                        request_billing_identity=copy_billing_identity(expected_billing_identity),
                        pricing=reservation_pricing,
                        registered_provider=provider_name,
                    )
                    # Once the ledger has accepted a fully validated record,
                    # retain it for pre-dispatch cleanup before constructing or
                    # attesting any event that can still fail. A proven identity
                    # conflict below removes it because this run must not settle
                    # the winning reservation.
                    reservations.append(reservation)
                reservation_event = Event(
                    type=(
                        EventType.BUDGET_RESERVED
                        if result.accepted
                        else EventType.BUDGET_RESERVATION_FAILED
                    ),
                    session_id=session.id,
                    agent_name=agent_name,
                    environment_name=environment_name,
                    payload=budget_reservation_payload(result),
                )
                reservation_event = _event_with_budget_authority(
                    reservation_event,
                    execution_identity=model_attempt_identity,
                    execution_profile_fingerprint=execution_profile_fingerprint,
                    additional_fields=(
                        "budget_limit_id",
                        "reservation_id",
                        "session_id",
                    ),
                )
                if result.accepted:
                    assert reservation is not None
                    try:
                        await identity_guard.claim(
                            accepted_record.reservation_id,
                            publication_session_id=reservation_event.session_id,
                            publication_id=reservation_event.id,
                        )
                    except (BudgetReservationIdentityConflict, SessionRunFenced):
                        _remove_reservation(reservations, reservation)
                        raise
                    reservation_ids.add(accepted_record.reservation_id)
                emitted_events.append(await self._event_writer.emit(reservation_event))
                await self.recover_pending_budget_settlements()
                if not result.accepted:
                    reservation_failure = result
                    release_reason = "reservation failed"
                    async for event in self.release_reservations(
                        reservations,
                        session=session,
                        agent_name=agent_name,
                        environment_name=environment_name,
                        reason=release_reason,
                    ):
                        emitted_events.append(event)
                    return BudgetReservationSetup(
                        tuple(reservations),
                        result,
                        tuple(emitted_events),
                        None,
                    )
        except BaseException as reservation_exc:
            async for event in self.settlement_events_preserving_failure(
                self.release_reservations(
                    reservations,
                    session=session,
                    agent_name=agent_name,
                    environment_name=environment_name,
                    reason=release_reason,
                ),
                authoritative_failure=reservation_exc,
            ):
                emitted_events.append(event)
            if not isinstance(reservation_exc, Exception):
                raise
            return BudgetReservationSetup(
                tuple(reservations),
                reservation_failure,
                tuple(emitted_events),
                reservation_exc,
            )
        return BudgetReservationSetup(tuple(reservations), None, tuple(emitted_events), None)

    async def provider_reservation_limits(
        self,
        *,
        session: Session,
        agent_name: str,
        budget_policy: BudgetPolicy | None,
        request_budget_limits: tuple[BudgetLimit, ...] = (),
    ) -> tuple[_EffectiveBudgetLimit, ...]:
        return tuple(
            limit
            for limit in await self.provider_budget_limits(
                session=session,
                agent_name=agent_name,
                budget_policy=budget_policy,
                request_budget_limits=request_budget_limits,
            )
            if limit.reservation is not None
        )

    async def provider_budget_limits(
        self,
        *,
        session: Session,
        agent_name: str,
        budget_policy: BudgetPolicy | None,
        request_budget_limits: tuple[BudgetLimit, ...] = (),
    ) -> tuple[_EffectiveBudgetLimit, ...]:
        effective_request_limits = request_budget_limits_for_session(
            limits=request_budget_limits,
            agent_name=agent_name,
            causal_budget_id=session.causal_budget_id,
        )
        return (
            *budget_limits_for_session(
                policy=budget_policy,
                agent_name=agent_name,
                causal_budget_id=session.causal_budget_id,
            ),
            *await self.fork_lineage_budget_limits(session),
            *effective_request_limits,
            *self.ceilings(),
        )

    async def ask_for_charge(self, call: PendingCharge, currency: str) -> None:
        """Ask a call's provider now what it charged, because somebody wants to know."""

        await self._pending_charges.ask(call, currency)

    async def keep_pending_charges(
        self, reservations: Iterable[BudgetStepReservation], completions: Iterable[Event]
    ) -> None:
        """Remember the calls whose charge the provider settles later.

        It runs before a completion is stored or settled, so nothing has to find the
        request again after a crash.
        """

        completions = tuple(completions)
        for reservation in reservations:
            await self._pending_charges.keep(
                limit=reservation.limit,
                record=reservation.record,
                pricing=reservation.pricing,
                provider_name=reservation.registered_provider,
                completions=completions,
            )

    async def _commit_expected_reconciliation(
        self,
        reservation: BudgetStepReservation,
        expected: BudgetReconciliation,
    ) -> BudgetReconciliation:
        """Commit one publication-safe reconciliation and verify its exact replay."""

        return await self._commit_expected_reconciliation_for_record(
            reservation.record,
            expected,
        )

    async def _commit_expected_reconciliation_for_record(
        self,
        record: BudgetReservationRecord,
        expected: BudgetReconciliation,
    ) -> BudgetReconciliation:
        """Commit settlement using immutable ledger authority retained by recovery."""

        try:
            expected = _publication_safe_reconciliation_for_record(
                self._event_writer.prepare,
                record=record,
                reconciliation=expected,
            )
        except ValueError as exact_error:
            fallback = budget_reconciliation_preview(
                record,
                actual_amount=record.reserved_amount,
                settlement_kind="conservative",
                reason=record.settlement_fallback.reconciliation_reason,
                occurred_at=expected.settled_at,
            )
            try:
                expected = _publication_safe_reconciliation_for_record(
                    self._event_writer.prepare,
                    record=record,
                    reconciliation=fallback,
                )
            except Exception as fallback_error:
                add_exception_note_safely(
                    exact_error,
                    "The prevalidated conservative budget-settlement fallback also failed: "
                    f"{type(fallback_error).__name__}.",
                )
                raise exact_error from fallback_error
        if expected.status != "reconciled" or expected.actual_amount is None:
            raise ValueError("Expected budget reconciliation must charge a reservation.")
        if expected.settlement_kind == "released":
            raise ValueError("Expected budget reconciliation cannot release a reservation.")
        pricing = _reconciliation_pricing_evidence(expected)
        billing_identity = copy_billing_identity(
            expected.billing_identity if record.billing_identity is not None else None
        )
        if billing_identity is None:
            reconciliation = await self._budget_ledger.reconcile(
                reservation_id=expected.reservation_id,
                actual_amount=expected.actual_amount,
                settlement_kind=expected.settlement_kind,
                reason=expected.reason,
                occurred_at=expected.settled_at,
                pricing=pricing,
            )
        else:
            reconciliation = await self._budget_ledger.reconcile(
                reservation_id=expected.reservation_id,
                actual_amount=expected.actual_amount,
                settlement_kind=expected.settlement_kind,
                reason=expected.reason,
                occurred_at=expected.settled_at,
                billing_identity=billing_identity,
                pricing=pricing,
            )
        reconciliation = _validate_ledger_reconciliation_against_reservation_record(
            reconciliation,
            record=record,
            expected_status="reconciled",
            expected_settlement_kind=expected.settlement_kind,
            expected_actual_amount=expected.actual_amount,
            expected_reason=expected.reason,
            expected_billing_identity=expected.billing_identity,
            expected_pricing=pricing,
        )
        if reconciliation != expected:
            raise RuntimeError("Budget ledger changed exact settlement evidence.")
        return reconciliation

    async def _commit_expected_release(
        self,
        reservation: BudgetStepReservation,
        expected: BudgetReconciliation,
    ) -> BudgetReconciliation:
        """Commit one publication-safe release and verify its exact replay."""

        try:
            expected = _publication_safe_reconciliation(
                self._event_writer.prepare,
                reservation=reservation,
                reconciliation=expected,
            )
        except ValueError as exact_error:
            fallback = budget_release_preview(
                reservation.record,
                reason=reservation.record.settlement_fallback.release_reason,
                occurred_at=reservation.record.settlement_fallback.settled_at,
            )
            try:
                expected = _publication_safe_reconciliation(
                    self._event_writer.prepare,
                    reservation=reservation,
                    reconciliation=fallback,
                )
            except Exception as fallback_error:
                add_exception_note_safely(
                    exact_error,
                    "The prevalidated budget-release fallback also failed: "
                    f"{type(fallback_error).__name__}.",
                )
                raise exact_error from fallback_error
        if (
            expected.status != "released"
            or expected.settlement_kind != "released"
            or expected.actual_amount is not None
        ):
            raise ValueError("Expected budget release must release one reservation.")
        reconciliation = await self._budget_ledger.release(
            reservation_id=expected.reservation_id,
            reason=expected.reason or "reservation released",
            occurred_at=expected.settled_at,
        )
        reconciliation = _validate_ledger_reconciliation(
            reconciliation,
            reservation=reservation,
            expected_status="released",
            expected_settlement_kind="released",
            expected_actual_amount=None,
            expected_reason=expected.reason,
            expected_billing_identity=expected.billing_identity,
        )
        if reconciliation != expected:
            expiration_reason = reservation.record.settlement_fallback.expiration_reason
            if (
                expiration_reason is None
                or reconciliation.reason != expiration_reason
                or _publication_safe_reconciliation(
                    self._event_writer.prepare,
                    reservation=reservation,
                    reconciliation=reconciliation,
                )
                != reconciliation
            ):
                raise RuntimeError("Budget ledger changed exact release evidence.")
        return reconciliation

    async def reconcile_dispatched_reservations(
        self,
        reservations: list[BudgetStepReservation],
        *,
        lifecycle: BudgetModelStepLifecycle,
        session: Session,
        agent_name: str,
        environment_name: str | None,
        unknown_reason: str,
    ) -> AsyncIterator[Event]:
        if not lifecycle.dispatches:
            raise ValueError("Cannot reconcile a model step with no provider dispatch.")
        active_lifecycle_reservation_ids = {
            reservation.record.reservation_id
            for dispatch in lifecycle.dispatches
            for reservation in dispatch.reservations
            if reservation.record.reservation_id not in dispatch.settled_reservation_ids
        }
        if lifecycle.pending_reservations is not None:
            active_lifecycle_reservation_ids.update(
                reservation.record.reservation_id for reservation in lifecycle.pending_reservations
            )
        if active_lifecycle_reservation_ids != {
            reservation.record.reservation_id for reservation in reservations
        }:
            raise RuntimeError("Budget dispatch lifecycle lost a reservation.")

        for dispatch in lifecycle.dispatches:
            if dispatch.settled:
                continue
            completed_settlements = (
                None
                if dispatch.completion is None
                else {
                    reconciliation.reservation_id: reconciliation
                    for reconciliation in model_completion_budget_settlements(
                        dispatch.completion,
                        reservation_ids=(
                            reservation.record.reservation_id
                            for reservation in dispatch.reservations
                        ),
                    )
                }
            )
            emitted_events: list[Event] = []
            settlement_failure: Exception | None = None
            async with lifecycle.reservation_transition_lock:
                refused = await self._release_refused_dispatch(dispatch) if dispatch.refused else {}
                for reservation in dispatch.reservations:
                    reservation_id = reservation.record.reservation_id
                    if reservation_id in dispatch.settled_reservation_ids:
                        continue
                    try:
                        if dispatch.refused:
                            reconciliation = refused[reservation_id]
                        else:
                            expected = (
                                budget_reconciliation_preview(
                                    reservation.record,
                                    actual_amount=reservation.record.reserved_amount,
                                    settlement_kind="conservative",
                                    reason=unknown_reason,
                                    occurred_at=self._clock(),
                                )
                                if completed_settlements is None
                                else completed_settlements[reservation_id]
                            )
                            assert expected.actual_amount is not None
                            if expected.settlement_kind == "released":
                                raise RuntimeError(
                                    "Model completion cannot release a dispatched reservation."
                                )
                            reconciliation = await self._commit_expected_reconciliation(
                                reservation,
                                expected,
                            )
                        settlement = await self._load_committed_settlement(reconciliation)
                        if (
                            settlement.session_id != session.id
                            or settlement.agent_name != agent_name
                            or settlement.environment_name != environment_name
                        ):
                            raise RuntimeError(
                                "Budget settlement audit context conflicts with its model step."
                            )
                        emitted_events.append(await self.publish_budget_settlement(settlement))
                    except Exception as exc:
                        settlement_failure = exc
                        break
                    dispatch.settled_reservation_ids.add(reservation_id)
                    reservations[:] = [
                        active
                        for active in reservations
                        if active.record.reservation_id != reservation_id
                    ]

            for event in emitted_events:
                yield event
            if settlement_failure is not None:
                raise settlement_failure

    async def _release_refused_dispatch(
        self, dispatch: BudgetProviderDispatch
    ) -> dict[str, BudgetReconciliation]:
        """Release everything reserved for a request that its provider refused.

        All of it goes in one ledger transaction, so a process that dies here never
        leaves the request free under one limit and charged under another. Repeating it
        returns the first release.
        """

        reservation_ids = tuple(item.record.reservation_id for item in dispatch.reservations)
        if not reservation_ids:
            return {}
        record = await self._budget_ledger.load_reservation(reservation_ids[0])
        if record is None or record.dispatch_id is None:
            raise RuntimeError("A refused model request lost its budget dispatch.")
        released = await self._budget_ledger.release_pre_provider_dispatch(
            reservation_ids=reservation_ids,
            dispatch_id=record.dispatch_id,
            reason=REFUSED_REQUEST_BUDGET_RELEASE_REASON,
            occurred_at=self._clock(),
        )
        return {
            reservation.record.reservation_id: _validate_ledger_reconciliation(
                reconciliation,
                reservation=reservation,
                expected_status="released",
                expected_settlement_kind="released",
                expected_actual_amount=None,
                expected_reason=REFUSED_REQUEST_BUDGET_RELEASE_REASON,
                expected_billing_identity=reservation.record.billing_identity,
            )
            for reservation, reconciliation in zip(dispatch.reservations, released, strict=True)
        }

    async def settle_after_model_failure(
        self,
        reservations: list[BudgetStepReservation],
        *,
        lifecycle: BudgetModelStepLifecycle,
        session: Session,
        agent_name: str,
        environment_name: str | None,
        release_reason: str,
        unknown_reason: str = UNKNOWN_POST_DISPATCH_BUDGET_REASON,
    ) -> AsyncIterator[Event]:
        if lifecycle.provider_dispatch_may_have_occurred:
            async for event in self.reconcile_dispatched_reservations(
                reservations,
                lifecycle=lifecycle,
                session=session,
                agent_name=agent_name,
                environment_name=environment_name,
                unknown_reason=unknown_reason,
            ):
                yield event

        if lifecycle.pending_reservations is not None:
            async for event in self.release_reservations(
                list(lifecycle.pending_reservations),
                session=session,
                agent_name=agent_name,
                environment_name=environment_name,
                reason=release_reason,
            ):
                yield event

    async def settlement_events_preserving_failure(
        self,
        settlement_events: AsyncIterator[Event],
        *,
        authoritative_failure: BaseException,
    ) -> AsyncIterator[Event]:
        # Finish cleanup before exposing events: a consumer may close at any yield.
        emitted_events: list[Event] = []
        try:
            async for event in settlement_events:
                emitted_events.append(event)
        except Exception as accounting_exc:
            add_budget_failure_note(
                authoritative_failure,
                operation="settlement",
                accounting_failure=accounting_exc,
            )
        for event in emitted_events:
            yield event

    async def before_provider_dispatch(
        self,
        reservations: list[BudgetStepReservation],
        *,
        lifecycle: BudgetModelStepLifecycle,
        model_attempt_identity: ModelAttemptIdentity,
    ) -> None:
        model_attempt_identity = copy_model_attempt_identity(model_attempt_identity)
        async with lifecycle.reservation_transition_lock:
            if reservations and self._budget_ledger.reservation_ttl_seconds is not None:
                try:
                    await self.renew_reservations(reservations)
                except BudgetReservationLeaseLost as exc:
                    if not lifecycle.provider_dispatch_may_have_occurred:
                        raise BudgetReservationLeaseLostBeforeModelDispatch(
                            "Budget reservation lease was lost before model dispatch."
                        ) from exc
                    raise
            deferred_failure = await self.mark_reservations_dispatched(
                reservations,
                dispatch_id=model_attempt_identity.model_attempt_id,
            )
            lifecycle.mark_provider_dispatch(model_attempt_identity)
            if deferred_failure is not None:
                raise deferred_failure

    async def mark_reservations_dispatched(
        self,
        reservations: Collection[BudgetStepReservation],
        *,
        dispatch_id: str,
    ) -> BaseException | None:
        """Fence every reservation, exactly replaying an ambiguous acknowledgement."""

        dispatch_id = require_clean_nonblank(dispatch_id, "dispatch_id")
        expected_records = tuple(reservation.record for reservation in reservations)
        if not expected_records:
            return None
        dispatched_at = self._clock()
        reservation_ids = tuple(record.reservation_id for record in expected_records)

        async def mark_once() -> None:
            marked_records = await self._budget_ledger.mark_dispatched(
                reservation_ids=reservation_ids,
                dispatch_id=dispatch_id,
                dispatched_at=dispatched_at,
            )
            if type(marked_records) is not tuple or len(marked_records) != len(expected_records):
                raise RuntimeError("Budget ledger returned an incomplete dispatch fence.")
            for expected, marked in zip(expected_records, marked_records, strict=True):
                if type(marked) is not BudgetReservationRecord:
                    raise TypeError(
                        "Budget ledger dispatch fences must be BudgetReservationRecord instances."
                    )
                marked = BudgetReservationRecord.model_validate(marked.model_dump(mode="python"))
                expected_marked = expected.model_copy(
                    update={
                        "dispatch_id": dispatch_id,
                        "dispatched_at": dispatched_at,
                        # A lease heartbeat immediately before the fence may
                        # have advanced this ledger-owned timestamp.
                        "updated_at": marked.updated_at,
                    },
                    deep=True,
                )
                if marked.updated_at < expected.updated_at or marked != expected_marked:
                    raise RuntimeError("Budget ledger returned a conflicting dispatch fence.")

        try:
            await mark_once()
            return None
        except BaseException as first_error:
            cancellation = first_error if isinstance(first_error, asyncio.CancelledError) else None
            replay_task = asyncio.create_task(mark_once())
            outcome = await await_shielded_task_outcome(
                replay_task,
                cancellation=cancellation,
            )
            if outcome.error is not None:
                replay_error = outcome.error
                if isinstance(replay_error, asyncio.CancelledError):
                    replay_error = unexpected_child_cancellation_error(
                        replay_error,
                        operation="Budget dispatch-fence acknowledgement replay",
                    )
                if outcome.cancellation is not None:
                    add_exception_note_safely(
                        outcome.cancellation,
                        "Budget dispatch-fence acknowledgement replay also failed after "
                        f"{type(first_error).__name__}.",
                    )
                    raise outcome.cancellation from replay_error
                add_exception_note_safely(
                    first_error,
                    "Budget dispatch-fence acknowledgement replay also failed: "
                    f"{type(replay_error).__name__}.",
                )
                raise first_error from replay_error
            deferred_failure = outcome.cancellation
            if deferred_failure is None and not isinstance(first_error, Exception):
                deferred_failure = first_error
            return deferred_failure

    async def _prior_pre_dispatch_release(
        self,
        record: BudgetReservationRecord,
    ) -> BudgetReconciliation:
        """Return the committed settlement of a reservation released before dispatch."""

        raw_settlement = await self._budget_ledger.load_settlement(
            budget_settlement_id(record.reservation_id)
        )
        if raw_settlement is None:
            raise RuntimeError("Budget ledger released a reservation without its settlement.")
        settlement = _validate_ledger_settlement_record(raw_settlement)
        try:
            return _validate_ledger_reconciliation_against_reservation_record(
                settlement.reconciliation,
                record=record,
                expected_status="released",
                expected_settlement_kind="released",
                expected_actual_amount=None,
                expected_reason=record.reason,
                expected_billing_identity=record.billing_identity,
            )
        except TypeError:
            raise
        except Exception:
            raise RuntimeError(
                "Budget ledger pre-provider release changed its requested outcome."
            ) from None

    async def release_pre_provider_dispatch_reservations(
        self,
        *,
        reservation_ids: tuple[str, ...],
        recovery_contexts: tuple[BudgetReservationRecoveryContext, ...],
        dispatch_id: str,
    ) -> list[Event]:
        """Release one receipt-less stage's exact reservation batch and audit it."""

        if type(reservation_ids) is not tuple:
            raise TypeError("reservation_ids must be a tuple.")
        reservation_ids = tuple(
            require_clean_nonblank(reservation_id, "reservation_id")
            for reservation_id in reservation_ids
        )
        if len(set(reservation_ids)) != len(reservation_ids):
            raise ValueError("reservation_ids must be distinct.")
        if not reservation_ids:
            return []
        if tuple(context.reservation_id for context in recovery_contexts) != reservation_ids:
            raise ValueError("Model-completion recovery lost its reservation authority.")
        dispatch_id = require_clean_nonblank(dispatch_id, "dispatch_id")
        released_at = self._clock()

        async def load_records() -> tuple[BudgetReservationRecord, ...]:
            records: list[BudgetReservationRecord] = []
            for reservation_id, context in zip(reservation_ids, recovery_contexts, strict=True):
                raw_record = await self._budget_ledger.load_reservation(reservation_id)
                if raw_record is None:
                    raise KeyError(f"Budget reservation not found: {reservation_id}")
                record = await _validate_ledger_reservation_against_recovery_context(
                    raw_record,
                    session_store=self._session_store,
                    context=context,
                    dispatch_id=dispatch_id,
                )
                if record.status not in {"active", "released"}:
                    raise RuntimeError(
                        "Budget ledger pre-provider release changed its reservation authority."
                    )
                records.append(record)
            return tuple(records)

        original_records = await load_records()

        async def release_once(
            records: tuple[BudgetReservationRecord, ...],
        ) -> tuple[BudgetReconciliation, ...]:
            # A model step that failed before dispatch may already have
            # released some of these under its own reason (its stage write
            # raised although it committed). Keep each such release rather
            # than ask the ledger for a conflicting one.
            released = {
                record.reservation_id: await self._prior_pre_dispatch_release(record)
                for record in records
                if _released_before_dispatch_under_another_reason(record)
            }
            pending = [record for record in records if record.reservation_id not in released]
            raw: object = ()
            if pending:
                raw = await self._budget_ledger.release_pre_provider_dispatch(
                    reservation_ids=tuple(record.reservation_id for record in pending),
                    dispatch_id=dispatch_id,
                    reason=PRE_PROVIDER_DISPATCH_BUDGET_RELEASE_REASON,
                    occurred_at=released_at,
                )
            if type(raw) is not tuple or len(raw) != len(pending):
                raise RuntimeError(
                    "Budget ledger returned an incomplete pre-provider release batch."
                )
            for record, item in zip(pending, raw, strict=True):
                try:
                    reconciliation = _validate_ledger_reconciliation_against_reservation_record(
                        item,
                        record=record,
                        expected_status="released",
                        expected_settlement_kind="released",
                        expected_actual_amount=None,
                        expected_reason=PRE_PROVIDER_DISPATCH_BUDGET_RELEASE_REASON,
                        expected_billing_identity=record.billing_identity,
                    )
                except TypeError:
                    raise
                except Exception:
                    raise RuntimeError(
                        "Budget ledger pre-provider release changed its requested outcome."
                    ) from None
                released[record.reservation_id] = reconciliation
            return tuple(released[reservation_id] for reservation_id in reservation_ids)

        async def release_with_exact_replay() -> tuple[BudgetReconciliation, ...]:
            try:
                return await release_once(original_records)
            except (Exception, asyncio.CancelledError) as first_error:
                try:
                    # Such a step release may have committed after the first
                    # load. Reload, through every check of the first load, so
                    # the one replay sees what the ledger holds now.
                    return await release_once(await load_records())
                except (Exception, asyncio.CancelledError) as replay_error:
                    add_exception_note_safely(
                        replay_error,
                        "Exact pre-provider budget release replay also failed after "
                        f"{type(first_error).__name__}.",
                    )
                    raise replay_error from first_error

        release_task = asyncio.create_task(release_with_exact_replay())
        outcome = await await_shielded_task_outcome(release_task)
        cancellation = outcome.cancellation
        error = outcome.error
        if isinstance(error, asyncio.CancelledError) and cancellation is None:
            error = unexpected_child_cancellation_error(
                error,
                operation="Pre-provider budget reservation release",
            )
        if error is not None:
            if cancellation is not None:
                add_exception_note_safely(
                    cancellation,
                    f"Pre-provider budget reservation release also failed: {type(error).__name__}.",
                )
                raise cancellation from error
            raise error
        if outcome.result is None:
            result_error = RuntimeError(
                "Pre-provider budget reservation release returned no acknowledgement."
            )
            if cancellation is not None:
                add_exception_note_safely(cancellation, str(result_error))
                raise cancellation from result_error
            raise result_error

        events: list[Event] = []
        try:
            for reconciliation in outcome.result:
                settlement = await self._load_committed_settlement(reconciliation)
                events.append(
                    settlement.event.model_copy(deep=True)
                    if settlement.event_published
                    else await self.publish_budget_settlement(settlement)
                )
        except BaseException as publication_error:
            if cancellation is not None:
                add_exception_note_safely(
                    cancellation,
                    "Pre-provider budget release publication also failed: "
                    f"{type(publication_error).__name__}.",
                )
                raise cancellation from publication_error
            raise
        if cancellation is not None:
            raise cancellation
        return events

    async def require_model_completion_reservation_settlements(
        self,
        *,
        reservation_ids: tuple[str, ...],
        recovery_contexts: tuple[BudgetReservationRecoveryContext, ...],
        dispatch_id: str,
    ) -> None:
        """Require durable settlement/outbox authority before a model stage is cleared."""

        if type(reservation_ids) is not tuple:
            raise TypeError("reservation_ids must be a tuple.")
        reservation_ids = tuple(
            require_clean_nonblank(reservation_id, "reservation_id")
            for reservation_id in reservation_ids
        )
        if len(set(reservation_ids)) != len(reservation_ids):
            raise ValueError("reservation_ids must be distinct.")
        if tuple(context.reservation_id for context in recovery_contexts) != reservation_ids:
            raise ValueError("Model-completion recovery lost its reservation authority.")
        dispatch_id = require_clean_nonblank(dispatch_id, "dispatch_id")
        for reservation_id, context in zip(reservation_ids, recovery_contexts, strict=True):
            raw_record = await self._budget_ledger.load_reservation(reservation_id)
            if raw_record is None or type(raw_record) is not BudgetReservationRecord:
                raise ModelCompletionBudgetSettlementPending(
                    "Model-completion budget reservation has no durable terminal authority: "
                    f"{reservation_id}"
                )
            record = await _validate_ledger_reservation_against_recovery_context(
                raw_record,
                session_store=self._session_store,
                context=context,
                dispatch_id=dispatch_id,
            )
            raw_settlement = await self._budget_ledger.load_settlement(
                budget_settlement_id(reservation_id)
            )
            if record.status == "active" or raw_settlement is None:
                raise ModelCompletionBudgetSettlementPending(
                    f"Model-completion budget reservation remains unsettled: {reservation_id}"
                )
            settlement = _validate_ledger_settlement_record(raw_settlement)
            if record.status not in {"reconciled", "released"}:
                raise RuntimeError(
                    "Model-completion budget reservation has a conflicting terminal status."
                )
            _validate_ledger_reconciliation_against_reservation_record(
                settlement.reconciliation,
                record=record,
                expected_status=record.status,
                expected_settlement_kind=settlement.settlement_kind,
                expected_actual_amount=record.actual_amount,
                expected_reason=record.reason,
                expected_billing_identity=record.billing_identity,
                expected_pricing=_reconciliation_pricing_evidence(settlement.reconciliation),
            )
            if (
                settlement.reservation_id != reservation_id
                or settlement.session_id != record.session_id
                or settlement.agent_name != record.agent_name
                or settlement.environment_name != record.environment_name
            ):
                raise RuntimeError(
                    "Model-completion budget settlement conflicts with its reservation."
                )

    async def _recorded_charge(self, session: Session, reservation_id: str) -> Event | None:
        """The settlement of a reservation that the session's own events record."""

        event_id = budget_settlement_event_id(budget_settlement_id(reservation_id))
        rows = await _session_store_call(
            self._session_store.query_events(
                EventQuery(session_id=session.id, event_id=event_id, limit=1)
            )
        )
        return rows[0].event if rows else None

    async def _require_recorded_charge_held(self, session: Session, reservation_id: str) -> None:
        """Refuse a reservation whose recorded charge its ledger does not hold.

        A ledger restored from a backup may have forgotten the charge, or charged again
        since. Neither charge can be published over the one that the session records.
        """

        recorded = await self._recorded_charge(session, reservation_id)
        if recorded is None:
            return
        held = await self._budget_ledger.load_settlement(budget_settlement_id(reservation_id))
        if held is None or held.event.payload.get("settled_at_unix_us") != recorded.payload.get(
            "settled_at_unix_us"
        ):
            raise ModelCompletionBudgetSettlementPending(
                "The budget ledger does not hold the model-completion charge that "
                f"the session records: {reservation_id}",
                reason="recorded_charge_not_held",
            )

    async def _require_pending_charges_held(self, session: Session) -> None:
        """Make the same check for every settlement that the session has yet to publish."""

        after: BudgetSettlementCursor | None = None
        while True:
            page = _validate_ledger_settlement_page(
                await self._budget_ledger.list_pending_settlements(
                    session_id=session.id, after=after, limit=100
                ),
                session_id=session.id,
                after=after,
                limit=100,
            )
            for settlement in page:
                await self._require_recorded_charge_held(session, settlement.reservation_id)
                after = BudgetSettlementCursor(
                    settled_at=settlement.reconciliation.settled_at,
                    settlement_id=settlement.settlement_id,
                )
            if not page:
                return

    async def without_published_charges(
        self,
        *,
        reservation_ids: tuple[str, ...],
        recovery_contexts: tuple[BudgetReservationRecoveryContext, ...],
        session: Session,
    ) -> tuple[tuple[str, ...], tuple[BudgetReservationRecoveryContext, ...]]:
        """The reservations of an unanswered call that the ledger must still settle.

        A process-local ledger loses its reservations with its process. One whose full charge
        the session's own event records needs nothing more. One without that event may never
        have been charged, and a ledger that does not hold a charge the session records, as
        when it was restored from a backup, cannot repeat it: both leave the call unsettled.
        """

        kept: list[BudgetReservationRecoveryContext] = []
        for context in recovery_contexts:
            if await self._budget_ledger.load_reservation(context.reservation_id) is not None:
                await self._require_recorded_charge_held(session, context.reservation_id)
                kept.append(context)
                continue
            recorded = await self._recorded_charge(session, context.reservation_id)
            charge = {} if recorded is None else recorded.payload
            if charge.get("settlement_kind") != "conservative" or Decimal(
                charge["actual_amount"]
            ) != Decimal(charge["reserved_amount"]):
                raise ModelCompletionBudgetSettlementPending(
                    "Model-completion budget reservation is missing from the ledger, and the "
                    f"session records no full charge for it: {context.reservation_id}",
                    reason="reservation_missing",
                )
        kept_ids = {context.reservation_id for context in kept}
        return tuple(item for item in reservation_ids if item in kept_ids), tuple(kept)

    async def reconcile_manual_model_completion_reservations(
        self,
        *,
        reservation_ids: tuple[str, ...],
        recovery_contexts: tuple[BudgetReservationRecoveryContext, ...],
        session: Session,
        provider_name: str,
        model: str,
        model_attempt_identity: ModelAttemptIdentity,
        dispatch_id: str,
        is_automatic_context_compaction: bool = False,
        inspect_only: bool = False,
    ) -> list[Event]:
        """Conservatively settle an ambiguous model dispatch.

        With ``inspect_only``, make every check that reads the ledger and change nothing.
        """

        if type(reservation_ids) is not tuple:
            raise TypeError("reservation_ids must be a tuple.")
        reservation_ids = tuple(
            require_clean_nonblank(reservation_id, "reservation_id")
            for reservation_id in reservation_ids
        )
        if len(set(reservation_ids)) != len(reservation_ids):
            raise ValueError("reservation_ids must be distinct.")
        if tuple(context.reservation_id for context in recovery_contexts) != reservation_ids:
            raise ValueError("Model-completion recovery lost its reservation authority.")
        if type(session) is not Session:
            raise TypeError("session must be a Session.")
        provider_name = require_clean_nonblank(provider_name, "provider_name")
        model = require_clean_nonblank(model, "model")
        model_attempt_identity = copy_model_attempt_identity(model_attempt_identity)
        dispatch_id = require_clean_nonblank(dispatch_id, "dispatch_id")
        if type(is_automatic_context_compaction) is not bool:
            raise TypeError("is_automatic_context_compaction must be a bool.")

        records: list[BudgetReservationRecord] = []
        for reservation_id, context in zip(reservation_ids, recovery_contexts, strict=True):
            raw_record = await self._budget_ledger.load_reservation(reservation_id)
            if raw_record is None:
                raise KeyError(f"Budget reservation not found: {reservation_id}")
            record = await _validate_ledger_reservation_against_recovery_context(
                raw_record,
                session_store=self._session_store,
                context=context,
                dispatch_id=dispatch_id,
            )
            if (
                record.budget_limit_id != context.budget_limit_id
                or record.model_step_id != model_attempt_identity.model_step_id
                or record.model_attempt_id != model_attempt_identity.model_attempt_id
                or record.session_id != session.id
                or record.agent_name != session.agent_name
                or record.environment_name != session.environment_name
                or record.provider_name != provider_name
                or record.model != model
                or record.dispatch_id != dispatch_id
                # Released here means that the provider refused the request.
                or record.status not in {"active", "reconciled", "released"}
            ):
                raise RuntimeError(
                    "Manual model recovery found conflicting budget reservation authority."
                )
            records.append(record)

        settled_at = self._clock()
        events: list[Event] = []
        for record in records:
            if record.status == "active":
                if inspect_only:
                    continue
                expected = budget_reconciliation_preview(
                    record,
                    actual_amount=record.reserved_amount,
                    settlement_kind="conservative",
                    reason=UNKNOWN_POST_DISPATCH_BUDGET_REASON,
                    occurred_at=settled_at,
                )
                reconciliation = await self._commit_expected_reconciliation_for_record(
                    record,
                    expected,
                )
                settlement = await self._load_committed_settlement(reconciliation)
            else:
                raw_settlement = await self._budget_ledger.load_settlement(
                    budget_settlement_id(record.reservation_id)
                )
                settlement = (
                    None
                    if raw_settlement is None
                    else _validate_ledger_settlement_record(raw_settlement)
                )
                if settlement is None:
                    raise RuntimeError(
                        "Manual model recovery found a settled reservation without settlement."
                    )

            reconciliation = settlement.reconciliation
            released = record.status == "released"
            accepted_reasons = (
                {
                    REFUSED_REQUEST_BUDGET_RELEASE_REASON,
                    record.settlement_fallback.release_reason,
                }
                if released
                else {
                    UNKNOWN_POST_DISPATCH_BUDGET_REASON,
                    record.settlement_fallback.reconciliation_reason,
                }
            )
            if not released and is_automatic_context_compaction:
                accepted_reasons.add(AUTOMATIC_CONTEXT_COMPACTION_UNCERTAIN_USAGE_BUDGET_REASON)
            if reconciliation.reason not in accepted_reasons:
                raise RuntimeError(
                    "Manual model recovery found a conflicting budget settlement reason."
                )
            _validate_ledger_reconciliation_against_reservation_record(
                reconciliation,
                record=record,
                expected_status="released" if released else "reconciled",
                expected_settlement_kind="released" if released else "conservative",
                expected_actual_amount=None if released else record.reserved_amount,
                expected_reason=reconciliation.reason,
                expected_billing_identity=record.billing_identity,
            )
            if (
                settlement.reservation_id != record.reservation_id
                or settlement.session_id != record.session_id
                or settlement.agent_name != record.agent_name
                or settlement.environment_name != record.environment_name
            ):
                raise RuntimeError(
                    "Manual model recovery found a settlement for another reservation owner."
                )
            if inspect_only:
                continue
            events.append(
                settlement.event.model_copy(deep=True)
                if settlement.event_published
                else await self.publish_budget_settlement(settlement)
            )
        return events

    async def _authenticate_settlement_session(
        self, settlement: BudgetSettlementRecord
    ) -> BudgetSettlementRecord:
        settlement = _validate_ledger_settlement_record(settlement)
        if "session_instance_id" not in settlement.event.payload:
            return settlement
        owner = await _session_store_call(self._session_store.load(settlement.session_id))
        if owner is None or settlement.event.payload["session_instance_id"] != owner.instance_id:
            raise RuntimeError("Budget settlement conflicts with its owning session incarnation.")
        return settlement.model_copy(
            update={
                "event": event_with_runtime_payload_authority(
                    settlement.event, "session_instance_id"
                )
            },
            deep=True,
        )

    async def publish_budget_settlement(
        self,
        settlement: BudgetSettlementRecord,
    ) -> Event:
        """Publish one ledger-owned audit event and acknowledge its exact handoff."""

        settlement = await self._authenticate_settlement_session(settlement)
        prepared_event = self._event_writer.prepare_exact_replay(settlement.event)
        persisted = await _session_store_call(
            self._event_writer.persist_exact_replay(prepared_event)
        )
        if persisted != settlement.event:
            raise RuntimeError("Budget settlement publication changed its durable audit event.")
        acknowledged = _validate_ledger_settlement_record(
            await self._budget_ledger.mark_settlement_event_published(
                settlement_id=settlement.settlement_id,
                event_id=settlement.event.id,
            )
        )
        if not acknowledged.event_published or acknowledged.model_copy(
            update={"event_published": False}, deep=True
        ) != settlement.model_copy(update={"event_published": False}, deep=True):
            raise RuntimeError("Budget ledger acknowledged a conflicting settlement event.")
        await _session_store_call(self._event_writer.fan_out_persisted([settlement.event]))
        return settlement.event.model_copy(deep=True)

    async def recover_pending_budget_settlements(
        self,
        *,
        session_id: str | None = None,
    ) -> list[Event]:
        """Publish reachable settlement outbox rows without reapplying amounts."""

        if session_id is not None:
            session_id = require_clean_nonblank(session_id, "session_id")
            return await self._recover_pending_budget_settlement_pages(
                session_id=session_id,
                after=None,
                max_pages=None,
            )
        async with self._global_settlement_recovery_lock:
            return await self._recover_pending_budget_settlement_pages(
                session_id=None,
                after=self._global_settlement_recovery_after,
                max_pages=10,
            )

    async def _settlement_belongs_to_another_instance(
        self, settlement: BudgetSettlementRecord, owner: Session
    ) -> bool:
        instance = settlement.event.payload.get("session_instance_id")
        if not isinstance(instance, str) or not instance or instance == owner.instance_id:
            return False
        # The event alone cannot establish the incarnation. Only skip a row
        # when the reservation independently identifies that other session.
        record = await self._budget_ledger.load_reservation(settlement.reservation_id)
        if type(record) is not BudgetReservationRecord:
            return False
        record = BudgetReservationRecord.model_validate(record.model_dump(mode="python"))
        return (
            record.reservation_id == settlement.reservation_id
            and record.settlement_event_payload.get("session_instance_id") == instance
            and record.status == settlement.reconciliation.status
            and record.model_step_id == settlement.reconciliation.model_step_id
            and record.model_attempt_id == settlement.reconciliation.model_attempt_id
            and record.budget_limit_id == settlement.reconciliation.budget_limit_id
            and record.reserved_amount == settlement.reconciliation.reserved_amount
            and record.actual_amount == settlement.reconciliation.actual_amount
            and record.reason == settlement.reconciliation.reason
            and record.updated_at == settlement.reconciliation.settled_at
            and record.billing_identity == settlement.reconciliation.billing_identity
            and _budget_settlement_record(record, settlement.reconciliation) == settlement
        )

    async def _recover_pending_budget_settlement_pages(
        self,
        *,
        session_id: str | None,
        after: BudgetSettlementCursor | None,
        max_pages: int | None,
    ) -> list[Event]:
        recovered: list[Event] = []
        pages = 0
        while True:
            page_limit = 100
            pending = _validate_ledger_settlement_page(
                await self._budget_ledger.list_pending_settlements(
                    session_id=session_id,
                    after=after,
                    limit=page_limit,
                ),
                session_id=session_id,
                after=after,
                limit=page_limit,
            )
            if not pending:
                if session_id is None:
                    self._global_settlement_recovery_after = None
                return recovered
            pages += 1
            for settlement in pending:
                next_cursor = BudgetSettlementCursor(
                    settled_at=settlement.reconciliation.settled_at,
                    settlement_id=settlement.settlement_id,
                )
                if session_id is None:
                    try:
                        owner = await self._session_store.load(settlement.session_id)
                    except KeyError:
                        owner = None
                    if owner is None or await self._settlement_belongs_to_another_instance(
                        settlement, owner
                    ):
                        after = next_cursor
                        self._global_settlement_recovery_after = after
                        continue
                    settlement = await self._authenticate_settlement_session(settlement)
                    try:
                        self._event_writer.prepare_exact_replay(settlement.event)
                    except ValueError:
                        # The owning publication domain may use a different
                        # workload-secret policy. Retain the outbox row for it.
                        after = next_cursor
                        self._global_settlement_recovery_after = after
                        continue
                try:
                    recovered.append(await self.publish_budget_settlement(settlement))
                except KeyError:
                    if session_id is not None:
                        raise
                    owner = await self._session_store.load(settlement.session_id)
                    if owner is not None:
                        raise
                after = next_cursor
                if session_id is None:
                    self._global_settlement_recovery_after = after
            if max_pages is not None and pages >= max_pages:
                return recovered

    async def reconcile_model_completion_settlements(
        self,
        completion_event: Event,
        *,
        reservation_ids: Collection[str],
    ) -> list[Event]:
        """Converge one durable model completion into its original reservations."""

        expected = model_completion_budget_settlements(
            completion_event,
            reservation_ids=reservation_ids,
        )
        events: list[Event] = []
        for evidence in expected:
            if evidence.actual_amount is None or evidence.settlement_kind == "released":
                raise ValueError("Model completion contains a non-reconcilable settlement.")
            raw_settlement = await self._budget_ledger.load_settlement(evidence.settlement_id)
            settlement = (
                None
                if raw_settlement is None
                else _validate_ledger_settlement_record(raw_settlement)
            )
            if settlement is None:
                reconciliation = await self._budget_ledger.reconcile(
                    reservation_id=evidence.reservation_id,
                    actual_amount=evidence.actual_amount,
                    settlement_kind=evidence.settlement_kind,
                    reason=evidence.reason,
                    occurred_at=evidence.settled_at,
                    billing_identity=copy_billing_identity(evidence.billing_identity),
                    pricing=_reconciliation_pricing_evidence(evidence),
                )
                if reconciliation != evidence:
                    raise RuntimeError(
                        "Recovered budget settlement conflicts with durable model completion."
                    )
                settlement = await self._load_committed_settlement(reconciliation)
            elif (
                settlement.reconciliation != evidence
                or settlement.reservation_id != evidence.reservation_id
            ):
                raise RuntimeError(
                    "Committed budget settlement conflicts with durable model completion."
                )
            if settlement.event_published:
                events.append(settlement.event.model_copy(deep=True))
            else:
                events.append(await self.publish_budget_settlement(settlement))
        return events

    async def recover_model_completion_budget_evidence(
        self,
        completion_event: Event,
        *,
        reservation_ids: tuple[str, ...],
        recovery_contexts: tuple[BudgetReservationRecoveryContext, ...],
        session: Session,
        provider_name: str,
        model_attempt_identity: ModelAttemptIdentity,
        dispatch_id: str,
        request_billing_identity: BillingIdentity | None,
    ) -> Event:
        """Attach the original reservation pricing to one recovered completion."""

        if type(completion_event) is not Event or completion_event.type not in {
            EventType.MODEL_COMPLETED,
            EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED,
        }:
            raise ValueError(
                "Recovered budget evidence requires one model accounting terminal event."
            )
        reservations = await self._reconstruct_provider_operation_reservations(
            reservation_ids=reservation_ids,
            recovery_contexts=recovery_contexts,
            session=session,
            provider_name=provider_name,
            model_attempt_identity=model_attempt_identity,
            dispatch_id=dispatch_id,
            request_billing_identity=request_billing_identity,
        )
        # Every recovered completion names the registered provider.
        registered_provider = completion_event.payload.get("provider_name")
        await self.keep_pending_charges(
            (replace(item, registered_provider=registered_provider) for item in reservations),
            (completion_event,),
        )
        prepared_event = self._event_writer.prepare(completion_event)
        reconciliations: list[BudgetReconciliation] = []
        settled_at = self._clock()
        for reservation in reservations:
            record = reservation.record
            if record.status == "active":
                reconciliations.append(
                    _publication_safe_model_completion_reconciliation(
                        prepared_event,
                        reservation,
                        prepare_event=self._event_writer.prepare,
                        settled_at=settled_at,
                    )
                )
                continue
            if record.status != "reconciled":
                raise ValueError(
                    "A dispatched provider-operation reservation was released unexpectedly."
                )
            settlement = await self._load_provider_operation_settlement(record)
            reconciliations.append(settlement.reconciliation)
        return _model_completion_with_reconciliation_evidence(
            prepared_event,
            reconciliations=tuple(reconciliations),
            reservation_ids=reservation_ids,
            prepare_event=self._event_writer.prepare,
        )

    async def reconcile_cancelled_provider_operation_reservations(
        self,
        *,
        reservation_ids: tuple[str, ...],
        recovery_contexts: tuple[BudgetReservationRecoveryContext, ...],
        session: Session,
        provider_name: str,
        model_attempt_identity: ModelAttemptIdentity,
        dispatch_id: str,
        request_billing_identity: BillingIdentity | None,
    ) -> list[Event]:
        """Conservatively settle the original reservations after confirmed cancellation."""

        return await self.reconcile_unavailable_provider_operation_reservations(
            reservation_ids=reservation_ids,
            recovery_contexts=recovery_contexts,
            session=session,
            provider_name=provider_name,
            model_attempt_identity=model_attempt_identity,
            dispatch_id=dispatch_id,
            request_billing_identity=request_billing_identity,
            reason="provider operation cancellation confirmed; charged reserved amount",
            occurred_at=self._clock(),
        )

    async def reconcile_unavailable_provider_operation_reservations(
        self,
        *,
        reservation_ids: tuple[str, ...],
        recovery_contexts: tuple[BudgetReservationRecoveryContext, ...],
        session: Session,
        provider_name: str,
        model_attempt_identity: ModelAttemptIdentity,
        dispatch_id: str,
        request_billing_identity: BillingIdentity | None,
        reason: str,
        occurred_at: datetime,
    ) -> list[Event]:
        """Conservatively settle reservations whose provider usage remains unknown."""

        reservations = await self._reconstruct_provider_operation_reservations(
            reservation_ids=reservation_ids,
            recovery_contexts=recovery_contexts,
            session=session,
            provider_name=provider_name,
            model_attempt_identity=model_attempt_identity,
            dispatch_id=dispatch_id,
            request_billing_identity=request_billing_identity,
        )
        events: list[Event] = []
        for reservation in reservations:
            record = reservation.record
            if record.status == "active":
                expected = budget_reconciliation_preview(
                    record,
                    actual_amount=record.reserved_amount,
                    settlement_kind="conservative",
                    reason=reason,
                    occurred_at=occurred_at,
                )
                reconciliation = await self._commit_expected_reconciliation(
                    reservation,
                    expected,
                )
                settlement = await self._load_committed_settlement(reconciliation)
            elif record.status == "reconciled":
                settlement = await self._load_provider_operation_settlement(record)
            else:
                raise ValueError(
                    "A dispatched provider-operation reservation was released unexpectedly."
                )
            events.append(
                settlement.event.model_copy(deep=True)
                if settlement.event_published
                else await self.publish_budget_settlement(settlement)
            )
        return events

    async def _reconstruct_provider_operation_reservations(
        self,
        *,
        reservation_ids: tuple[str, ...],
        recovery_contexts: tuple[BudgetReservationRecoveryContext, ...],
        session: Session,
        provider_name: str,
        model_attempt_identity: ModelAttemptIdentity,
        dispatch_id: str,
        request_billing_identity: BillingIdentity | None,
    ) -> tuple[BudgetStepReservation, ...]:
        if tuple(context.reservation_id for context in recovery_contexts) != reservation_ids:
            raise ValueError(
                "Provider-operation recovery lost its original budget reservation order."
            )
        model_attempt_identity = copy_model_attempt_identity(model_attempt_identity)
        reservations: list[BudgetStepReservation] = []
        for context in recovery_contexts:
            limit = context.limit
            if limit is None:
                raise ValueError("Provider-operation recovery lost its original budget pricing.")
            record = await self._budget_ledger.load_reservation(context.reservation_id)
            if record is None:
                raise KeyError(f"Budget reservation not found: {context.reservation_id}")
            record = await _validate_ledger_reservation_against_recovery_context(
                record,
                session_store=self._session_store,
                context=context,
                dispatch_id=dispatch_id,
            )
            if (
                record.budget_limit_id != context.budget_limit_id
                or record.model_step_id != model_attempt_identity.model_step_id
                or record.model_attempt_id != model_attempt_identity.model_attempt_id
                or record.session_id != session.id
                or record.agent_name != session.agent_name
                or record.environment_name != session.environment_name
                or record.provider_name != provider_name
                or record.model != session.model
                or record.dispatch_id != dispatch_id
                or record.scope != limit.scope
                or record.key != limit.key
                or record.window != limit.window
                or record.currency != limit.currency
            ):
                raise ValueError(
                    "Provider-operation budget reservation conflicts with its recovery context."
                )
            reservations.append(
                BudgetStepReservation(
                    # The durable identity is checked against the ledger above;
                    # only this frozen limit's pricing fields are consumed.
                    limit=cast("_EffectiveBudgetLimit", limit),
                    record=record,
                    request_billing_identity=copy_billing_identity(request_billing_identity),
                )
            )
        return tuple(reservations)

    async def _load_provider_operation_settlement(
        self,
        record: BudgetReservationRecord,
    ) -> BudgetSettlementRecord:
        raw = await self._budget_ledger.load_settlement(budget_settlement_id(record.reservation_id))
        settlement = None if raw is None else _validate_ledger_settlement_record(raw)
        if settlement is None or settlement.reservation_id != record.reservation_id:
            raise RuntimeError("Reconciled provider-operation reservation has no exact settlement.")
        return settlement

    async def _load_committed_settlement(
        self,
        reconciliation: BudgetReconciliation,
    ) -> BudgetSettlementRecord:
        raw_settlement = await self._budget_ledger.load_settlement(reconciliation.settlement_id)
        settlement = (
            None if raw_settlement is None else _validate_ledger_settlement_record(raw_settlement)
        )
        if (
            settlement is None
            or settlement.reconciliation != reconciliation
            or settlement.reservation_id != reconciliation.reservation_id
        ):
            raise RuntimeError("Budget ledger did not retain its exact committed settlement.")
        return settlement

    async def budget_settlement_event(
        self,
        reconciliation: BudgetReconciliation,
    ) -> Event:
        """Return the exact audit event material committed beside a settlement."""

        settlement = await self._load_committed_settlement(reconciliation)
        settlement = await self._authenticate_settlement_session(settlement)
        return settlement.event.model_copy(deep=True)

    async def acknowledge_budget_settlement_events(
        self,
        events: Collection[Event],
    ) -> None:
        """Mark already-persisted exact settlement events as published."""

        for event in events:
            if event.type not in {
                EventType.BUDGET_RECONCILED,
                EventType.BUDGET_RESERVATION_RELEASED,
            }:
                continue
            raw_settlement_id = event.payload.get("settlement_id")
            if type(raw_settlement_id) is not str:
                continue
            raw_settlement = await self._budget_ledger.load_settlement(raw_settlement_id)
            settlement = (
                None
                if raw_settlement is None
                else _validate_ledger_settlement_record(raw_settlement)
            )
            if settlement is None or settlement.event != event:
                raise RuntimeError("Persisted budget event conflicts with its ledger settlement.")
            acknowledged = _validate_ledger_settlement_record(
                await self._budget_ledger.mark_settlement_event_published(
                    settlement_id=settlement.settlement_id,
                    event_id=event.id,
                )
            )
            if not acknowledged.event_published or acknowledged.model_copy(
                update={"event_published": False}, deep=True
            ) != settlement.model_copy(update={"event_published": False}, deep=True):
                raise RuntimeError("Budget ledger acknowledged a conflicting settlement event.")

    async def model_step_events_with_heartbeat(
        self,
        model_step_events: AsyncIterator[tuple[Event | None, _StreamResultT | None]],
        *,
        reservations: list[BudgetStepReservation],
        lifecycle: BudgetModelStepLifecycle,
    ) -> AsyncIterator[tuple[Event | None, _StreamResultT | None]]:
        ttl_seconds = self._budget_ledger.reservation_ttl_seconds
        if not reservations or ttl_seconds is None:
            async for item in model_step_events:
                yield item
            return

        heartbeat_task = asyncio.create_task(
            self.heartbeat_reservations(
                reservations,
                reservation_transition_lock=lifecycle.reservation_transition_lock,
                interval_seconds=ttl_seconds / 3,
            )
        )
        iterator = model_step_events.__aiter__()
        next_item_task: asyncio.Task[tuple[Event | None, _StreamResultT | None]] | None = None
        exhausted = False
        try:
            while True:
                if heartbeat_task.done():
                    heartbeat_failure = budget_heartbeat_task_failure(heartbeat_task)
                    if not lifecycle.provider_dispatch_may_have_occurred:
                        raise BudgetReservationLeaseLostBeforeModelDispatch(
                            "Budget reservation lease was lost before model dispatch."
                        ) from heartbeat_failure
                    raise heartbeat_failure

                next_item_task = asyncio.create_task(_next_model_step_item(iterator))
                done, _ = await asyncio.wait(
                    {next_item_task, heartbeat_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if heartbeat_task in done:
                    heartbeat_failure = budget_heartbeat_task_failure(heartbeat_task)
                    completed_item: tuple[Event | None, _StreamResultT | None] | None = None
                    provider_failure: Exception | None = None
                    if not next_item_task.done():
                        next_item_task.cancel()
                        try:
                            await next_item_task
                        except asyncio.CancelledError as cancellation:
                            provider_failure = _safe_provider_stream_cleanup_failure(cancellation)
                        except Exception as exc:
                            provider_failure = exc
                    else:
                        try:
                            completed_item = next_item_task.result()
                        except StopAsyncIteration:
                            pass
                        except asyncio.CancelledError as cancellation:
                            provider_failure = _safe_provider_stream_cleanup_failure(cancellation)
                        except Exception as exc:
                            provider_failure = exc
                    if provider_failure is not None:
                        _record_provider_cleanup_failure(
                            heartbeat_failure,
                            provider_failure,
                        )
                    if completed_item is not None:
                        next_item_task = None
                        yield completed_item
                    if not lifecycle.provider_dispatch_may_have_occurred:
                        raise BudgetReservationLeaseLostBeforeModelDispatch(
                            "Budget reservation lease was lost before model dispatch."
                        ) from heartbeat_failure
                    raise heartbeat_failure
                try:
                    item = next_item_task.result()
                except StopAsyncIteration:
                    exhausted = True
                    break
                next_item_task = None
                yield item

            if (heartbeat_failure := await cancel_and_join(heartbeat_task)) is not None:
                raise heartbeat_failure
            async with lifecycle.reservation_transition_lock:
                await self.renew_reservations(reservations)
        except asyncio.CancelledError as authoritative_exc:
            if next_item_task is not None:
                if not next_item_task.done():
                    next_item_task.cancel()
                try:
                    await next_item_task
                except asyncio.CancelledError as cancellation:
                    # Remote cancellation resolves in the child task. Preserve its
                    # accounting handoff on the caller's authoritative cancellation.
                    for name in (
                        "provider_operation_accounting_pending",
                        "provider_operation_cancellation_claim",
                    ):
                        if name in cancellation.__dict__:
                            authoritative_exc.__dict__[name] = cancellation.__dict__[name]
                except StopAsyncIteration:
                    pass
                except Exception as provider_failure:
                    raise authoritative_exc from provider_failure
                next_item_task = None
            raise
        finally:
            if next_item_task is not None and not next_item_task.done():
                next_item_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await next_item_task
            if not heartbeat_task.done():
                heartbeat_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await heartbeat_task
            if not exhausted:
                close = getattr(iterator, "aclose", None)
                if close is not None:
                    with contextlib.suppress(Exception):
                        await close()

    async def heartbeat_reservations(
        self,
        reservations: list[BudgetStepReservation],
        *,
        reservation_transition_lock: asyncio.Lock | None,
        interval_seconds: float,
    ) -> None:
        while True:
            await asyncio.sleep(interval_seconds)
            if reservation_transition_lock is None:
                await self.renew_reservations(reservations)
            else:
                async with reservation_transition_lock:
                    await self.renew_reservations(reservations)

    async def renew_reservations(
        self,
        reservations: list[BudgetStepReservation],
    ) -> None:
        for reservation in reservations:
            reservation_id = reservation.record.reservation_id
            try:
                renewed = await self._budget_ledger.heartbeat(
                    reservation_id=reservation_id,
                )
            except Exception as exc:
                raise BudgetReservationLeaseLost(
                    f"Could not renew budget reservation: {reservation_id}"
                ) from exc
            if not renewed:
                raise BudgetReservationLeaseLost(
                    f"Budget reservation lease was lost: {reservation_id}"
                )

    async def run_operation_with_reservation_heartbeat(
        self,
        operation: Callable[[], Awaitable[_OperationResultT]],
        *,
        reservations: list[BudgetStepReservation],
        authoritative_failure_types: tuple[type[BaseException], ...],
        lease_lost_before_dispatch_message: str,
        authoritative_failure_note: str,
        concurrent_failure_note: str,
        completed_metadata_from_result: (
            Callable[[_OperationResultT], dict[str, object] | None] | None
        ) = None,
    ) -> tuple[_OperationResultT, BaseException | None]:
        if not reservations:
            return await operation(), None
        ttl_seconds = self._budget_ledger.reservation_ttl_seconds
        if ttl_seconds is None:
            return await operation(), None
        try:
            await self.renew_reservations(reservations)
        except BudgetReservationLeaseLost as exc:
            raise BudgetReservationLeaseLostBeforeModelDispatch(
                lease_lost_before_dispatch_message
            ) from exc

        async def await_operation() -> _OperationResultT:
            return await operation()

        operation_task = asyncio.create_task(await_operation())
        heartbeat_task = asyncio.create_task(
            self.heartbeat_reservations(
                reservations,
                reservation_transition_lock=None,
                interval_seconds=ttl_seconds / 3,
            )
        )
        try:
            done, _ = await asyncio.wait(
                {operation_task, heartbeat_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if heartbeat_task in done:
                failure = budget_heartbeat_task_failure(heartbeat_task)
                if operation_task.done():
                    try:
                        return operation_task.result(), failure
                    except BaseException as operation_failure:
                        if isinstance(operation_failure, authoritative_failure_types):
                            operation_failure.add_note(f"{authoritative_failure_note}: {failure}")
                            raise operation_failure from failure
                        _preserve_completed_metadata(operation_failure, failure)
                        failure.add_note(
                            f"{concurrent_failure_note}: "
                            f"{type(operation_failure).__name__}: {operation_failure}"
                        )
                        raise failure from operation_failure
                operation_task.cancel()
                try:
                    return await operation_task, failure
                except asyncio.CancelledError as operation_cancellation:
                    _preserve_completed_metadata(operation_cancellation, failure)
                except BaseException as operation_failure:
                    if isinstance(operation_failure, authoritative_failure_types):
                        operation_failure.add_note(f"{authoritative_failure_note}: {failure}")
                        raise operation_failure from failure
                    _preserve_completed_metadata(operation_failure, failure)
                    failure.add_note(
                        f"{concurrent_failure_note}: "
                        f"{type(operation_failure).__name__}: {operation_failure}"
                    )
                raise failure
            result = operation_task.result()
            if (heartbeat_failure := await cancel_and_join(heartbeat_task)) is not None:
                return result, heartbeat_failure
            try:
                await self.renew_reservations(reservations)
            except BudgetReservationLeaseLost as exc:
                return result, exc
            return result, None
        except asyncio.CancelledError as exc:
            if not operation_task.done():
                operation_task.cancel()
            try:
                completed_result = await operation_task
            except asyncio.CancelledError as operation_cancellation:
                _preserve_completed_metadata(operation_cancellation, exc)
            except BaseException as operation_failure:
                _preserve_completed_metadata(operation_failure, exc)
                exc.add_note(
                    "Budgeted operation also failed while caller cancellation was handled: "
                    f"{type(operation_failure).__name__}: {operation_failure}"
                )
            else:
                try:
                    completed_metadata = (
                        None
                        if completed_metadata_from_result is None
                        else completed_metadata_from_result(completed_result)
                    )
                    if completed_metadata is not None:
                        if type(completed_metadata) is not dict:
                            raise TypeError(
                                "completed_metadata_from_result must return a dictionary or None."
                            )
                        exc.__dict__["completed_metadata"] = copy_json_value(
                            completed_metadata,
                            "completed_metadata",
                        )
                except BaseException as evidence_failure:
                    exc.add_note(
                        "Completed operation evidence could not be preserved during "
                        f"caller cancellation: {type(evidence_failure).__name__}: "
                        f"{evidence_failure}"
                    )
            raise
        finally:
            if not operation_task.done():
                operation_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await operation_task
            if not heartbeat_task.done():
                heartbeat_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await heartbeat_task

    async def run_automatic_compaction_dispatch(
        self,
        operation: Callable[[], Awaitable[_OperationResultT]],
        *,
        completed_events: Callable[[], list[Event]],
        prior_completion_events: list[Event] | None = None,
        operation_parent_model_step_id: str | None = None,
        budget_limits: tuple[BudgetLimit, ...],
        session: Session,
        agent_name: str,
        environment_name: str | None,
        provider_name: str,
        model: str,
        model_attempt_identity: ModelAttemptIdentity,
        authoritative_failure_types: tuple[type[BaseException], ...],
        billing_identity: BillingIdentity | None = None,
        pricing_provider_name: str | None = None,
        may_repeat_requests: bool = False,
        reports_request_charge: bool | None = None,
        registered_provider: str | None = None,
        execution_profile_fingerprint: str | None = None,
        reservation_identity_guard: BudgetReservationIdentityGuard | None = None,
        before_provider_dispatch: Callable[[], Awaitable[None]] | None = None,
        before_reservations_dispatched: Callable[
            [tuple[BudgetStepReservation, ...]], Awaitable[None]
        ]
        | None = None,
        after_reservations_dispatched: Callable[
            [tuple[BudgetStepReservation, ...]], Awaitable[BaseException | None]
        ]
        | None = None,
        on_pre_provider_dispatch_failure: Callable[[BaseException], Awaitable[None]] | None = None,
        size: CallSize | None = None,
    ) -> (
        BudgetedOperationSucceeded[_OperationResultT]
        | BudgetedOperationRejected
        | BudgetedOperationFailed
    ):
        """Run one observable compactor dispatch under strict budget accounting."""

        model_attempt_identity = copy_model_attempt_identity(model_attempt_identity)
        budget_limits = _operation_budget_limits_for_session(
            limits=budget_limits,
            agent_name=agent_name,
            causal_budget_id=session.causal_budget_id,
        )
        lifecycle = _BudgetedOperationLifecycle()
        identity_guard = reservation_identity_guard or self.reservation_identity_guard()
        prior_completion_events = (
            []
            if prior_completion_events is None
            else [event.model_copy(deep=True) for event in prior_completion_events]
        )
        effective_pricing_provider_name = pricing_provider_name or provider_name
        dispatch_preflight_limits = tuple(
            limit for limit in budget_limits if limit.action == "interrupt"
        )
        if dispatch_preflight_limits:
            resolved_checks = await self.evaluate_operation_budgets(
                session=session,
                budget_limits=dispatch_preflight_limits,
                operation_events=prior_completion_events,
                operation_model_step_id=model_attempt_identity.model_step_id,
                operation_parent_model_step_id=operation_parent_model_step_id,
                provider_name=effective_pricing_provider_name,
                model=model,
                billing_identity_state=resolved_billing_identity(billing_identity),
            )
            for resolved in resolved_checks:
                if not resolved.check.limit_reached:
                    continue
                failure = BudgetReservationResult(
                    accepted=False,
                    budget_limit_id=resolved.check.budget_limit_id,
                    model_step_id=model_attempt_identity.model_step_id,
                    model_attempt_id=model_attempt_identity.model_attempt_id,
                    scope=resolved.limit.scope,
                    key=resolved.limit.key,
                    window=resolved.limit.window,
                    currency=resolved.limit.currency,
                    maximum=resolved.limit.max_estimated_cost,
                    action=resolved.limit.action,
                    requested=Decimal("0"),
                    actual=resolved.check.actual,
                    message=resolved.check.message,
                )
                event = await self._event_writer.emit(
                    _event_with_budget_authority(
                        Event(
                            type=EventType.BUDGET_RESERVATION_FAILED,
                            session_id=session.id,
                            agent_name=agent_name,
                            environment_name=environment_name,
                            payload=budget_reservation_payload(failure),
                        ),
                        execution_identity=model_attempt_identity,
                        execution_profile_fingerprint=execution_profile_fingerprint,
                        additional_fields=("budget_limit_id",),
                    )
                )
                return BudgetedOperationRejected(failure=failure, events=(event,))
        result: _OperationResultT | None = None
        reservation_failure: BudgetReservationResult | None = None
        authoritative_failure: BaseException | None = None
        authoritative_cause: BaseException | None = None
        lease_failure: BaseException | None = None

        try:
            setup = await self.reserve_operation_budgets(
                budget_limits=budget_limits,
                session_id=session.id,
                session_instance_id=session.instance_id,
                agent_name=agent_name,
                provider_name=provider_name,
                model=model,
                model_attempt_identity=model_attempt_identity,
                environment_name=environment_name,
                may_repeat_requests=may_repeat_requests,
                reports_request_charge=reports_request_charge,
                size=size,
                registered_provider=registered_provider,
                billing_identity=billing_identity,
                execution_profile_fingerprint=execution_profile_fingerprint,
                reservation_identity_guard=identity_guard,
                rejection_release_reason="reservation failed",
                accepted_record_error=(
                    "Accepted automatic compaction budget reservation has no record."
                ),
                reservation_event_factory=lambda reservation_result: Event(
                    type=(
                        EventType.BUDGET_RESERVED
                        if reservation_result.accepted
                        else EventType.BUDGET_RESERVATION_FAILED
                    ),
                    session_id=session.id,
                    agent_name=agent_name,
                    environment_name=environment_name,
                    payload=budget_reservation_payload(reservation_result),
                ),
            )
            lifecycle.reservations.extend(setup.reservations)
            for reservation_event in setup.events:
                lifecycle.events.append(await self._event_writer.emit(reservation_event))
            for reconciliation in setup.releases:
                settlement = await self._load_committed_settlement(reconciliation)
                lifecycle.events.append(await self.publish_budget_settlement(settlement))
            if setup.error is not None:
                raise setup.error
            if setup.failure is not None:
                reservation_failure = setup.failure
            else:

                async def run_dispatched_operation() -> _OperationResultT:
                    if before_provider_dispatch is not None:
                        await before_provider_dispatch()
                    if before_reservations_dispatched is not None:
                        await before_reservations_dispatched(tuple(lifecycle.reservations))
                    deferred_dispatch_failure = await self.mark_reservations_dispatched(
                        lifecycle.reservations,
                        dispatch_id=model_attempt_identity.model_attempt_id,
                    )
                    lifecycle.reservation_dispatch_id = model_attempt_identity.model_attempt_id
                    if deferred_dispatch_failure is not None:
                        raise deferred_dispatch_failure
                    if after_reservations_dispatched is not None:
                        deferred_dispatch_failure = await after_reservations_dispatched(
                            tuple(lifecycle.reservations)
                        )
                        if deferred_dispatch_failure is not None and not isinstance(
                            deferred_dispatch_failure,
                            BaseException,
                        ):
                            raise TypeError(
                                "Automatic-compaction dispatch finalization returned an "
                                "invalid deferred failure."
                            )
                    lifecycle.provider_dispatch_started = True
                    if deferred_dispatch_failure is not None:
                        raise deferred_dispatch_failure
                    return await operation()

                result, lease_failure = await self.run_operation_with_reservation_heartbeat(
                    run_dispatched_operation,
                    reservations=lifecycle.reservations,
                    authoritative_failure_types=authoritative_failure_types,
                    lease_lost_before_dispatch_message=(
                        "Compaction budget reservation lease was lost before provider dispatch."
                    ),
                    authoritative_failure_note=(
                        "Budget reservation lease was also lost as compaction failed"
                    ),
                    concurrent_failure_note=(
                        "Compactor also failed while reservation lease loss was handled"
                    ),
                )
        except BaseException as exc:
            authoritative_failure = exc
            authoritative_cause = exception_cause(exc)
            if not lifecycle.provider_dispatch_started:
                if on_pre_provider_dispatch_failure is not None:
                    try:
                        await on_pre_provider_dispatch_failure(authoritative_failure)
                    except BaseException as cleanup_failure:
                        if isinstance(cleanup_failure, asyncio.CancelledError) and not isinstance(
                            authoritative_failure,
                            asyncio.CancelledError,
                        ):
                            cleanup_failure.add_note(
                                "Cancellation arrived while cleaning up an automatic-compaction "
                                "pre-provider dispatch failure."
                            )
                            authoritative_cause = authoritative_failure
                            authoritative_failure = cleanup_failure
                        else:
                            authoritative_failure.add_note(
                                "Automatic-compaction pre-provider cleanup also failed: "
                                f"{type(cleanup_failure).__name__}: {cleanup_failure}"
                            )
                lifecycle.predispatch_release_reason = (
                    "reservation setup cancelled"
                    if isinstance(authoritative_failure, asyncio.CancelledError)
                    else "reservation setup failed"
                )

        completion_events: list[Event] = []
        if lifecycle.provider_dispatch_started:
            try:
                completion_events = completed_events()
            except BaseException as evidence_failure:
                if authoritative_failure is None:
                    authoritative_failure = evidence_failure
                    authoritative_cause = exception_cause(evidence_failure)
                else:
                    authoritative_failure.add_note(
                        "Automatic compaction completion evidence also failed: "
                        f"{type(evidence_failure).__name__}: {evidence_failure}"
                    )

        (
            settlement_cancellation,
            settlement_failure,
        ) = await self._settle_budgeted_operation_resisting_cancellation(
            lifecycle=lifecycle,
            completed_events=completion_events,
            session=session,
            agent_name=agent_name,
            environment_name=environment_name,
        )

        if settlement_failure is not None and lease_failure is not None:
            add_budget_failure_note(
                settlement_failure,
                operation="reservation renewal",
                accounting_failure=lease_failure,
            )

        if settlement_cancellation is not None:
            propagated_cancellation = (
                authoritative_failure
                if isinstance(authoritative_failure, asyncio.CancelledError)
                else settlement_cancellation
            )
            cancellation_cause: BaseException | None = None
            if settlement_failure is not None:
                propagated_cancellation.__dict__["_cayu_compaction_budget_settlement_failed"] = True
                propagated_cancellation.add_note(
                    "Automatic compaction budget settlement also failed: "
                    f"{type(settlement_failure).__name__}: {settlement_failure}"
                )
                cancellation_cause = settlement_failure
            elif (
                authoritative_failure is not None
                and authoritative_failure is not propagated_cancellation
            ):
                propagated_cancellation.add_note(
                    "Automatic compaction had already failed before cancellation: "
                    f"{type(authoritative_failure).__name__}: {authoritative_failure}"
                )
                cancellation_cause = authoritative_failure
            return BudgetedOperationFailed(
                error=propagated_cancellation,
                cause=cancellation_cause,
                events=tuple(lifecycle.events),
            )

        if settlement_failure is not None:
            if authoritative_failure is not None:
                authoritative_failure.__dict__["_cayu_compaction_budget_settlement_failed"] = True
                if isinstance(authoritative_failure, ModelProviderError):
                    authoritative_failure.retryable = False
                authoritative_failure.add_note(
                    "Automatic compaction budget settlement also failed: "
                    f"{type(settlement_failure).__name__}: {settlement_failure}"
                )
                return BudgetedOperationFailed(
                    error=authoritative_failure,
                    cause=settlement_failure,
                    events=tuple(lifecycle.events),
                )
            settlement_failure.__dict__["_cayu_compaction_budget_settlement_failed"] = True
            return BudgetedOperationFailed(
                error=settlement_failure,
                cause=None,
                events=tuple(lifecycle.events),
            )

        if authoritative_failure is not None:
            return BudgetedOperationFailed(
                error=authoritative_failure,
                cause=authoritative_cause,
                events=tuple(lifecycle.events),
            )
        if lease_failure is not None:
            return BudgetedOperationFailed(
                error=lease_failure,
                cause=exception_cause(lease_failure),
                events=tuple(lifecycle.events),
            )
        if reservation_failure is not None:
            return BudgetedOperationRejected(
                failure=reservation_failure,
                events=tuple(lifecycle.events),
            )
        if result is None:
            return BudgetedOperationFailed(
                error=RuntimeError("Automatic compaction completed without a result."),
                cause=None,
                events=tuple(lifecycle.events),
            )
        return BudgetedOperationSucceeded(result=result, events=tuple(lifecycle.events))

    async def _settle_budgeted_operation_resisting_cancellation(
        self,
        *,
        lifecycle: _BudgetedOperationLifecycle,
        completed_events: list[Event],
        session: Session,
        agent_name: str,
        environment_name: str | None,
    ) -> tuple[asyncio.CancelledError | None, BaseException | None]:
        settlement_task = asyncio.create_task(
            self._settle_budgeted_operation(
                lifecycle=lifecycle,
                completed_events=completed_events,
                session=session,
                agent_name=agent_name,
                environment_name=environment_name,
            )
        )
        cancellation: asyncio.CancelledError | None = None
        settlement_failure: BaseException | None = None
        while not settlement_task.done():
            try:
                await asyncio.shield(settlement_task)
            except asyncio.CancelledError as exc:
                if settlement_task.cancelled():
                    settlement_failure = exc
                    break
                if cancellation is None:
                    cancellation = exc
            except BaseException as exc:
                settlement_failure = exc
                break
        if settlement_failure is None:
            try:
                settlement_task.result()
            except BaseException as exc:
                settlement_failure = exc
        return cancellation, settlement_failure

    async def _settle_budgeted_operation(
        self,
        *,
        lifecycle: _BudgetedOperationLifecycle,
        completed_events: list[Event],
        session: Session,
        agent_name: str,
        environment_name: str | None,
    ) -> None:
        if lifecycle.settled:
            return
        if not lifecycle.reservations:
            lifecycle.settled = True
            return
        settlement_failures: list[tuple[str, Exception]] = []

        def raise_settlement_failure() -> None:
            if not settlement_failures:
                return
            first_reservation_id, first_failure = settlement_failures[0]
            first_failure.add_note(
                "Automatic compaction budget settlement failed for reservation "
                f"{first_reservation_id}."
            )
            for reservation_id, failure in settlement_failures[1:]:
                first_failure.add_note(
                    "Additional automatic compaction budget settlement failure for "
                    f"reservation {reservation_id}: {type(failure).__name__}: {failure}"
                )
            raise first_failure

        if not lifecycle.provider_dispatch_started:
            if lifecycle.reservation_dispatch_id is not None:
                try:
                    lifecycle.events.extend(
                        await self.release_pre_provider_dispatch_reservations(
                            reservation_ids=tuple(
                                reservation.record.reservation_id
                                for reservation in lifecycle.reservations
                            ),
                            recovery_contexts=tuple(
                                BudgetReservationRecoveryContext(
                                    reservation_id=reservation.record.reservation_id,
                                    budget_limit_id=reservation.record.budget_limit_id,
                                    reservation_authority_sha256=(
                                        budget_reservation_authority_sha256(reservation.record)
                                    ),
                                )
                                for reservation in lifecycle.reservations
                            ),
                            dispatch_id=lifecycle.reservation_dispatch_id,
                        )
                    )
                except Exception as exc:
                    settlement_failures.append(
                        (lifecycle.reservations[0].record.reservation_id, exc)
                    )
            else:
                for reservation in list(lifecycle.reservations):
                    try:
                        working_reservations = [reservation]
                        async for reconciliation in self.release_operation_reservations(
                            working_reservations,
                            reason=lifecycle.predispatch_release_reason,
                        ):
                            settlement = await self._load_committed_settlement(reconciliation)
                            lifecycle.events.append(
                                await self.publish_budget_settlement(settlement)
                            )
                    except Exception as exc:
                        settlement_failures.append((reservation.record.reservation_id, exc))
            lifecycle.settled = True
            raise_settlement_failure()
            return

        await self.keep_pending_charges(lifecycle.reservations, completed_events)
        for reservation in list(lifecycle.reservations):
            try:
                priced_actuals = []
                missing: RequestChargeMissing | None = None
                uncertain_completion_count = 0
                for event in completed_events:
                    try:
                        priced_actuals.append(
                            budget_actual_cost_for_event(
                                limit=reservation.limit, event=event, pricing=reservation.pricing
                            )
                        )
                    except ValueError as exc:
                        if isinstance(exc, RequestChargeMissing):
                            missing = exc
                        uncertain_completion_count += 1
                if not completed_events:
                    actual_amount = reservation.record.reserved_amount
                    reason = AUTOMATIC_CONTEXT_COMPACTION_UNCERTAIN_USAGE_BUDGET_REASON
                else:
                    actual_amount = sum(
                        (priced.amount for priced in priced_actuals),
                        start=(reservation.record.reserved_amount * uncertain_completion_count),
                    )
                    if missing is not None:
                        reason = f"automatic context compaction model completed; {missing}"
                    elif uncertain_completion_count:
                        reason = (
                            "automatic context compaction completed with partially uncertain "
                            "usage; charged known cost plus reserved amount per uncertain "
                            "completion"
                        )
                    else:
                        reason = _settled_reason(
                            "automatic context compaction model completed", reservation.limit
                        )
                completed_billing_identity = _single_completion_billing_identity(completed_events)
                if len(completed_events) == 1 and len(priced_actuals) == 1:
                    completed_billing_identity = (
                        priced_actuals[0].billing_identity or completed_billing_identity
                    )
                occurred_at = completed_events[-1].timestamp if completed_events else self._clock()
                settlement_kind: Literal["completed", "conservative"] = (
                    "completed"
                    if completed_events and not uncertain_completion_count
                    else "conservative"
                )
                pricing = (
                    priced_actuals[0].pricing
                    if len(completed_events) == 1 and len(priced_actuals) == 1
                    else None
                )
                expected = budget_reconciliation_preview(
                    _accounting_reservation_record(reservation),
                    actual_amount=actual_amount,
                    settlement_kind=settlement_kind,
                    reason=reason,
                    occurred_at=occurred_at,
                    billing_identity=completed_billing_identity,
                    pricing=pricing,
                )
                reconciliation = await self._commit_expected_reconciliation(
                    reservation,
                    expected,
                )
                settlement = await self._load_committed_settlement(reconciliation)
                lifecycle.events.append(await self.publish_budget_settlement(settlement))
            except Exception as exc:
                settlement_failures.append((reservation.record.reservation_id, exc))
        lifecycle.settled = True
        raise_settlement_failure()

    async def reserve_operation_budgets(
        self,
        *,
        budget_limits: tuple[BudgetLimit, ...],
        session_id: str,
        agent_name: str,
        provider_name: str | None,
        model: str | None,
        model_attempt_identity: ModelAttemptIdentity,
        session_instance_id: str | None = None,
        environment_name: str | None = None,
        settlement_event_payload: dict[str, object] | None = None,
        execution_profile_fingerprint: str | None = None,
        rejection_release_reason: str,
        accepted_record_error: str,
        reservation_event_factory: Callable[[BudgetReservationResult], Event] | None = None,
        billing_identity: BillingIdentity | None = None,
        reservation_identity_guard: BudgetReservationIdentityGuard | None = None,
        binding: BudgetBinding | None = None,
        allowance: OperationAllowance | None = None,
        _binding_provenance: object | None = None,
        admitted_pricing: Mapping[str, PriceBook] | None = None,
        observed_ceiling_spend: _ObservedCeilingSpend | None = None,
        runtime_tool_step: bool = False,
        web_search_calls: int = 0,
        may_repeat_requests: bool = False,
        reports_request_charge: bool | None = None,
        size: CallSize | None = None,
        registered_provider: str | None = None,
    ) -> OperationReservationSetup:
        """Reserve one operation against its limits, or release what it took and say why.

        ``allowance`` is the operation's own worst case, reserved in place of each
        limit's configured one. Every limit that stops work must then be able to price
        it, whether or not it reserves; ``OperationAllowanceRefused`` says which can't,
        before anything is reserved. ``web_search_calls`` are the provider's searches a
        model step can bill, held on top of each limit's configured reservation.
        ``size`` is the most the operation can use, held against the spending ceilings
        when it states no allowance.
        """

        model_attempt_identity = copy_model_attempt_identity(model_attempt_identity)
        # One book of the prices read so far for every limit this operation reserves.
        seen_prices = self._seen_prices()
        binding = await self._binding_for_dispatch(
            request={"session_id": session_id, "agent_name": agent_name, "kind": "operation"},
            binding=binding,
            trusted_binding=_binding_provenance is _TRUSTED_BINDING_PROVENANCE
            or _binding_provenance is _DISPATCH_RESOLVED_BINDING_PROVENANCE,
            constraint_checked=_binding_provenance is _DISPATCH_RESOLVED_BINDING_PROVENANCE,
        )
        if binding is not None and _binding_refuses_dispatch(
            binding,
            provider_name=provider_name,
            model=model,
            environment_name=environment_name,
            runtime_tool_step=runtime_tool_step,
        ):
            raise ValueError("Budget binding conflicts with the operation identity.")
        effective_limits = _effective_budget_limits(
            (*budget_limits, *(() if binding is None else binding.limits)),
            identity_namespace="operation",
            preserve_effective=True,
        )
        limits = await self._at_managed_amounts(
            limit for limit in effective_limits if limit.reservation is not None
        )
        reserved_allowance = None if allowance is None else allowance.reservation
        if allowance is not None:
            checked_at = self._clock()
            _require_priced_allowance(
                allowance,
                effective_limits,
                provider_name=provider_name,
                model=model,
                price=lambda limit, provider, model: self._reservation_amount(
                    limit,
                    provider_name=provider,
                    model=model,
                    effective_at=checked_at,
                    billing_identity=billing_identity,
                    admitted_pricing=admitted_pricing,
                    seen=seen_prices,
                    may_repeat_requests=may_repeat_requests,
                    reports_request_charge=reports_request_charge,
                    allowance=reserved_allowance,
                ),
            )
        if provider_name is not None and model is not None:
            call_provider, call_model, held_at = provider_name, model, self._clock()
            ceilings, refusal = await self._ceilings_for_call(
                tuple(
                    limit
                    for limit in effective_limits
                    if _is_ceiling(limit) and limit.reservation is None
                ),
                size if reserved_allowance is None else reserved_allowance,
                price=lambda limit, reservation: self._reservation_amount(
                    limit,
                    provider_name=call_provider,
                    model=call_model,
                    effective_at=held_at,
                    billing_identity=billing_identity,
                    admitted_pricing=admitted_pricing,
                    seen=seen_prices,
                    allowance=reservation,
                    may_repeat_requests=may_repeat_requests,
                    reports_request_charge=reports_request_charge,
                )[0],
                model_attempt_identity=model_attempt_identity,
                provider_name=call_provider,
                model=call_model,
                billing_identity=billing_identity,
                effective_at=held_at,
                observed_ceiling_spend=observed_ceiling_spend,
            )
            if refusal is not None:
                event = (
                    Event(
                        type=EventType.BUDGET_RESERVATION_FAILED,
                        session_id=session_id,
                        agent_name=agent_name,
                        payload=budget_reservation_payload(refusal),
                    )
                    if reservation_event_factory is None
                    else reservation_event_factory(refusal)
                )
                event = _event_with_budget_authority(
                    event,
                    execution_identity=model_attempt_identity,
                    execution_profile_fingerprint=execution_profile_fingerprint,
                    additional_fields=("budget_limit_id",),
                )
                return OperationReservationSetup((), (refusal,), (event,), (), refusal, None)
            limits = (*limits, *ceilings)
        if not limits or provider_name is None or model is None:
            return OperationReservationSetup((), (), (), (), None, None)

        reservations: list[BudgetStepReservation] = []
        reservation_ids: set[str] = set()
        results: list[BudgetReservationResult] = []
        events: list[Event] = []
        releases: list[BudgetReconciliation] = []
        expected_billing_identity = copy_billing_identity(billing_identity)
        profile_settlement_payload = copy_durable_json_object(
            settlement_event_payload or {},
            "settlement_event_payload",
        )
        if session_instance_id is not None:
            if type(session_instance_id) is not str or not session_instance_id:
                raise ValueError("Budget reservation requires an exact session incarnation.")
            existing_instance = profile_settlement_payload.get("session_instance_id")
            if existing_instance not in {None, session_instance_id}:
                raise ValueError("Settlement payload conflicts with its session incarnation.")
            profile_settlement_payload["session_instance_id"] = session_instance_id
        if execution_profile_fingerprint is not None:
            existing_fingerprint = profile_settlement_payload.get("execution_profile_fingerprint")
            if existing_fingerprint not in {None, execution_profile_fingerprint}:
                raise ValueError("Settlement event payload conflicts with its execution profile.")
            profile_settlement_payload["execution_profile_fingerprint"] = (
                execution_profile_fingerprint
            )
        if binding is not None:
            profile_settlement_payload.update(
                {
                    "budget_binding_id": binding.binding_id,
                    "budget_binding_authority_sha256": binding.authority_digest,
                    "budget_root_id": binding.root_budget_id,
                }
            )
        expected_settlement_event_payload = _interaction_bound_settlement_event_payload(
            self._event_writer,
            session_id=session_id,
            agent_name=agent_name,
            environment_name=environment_name,
            payload=profile_settlement_payload,
        )
        identity_guard = reservation_identity_guard or self.reservation_identity_guard()
        if reservation_event_factory is None:

            def event_factory(result: BudgetReservationResult) -> Event:
                return Event(
                    type=(
                        EventType.BUDGET_RESERVED
                        if result.accepted
                        else EventType.BUDGET_RESERVATION_FAILED
                    ),
                    session_id=session_id,
                    agent_name=agent_name,
                    payload=budget_reservation_payload(result),
                )
        else:
            event_factory = reservation_event_factory
        if binding is not None:
            # Bound dispatches must cross the ledger as one transaction.  The
            # individual reserve() loop below remains for legacy/unbound
            # operations, whose compatibility semantics are intentionally
            # unchanged.
            from cayu.budgets._batch import BudgetBatchMember

            authorities: list[
                tuple[_EffectiveBudgetLimit, _PublishableBudgetReservationAuthority]
            ] = []
            # The book each reservation is priced with, by reservation id, when it isn't
            # its limit's own.
            batch_pricing: dict[str, PriceBook | None] = {}
            for limit in limits:
                expected_limit = _copy_effective_budget_limit(limit)
                effective_at = self._clock()
                requested, reservation_pricing = self._reservation_amount(
                    expected_limit,
                    provider_name=provider_name,
                    model=model,
                    effective_at=effective_at,
                    billing_identity=expected_billing_identity,
                    admitted_pricing=admitted_pricing,
                    seen=seen_prices,
                    may_repeat_requests=may_repeat_requests,
                    reports_request_charge=reports_request_charge,
                    allowance=reserved_allowance
                    or _with_web_searches(expected_limit, web_search_calls),
                )
                authority = _new_publishable_budget_reservation_authority(
                    self._event_writer,
                    limit=expected_limit,
                    model_attempt_identity=model_attempt_identity,
                    session_id=session_id,
                    agent_name=agent_name,
                    environment_name=environment_name,
                    provider_name=provider_name,
                    model=model,
                    settlement_event_payload=expected_settlement_event_payload,
                    billing_identity=expected_billing_identity,
                    reserved_amount=requested,
                    fallback_settled_at=effective_at,
                    reservation_ttl_seconds=self.reservation_ttl_seconds,
                    binding=binding,
                )
                authorities.append((expected_limit, authority))
                batch_pricing[authority.reservation_id] = reservation_pricing
            members = tuple(
                BudgetBatchMember(limit, authority.record) for limit, authority in authorities
            )
            batch = await self._pending_charges.reserve_batch(
                members,
                partial(
                    self._budget_ledger.reserve_batch,
                    members=members,
                    binding_id=binding.binding_id,
                    binding_authority_digest=binding.authority_digest,
                    binding_allowance=binding.allowance,
                    binding_consumption_id=model_attempt_identity.model_attempt_id,
                ),
            )
            if batch.failure is not None:
                failure = batch.failure
                event = event_factory(failure)
                if type(event) is not Event or event.type != EventType.BUDGET_RESERVATION_FAILED:
                    raise ValueError("Reservation event factory returned an invalid batch failure.")
                event = _event_with_budget_authority(
                    event,
                    execution_identity=model_attempt_identity,
                    execution_profile_fingerprint=execution_profile_fingerprint,
                    additional_fields=("budget_limit_id", "session_id"),
                )
                return OperationReservationSetup((), (failure,), (event,), (), failure, None)
            if len(batch.records) != len(authorities):
                raise RuntimeError("Budget ledger returned an incomplete atomic reservation batch.")
            batch_reservations = [
                BudgetStepReservation(
                    limit=limit,
                    record=record,
                    request_billing_identity=copy_billing_identity(expected_billing_identity),
                    pricing=batch_pricing[authority.reservation_id],
                    registered_provider=registered_provider,
                )
                for (limit, authority), record in zip(authorities, batch.records, strict=True)
            ]
            reservations.extend(batch_reservations)
            try:
                for index, ((limit, authority), reservation) in enumerate(
                    zip(authorities, batch_reservations, strict=True)
                ):
                    record = reservation.record
                    if (
                        record
                        != authority.record.model_copy(
                            update={
                                "created_at": record.created_at,
                                "updated_at": record.updated_at,
                            },
                            deep=True,
                        )
                        or record.status != "active"
                    ):
                        raise RuntimeError("Budget ledger changed atomic reservation identity.")
                    maximum = (
                        batch.maximums[index]
                        if index < len(batch.maximums)
                        else limit.max_estimated_cost
                    )
                    result = _reservation_result(
                        limit=(
                            limit
                            if limit.managed_amount is None
                            else _with_managed_amount(limit, limit.managed_amount, maximum)
                        ),
                        model_attempt_identity=model_attempt_identity,
                        accepted=True,
                        requested=record.reserved_amount,
                        actual=(
                            batch.projected_usage[index]
                            if index < len(batch.projected_usage)
                            else record.reserved_amount
                        ),
                        message="Budget reservation accepted atomically.",
                        record=record,
                    )
                    event = event_factory(result)
                    expected_payload = budget_reservation_payload(result)
                    if type(event) is not Event or event.type != EventType.BUDGET_RESERVED:
                        raise ValueError(
                            "Reservation event factory returned an invalid batch event."
                        )
                    if any(event.payload.get(k) != v for k, v in expected_payload.items()):
                        raise ValueError(
                            "Reservation event factory changed atomic budget evidence."
                        )
                    event = _event_with_budget_authority(
                        event,
                        execution_identity=model_attempt_identity,
                        execution_profile_fingerprint=execution_profile_fingerprint,
                        additional_fields=("budget_limit_id", "reservation_id", "session_id"),
                    )
                    await identity_guard.claim(
                        record.reservation_id,
                        publication_session_id=event.session_id,
                        publication_id=event.id,
                    )
                    results.append(result)
                    events.append(event)
            except BaseException as exc:
                cleanup_errors: list[BaseException] = []
                try:
                    async for reconciliation in self.release_operation_reservations(
                        reservations,
                        reason=rejection_release_reason,
                    ):
                        releases.append(reconciliation)
                except BaseException as release_error:
                    cleanup_errors.append(release_error)
                    exc.add_note(f"atomic reservation cleanup failed: {release_error!r}")
                if cleanup_errors and not isinstance(exc, asyncio.CancelledError):
                    exc = BaseExceptionGroup(
                        "Atomic reservation setup and cleanup failed",
                        [exc, *cleanup_errors],
                    )
                return OperationReservationSetup(
                    # Successful releases are removed from this mutable list;
                    # any remaining entries retain an explicit cleanup owner.
                    reservations=tuple(reservations),
                    results=tuple(results),
                    events=tuple(events),
                    releases=tuple(releases),
                    failure=None,
                    error=exc,
                )
            reservations = batch_reservations
            try:
                await self.recover_pending_budget_settlements()
            except BaseException as recovery_error:
                cleanup_errors: list[BaseException] = []
                remaining = list(batch_reservations)
                try:
                    async for _ in self.release_operation_reservations(
                        remaining,
                        reason="budget settlement recovery failed before dispatch",
                    ):
                        pass
                except BaseException as cleanup_error:
                    cleanup_errors.append(cleanup_error)
                if cleanup_errors and not isinstance(recovery_error, asyncio.CancelledError):
                    recovery_error = BaseExceptionGroup(
                        "Budget settlement recovery and cleanup failed",
                        [recovery_error, *cleanup_errors],
                    )
                return OperationReservationSetup(
                    reservations=tuple(remaining),
                    results=tuple(results),
                    events=tuple(events),
                    releases=(),
                    failure=None,
                    error=recovery_error,
                )
            return OperationReservationSetup(
                tuple(reservations), tuple(results), tuple(events), (), None, None
            )
        for limit in limits:
            try:
                expected_limit = _copy_effective_budget_limit(limit)
                ledger_limit = _copy_effective_budget_limit(limit)
                ledger_model_attempt_identity = copy_model_attempt_identity(model_attempt_identity)
                ledger_settlement_event_payload = copy_durable_json_object(
                    expected_settlement_event_payload,
                    "settlement_event_payload",
                )
                reservation_effective_at = self._clock()
                expected_requested_amount, reservation_pricing = self._reservation_amount(
                    expected_limit,
                    provider_name=provider_name,
                    model=model,
                    effective_at=reservation_effective_at,
                    billing_identity=expected_billing_identity,
                    admitted_pricing=admitted_pricing,
                    seen=seen_prices,
                    may_repeat_requests=may_repeat_requests,
                    reports_request_charge=reports_request_charge,
                    allowance=reserved_allowance
                    or _with_web_searches(expected_limit, web_search_calls),
                )
                authority = _new_publishable_budget_reservation_authority(
                    self._event_writer,
                    limit=expected_limit,
                    model_attempt_identity=model_attempt_identity,
                    session_id=session_id,
                    agent_name=agent_name,
                    environment_name=environment_name,
                    provider_name=provider_name,
                    model=model,
                    settlement_event_payload=expected_settlement_event_payload,
                    billing_identity=expected_billing_identity,
                    reserved_amount=expected_requested_amount,
                    fallback_settled_at=reservation_effective_at,
                    reservation_ttl_seconds=self.reservation_ttl_seconds,
                    binding=binding,
                )
                ledger_billing_identity = copy_billing_identity(authority.record.billing_identity)
                try:
                    plain = (
                        allowance is None
                        and web_search_calls == 0
                        and expected_billing_identity is None
                        and ledger_billing_identity is None
                        and reservation_pricing is None
                    )
                    result = await self._pending_charges.reserve(
                        expected_limit,
                        partial(
                            self._budget_ledger.reserve,
                            reservation_id=authority.reservation_id,
                            limit=ledger_limit,
                            session_id=session_id,
                            agent_name=agent_name,
                            provider_name=provider_name,
                            model=model,
                            model_attempt_identity=ledger_model_attempt_identity,
                            environment_name=environment_name,
                            settlement_event_payload=ledger_settlement_event_payload,
                            settlement_fallback=authority.record.settlement_fallback,
                            effective_at=reservation_effective_at,
                            **(
                                {}
                                if plain
                                else {
                                    "requested_amount": expected_requested_amount,
                                    "billing_identity": ledger_billing_identity,
                                }
                            ),
                        ),
                        renew=partial(self.renew_reservations, reservations),
                    )
                finally:
                    _validate_ledger_limit_unchanged(
                        ledger_limit,
                        expected=expected_limit,
                    )
                result = _validate_ledger_reservation_result(
                    result,
                    expected_reservation_id=authority.reservation_id,
                    limit=expected_limit,
                    model_attempt_identity=model_attempt_identity,
                    session_id=session_id,
                    agent_name=agent_name,
                    provider_name=provider_name,
                    model=model,
                    environment_name=environment_name,
                    settlement_event_payload=expected_settlement_event_payload,
                    settlement_fallback=authority.record.settlement_fallback,
                    billing_identity=authority.record.billing_identity,
                    expected_requested_amount=expected_requested_amount,
                )
                reservation: BudgetStepReservation | None = None
                if result.accepted:
                    accepted_record = result.record
                    if accepted_record is None:  # pragma: no cover - validated above
                        raise RuntimeError(accepted_record_error)
                    if accepted_record.reservation_id in reservation_ids:
                        raise RuntimeError("Budget ledger reused a reservation identity.")
                    reservation = BudgetStepReservation(
                        limit=expected_limit,
                        record=accepted_record,
                        request_billing_identity=copy_billing_identity(expected_billing_identity),
                        pricing=reservation_pricing,
                        registered_provider=registered_provider,
                    )
                    # An accepted, validated record must remain reachable by
                    # caller-owned cleanup even if custom event construction or
                    # authority attestation fails before publication.
                    reservations.append(reservation)
                reservation_event = event_factory(result)
                if type(reservation_event) is not Event:
                    raise TypeError("Reservation event factory must return an Event.")
                expected_event_type = (
                    EventType.BUDGET_RESERVED
                    if result.accepted
                    else EventType.BUDGET_RESERVATION_FAILED
                )
                if (
                    reservation_event.type != expected_event_type
                    or reservation_event.session_id != session_id
                ):
                    raise ValueError(
                        "Reservation event factory returned an event for a different result."
                    )
                expected_payload = budget_reservation_payload(result)
                if any(
                    key not in reservation_event.payload or reservation_event.payload[key] != value
                    for key, value in expected_payload.items()
                ):
                    raise ValueError(
                        "Reservation event factory changed runtime-owned budget evidence."
                    )
                reservation_event = _event_with_budget_authority(
                    reservation_event,
                    execution_identity=model_attempt_identity,
                    execution_profile_fingerprint=execution_profile_fingerprint,
                    additional_fields=(
                        "budget_limit_id",
                        "reservation_id",
                        "session_id",
                    ),
                )
                if not result.accepted:
                    results.append(result)
                    events.append(reservation_event)
                    await self.recover_pending_budget_settlements()
                    async for reconciliation in self.release_operation_reservations(
                        reservations,
                        reason=rejection_release_reason,
                    ):
                        releases.append(reconciliation)
                    return OperationReservationSetup(
                        reservations=(),
                        results=tuple(results),
                        events=tuple(events),
                        releases=tuple(releases),
                        failure=result,
                        error=None,
                    )
                assert reservation is not None
                try:
                    await identity_guard.claim(
                        accepted_record.reservation_id,
                        publication_session_id=reservation_event.session_id,
                        publication_id=reservation_event.id,
                    )
                except (BudgetReservationIdentityConflict, SessionRunFenced):
                    _remove_reservation(reservations, reservation)
                    raise
                reservation_ids.add(accepted_record.reservation_id)
                results.append(result)
                events.append(reservation_event)
                await self.recover_pending_budget_settlements()
            except BaseException as exc:
                return OperationReservationSetup(
                    reservations=tuple(reservations),
                    results=tuple(results),
                    events=tuple(events),
                    releases=tuple(releases),
                    failure=(results[-1] if results and not results[-1].accepted else None),
                    error=exc,
                )
        return OperationReservationSetup(
            reservations=tuple(reservations),
            results=tuple(results),
            events=tuple(events),
            releases=(),
            failure=None,
            error=None,
        )

    async def reconcile_operation_reservations(
        self,
        reservations: list[BudgetStepReservation],
        *,
        model_completed_events: list[Event],
        completed_reason: str,
        missing_usage_reason: str,
    ) -> AsyncIterator[BudgetReconciliation]:
        for reservation in list(reservations):
            reconciliation = await self._reconcile_operation_reservation(
                reservation,
                model_completed_events=model_completed_events,
                completed_reason=completed_reason,
                missing_usage_reason=missing_usage_reason,
            )
            _remove_reservation(reservations, reservation)
            yield reconciliation

    async def _reconcile_operation_reservation(
        self,
        reservation: BudgetStepReservation,
        *,
        model_completed_events: list[Event],
        completed_reason: str,
        missing_usage_reason: str,
    ) -> BudgetReconciliation:
        await self.keep_pending_charges((reservation,), model_completed_events)
        priced_actuals = []
        missing: RequestChargeMissing | None = None
        actual_amount = Decimal("0")
        try:
            for event in model_completed_events:
                try:
                    priced = budget_actual_cost_for_event(
                        limit=reservation.limit, event=event, pricing=reservation.pricing
                    )
                except RequestChargeMissing as exc:
                    # Only this call counts in full; the others have their own charge.
                    missing = exc
                    actual_amount += reservation.record.reserved_amount
                else:
                    priced_actuals.append(priced)
                    actual_amount += priced.amount
            if not model_completed_events:
                raise ValueError("Operation completed without model usage.")
            reason = (
                _settled_reason(completed_reason, reservation.limit)
                if missing is None
                else f"{completed_reason}; {missing}"
            )
        except ValueError:
            priced_actuals = []
            actual_amount = reservation.record.reserved_amount
            reason = missing_usage_reason
        completed_billing_identity = _single_completion_billing_identity(model_completed_events)
        if len(model_completed_events) == 1 and len(priced_actuals) == 1:
            completed_billing_identity = (
                priced_actuals[0].billing_identity or completed_billing_identity
            )
        if reservation.record.billing_identity is None:
            # A context-free price may reserve before the provider's optional
            # billing hook runs. Completion cannot introduce an identity that
            # was absent from the request-time reservation.
            completed_billing_identity = None
        occurred_at = (
            model_completed_events[-1].timestamp if model_completed_events else self._clock()
        )
        settlement_kind: Literal["completed", "conservative"] = (
            "completed" if priced_actuals and missing is None else "conservative"
        )
        pricing = (
            priced_actuals[0].pricing if len(priced_actuals) == 1 and missing is None else None
        )
        expected = budget_reconciliation_preview(
            _accounting_reservation_record(reservation),
            actual_amount=actual_amount,
            settlement_kind=settlement_kind,
            reason=reason,
            occurred_at=occurred_at,
            billing_identity=completed_billing_identity,
            pricing=pricing,
        )
        reconciliation = await self._commit_expected_reconciliation(
            reservation,
            expected,
        )
        return reconciliation

    async def reconcile_uncertain_operation_reservations(
        self,
        reservations: list[BudgetStepReservation],
        *,
        reason: str,
    ) -> AsyncIterator[BudgetReconciliation]:
        for reservation in list(reservations):
            expected = budget_reconciliation_preview(
                reservation.record,
                actual_amount=reservation.record.reserved_amount,
                settlement_kind="conservative",
                reason=reason,
                occurred_at=self._clock(),
            )
            reconciliation = await self._commit_expected_reconciliation(
                reservation,
                expected,
            )
            _remove_reservation(reservations, reservation)
            yield reconciliation

    async def release_operation_reservations(
        self,
        reservations: list[BudgetStepReservation],
        *,
        reason: str,
    ) -> AsyncIterator[BudgetReconciliation]:
        for reservation in list(reservations):
            expected = budget_release_preview(
                reservation.record,
                reason=reason,
                occurred_at=self._clock(),
            )
            reconciliation = await self._commit_expected_release(
                reservation,
                expected,
            )
            _remove_reservation(reservations, reservation)
            yield reconciliation

    async def release_reservations(
        self,
        reservations: list[BudgetStepReservation],
        *,
        session: Session,
        agent_name: str,
        environment_name: str | None,
        reason: str,
    ) -> AsyncIterator[Event]:
        for reservation in list(reservations):
            expected = budget_release_preview(
                reservation.record,
                reason=reason,
                occurred_at=self._clock(),
            )
            reconciliation = await self._commit_expected_release(
                reservation,
                expected,
            )
            settlement = await self._load_committed_settlement(reconciliation)
            if (
                settlement.session_id != session.id
                or settlement.agent_name != agent_name
                or settlement.environment_name != environment_name
            ):
                raise RuntimeError("Budget release audit context conflicts with its reservation.")
            event = await self.publish_budget_settlement(settlement)
            _remove_reservation(reservations, reservation)
            yield event


class RunLimitGate:
    """Retain one run's limit inputs and incremental usage watermark."""

    def __init__(
        self,
        controller: RunLimitController,
        *,
        session: Session,
        agent_name: str,
        environment_name: str | None,
        limits: RunLimits,
        budget_limits: tuple[BudgetLimit, ...],
        run_started_at: float,
        run_baseline: SessionUsageSummary | None,
        budget_baseline_events: list[Event],
        budget_notify_events: list[Event],
        run_budget_authorities: Mapping[str, RunBudgetAccountingAuthority] | None = None,
        pricing_provider_name: str | None = None,
        execution_profile_fingerprint: str | None = None,
        reserve_finish_time: bool = False,
    ) -> None:
        self._controller = controller
        self._session = session
        self._agent_name = agent_name
        self._environment_name = environment_name
        self._limits = limits
        self._budget_limits = budget_limits
        self._run_started_at = run_started_at
        self._run_baseline = run_baseline
        self._budget_baseline_events = budget_baseline_events
        self._run_budget_authorities = run_budget_authorities
        self._budget_notify_events = budget_notify_events
        self._pricing_provider_name = pricing_provider_name
        self._pricing_model: str | None = None
        self._execution_profile_fingerprint = execution_profile_fingerprint
        self._usage_tracker = controller.usage_tracker(session.id)
        #: The books the last budget check admitted reserving limits at (``BudgetEvaluation``).
        self.admitted_pricing: Mapping[str, PriceBook] = {}
        #: What the last budget check observed spent under each spending ceiling.
        self.observed_ceiling_spend: _ObservedCeilingSpend = {}
        # A run that finishes with a structured answer stops ordinary tool calls
        # finish_reserve_seconds before max_elapsed_seconds, so the finishing
        # model step keeps that time.
        self._tool_reserve_seconds = (
            limits.finish_reserve_seconds
            if reserve_finish_time and limits.on_limit == "finish"
            else 0
        )

    def defers_policy_price(
        self, limits: Iterable[BudgetLimit], *, provider_name: str, model: str
    ) -> bool:
        """Whether the Gateways' prices these limits take price ``model`` only in a pricing
        context (``PolicyPrices.defers``)."""

        prices = self._controller._policy_prices
        return prices is not None and prices.defers(
            map(_effective_budget_limit_id, limits), provider_name=provider_name, model=model
        )

    def set_pricing_target(self, *, pricing_provider_name: str, model: str) -> None:
        """Keep shared loop and tool checks on the selected model target."""

        pricing_provider_name = require_clean_nonblank(
            pricing_provider_name, "pricing_provider_name"
        )
        model = require_clean_nonblank(model, "model")
        self._pricing_provider_name = pricing_provider_name
        self._pricing_model = model

    def _elapsed_seconds(self) -> float:
        return self._controller.elapsed_seconds(
            session=self._session, limits=self._limits, started_at=self._run_started_at
        )

    def elapsed_seconds_left(self) -> float | None:
        """Seconds left before ``max_elapsed_seconds``, or ``None`` without that limit."""

        maximum = self._limits.max_elapsed_seconds
        if maximum is None:
            return None
        return maximum - self._elapsed_seconds()

    def _deadline_seconds_left(self) -> float | None:
        # The execution deadline cancels the whole run at its expiry. Only a
        # finishing reserve needs ordinary tool calls to stop before it.
        if not self._tool_reserve_seconds:
            return None
        return current_execution_deadline().remaining_seconds()

    def tool_seconds_left(self) -> float | None:
        """Seconds an ordinary tool call may still run before the run's time limit stops it.

        That is the time left before ``max_elapsed_seconds`` or, with a finishing
        reserve, before the earlier of that limit and the execution deadline,
        less the reserve.
        """

        bounds = [
            bound
            for bound in (self.elapsed_seconds_left(), self._deadline_seconds_left())
            if bound is not None
        ]
        return min(bounds) - self._tool_reserve_seconds if bounds else None

    def elapsed_limit_decision(self) -> StopDecision:
        """The stop for work cut off in flight when ``max_elapsed_seconds`` passed."""

        maximum = self._limits.max_elapsed_seconds
        if maximum is None:
            raise RuntimeError("An elapsed-time stop requires max_elapsed_seconds.")
        # The cut fires at the limit; whole-second rounding must not report less.
        actual = max(int(self._elapsed_seconds()), maximum)
        return StopDecision(
            limit=StopLimit.ELAPSED_SECONDS,
            maximum=maximum,
            actual=actual,
            message=f"Run limit reached: elapsed_seconds {actual} >= {maximum}.",
        )

    def model_step_finish_decision(
        self, *, step: int, max_steps: int | None, proposed: StopDecision | None
    ) -> StopDecision | None:
        """The last allowed step wins, then a run or budget limit, then the deadline."""
        if max_steps is not None and step >= max_steps:
            return StopDecision(
                limit=StopLimit.MODEL_STEPS,
                maximum=max_steps,
                actual=step,
                message="Finishing in the final allowed model step.",
            )
        return proposed or self._deadline_finish_decision(
            current_execution_deadline().remaining_seconds()
        )

    def _deadline_finish_decision(self, remaining: float | None) -> StopDecision | None:
        reserve = self._limits.finish_reserve_seconds
        if remaining is None or remaining > reserve:
            return None
        return StopDecision(
            limit=StopLimit.EXECUTION_DEADLINE,
            maximum=reserve,
            actual=Decimal(str(remaining)),
            message="Finishing within the remaining execution deadline.",
        )

    def tool_cutoff_decision(self) -> StopDecision | None:
        """The finishing stop for tool dispatch once only the finishing reserve is left.

        ``None`` unless the run reserves time for a finishing step and no time
        before that reserve is left. Without a reserve, the hard elapsed-time
        check stops tool dispatch instead.
        """

        reserve = self._tool_reserve_seconds
        if not reserve:
            return None
        maximum = self._limits.max_elapsed_seconds
        elapsed_left = self.elapsed_seconds_left()
        deadline_left = self._deadline_seconds_left()
        if (
            maximum is not None
            and elapsed_left is not None
            and elapsed_left <= reserve
            and (deadline_left is None or elapsed_left <= deadline_left)
        ):
            return StopDecision(
                limit=StopLimit.ELAPSED_SECONDS,
                maximum=maximum,
                actual=int(self._elapsed_seconds()),
                message="Finishing before the elapsed-time limit.",
            )
        return self._deadline_finish_decision(deadline_left)

    async def evaluate_limits(
        self,
        *,
        pending_tool_calls: int = 0,
        billing_identity_state: BillingIdentityState = UNRESOLVED_BILLING_IDENTITY,
        pricing_provider_name: str | None = None,
        model: str | None = None,
        additional_usage_events: list[Event] | None = None,
        budget_limits: tuple[BudgetLimit, ...] | None = None,
        execution_identity: ModelStepIdentity | ModelAttemptIdentity | None = None,
    ) -> LimitEvaluation:
        return await self._controller.evaluate_request_limits(
            session=self._session,
            agent_name=self._agent_name,
            environment_name=self._environment_name,
            limits=self._limits,
            budget_limits=self._budget_limits if budget_limits is None else budget_limits,
            run_started_at=self._run_started_at,
            run_baseline=self._run_baseline,
            budget_baseline_events=self._budget_baseline_events,
            run_budget_authorities=self._run_budget_authorities,
            pending_tool_calls=pending_tool_calls,
            budget_notify_events=self._budget_notify_events,
            usage_tracker=self._usage_tracker,
            billing_identity_state=billing_identity_state,
            pricing_provider_name=pricing_provider_name or self._pricing_provider_name,
            model=model or self._pricing_model,
            additional_usage_events=additional_usage_events,
            execution_identity=execution_identity,
            execution_profile_fingerprint=self._execution_profile_fingerprint,
        )

    async def evaluate_budget(
        self,
        budget_policy: BudgetPolicy | None,
        *,
        billing_identity_state: BillingIdentityState = UNRESOLVED_BILLING_IDENTITY,
        pricing_provider_name: str | None = None,
        model: str | None = None,
        additional_usage_events: list[Event] | None = None,
        execution_identity: ModelStepIdentity | ModelAttemptIdentity | None = None,
    ) -> BudgetEvaluation:
        evaluation = await self._controller.evaluate_policy_budgets(
            session=self._session,
            agent_name=self._agent_name,
            environment_name=self._environment_name,
            budget_policy=budget_policy,
            usage_tracker=self._usage_tracker,
            billing_identity_state=billing_identity_state,
            pricing_provider_name=pricing_provider_name or self._pricing_provider_name,
            model=model or self._pricing_model,
            additional_usage_events=additional_usage_events,
            execution_identity=execution_identity,
            execution_profile_fingerprint=self._execution_profile_fingerprint,
        )
        # The next reservation of this run prices at what this check admitted.
        self.admitted_pricing = evaluation.admitted_pricing
        self.observed_ceiling_spend = evaluation.observed_ceiling_spend
        return evaluation

    async def evaluate_budget_within_elapsed_limit(
        self,
        budget_policy: BudgetPolicy | None,
        *,
        execution_identity: ModelStepIdentity | ModelAttemptIdentity | None,
        pending_tool_calls: int,
    ) -> tuple[BudgetEvaluation, LimitEvaluation | None]:
        """``evaluate_budget``, bounded by ``max_elapsed_seconds`` as a model call is.

        A served limit's check may wait for a Gateway's catalog. When the limit passes
        during it, the check is dropped and returned beside it is the run limits'
        evaluation that stops the run at its elapsed limit. The timer fires at the limit,
        and that evaluation reads the application's clock in whole seconds, so a stop it
        doesn't see yet is ``elapsed_limit_decision()``.
        """

        from cayu.runtime._elapsed_limit import ElapsedLimitExpired, elapsed_limit_call

        try:
            evaluation = await elapsed_limit_call(
                self.evaluate_budget(budget_policy, execution_identity=execution_identity),
                self.elapsed_seconds_left,
            )
        except ElapsedLimitExpired:
            stop = await self.evaluate_limits(
                pending_tool_calls=pending_tool_calls, execution_identity=execution_identity
            )
            if stop.decision is None:
                stop = replace(stop, decision=self.elapsed_limit_decision(), cost_summary=None)
            return BudgetEvaluation(check=None), stop
        return evaluation, None

    def has_run_limits(self) -> bool:
        """Return whether provider dispatches need per-call run-limit admission."""

        return has_run_limits(self._limits)


def _latest_model_event_identity(events: list[Event]) -> tuple[str | None, str | None]:
    for event in reversed(events):
        if event.type not in {EventType.MODEL_COMPLETED, EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED}:
            continue
        provider_name = event.payload.get("provider_name")
        model = event.payload.get("model") or event.payload.get("requested_model")
        return (
            provider_name if type(provider_name) is str else None,
            model if type(model) is str else None,
        )
    return None, None


def _single_completion_billing_identity(events: list[Event]) -> BillingIdentity | None:
    if len(events) != 1:
        return None
    raw_identity = events[0].payload.get("billing_identity")
    return BillingIdentity.model_validate(raw_identity) if type(raw_identity) is dict else None


def _remove_reservation(
    reservations: list[BudgetStepReservation],
    settled: BudgetStepReservation,
) -> None:
    reservation_id = settled.record.reservation_id
    reservations[:] = [
        reservation
        for reservation in reservations
        if reservation.record.reservation_id != reservation_id
    ]


def budget_limit_reached_payload(check: BudgetCheck) -> dict[str, object]:
    if type(check) is not BudgetCheck:
        raise TypeError("check must be a BudgetCheck.")
    return budget_check_payload(check)


def _budget_limit_reached_payload_matches(
    payload: dict[str, object],
    *,
    check: BudgetCheck,
) -> bool:
    if not isinstance(payload, dict):
        return False
    if type(check) is not BudgetCheck:
        raise TypeError("check must be a BudgetCheck.")
    return payload.get("budget_limit_id") == check.budget_limit_id


def _budget_notify_already_emitted_in_invocation(
    events: list[Event],
    *,
    check: BudgetCheck,
) -> bool:
    if type(check) is not BudgetCheck:
        raise TypeError("check must be a BudgetCheck.")
    return any(
        event.type == EventType.BUDGET_LIMIT_REACHED
        and _budget_limit_reached_payload_matches(event.payload, check=check)
        for event in events
    )


def _budget_actual_cost(
    limit: BudgetLimit,
    cost_summary: SessionCostTotals,
    cost_baseline: SessionCostTotals | None,
) -> Decimal:
    if limit.scope == "run" and cost_baseline is not None:
        return max(cost_summary.total_cost - cost_baseline.total_cost, Decimal("0"))
    return cost_summary.total_cost


def _first_budget_limit_outcome(
    *,
    session: Session,
    limit: BudgetLimit,
    cost_summary: SessionCostTotals,
    cost_baseline: SessionCostTotals | None,
    effective_at: datetime,
    billing_identity_state: BillingIdentityState = UNRESOLVED_BILLING_IDENTITY,
    pricing_provider_name: str | None = None,
    model: str | None = None,
) -> _BudgetLimitOutcome | None:
    if type(session) is not Session:
        raise TypeError("session must be a Session instance.")
    if type(limit) is not _EffectiveBudgetLimit:
        raise TypeError("limit must be a BudgetLimit instance.")
    if type(cost_summary) not in {SessionCostTotals, SessionCostSummary}:
        raise TypeError("cost_summary must be SessionCostTotals.")
    if cost_baseline is not None and type(cost_baseline) not in {
        SessionCostTotals,
        SessionCostSummary,
    }:
        raise TypeError("cost_baseline must be SessionCostTotals.")

    actual_cost = _budget_actual_cost(limit, cost_summary, cost_baseline)
    unpriced = _unpriced_cost(
        cost_summary,
        since=cost_baseline if limit.scope == "run" else None,
        reserved=limit.reservation is not None,
    )
    if unpriced.any_unpriced() and not limit.allow_unpriced:
        decision = StopDecision(
            limit=StopLimit.ESTIMATED_COST,
            maximum=limit.max_estimated_cost,
            actual=actual_cost,
            message=f"Estimated cost budget cannot be verified because {unpriced.reasons()}.",
        )
        return _BudgetLimitOutcome(
            decision=decision,
            check=_budget_check_from_stop_decision(
                limit=limit,
                decision=decision,
                cost_summary=cost_summary,
                unpriced=unpriced,
            ),
        )
    preflight_error = _budget_limit_preflight_error(
        session=session,
        limit=limit,
        effective_at=effective_at,
        billing_identity_state=billing_identity_state,
        pricing_provider_name=pricing_provider_name,
        model=model,
    )
    if preflight_error is not None:
        decision = StopDecision(
            limit=StopLimit.ESTIMATED_COST,
            maximum=limit.max_estimated_cost,
            actual=actual_cost,
            message=preflight_error,
        )
        return _BudgetLimitOutcome(
            decision=decision,
            check=_budget_check_from_stop_decision(
                limit=limit,
                decision=decision,
                cost_summary=cost_summary,
                unpriced=unpriced,
            ),
        )
    if actual_cost >= limit.max_estimated_cost:
        decision = StopDecision(
            limit=StopLimit.ESTIMATED_COST,
            maximum=limit.max_estimated_cost,
            actual=actual_cost,
            message=(
                "Estimated cost budget reached: "
                f"{actual_cost} >= {limit.max_estimated_cost} {limit.currency}."
            ),
        )
        return _BudgetLimitOutcome(
            decision=decision,
            check=_budget_check_from_stop_decision(
                limit=limit,
                decision=decision,
                cost_summary=cost_summary,
                unpriced=unpriced,
            ),
        )
    return None


def _budget_check_from_stop_decision(
    *,
    limit: _EffectiveBudgetLimit,
    decision: StopDecision,
    cost_summary: SessionCostTotals,
    unpriced: _UnpricedCost,
) -> BudgetCheck:
    if decision.limit != StopLimit.ESTIMATED_COST:
        raise ValueError("Budget checks can only be created for estimated-cost decisions.")
    if type(decision.actual) is not Decimal:
        raise TypeError("Estimated-cost decisions must use Decimal actual values.")
    return BudgetCheck(
        budget_limit_id=limit.budget_limit_id,
        scope=limit.scope,
        key=limit.key,
        window=limit.window,
        currency=limit.currency,
        maximum=limit.max_estimated_cost,
        actual=decision.actual,
        action=limit.action,
        model_steps=cost_summary.model_steps,
        unpriced_model_steps=unpriced.model_steps,
        unpriced_auxiliary_attempts=unpriced.auxiliary_attempts,
        limit_reached=True,
        message=decision.message,
        cost_summary=cost_summary,
    )


def _budget_limit_preflight_error(
    *,
    session: Session,
    limit: BudgetLimit,
    effective_at: datetime,
    billing_identity_state: BillingIdentityState = UNRESOLVED_BILLING_IDENTITY,
    pricing_provider_name: str | None = None,
    model: str | None = None,
) -> str | None:
    effective_provider_name = pricing_provider_name or session.provider_name
    effective_model = require_clean_nonblank(model or session.model, "model")
    if not isinstance(billing_identity_state, ResolvedBillingIdentity):
        if limit.allow_unpriced:
            return None
        price = budget_price(
            limit,
            provider_name=effective_provider_name,
            model=effective_model,
            effective_at=effective_at,
        )
        if price is None:
            # Contextual rates cannot be selected until the provider resolves
            # request pricing dimensions. Recheck immediately before dispatch.
            deferred = budget_check_from_events(
                limit=limit,
                events=[],
                provider_name=effective_provider_name,
                model=effective_model,
                effective_at=effective_at,
            )
            if not deferred.limit_reached:
                return None
            return (
                "Estimated cost budget cannot be verified because "
                f"{effective_provider_name}/{effective_model} has no matching pricing."
            )
        if price.currency.upper() != limit.currency.upper():
            return (
                "Estimated cost budget cannot be verified because "
                f"{effective_provider_name}/{effective_model} pricing currency {price.currency} "
                f"does not match requested {limit.currency}."
            )
        if (
            limit.reservation is not None
            and limit.reservation.max_web_search_calls
            and price.web_search_per_thousand is None
        ):
            return (
                "Estimated cost budget cannot be verified because "
                f"{effective_provider_name}/{effective_model} has no hosted web-search price."
            )
        return None
    check = budget_check_from_events(
        limit=limit,
        events=[],
        provider_name=effective_provider_name,
        model=effective_model,
        billing_identity_state=billing_identity_state,
        effective_at=effective_at,
    )
    return check.message if check.limit_reached else None
