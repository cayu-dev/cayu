"""Charge an application's budgets for model or search calls made outside a Cayu provider.

A charge goes through the model-step path: the same limits, the same check of recorded
spend, the same reservations, and a settlement against the limits it was admitted
under. What it adds is a record of its own on the session, because no model step
holds one for it. That record, not this object, says what happened after a crash:

- ``custom.budget_charge.reserved``: the call was admitted and may have been sent. It
  holds the frozen limits that settle it.
- ``model.auxiliary.attempt_settled``: what the call cost.
- ``custom.budget_charge.released``: the call was never sent.

The last two share one event id, so the first outcome recorded is the only one.
"""

from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, StrictBool, field_validator

from cayu._validation import canonical_durable_json_bytes
from cayu._validation import require_durable_clean_nonblank as require_clean_nonblank
from cayu.budgets.base import (
    BudgetLimit,
    BudgetReservation,
    BudgetReservationRecoveryContext,
    _copy_budget_limit_definition,
    budget_reservation_authority_sha256,
    copy_budget_reservation,
    settles_at_reported_charge,
)
from cayu.budgets.pricing import PriceBook, _normalize_provider
from cayu.budgets.usage import CacheUsageMetrics, HostedToolUsageMetrics, UsageMetrics
from cayu.events import Event, EventType, event_with_runtime_payload_authority
from cayu.execution_units import ModelAttemptIdentity
from cayu.sessions.event_queries import EventQuery

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.runtime._run_limits import BudgetStepReservation, RunLimitController
    from cayu.sessions.records import Session

#: How a charge ended: with its reported usage, with its whole allowance because
#: nobody knows its usage, or with nothing because it was never sent.
BudgetChargeOutcome = Literal["settled", "abandoned", "released"]

_CHARGE_KEY = "budget_charge"
_RESERVED = "custom.budget_charge.reserved"
_RELEASED = "custom.budget_charge.released"
# One store read of reserved charges while recovering; the cursor covers the rest.
_PAGE = 100


class BudgetChargeRefused(RuntimeError):
    """A budget limit does not admit the charge. Nothing stays reserved for it."""


class BudgetChargeConflict(RuntimeError):
    """The charge id already names other work, or the charge already ended another way."""


class BudgetCharge(BaseModel):
    """One call outside a Cayu provider, admitted by the application's budgets."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    id: str
    session_id: str
    provider_name: str
    model: str
    allowance: BudgetReservation
    unbounded_web_search: StrictBool = False
    reservation_ids: tuple[str, ...] = ()
    outcome: BudgetChargeOutcome | None = None
    #: The charge existed before this ``reserve`` call, so an earlier attempt may
    #: already have sent the request.
    replayed: StrictBool = False

    @field_validator("id", "session_id", "provider_name", "model")
    @classmethod
    def validate_text(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("allowance")
    @classmethod
    def copy_allowance(cls, value: BudgetReservation) -> BudgetReservation:
        return copy_budget_reservation(value)


class _Record(BaseModel):
    """What ``custom.budget_charge.reserved`` holds."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    id: str
    # Names the ``reserve`` call that recorded the charge, so that of two callers with
    # the same id exactly one knows the charge is its own.
    claim: str
    provider_name: str
    model: str
    allowance: BudgetReservation
    unbounded_web_search: StrictBool
    contexts: tuple[BudgetReservationRecoveryContext, ...] = ()

    def charge(self, session: Session, **changes: Any) -> BudgetCharge:
        return BudgetCharge(
            id=self.id,
            session_id=session.id,
            provider_name=self.provider_name,
            model=self.model,
            allowance=self.allowance,
            unbounded_web_search=self.unbounded_web_search,
            reservation_ids=tuple(context.reservation_id for context in self.contexts),
            **changes,
        )


class BudgetCharges:
    """Reserve, settle and release charges for work an application does itself.

    An application that calls a provider's SDK directly still spends against its
    budgets. Reserve the call's worst case before sending it, then settle it with
    the usage the provider reported::

        charges = BudgetCharges(app)
        charge = await charges.reserve(
            session_id,
            "probe-42",
            provider_name="anthropic",
            model="claude-opus-5-5",
            allowance=BudgetReservation(
                max_input_tokens=20_000, max_output_tokens=2_000, max_web_search_calls=3
            ),
        )
        ...  # send the request, with the same limits
        await charges.settle(session_id, charge.id, usage)

    The charge meets the limits a model step of that session meets: the application's
    ``BudgetPolicy``, a common-root binding, and any cap the host holds on the session.
    As for a model step, a limit with a ``reservation`` holds the charge in the ledger
    and is a hard cap across processes; one without is checked before the call.

    A charge is named by its session and id. Every method can be called again with
    the same arguments, from any process that shares the application's stores.
    """

    def __init__(self, app: CayuApp) -> None:
        self._app = app

    @property
    def _controller(self) -> RunLimitController:
        return self._app._run_limit_controller

    async def reserve(
        self,
        session_id: str,
        charge_id: str,
        *,
        provider_name: str,
        model: str,
        allowance: BudgetReservation,
        unbounded_web_search: bool = False,
    ) -> BudgetCharge:
        """Admit one call that uses at most ``allowance``, or refuse it.

        ``allowance`` comes from limits the request itself sets: its output cap, and
        the search count the provider was told not to pass. Set
        ``unbounded_web_search`` when the provider takes no such bound; only limits
        with ``allow_unpriced=True`` then admit the call.

        Raises ``BudgetChargeRefused`` when a limit was reached, has no room or can't
        price the call. Once it returns, the amount stays held until the charge ends,
        however long that takes and whatever process does it. Called again for a
        charge that exists, it returns it with ``replayed=True``: the earlier attempt
        may have sent the request.
        """

        from cayu.runtime._run_limits import OperationAllowance, OperationAllowanceRefused

        session = await self._session(session_id)
        wanted = _Record(
            id=require_clean_nonblank(charge_id, "charge_id"),
            claim=uuid4().hex,
            provider_name=require_clean_nonblank(provider_name, "provider_name"),
            model=require_clean_nonblank(model, "model"),
            allowance=allowance,
            unbounded_web_search=unbounded_web_search,
        )
        existing = await self._record(session, wanted.id)
        if existing is not None:
            return await self._replayed(session, existing, wanted)
        policy = self._app.budget_policy
        identity = _attempt_identity(session, wanted.id)
        evaluation = await self._controller.evaluate_policy_budgets(
            session=session,
            agent_name=session.agent_name,
            environment_name=session.environment_name,
            budget_policy=policy,
            pricing_provider_name=wanted.provider_name,
            model=wanted.model,
            execution_identity=identity,
        )
        if evaluation.check is not None:
            raise BudgetChargeRefused(evaluation.check.message)
        reservations: list[BudgetStepReservation] = []
        try:
            try:
                setup = await self._controller.reserve_operation_budgets(
                    budget_limits=await self._controller.provider_budget_limits(
                        session=session, agent_name=session.agent_name, budget_policy=policy
                    ),
                    session_id=session.id,
                    session_instance_id=session.instance_id,
                    agent_name=session.agent_name,
                    environment_name=session.environment_name,
                    provider_name=wanted.provider_name,
                    model=wanted.model,
                    model_attempt_identity=identity,
                    allowance=OperationAllowance(wanted.allowance, wanted.unbounded_web_search),
                    admitted_pricing=evaluation.admitted_pricing,
                    observed_ceiling_spend=evaluation.observed_ceiling_spend,
                    rejection_release_reason="budget charge refused",
                    accepted_record_error="Budget charge reservation did not produce a record.",
                )
            except OperationAllowanceRefused as exc:
                raise BudgetChargeRefused(str(exc)) from exc
            reservations = list(setup.reservations)
            for event in setup.events:
                await self._app._event_writer.emit(event)
            if setup.error is not None:
                raise setup.error
            if setup.failure is not None:
                raise BudgetChargeRefused(setup.failure.message)
            mine = wanted.model_copy(
                update={"contexts": tuple(_context(item, wanted) for item in reservations)}
            )
            stored = await self._emit_once(
                session,
                self._event(session, mine.id, _RESERVED, "reserved", mine.model_dump(mode="json")),
            )
            recorded = _Record.model_validate(stored.payload[_CHARGE_KEY])
        except BaseException:
            await self._drop(session, reservations, reason="budget charge was not admitted")
            raise
        if recorded.claim != mine.claim:
            # Another caller recorded this charge first; its reservations stand.
            await self._drop(session, reservations, reason="budget charge already reserved")
            return await self._replayed(session, recorded, wanted)
        await self._hold(session, recorded)
        return recorded.charge(session)

    async def settle(self, session_id: str, charge_id: str, usage: UsageMetrics) -> BudgetCharge:
        """Charge what the provider reported, searches included, and free the rest.

        ``normalize_usage_metrics`` builds ``usage`` from a provider's raw usage.
        """

        if type(usage) is not UsageMetrics:
            raise TypeError("usage must be UsageMetrics.")
        return await self._end(session_id, charge_id, "settled", usage=usage)

    async def abandon(self, session_id: str, charge_id: str, *, reason: str) -> BudgetCharge:
        """Charge the whole allowance for a call that may have run with usage nobody has."""

        return await self._end(session_id, charge_id, "abandoned", reason=reason)

    async def release(self, session_id: str, charge_id: str, *, reason: str) -> BudgetCharge:
        """Charge nothing, for a call that was never sent."""

        return await self._end(session_id, charge_id, "released", reason=reason)

    async def recover(self, session_id: str) -> tuple[BudgetCharge, ...]:
        """Finish every recorded outcome and return the charges that have none.

        Call it after a crash. A charge it returns was admitted and never ended:
        settle it when its usage can still be read, abandon it when the request may
        have been sent, and release it only when it was not.
        """

        session = await self._session(session_id)
        open_charges: list[BudgetCharge] = []
        after: int | None = None
        while True:
            records = await self._app.session_store.query_events(
                EventQuery(
                    session_id=session.id, event_type=_RESERVED, after_sequence=after, limit=_PAGE
                )
            )
            for stored in records:
                record = _Record.model_validate(stored.event.payload[_CHARGE_KEY])
                if stored.event.id != _event_id(session, record.id, "reserved"):
                    continue
                ended = await self._stored(session, _event_id(session, record.id, "ended"))
                if ended is None:
                    open_charges.append(record.charge(session))
                else:
                    await self._settle_ledger(session, record, ended)
            if len(records) < _PAGE:
                break
            after = records[-1].sequence
        await self._controller.recover_pending_budget_settlements(session_id=session.id)
        return tuple(open_charges)

    async def _session(self, session_id: str) -> Session:
        session_id = require_clean_nonblank(session_id, "session_id")
        private_id, _ = await self._app._resolve_public_session_authority(session_id)
        session = await self._app.session_store.load(private_id)
        if session is None:
            raise KeyError(f"Session not found: {session_id}")
        return session

    async def _stored(self, session: Session, event_id: str) -> Event | None:
        records = await self._app.session_store.query_events(
            EventQuery(session_id=session.id, event_id=event_id, limit=1)
        )
        return records[0].event if records else None

    async def _record(self, session: Session, charge_id: str) -> _Record | None:
        stored = await self._stored(session, _event_id(session, charge_id, "reserved"))
        return None if stored is None else _Record.model_validate(stored.payload[_CHARGE_KEY])

    async def _replayed(self, session: Session, existing: _Record, wanted: _Record) -> BudgetCharge:
        if existing.model_copy(update={"claim": wanted.claim, "contexts": ()}) != wanted:
            raise BudgetChargeConflict(
                f"Budget charge {wanted.id!r} was already reserved for a different call."
            )
        ended = await self._stored(session, _event_id(session, existing.id, "ended"))
        if ended is not None:
            return existing.charge(session, replayed=True, outcome=_outcome(ended))
        await self._hold(session, existing)
        return existing.charge(session, replayed=True)

    async def _emit_once(self, session: Session, event: Event) -> Event:
        """Append the event, or return the one already stored under its identity."""

        try:
            await self._app._event_writer.emit(event)
        except Exception:
            stored = await self._stored(session, event.id)
            if stored is None:
                raise
            return stored
        stored = await self._stored(session, event.id)
        return event if stored is None else stored

    async def _hold(self, session: Session, record: _Record) -> None:
        """Keep the reservations past their lease: the request may be sent from here on."""

        if not record.contexts:
            return
        try:
            await self._app.budget_ledger.mark_dispatched(
                reservation_ids=tuple(context.reservation_id for context in record.contexts),
                dispatch_id=_attempt_identity(session, record.id).model_attempt_id,
            )
        except ValueError as exc:
            raise BudgetChargeRefused(
                f"Budget charge {record.id!r} lost its reservation before it was held. "
                "Release it and reserve a charge with a new id."
            ) from exc

    async def _drop(
        self, session: Session, reservations: list[BudgetStepReservation], *, reason: str
    ) -> None:
        async for _ in self._controller.release_operation_reservations(reservations, reason=reason):
            pass
        # Also publishes what a refusal by a later limit already released.
        await self._controller.recover_pending_budget_settlements(session_id=session.id)

    async def _end(
        self,
        session_id: str,
        charge_id: str,
        outcome: BudgetChargeOutcome,
        *,
        usage: UsageMetrics | None = None,
        reason: str | None = None,
    ) -> BudgetCharge:
        session = await self._session(session_id)
        record = await self._record(session, require_clean_nonblank(charge_id, "charge_id"))
        if record is None:
            raise KeyError(f"Budget charge not found: {charge_id}")
        charge: dict[str, Any] = {"id": record.id, "outcome": outcome}
        if reason is not None:
            charge["reason"] = require_clean_nonblank(reason, "reason")
        if outcome == "released":
            event = self._event(session, record.id, _RELEASED, "ended", charge)
        else:
            event = self._cost_event(
                session, record, charge, _allowance_usage(record) if usage is None else usage
            )
        # The first recorded outcome is the charge's outcome. The ledger follows it,
        # so a crash between the two is finished by calling again, or by recover().
        ended = await self._emit_once(session, event)
        if _outcome(ended) != outcome or ended.payload.get("usage_metrics") != event.payload.get(
            "usage_metrics"
        ):
            raise BudgetChargeConflict(
                f"Budget charge {record.id!r} was already {_outcome(ended)}"
                + (" with other usage." if _outcome(ended) == outcome else ".")
            )
        await self._settle_ledger(session, record, ended)
        await self._controller.recover_pending_budget_settlements(session_id=session.id)
        return record.charge(session, outcome=outcome)

    async def _settle_ledger(self, session: Session, record: _Record, ended: Event) -> None:
        """Make the ledger agree with the recorded outcome, by the limits that admitted it.

        Nothing about the application's current limits, prices or fork controllers is
        read: a call already admitted settles whatever has changed since.
        """

        from cayu.runtime._run_limits import (
            BudgetStepReservation,
            _validate_ledger_reservation_against_recovery_context,
        )

        dispatch_id = _attempt_identity(session, record.id).model_attempt_id
        active: list[BudgetStepReservation] = []
        for context in record.contexts:
            loaded = await self._app.budget_ledger.load_reservation(context.reservation_id)
            if loaded is None:
                raise KeyError(f"Budget reservation not found: {context.reservation_id}")
            loaded = await _validate_ledger_reservation_against_recovery_context(
                loaded,
                session_store=self._app.session_store,
                context=context,
                dispatch_id=dispatch_id,
            )
            if loaded.status == "active":
                # Only the frozen limit's prices are used, as in provider recovery.
                active.append(
                    BudgetStepReservation(limit=cast("Any", context.limit), record=loaded)
                )
        if not active:
            return
        if _outcome(ended) == "released":
            await self._app.budget_ledger.release_pre_provider_dispatch(
                reservation_ids=tuple(item.record.reservation_id for item in active),
                dispatch_id=dispatch_id,
                reason=ended.payload[_CHARGE_KEY]["reason"],
                occurred_at=ended.timestamp,
            )
            return
        async for _ in self._controller.reconcile_operation_reservations(
            active,
            model_completed_events=[ended],
            completed_reason=f"budget charge {_outcome(ended)}",
            missing_usage_reason="budget charge usage could not be priced; charged reserved amount",
        ):
            pass

    def _event(
        self,
        session: Session,
        charge_id: str,
        event_type: EventType | str,
        part: str,
        charge: dict[str, Any],
        payload: dict[str, Any] | None = None,
    ) -> Event:
        return Event(
            id=_event_id(session, charge_id, part),
            type=event_type,
            session_id=session.id,
            agent_name=session.agent_name,
            environment_name=session.environment_name,
            timestamp=self._app._clock(),
            payload={**(payload or {}), _CHARGE_KEY: charge},
        )

    def _cost_event(
        self, session: Session, record: _Record, charge: dict[str, Any], usage: UsageMetrics
    ) -> Event:
        abandoned = charge["outcome"] == "abandoned"
        usage = usage.model_copy(
            update={
                "provider_name": record.provider_name,
                "requested_model": record.model,
                "model": usage.model or record.model,
            },
            deep=True,
        )
        event = self._event(
            session,
            record.id,
            EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED,
            "ended",
            charge,
            {
                **_attempt_identity(session, record.id).payload(),
                "attempt": 1,
                "provider_name": record.provider_name,
                "requested_model": record.model,
                "provider": record.provider_name,
                "model": usage.model,
                "auxiliary_outcome": "outcome_unknown" if abandoned else "completed",
                "usage_status": "missing" if abandoned else "observed",
                "usage_metrics": usage.model_dump(mode="json"),
            },
        )
        return event_with_runtime_payload_authority(event, "model_step_id", "model_attempt_id")


def _context(
    reservation: BudgetStepReservation, record: _Record
) -> BudgetReservationRecoveryContext:
    """What settles this reservation later: its limit, with this provider's prices.

    All of them, because the provider may report another model than the one requested,
    and the reported one is what it bills. They come from the book the reservation was
    priced with, a Gateway's when the limit takes its prices.
    """

    limit = _copy_budget_limit_definition(reservation.priced_limit)
    provider = _normalize_provider(record.provider_name)
    prices = tuple(
        price
        for price in limit.pricing.prices
        if _normalize_provider(price.provider_name) == provider
    )
    return BudgetReservationRecoveryContext(
        reservation_id=reservation.record.reservation_id,
        budget_limit_id=reservation.record.budget_limit_id,
        limit=BudgetLimit(
            scope=limit.scope,
            key=limit.key,
            window=limit.window,
            currency=limit.currency,
            max_estimated_cost=limit.max_estimated_cost,
            # The allowance is the call's size; how it settles stays the limit's own.
            reservation=copy_budget_reservation(record.allowance).model_copy(
                update={"settle": "reported" if settles_at_reported_charge(limit) else "estimate"}
            ),
            pricing=PriceBook(
                price_book_version=limit.pricing.price_book_version,
                generated_at=limit.pricing.generated_at,
                prices=prices,
                contextual_pricing_requirements=limit.pricing.contextual_pricing_requirements,
                resource_mappings=limit.pricing.resource_mappings,
            ),
        ),
        reservation_authority_sha256=budget_reservation_authority_sha256(reservation.record),
    )


def _outcome(ended: Event) -> BudgetChargeOutcome:
    return ended.payload[_CHARGE_KEY]["outcome"]


def _digest(session: Session, charge_id: str) -> str:
    # A session's instance id is unique across stores and incarnations, so a charge
    # id is free to repeat in another session, or in one recreated under this id.
    material = {"session": session.id, "instance": session.instance_id, "charge": charge_id}
    return sha256(canonical_durable_json_bytes(material, "budget_charge")).hexdigest()


def _event_id(session: Session, charge_id: str, part: str) -> str:
    return f"budget-charge-{part}-{_digest(session, charge_id)}"


def _attempt_identity(session: Session, charge_id: str) -> ModelAttemptIdentity:
    digest = _digest(session, charge_id)
    return ModelAttemptIdentity(
        model_step_id=f"mstep_{digest[:32]}", model_attempt_id=f"matt_{digest[32:]}"
    )


def _allowance_usage(record: _Record) -> UsageMetrics:
    """The whole allowance as usage, so a lost call costs its worst case in reports too."""

    allowance = record.allowance
    read, write = allowance.max_cache_read_input_tokens, allowance.max_cache_write_input_tokens
    input_tokens = allowance.max_input_tokens + read + write
    return UsageMetrics(
        input_tokens=input_tokens,
        output_tokens=allowance.max_output_tokens,
        total_tokens=input_tokens + allowance.max_output_tokens,
        cache=CacheUsageMetrics(
            read_tokens=read,
            write_tokens=write,
            write_unknown_ttl_tokens=write,
            cached_input_tokens=read,
            uncached_input_tokens=allowance.max_input_tokens,
        ),
        hosted_tools=HostedToolUsageMetrics(
            web_search_calls=allowance.max_web_search_calls,
            web_search_outcome_unknown=int(record.unbounded_web_search),
        ),
    )


__all__ = [
    "BudgetCharge",
    "BudgetChargeConflict",
    "BudgetChargeOutcome",
    "BudgetChargeRefused",
    "BudgetCharges",
]
