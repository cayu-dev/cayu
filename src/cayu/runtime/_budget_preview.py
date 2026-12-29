"""Whether a budget would refuse a turn, asked before anything is written for it."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, NamedTuple

from cayu.budgets._run_limit_accounting import run_budget_authorities_from_context
from cayu.budgets.base import (
    BudgetLimit,
    BudgetPolicy,
    _budget_reservation_amount,
    _ceiling_for_call,
    _effective_budget_limit_id,
    budget_limits_for_session,
    request_budget_limits_for_session,
)
from cayu.budgets.billing import UNRESOLVED_BILLING_IDENTITY, resolved_billing_identity
from cayu.budgets.run_limits import RunLimits
from cayu.execution_units import new_model_step_identity
from cayu.providers.base import ModelProviderError, ModelRequest
from cayu.runtime._fork_cap_requests import (
    ForkCapRequestRefused,
    ReservedOutputRequestRefused,
    call_size,
)
from cayu.runtime._model_errors import resolve_request_billing_identity
from cayu.runtime._run_limits import _with_web_searches
from cayu.runtime._step_request import held_step_request

if TYPE_CHECKING:
    from collections.abc import Iterable
    from datetime import datetime
    from decimal import Decimal

    from cayu.budgets.base import BudgetReservation, _EffectiveBudgetLimit
    from cayu.budgets.billing import BillingIdentity
    from cayu.budgets.pricing import PriceBook
    from cayu.providers.base import ModelProvider
    from cayu.runtime._model_completion_contracts import ModelCompletionRecoveryContext
    from cayu.runtime._run_limits import RunLimitController
    from cayu.sessions.records import Session

#: The scopes of a budget that counts one session's calls.
_OWN_SCOPES = frozenset({"session", "run"})


class BudgetRefusal(NamedTuple):
    """Why a budget refuses a step, and how long until its calendar window ends, if it has one."""

    message: str
    window_ends_in: timedelta | None


async def first_step_refusal(
    controller: RunLimitController,
    *,
    policy: BudgetPolicy | None,
    cap: BudgetLimit | None,
    session_id: str,
    agent_name: str,
    causal_budget_id: str,
    provider: ModelProvider,
    provider_name: str,
    request: ModelRequest,
) -> str | None:
    """Why the application's ``policy``, a spending ceiling or a ``cap`` on the session would
    refuse the first step of a run that isn't started yet; ``None`` when nothing says so now.
    ``session_id`` is the name its session would get.

    It asks with the run's own functions: what each limit's window cost so far, and what the
    step reserves on top of what the ledger already counts. Like a reservation, it asks what
    earlier calls were charged when there is no room. It holds nothing for the run, which can
    still be refused itself. What can't be told without a session, such as a price that can't
    be read, is left to the run too.
    """

    try:
        identity = await resolve_request_billing_identity(
            provider, request, provider_name=provider_name
        )
    except ModelProviderError:
        return None
    if cap is not None:
        try:
            amount = _budget_reservation_amount(
                limit=cap,
                provider_name=provider_name,
                model=request.model,
                effective_at=controller.budget_settlement_time(),
                billing_identity=identity,
                may_repeat_requests=provider.may_repeat_requests,
            )
        except ValueError:
            pass
        else:
            if amount > cap.max_estimated_cost:
                return f"a step can cost {amount} {cap.currency}, more than a session's cap"
    refused = await _refusal(
        controller,
        budget_limits_for_session(
            policy=policy, agent_name=agent_name, causal_budget_id=causal_budget_id
        ),
        session_id=session_id,
        provider=provider,
        provider_name=provider_name,
        model=request.model,
        identity=identity,
        request=request,
        held_to=() if cap is None else (cap,),
    )
    return None if refused is None else refused.message


async def recovered_turn_refusal(
    controller: RunLimitController,
    *,
    policy: BudgetPolicy | None,
    semantics: ModelCompletionRecoveryContext,
    session: Session,
    provider: ModelProvider,
    provider_name: str,
    request: ModelRequest | None,
) -> BudgetRefusal | None:
    """Why the application's ``policy``, a spending ceiling or a budget of its own request
    would end a turn again that recovery is about to go on with; ``None`` when nothing says so now.

    ``semantics`` are those stored with the turn's last model step. ``request`` is the call
    it makes next, or ``None`` when its answer is complete: that reserves nothing, so only
    a budget that is spent ends it.
    """

    identity = None
    if request is not None:
        try:
            identity = await resolve_request_billing_identity(
                provider, request, provider_name=provider_name
            )
        except ModelProviderError:
            # What the call would reserve can't be told, but a spent budget still can.
            request = None
    requested = request_budget_limits_for_session(
        limits=semantics.budget_limits,
        agent_name=session.agent_name,
        causal_budget_id=session.causal_budget_id,
    )
    # These read one session. The others can read a whole application, so they come after.
    refused = await _own_budget_refusal(
        controller,
        requested,
        semantics=semantics,
        session=session,
        pricing_provider_name=provider.billing_provider_name or provider_name,
    )
    if refused is not None:
        return refused
    held_to = requested
    if request is not None:
        try:
            held_to = (*held_to, *await controller.fork_lineage_budget_limits(session))
        except Exception:
            request = None  # The run says why the session may not go on.
    return await _refusal(
        controller,
        (
            *budget_limits_for_session(
                policy=policy,
                agent_name=session.agent_name,
                causal_budget_id=session.causal_budget_id,
            ),
            *(limit for limit in requested if limit.scope not in _OWN_SCOPES),
        ),
        session_id=session.id,
        provider=provider,
        provider_name=provider_name,
        model=session.model,
        identity=identity,
        request=request,
        held_to=held_to,
    )


async def _own_budget_refusal(
    controller: RunLimitController,
    requested: tuple[_EffectiveBudgetLimit, ...],
    *,
    semantics: ModelCompletionRecoveryContext,
    session: Session,
    pricing_provider_name: str,
) -> BudgetRefusal | None:
    """Why a budget on the session or on its run ends the turn again. They reserve nothing."""

    accounting = semantics.run_limit_accounting
    starts = (
        {}
        if accounting is None
        else run_budget_authorities_from_context(accounting, budget_limits=requested)
    )
    limits = tuple(
        limit
        for limit in requested
        if limit.scope in _OWN_SCOPES
        # One that only notifies writes an event when it is reached, and ends nothing.
        and limit.action == "interrupt"
        # Without a stored start, a run's budget starts with the recovery.
        and (limit.scope == "session" or accounting is not None)
    )
    if not limits:
        return None
    asked_at = controller.budget_settlement_time()
    evaluation = await controller.evaluate_request_limits(
        session=session,
        agent_name=session.agent_name,
        environment_name=session.environment_name,
        limits=RunLimits(),
        budget_limits=limits,
        run_started_at=0.0,  # Only the run's elapsed time counts from it.
        run_budget_authorities={
            limit.budget_limit_id: starts[limit.budget_limit_id]
            for limit in limits
            if limit.scope == "run"
        },
        pricing_provider_name=pricing_provider_name,
        now=asked_at,
    )
    if evaluation.decision is None:
        return None
    return _refused(controller, evaluation.decision.message, asked_at, *limits)


def _refused(
    controller: RunLimitController,
    message: str,
    asked_at: datetime,
    *limits: _EffectiveBudgetLimit,
) -> BudgetRefusal:
    """A refusal by what a window held at ``asked_at``; reading it can outlast the window."""

    ends = [limit.window.until(asked_at) for limit in limits if limit.window.kind == "calendar"]
    now = controller.budget_settlement_time()
    left = (max(end - now, timedelta(0)) for end in ends if end is not None)
    return BudgetRefusal(message, min(left, default=None))


async def _refusal(
    controller: RunLimitController,
    limits: Iterable[_EffectiveBudgetLimit],
    *,
    session_id: str,
    provider: ModelProvider,
    provider_name: str,
    model: str,
    identity: BillingIdentity | None,
    request: ModelRequest | None,
    held_to: Iterable[BudgetLimit] = (),
) -> BudgetRefusal | None:
    """Why one of ``limits`` or a spending ceiling would refuse a model step. Without a
    ``request`` nothing is reserved, so only one that is reached does. The step's output is
    lowered to what ``limits`` and ``held_to`` reserve, which is what a ceiling then holds.

    ``request`` is the least that the step sends, so what it has no room for, the run refuses
    too. Whatever else the step may send or cost is left to the run."""

    admitted_pricing: dict[str, PriceBook] = {}
    # What a step holds for its provider's searches comes on top of each reservation. A tool
    # that nothing bounds is refused by the run itself.
    web_searches = (
        0
        if request is None
        else sum(tool.billed_search_ceiling or 0 for tool in request.hosted_tools)
    )

    def step_amount(limit: _EffectiveBudgetLimit, allowance: BudgetReservation | None) -> Decimal:
        amount, _ = controller._reservation_amount(
            limit,
            provider_name=provider_name,
            model=model,
            effective_at=controller.budget_settlement_time(),
            billing_identity=identity,
            admitted_pricing=admitted_pricing,
            seen=controller._seen_prices(),
            allowance=_with_web_searches(
                limit if allowance is None else _ceiling_for_call(limit, allowance), web_searches
            )
            or allowance,
            may_repeat_requests=provider.may_repeat_requests,
        )
        return amount

    async def no_room(limit: _EffectiveBudgetLimit) -> str | None:
        try:
            amount = step_amount(limit, None)
        except ValueError:
            return None
        held = await controller.held_against(limit, amount)
        if held is None or held + amount <= limit.max_estimated_cost:
            return None
        return (
            f"{held} of {limit.max_estimated_cost} {limit.currency} is used or held, and "
            f"a step can cost {amount}"
        )

    limits = await controller._at_managed_amounts(limits, renew=False)
    ceilings = await controller._at_managed_amounts(controller.ceilings(), renew=False)
    for limit in (*limits, *ceilings):
        asked_at = controller.budget_settlement_time()
        cost, check = await controller.check_policy_limit(
            limit,
            session_id=session_id,
            provider_name=provider.billing_provider_name or provider_name,
            model=model,
            billing_identity_state=(
                UNRESOLVED_BILLING_IDENTITY
                if request is None
                else resolved_billing_identity(identity)
            ),
            now=asked_at,
        )
        if check.limit_reached and limit.action == "interrupt":
            return _refused(controller, check.message, asked_at, limit)
        if cost.pricing is not None:
            admitted_pricing[_effective_budget_limit_id(limit)] = cost.pricing
        if request is None or limit.reservation is None:
            continue
        if (why := await no_room(limit)) is not None:
            return _refused(controller, why, asked_at, limit)
    if request is None:
        return None
    if controller._common_root_budget_binding_enabled:
        return None  # The binding can lower the step's output, and only the run reads it.
    try:
        request = held_step_request(request, provider, (*limits, *held_to))
    except (ForkCapRequestRefused, ReservedOutputRequestRefused):
        return None  # It isn't the budget that refuses this step.
    asked_at, configured = controller.budget_settlement_time(), controller.ceilings()
    # The messages that the call will send aren't known here, so it holds at least this much.
    ceilings, refusal = await controller._ceilings_for_call(
        configured,
        lambda: call_size(provider, provider.billing_provider_name or provider_name, request),
        price=step_amount,
        model_attempt_identity=new_model_step_identity().new_attempt(),
        renew=False,
    )
    if refusal is not None:
        return _refused(controller, refusal.message, asked_at, *configured)
    for ceiling in ceilings:
        if (why := await no_room(ceiling)) is not None:
            return _refused(controller, why, asked_at, ceiling)
    return None
