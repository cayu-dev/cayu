"""Whether a budget would refuse a run's first model step, asked before its session exists."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cayu.budgets.base import (
    BudgetLimit,
    BudgetPolicy,
    _budget_reservation_amount,
    _effective_budget_limit_id,
    budget_limits_for_session,
)
from cayu.budgets.billing import resolved_billing_identity
from cayu.execution_units import new_model_step_identity
from cayu.providers.base import ModelProviderError, ModelRequest
from cayu.runtime._fork_cap_requests import (
    ForkCapRequestRefused,
    ReservedOutputRequestRefused,
    call_size,
)
from cayu.runtime._model_errors import resolve_request_billing_identity
from cayu.runtime._step_request import held_step_request

if TYPE_CHECKING:
    from decimal import Decimal

    from cayu.budgets.base import BudgetReservation, _EffectiveBudgetLimit
    from cayu.budgets.pricing import PriceBook
    from cayu.providers.base import ModelProvider
    from cayu.runtime._run_limits import RunLimitController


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
    admitted_pricing: dict[str, PriceBook] = {}

    def step_amount(limit: _EffectiveBudgetLimit, allowance: BudgetReservation | None) -> Decimal:
        amount, _ = controller._reservation_amount(
            limit,
            provider_name=provider_name,
            model=request.model,
            effective_at=controller.budget_settlement_time(),
            billing_identity=identity,
            admitted_pricing=admitted_pricing,
            seen=controller._seen_prices(),
            allowance=allowance,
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

    policy_limits = budget_limits_for_session(
        policy=policy, agent_name=agent_name, causal_budget_id=causal_budget_id
    )
    for limit in (
        *policy_limits,
        *await controller._at_managed_amounts(controller.ceilings()),
    ):
        cost, check = await controller.check_policy_limit(
            limit,
            session_id=session_id,
            provider_name=provider.billing_provider_name or provider_name,
            model=request.model,
            billing_identity_state=resolved_billing_identity(identity),
        )
        if check.limit_reached and limit.action == "interrupt":
            return check.message
        if cost.pricing is not None:
            admitted_pricing[_effective_budget_limit_id(limit)] = cost.pricing
        if limit.reservation is not None and (why := await no_room(limit)) is not None:
            return why
    if controller._common_root_budget_binding_enabled:
        return None  # The binding can lower the step's output, and only the run reads it.
    try:
        request = held_step_request(
            request, provider, (*policy_limits, *(() if cap is None else (cap,)))
        )
    except (ForkCapRequestRefused, ReservedOutputRequestRefused):
        return None  # It isn't the budget that refuses this step.
    # The run's messages aren't written yet, so its first call holds at least this much.
    ceilings, refusal = await controller._ceilings_for_call(
        controller.ceilings(),
        lambda: call_size(provider, provider.billing_provider_name or provider_name, request),
        price=step_amount,
        model_attempt_identity=new_model_step_identity().new_attempt(),
    )
    if refusal is not None:
        return refusal.message
    for ceiling in ceilings:
        if (why := await no_room(ceiling)) is not None:
            return why
    return None
