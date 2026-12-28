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
from cayu.providers.base import ModelProviderError, ModelRequest
from cayu.runtime._model_errors import resolve_request_billing_identity

if TYPE_CHECKING:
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
    """Why the application's ``policy``, or a ``cap`` on the session, would refuse the first
    step of a run that isn't started yet; ``None`` when nothing says so now. ``session_id``
    is the name its session would get.

    It asks with the run's own functions: what each limit's window cost so far, and what the
    step reserves on top of what the ledger already counts. Like a reservation, it asks what
    earlier calls were charged when there is no room. It
    holds nothing for the run, which can still be refused itself. What can't be told without
    a session, such as a price that can't be read, is left to the run too.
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
    for limit in budget_limits_for_session(
        policy=policy, agent_name=agent_name, causal_budget_id=causal_budget_id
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
        if limit.reservation is None:
            continue
        try:
            amount, _ = controller._reservation_amount(
                limit,
                provider_name=provider_name,
                model=request.model,
                effective_at=controller.budget_settlement_time(),
                billing_identity=identity,
                admitted_pricing=(
                    None
                    if cost.pricing is None
                    else {_effective_budget_limit_id(limit): cost.pricing}
                ),
                seen=controller._seen_prices(),
                may_repeat_requests=provider.may_repeat_requests,
            )
        except ValueError:
            continue
        held = await controller.held_against(limit, amount)
        if held is not None and held + amount > limit.max_estimated_cost:
            return (
                f"{held} of {limit.max_estimated_cost} {limit.currency} is used or held, and "
                f"a step can cost {amount}"
            )
    return None
