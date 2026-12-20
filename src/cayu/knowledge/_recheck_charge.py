"""Who pays for the agent rechecks one maintenance pass starts, when its caller says."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from cayu._validation import require_clean_nonblank
from cayu.budgets.base import BudgetLimit, copy_request_budget_limits


@dataclass(frozen=True)
class KnowledgeRecheckCharge:
    """The causal budget a pass's agent rechecks are charged to, and the limits on it.

    Every recheck the pass starts is charged to ``causal_budget_id`` instead of the budget
    its check names, and runs under ``budget_limits``, as a session's subagents run under
    the limits they inherit. Each limit must have ``scope="causal"`` and this budget as its
    key, so it counts everything charged there: the pass's rechecks together, with whatever
    else the caller charges to it. The application's own limits on that budget, and a check's
    ``cap``, apply as well.

    Several rechecks run at once. A limit is a hard ceiling only when it has a
    ``reservation`` that covers the largest step, and all work charged to the budget runs
    under that same limit and one budget ledger: the ledger counts reservations per limit,
    not per budget. Spend made without it counts once its step has completed, but holds no
    reservation, so the steps in flight can then take the total past the limit, as they can
    under a limit without one. A budget used for the pass alone meets this.
    """

    causal_budget_id: str
    budget_limits: tuple[BudgetLimit, ...] = ()

    def __post_init__(self) -> None:
        budget = require_clean_nonblank(self.causal_budget_id, "causal_budget_id")
        limits = copy_request_budget_limits(self.budget_limits)
        for limit in limits:
            # A run refuses a limit keyed to another budget, so every recheck would fail.
            if limit.scope != "causal" or limit.key != budget:
                raise ValueError(
                    "budget_limits must have scope='causal' and causal_budget_id as their key."
                )
        object.__setattr__(self, "budget_limits", limits)


_CHARGE: ContextVar[KnowledgeRecheckCharge | None] = ContextVar(
    "cayu_knowledge_recheck_charge", default=None
)


@contextmanager
def recheck_charge_scope(charge: KnowledgeRecheckCharge | None) -> Iterator[None]:
    """Charge the scheduled agent rechecks started in this context to ``charge``; ``None``
    charges each to its check's own budget, also inside another pass."""

    if charge is not None and type(charge) is not KnowledgeRecheckCharge:
        raise TypeError("rechecks must be a KnowledgeRecheckCharge or None.")
    token = _CHARGE.set(charge)
    try:
        yield
    finally:
        _CHARGE.reset(token)


def current_recheck_charge() -> KnowledgeRecheckCharge | None:
    return _CHARGE.get()


__all__ = ["KnowledgeRecheckCharge", "current_recheck_charge", "recheck_charge_scope"]
