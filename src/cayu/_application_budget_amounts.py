"""Self-hosted budget amount management entrances for ``CayuApp``.

``CayuApp`` inherits these so the application module stays within its size limit.
An application opts in with ``budget_application="orders"`` and reads, sets, or clears
any unique reserving ``BudgetPolicy`` limit without Cayu Cloud.
"""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from types import MappingProxyType
from typing import TYPE_CHECKING

from cayu._application_managed_settings import budget_limit_name
from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    require_durable_clean_nonblank,
)
from cayu.budgets.amounts import (
    BudgetAmountState,
    budget_amount_state,
    conflict_error,
)
from cayu.budgets.base import (
    BudgetLimit,
    BudgetPolicy,
    _effective_budget_limits,
)
from cayu.runtime.application_lifecycle import _tracked_entrance

if TYPE_CHECKING:
    from cayu.applications import CayuApp


def validate_budget_application(value: str | None) -> str | None:
    """Validate ``CayuApp(..., budget_application=...)``."""

    if value is None:
        return None
    if type(value) is not str:
        raise TypeError("budget_application must be a string or None.")
    return require_durable_clean_nonblank(value, "budget_application")


def _validate_positive_amount(amount: Decimal) -> Decimal:
    if type(amount) is not Decimal or not amount.is_finite() or amount <= 0:
        raise ValueError("amount must be a finite Decimal greater than 0.")
    return amount


def _validate_expected_revision(expected_revision: int) -> int:
    if (
        type(expected_revision) is not int
        or expected_revision < 0
        or expected_revision > MAX_DURABLE_JSON_INTEGER
    ):
        raise ValueError(
            "expected_revision must be a non-negative integer (0 when no amount has been set)."
        )
    return expected_revision


def _self_hosted_live_budget(policy: BudgetPolicy | None) -> Mapping[str, tuple[str, Decimal]]:
    """Map each unique reserving policy limit's ledger id to ``(limit_name, code_amount)``."""

    if policy is None:
        return MappingProxyType({})
    names = [budget_limit_name(limit) for limit in policy.limits]
    settable: dict[str, tuple[str, Decimal]] = {}
    for name, limit in zip(
        names,
        _effective_budget_limits(policy.limits, identity_namespace="app_policy"),
        strict=True,
    ):
        if names.count(name) == 1 and limit.reservation is not None:
            settable[limit.budget_limit_id] = (name, limit.max_estimated_cost)
    return MappingProxyType(settable)


class BudgetAmountEntrances:
    """Self-hosted budget amount methods inherited by ``CayuApp``."""

    _budget_application: str | None = None
    _self_hosted_budget_limits: Mapping[str, tuple[str, Decimal]] = MappingProxyType({})

    @property
    def budget_application(self) -> str | None:
        """The stable name this self-hosted application stores its budget amounts under."""

        return self._budget_application

    def _refresh_self_hosted_budget_limits(
        self: CayuApp, policy: BudgetPolicy | None
    ) -> Mapping[str, tuple[str, Decimal]]:
        if self._managed_settings_controller is not None or self._budget_application is None:
            return MappingProxyType({})
        return _self_hosted_live_budget(policy)

    def _require_self_hosted_budget_amounts(self: CayuApp) -> str:
        if self._managed_settings_controller is not None:
            raise RuntimeError(
                "Budget amounts are managed by Cayu Cloud when managed_settings is active; "
                "change the budget setting in Cayu Cloud instead."
            )
        if self._budget_application is None:
            raise RuntimeError(
                "Set budget_application on CayuApp to read or change budget amounts without "
                "Cayu Cloud."
            )
        if not self.budget_ledger._keeps_managed_amounts():
            raise RuntimeError(
                "The configured budget_ledger does not keep budget amounts; use a bundled "
                "budget ledger (InMemoryBudgetLedger, SQLiteBudgetLedger, or "
                "PostgresBudgetLedger)."
            )
        return self._budget_application

    def _settable_budget_limit_names(self: CayuApp) -> tuple[str, ...]:
        limits = () if self._budget_policy is None else self._budget_policy.limits
        names = [budget_limit_name(limit) for limit in limits]
        return tuple(
            sorted(
                name
                for name, limit in zip(names, limits, strict=True)
                if names.count(name) == 1 and limit.reservation is not None
            )
        )

    def _resolve_settable_budget_limit(self: CayuApp, name: str) -> tuple[str, BudgetLimit]:
        name = require_durable_clean_nonblank(name, "name")
        limits = () if self._budget_policy is None else self._budget_policy.limits
        names = [budget_limit_name(limit) for limit in limits]
        settable = tuple(
            sorted(
                item_name
                for item_name, limit in zip(names, limits, strict=True)
                if names.count(item_name) == 1 and limit.reservation is not None
            )
        )
        valid = (
            f"Valid settable budget limits: {', '.join(settable)}."
            if settable
            else "This application has no settable budget limits "
            "(a limit must have a unique name and a reservation)."
        )
        matches = [
            limit for item_name, limit in zip(names, limits, strict=True) if item_name == name
        ]
        if not matches:
            raise ValueError(f"No budget limit named {name!r} in budget_policy. {valid}")
        if len(matches) > 1:
            raise ValueError(
                f"Budget limit name {name!r} matches {len(matches)} limits in budget_policy "
                f"and cannot be set unambiguously. {valid}"
            )
        limit = matches[0]
        if limit.reservation is None:
            raise ValueError(
                f"Budget limit {name!r} has no reservation; only limits with a reservation "
                f"can change while work runs. {valid}"
            )
        return name, limit

    @_tracked_entrance
    async def read_budget_amount(self: CayuApp, name: str) -> BudgetAmountState:
        """Read the current effective amount and revision for a settable ``BudgetPolicy`` limit."""

        application_name = self._require_self_hosted_budget_amounts()
        limit_name, limit = self._resolve_settable_budget_limit(name)
        stored = await self.budget_ledger._read_set_amount(application_name, limit_name)
        return budget_amount_state(
            limit_name,
            code_amount=limit.max_estimated_cost,
            currency=limit.currency,
            stored=stored,
        )

    @_tracked_entrance
    async def set_budget_amount(
        self: CayuApp,
        name: str,
        amount: Decimal,
        *,
        expected_revision: int,
        set_by: str,
    ) -> BudgetAmountState:
        """Set a new amount for a settable ``BudgetPolicy`` limit, holding for the next call."""

        application_name = self._require_self_hosted_budget_amounts()
        validated_amount = _validate_positive_amount(amount)
        expected = _validate_expected_revision(expected_revision)
        actor = require_durable_clean_nonblank(set_by, "set_by")
        limit_name, limit = self._resolve_settable_budget_limit(name)
        written, stored = await self.budget_ledger._write_set_amount(
            application_name,
            limit_name,
            validated_amount,
            expected_revision=expected,
            set_by=actor,
        )
        state = budget_amount_state(
            limit_name,
            code_amount=limit.max_estimated_cost,
            currency=limit.currency,
            stored=stored,
        )
        if not written:
            raise conflict_error(expected_revision=expected, current=state)
        return state

    @_tracked_entrance
    async def clear_budget_amount(
        self: CayuApp,
        name: str,
        *,
        expected_revision: int,
        set_by: str,
    ) -> BudgetAmountState:
        """Clear a stored budget amount so the limit falls back to its ``BudgetPolicy`` amount."""

        application_name = self._require_self_hosted_budget_amounts()
        expected = _validate_expected_revision(expected_revision)
        actor = require_durable_clean_nonblank(set_by, "set_by")
        limit_name, limit = self._resolve_settable_budget_limit(name)
        written, stored = await self.budget_ledger._write_set_amount(
            application_name,
            limit_name,
            None,
            expected_revision=expected,
            set_by=actor,
        )
        state = budget_amount_state(
            limit_name,
            code_amount=limit.max_estimated_cost,
            currency=limit.currency,
            stored=stored,
        )
        if not written:
            raise conflict_error(expected_revision=expected, current=state)
        return state
