"""The budget binding options of an application."""

from __future__ import annotations

from cayu.budgets.binding import BudgetBindingReceiver


def require_budget_binding_options(
    *,
    receiver: object | None,
    enabled: object,
    allow_unaccounted_external_tools: object,
) -> None:
    """Check the budget binding options an application is built with."""

    if (
        receiver is not None
        and not isinstance(receiver, BudgetBindingReceiver)
        and not callable(getattr(receiver, "register", None))
    ):
        raise TypeError("budget_binding_receiver must implement BudgetBindingReceiver.")
    if type(enabled) is not bool:
        raise TypeError("enable_common_root_budget_binding must be bool.")
    if enabled and receiver is None:
        raise ValueError(
            "A trusted budget binding receiver is required when common-root binding is enabled."
        )
    if type(allow_unaccounted_external_tools) is not bool:
        raise TypeError("allow_unaccounted_external_tools must be bool.")
    if allow_unaccounted_external_tools and not enabled:
        raise ValueError(
            "allow_unaccounted_external_tools applies only when common-root binding is "
            "enabled; without it external tools are not refused."
        )
