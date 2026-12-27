"""What a provider says it charged for one request, read from the request's own answer.

A provider that reports a charge puts it in its completed event under
``REQUEST_CHARGE_KEY``. A budget limit with ``BudgetReservation(settle="reported")``
settles each call at it. The readers here take the charge out of the answers of
services that report one. A provider of your own writes ``RequestCharge(...).payload()``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Context, Decimal, DecimalException, Inexact
from typing import Any

REQUEST_CHARGE_KEY = "request_charge"
_LOGGER = logging.getLogger(__name__)
_USD_TICKS_EXPONENT = -10
# A ledger adds amounts in Python's default decimal context. An amount outside these
# digits would be rounded there, and no price of a request needs them.
_DIGITS = Context().prec


@dataclass(frozen=True, slots=True)
class RequestCharge:
    """An amount a provider charged for one request. Zero is a charge."""

    amount: Decimal
    currency: str = "USD"

    def __post_init__(self) -> None:
        amount = self.amount
        if type(amount) is not Decimal:
            raise TypeError("A request charge must be a Decimal.")
        if not amount.is_finite() or amount < 0:
            raise ValueError("A request charge must be a finite, nonnegative amount.")
        exponent = amount.as_tuple().exponent
        if amount.adjusted() >= _DIGITS or type(exponent) is not int or exponent < -_DIGITS:
            raise ValueError("A request charge has too many digits.")
        if type(self.currency) is not str or not self.currency.strip():
            raise ValueError("A request charge needs its currency.")

    def payload(self) -> dict[str, str]:
        """The value a provider's completed event carries under ``REQUEST_CHARGE_KEY``."""

        return {"amount": format(self.amount, "f"), "currency": self.currency.strip().upper()}


RequestChargeReader = Callable[[Mapping[str, Any]], RequestCharge | None]
"""Reads the charge from a completed event's payload, whose ``usage`` is what the service
sent; ``None`` when it has none."""


def gateway_request_charge(payload: Mapping[str, Any]) -> RequestCharge | None:
    """The Cayu Gateway's settled ``cost``. A cost still ``pending`` is no charge."""

    usage = _object(payload, "usage")
    currency = usage.get("cost_currency")
    if usage.get("cost_status") != "reported" or type(currency) is not str:
        return None
    return _charge(usage.get("cost"), currency)


def openrouter_request_charge(payload: Mapping[str, Any]) -> RequestCharge | None:
    """OpenRouter's ``cost``, what it took from the account's US dollar credits.

    With a provider key of your own that is only OpenRouter's fee, so it is no charge.
    """

    usage = _object(payload, "usage")
    # The usage says so, and so does the routing metadata when the request asks for that.
    if True in (usage.get("is_byok"), _object(payload, "openrouter_metadata").get("is_byok")):
        return None
    return _charge(usage.get("cost"), "USD")


def xai_request_charge(payload: Mapping[str, Any]) -> RequestCharge | None:
    """xAI's ``cost_in_usd_ticks``, tokens and server-side tools: 10^10 ticks to the dollar."""

    ticks = _object(payload, "usage").get("cost_in_usd_ticks")
    if type(ticks) is not int:
        return None
    try:
        return RequestCharge(Decimal(ticks).scaleb(_USD_TICKS_EXPONENT))
    except (ValueError, DecimalException):
        return None


def request_charge_from_payload(payload: Mapping[str, Any]) -> RequestCharge | None:
    """The charge a completed event carries; one that can't be a charge counts as none."""

    value = payload.get(REQUEST_CHARGE_KEY)
    if not isinstance(value, Mapping) or type(value.get("currency")) is not str:
        return None
    amount = value.get("amount")
    return _charge(amount, value["currency"]) if type(amount) is str else None


def reported_amount(payload: Mapping[str, Any], currency: str) -> Decimal | None:
    """What a completed event's charge counts for in ``currency``, or ``None`` without one.

    Settlements and the totals a limit is checked against both read it here.
    """

    charge = request_charge_from_payload(payload)
    # Nothing is nothing in every currency.
    if charge is None or (charge.amount and charge.currency != currency):
        return None
    return charge.amount


def with_request_charge(payload: Mapping[str, Any], reader: RequestChargeReader) -> dict[str, Any]:
    """A completed event's payload with the charge ``reader`` finds in it.

    The call has already run, so a reader that fails is an answer without a charge.
    """

    copied = {key: value for key, value in payload.items() if key != REQUEST_CHARGE_KEY}
    try:
        charge = reader(copied)
        if charge is not None:
            copied[REQUEST_CHARGE_KEY] = charge.payload()
    except Exception as exc:
        _LOGGER.warning("Could not read a request's charge (%s).", type(exc).__name__)
    return copied


def _object(payload: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = payload.get(key)
    return value if isinstance(value, Mapping) else {}


def _charge(amount: object, currency: str) -> RequestCharge | None:
    if type(amount) not in {str, int, float}:
        return None
    try:
        # A float's text is the number the provider wrote.
        parsed = Decimal(str(amount))
        Context(prec=_DIGITS, traps=[Inexact]).plus(parsed)
        return RequestCharge(parsed, currency.strip().upper())
    except (ValueError, DecimalException):
        return None
