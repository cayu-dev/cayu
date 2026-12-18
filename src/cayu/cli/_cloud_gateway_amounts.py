"""USD amounts as the Gateway counts them: whole nano-USD, converted exactly, never via float."""

from __future__ import annotations

import argparse
import re

NANO_PER_USD = 1_000_000_000
#: The largest amount Cloud takes: the largest whole number a JSON reader keeps exactly.
MAX_NANO_USD = 2**53 - 1
# Any whole number of dollars, to the nano-dollar the request counts in; Cloud judges the rest.
_USD = re.compile(r"(0|[1-9][0-9]*)(\.[0-9]{1,9})?")


def dollars_to_nano(value: str) -> int:
    if _USD.fullmatch(value) is None:
        raise argparse.ArgumentTypeError(
            "must be a USD amount with at most nine decimal places, such as 25 or 0.50"
        )
    whole, _, fraction = value.partition(".")
    return int(whole) * NANO_PER_USD + int(fraction.ljust(9, "0"))


def within_cap_range(amount: int) -> bool:
    """Whether ``amount`` (nano-USD) can be a key's lifetime cap: more than zero, and no more
    than Cloud takes."""

    return 1 <= amount <= MAX_NANO_USD


def lifetime_cap(value: str) -> int:
    """A new key's lifetime cap given in USD, as nano-USD within `within_cap_range`."""

    amount = dollars_to_nano(value)
    if not within_cap_range(amount):
        raise argparse.ArgumentTypeError(
            f"must be more than zero and at most {nano_to_usd(MAX_NANO_USD)}"
        )
    return amount


def capped_amount(value: str) -> int:
    """An amount in USD, zero included, as nano-USD no larger than Cloud takes."""

    amount = dollars_to_nano(value)
    if amount > MAX_NANO_USD:
        raise argparse.ArgumentTypeError(f"must be at most {nano_to_usd(MAX_NANO_USD)}")
    return amount


def nano_to_dollars(value: object) -> str:
    """An amount for people to read, such as $1,000.50; "-" for anything else."""

    if type(value) is not int or value < 0:
        return "-"
    whole, fraction = divmod(value, NANO_PER_USD)
    return f"${whole:,}.{_cents(fraction)}"


def nano_to_usd(value: object) -> str | None:
    """An amount as the plain USD string `--lifetime-cap` and policy files take back, such as
    1000.50; None for anything else."""

    if type(value) is not int or value < 0:
        return None
    whole, fraction = divmod(value, NANO_PER_USD)
    return f"{whole}.{_cents(fraction)}"


def _cents(fraction: int) -> str:
    return str(fraction).rjust(9, "0").rstrip("0").ljust(2, "0")
