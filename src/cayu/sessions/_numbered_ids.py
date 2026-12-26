"""Session IDs an application numbers under a prefix, in an order that every store shares.

A number is written with its count of digits in front, so 9 is ``n19`` and 10 is ``n210``.
IDs of one prefix then sort in the order of their numbers by their bytes and by a language's
collation, also by one that compares runs of digits as numbers.
"""

from __future__ import annotations

import re

LAST_NUMBER = 999_999_999
_PREFIX = re.compile(r"[A-Za-z0-9-]*-")
_COUNTED = [(count, count - 1) for count in range(1, len(str(LAST_NUMBER)) + 1)]
# What follows the prefix, for PostgreSQL and Python, and for SQLite.
NUMBER_PATTERN = f"^n({'|'.join(f'{n}[1-9][0-9]{{{more}}}' for n, more in _COUNTED)})$"
NUMBER_GLOBS = tuple(f"n{n}[1-9]{'[0-9]' * more}" for n, more in _COUNTED)


def require_prefix(prefix: str) -> str:
    if type(prefix) is not str or _PREFIX.fullmatch(prefix) is None:
        raise ValueError("prefix must be ASCII letters, digits and hyphens, ending in a hyphen.")
    return prefix


def numbered_session_id(prefix: str, number: int) -> str:
    require_prefix(prefix)
    if type(number) is not int or not 1 <= number <= LAST_NUMBER:
        raise ValueError(f"A numbered session ID needs a number from 1 to {LAST_NUMBER}.")
    return f"{prefix}n{len(str(number))}{number}"


def session_number(prefix: str, session_id: str) -> int | None:
    """The number ``session_id`` has under ``prefix``, or ``None`` when it has none."""

    if not session_id.startswith(prefix):
        return None
    numbered = session_id[len(prefix) :]
    return int(numbered[2:]) if re.fullmatch(NUMBER_PATTERN, numbered) else None


def bounds(prefix: str, before: int | None) -> tuple[str, str]:
    """The texts between which the IDs with a number, or one below ``before``, sort."""

    require_prefix(prefix)
    return f"{prefix}n", f"{prefix}o" if before is None else numbered_session_id(prefix, before)
