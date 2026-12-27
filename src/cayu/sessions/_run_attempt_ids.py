"""The session IDs that ``run_once(..., attempts=N)`` gives the attempts of one piece of work.

The first attempt has the ID of the work, attempt 10 has ``{id}~attempt-10``. Longer IDs of
one piece of work are later attempts, and those of one length sort by their number.
"""

from __future__ import annotations

import re

# The number after the prefix, for PostgreSQL and Python. SQLite says the same with globs.
NUMBER_PATTERN = "^([2-9]|[1-9][0-9]+)$"


def attempt_prefix(session_id: str) -> str:
    return f"{session_id}~attempt-"


def attempt_bounds(session_id: str) -> tuple[str, str]:
    """The texts between which the IDs of later attempts sort, whatever the collation."""

    prefix = attempt_prefix(session_id)
    return prefix, f"{prefix}a"


def attempt_number(session_id: str, attempt_id: str) -> int | None:
    """Which attempt at ``session_id`` has ``attempt_id``, or ``None`` when none has."""

    if attempt_id == session_id:
        return 1
    prefix = attempt_prefix(session_id)
    number = attempt_id.removeprefix(prefix)
    if number == attempt_id or re.fullmatch(NUMBER_PATTERN, number) is None:
        return None
    return int(number)
