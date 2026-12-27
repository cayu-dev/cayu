"""The one place where names that go into SQL are checked and quoted."""

from __future__ import annotations

import re

# PostgreSQL keeps 63 bytes of an identifier (NAMEDATALEN - 1) and drops the rest.
_NAME = re.compile(r"[a-z_][a-z0-9_]{0,62}")
_TAKEN_SCHEMAS = frozenset({"information_schema", "main", "temp"})
_TAKEN_PREFIXES = ("cayu_", "pg_", "sqlite_")

# Where a whole data move marks that it was kept (`cayu.whole_data_moves`).
DATA_MOVES = "cayu_data_moves"


def checked_name(value: str, field: str) -> str:
    """``value`` when both databases take it as an identifier and neither they nor Cayu use it."""

    if (
        not isinstance(value, str)
        or _NAME.fullmatch(value) is None
        or value.startswith(_TAKEN_PREFIXES)
        or (field == "schema" and value in _TAKEN_SCHEMAS)
    ):
        raise ValueError(
            f"{field} must be a lower-case identifier of at most 63 characters, such as 'app', "
            "that neither the database nor Cayu reserves."
        )
    return value


def quoted(*names: str) -> str:
    """The checked ``names`` as one quoted, dotted SQL identifier."""

    return ".".join(f'"{name}"' for name in names)
