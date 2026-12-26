"""Lay generated Python out as `ruff format` does, where a name decides a line's length.

A generated project passes `ruff format --check` as it is written. Most template lines have
one layout, but a line that holds a project, agent or tool name is as long as that name, so
its layout is chosen here. Ruff is a tool of the generated project, not a dependency of Cayu.
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Sequence

# Ruff's default, which generated projects use: they set no line length.
LINE_LENGTH = 88
_INDENT = "    "
# A module constant set to a plain string, on one line.
_STRING_CONSTANT_RE = re.compile(
    r"""^(?P<name>[A-Z_][A-Z0-9_]*) = (?P<value>"[^"\\\n]*"|'[^'\\\n]*')$""", re.MULTILINE
)


def wrap_long_constants(source: str) -> str:
    """Wrap ``NAME = "..."`` lines in parentheses when a value makes one too long."""

    def wrap(match: re.Match[str]) -> str:
        opening, wrapped = f"{match['name']} = (", f"{_INDENT}{match['value']}"
        # Ruff leaves the line as it is when parentheses wouldn't make it fit.
        if len(match[0]) <= LINE_LENGTH or max(len(opening), len(wrapped)) > LINE_LENGTH:
            return match[0]
        return f"{opening}\n{wrapped}\n)"

    return _STRING_CONSTANT_RE.sub(wrap, source)


def bracketed(
    head: str, items: Sequence[str], tail: str, *, indent: int = 0, comma: bool = False
) -> str:
    """``head`` + ``items`` + ``tail``, split at the bracket when it doesn't fit one line.

    ``indent`` is how far the caller indents the result, whose own first line starts at column
    0. ``comma`` puts each item on its own line, with a comma after the last one, whenever the
    line is split, as Ruff does for an import. A one-element tuple passes ``comma`` too, with
    its comma in ``tail`` when it fits.
    """

    joined = ", ".join(items)
    flat = f"{head}{joined}{tail}"
    if "\n" not in flat and indent + len(flat) <= LINE_LENGTH:
        return flat
    if comma or (
        len(items) > 1 and ("\n" in joined or indent + len(_INDENT) + len(joined) > LINE_LENGTH)
    ):
        joined = "".join(f"{item},\n" for item in items).rstrip("\n")
    return f"{head}\n{textwrap.indent(joined, _INDENT)}\n{tail.lstrip(',')}"


def from_import(module: str, *names: str) -> str:
    """``from module import names`` on one line, or one name a line in parentheses."""

    flat = f"from {module} import {', '.join(names)}"
    if len(flat) <= LINE_LENGTH:
        return flat
    return bracketed(f"from {module} import (", names, ")", comma=True)


def string_literal(value: str) -> str:
    """``repr(value)`` in the double quotes Ruff prefers."""

    literal = repr(value)
    if literal.startswith("'") and '"' not in value:
        return f'"{literal[1:-1]}"'
    return literal
