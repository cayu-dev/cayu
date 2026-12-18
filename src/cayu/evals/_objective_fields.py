"""Shared bounds and syntax for the two project documents."""

import re

from cayu.evals.corpus import _bounded_durable_text

PROJECT_OBJECTIVES_MAX_BYTES = 1 << 20
_MAX_ENTRIES = 256
_MAX_EVAL_TARGET_CHARS = 512
_EVAL_TARGET_PATTERN = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
    r":[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\Z",
    re.ASCII,
)


def _module_attribute(value: str, field_name: str) -> str:
    _bounded_durable_text(
        value, field_name, max_chars=_MAX_EVAL_TARGET_CHARS, nonblank=True, clean=True
    )
    if _EVAL_TARGET_PATTERN.fullmatch(value) is None:
        raise ValueError(f"`{field_name}` must use module:attribute syntax.")
    return value
