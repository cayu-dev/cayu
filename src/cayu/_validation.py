from __future__ import annotations

import json
import re
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from enum import Enum
from itertools import accumulate, islice
from math import isfinite
from types import MappingProxyType
from typing import Any, Literal, Never, cast

from pydantic import BaseModel, ValidationError

LABEL_MAX_KEY_CHARS = 128
LABEL_MAX_VALUE_CHARS = 512
LABEL_TEXT_LENGTH_UNIT: Literal["unicode_scalar_values"] = "unicode_scalar_values"
_RESERVED_LABEL_PREFIX = "cayu:"

EXECUTION_UNIT_ID_MAX_CHARS = 70
_EXECUTION_UNIT_ID_PATTERNS = {
    "model_step_id": re.compile(r"mstep_[0-9a-f]{32}\Z"),
    "model_attempt_id": re.compile(r"matt_[0-9a-f]{32}\Z"),
    "tool_round_id": re.compile(r"tround_[0-9a-f]{32}\Z"),
    "budget_limit_id": re.compile(r"blim_[0-9a-f]{64}\Z"),
}

MIN_DURABLE_JSON_INTEGER = -(2**63)
MAX_DURABLE_JSON_INTEGER = 2**63 - 1
# Public JSON contracts cross runtimes that represent numbers with IEEE-754
# doubles. Integers outside this range cannot make that trip exactly even
# though Cayu's durable stores can retain the wider signed-64-bit domain.
MAX_PORTABLE_JSON_INTEGER = 2**53 - 1
MAX_DURABLE_JSON_NESTING = 64
# Typed transcript records add at most six owned containers around a JSON leaf:
# terminal record, publication, messages, message, content, part. Payload limits
# remain unchanged; only explicit internal envelope callers use this ceiling.
MAX_DURABLE_JSON_ENVELOPE_NESTING = MAX_DURABLE_JSON_NESTING + 6
# Session ids are admitted up to this many UTF-8 bytes; records that copy one use it.
MAX_SESSION_ID_BYTES = 2048


@dataclass(frozen=True, slots=True)
class DurableJsonLimits:
    """Inclusive compact UTF-8 JSON limits for a single durable record."""

    max_bytes: int
    max_nodes: int
    max_nesting: int = 64


DURABLE_DOCUMENT_LIMITS = DurableJsonLimits(16 * 1024 * 1024, 250_000)
DURABLE_METADATA_LIMITS = DurableJsonLimits(256 * 1024, 50_000)
SESSION_METADATA_LIMITS = DurableJsonLimits(1024 * 1024, 100_000)
DURABLE_EVENT_LIMITS = DurableJsonLimits(2 * 1024 * 1024, 100_000)
SESSION_LABEL_MAX_ENTRIES = 200
# The walker counts the object, each key, and each value as nodes.
SESSION_LABEL_LIMITS = DurableJsonLimits(
    128 * 1024,
    1 + (2 * SESSION_LABEL_MAX_ENTRIES),
)


def revalidate_model_input(value: Any, *model_types: type[BaseModel]) -> Any:
    """Reconstruct an already-validated model while leaving raw input unchanged.

    Pydantic normally accepts a model instance for a nested field by reference.
    Public snapshot contracts use this helper in ``mode="before"`` validators
    so caller-owned instances are detached and revalidated just like raw
    mappings. Private model attributes are intentionally not preserved; values
    whose runtime provenance is part of their contract need a dedicated copier.
    """

    for model_type in model_types:
        if isinstance(value, model_type):
            return model_type.model_validate(_model_instance_python_input(value))
    return value


def revalidate_model_inputs(
    value: Any,
    *model_types: type[BaseModel],
    maximum: int | None = None,
    field_name: str = "value",
) -> Any:
    """Reconstruct validated models inside one optionally bounded iterable input."""

    if (
        value is None
        or isinstance(value, (str, bytes, bytearray, Mapping, BaseModel))
        or not isinstance(value, Iterable)
    ):
        return value
    if maximum is None:
        items = value
    else:
        if type(maximum) is not int or maximum < 0:
            raise ValueError("maximum must be a non-negative integer.")
        items = tuple(islice(value, maximum + 1))
        if len(items) > maximum:
            raise ValueError(f"{field_name} must contain at most {maximum} values.")
    return tuple(revalidate_model_input(item, *model_types) for item in items)


def _model_instance_python_input(value: BaseModel) -> dict[str, Any]:
    """Dump a model for validation without dropping excluded nested fields."""

    nested_fields: dict[str, Any] = {}
    for field_name, field_info in type(value).model_fields.items():
        field_value = getattr(value, field_name)
        if field_info.exclude or isinstance(field_value, (BaseModel, Mapping, list, tuple)):
            nested_fields[field_name] = field_value
    document = value.model_dump(
        mode="python",
        warnings=False,
        exclude=set(nested_fields),
    )
    for field_name, field_value in nested_fields.items():
        document[field_name] = _nested_model_python_input(field_value)
    return document


def _nested_model_python_input(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _model_instance_python_input(value)
    if isinstance(value, Mapping):
        return {key: _nested_mapping_python_input(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_nested_model_python_input(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_nested_model_python_input(item) for item in value)
    return value


def _nested_mapping_python_input(value: Any) -> Any:
    """Thaw recursively immutable containers nested inside mapping fields."""

    if isinstance(value, BaseModel):
        return _model_instance_python_input(value)
    if isinstance(value, Mapping):
        return {key: _nested_mapping_python_input(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_nested_mapping_python_input(item) for item in value]
    return value


_MAX_DURABLE_ERROR_FIELD_CHARS = 128
_MAX_DURABLE_ERROR_PATH_CHARS = 512
_DURABLE_ERROR_MESSAGES = {
    "invalid_text_type": "must be a string.",
    "invalid_json_type": "must contain JSON-compatible values.",
    "invalid_json_object": "must be a JSON object.",
    "invalid_json_key": "JSON object keys must be strings.",
    "duplicate_json_key": "must not contain duplicate JSON object keys.",
    "nul_character": "must not contain NUL characters.",
    "unicode_surrogate": "must not contain Unicode surrogate code points.",
    "non_finite_number": "must contain finite JSON numbers.",
    "integer_out_of_range": "must contain signed 64-bit JSON integers.",
    "integral_float_out_of_range": (
        "must not contain integral floating-point values outside the signed 64-bit range."
    ),
    "circular_reference": "must not contain circular references.",
    "nesting_too_deep": (f"must not exceed {MAX_DURABLE_JSON_NESTING} levels of JSON nesting."),
    "too_many_json_nodes": "must not exceed the configured JSON node limit.",
    "json_value_too_large": "must not exceed the configured encoded JSON byte limit.",
    "too_many_json_entries": "must not exceed the configured JSON container entry limit.",
}
# JSON string sizing in C-level operations. Characters escaped as a two-byte
# sequence, other control characters escaped as \\u00XX, and characters that a
# durable value must never contain.
_JSON_SHORT_ESCAPES = ('"', "\\", "\b", "\f", "\n", "\r", "\t")
_JSON_OTHER_CONTROL_RE = re.compile(r"[\x00-\x07\x0b\x0e-\x1f]")
_NONPORTABLE_STRING_RE = re.compile(r"[\x00\ud800-\udfff]")
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
_JSON_ESCAPED_OR_NONPORTABLE_RE = re.compile(r'[\x00-\x1f"\\\ud800-\udfff]')
_DURABLE_STRING_CHUNK_CHARS = 4096
_ASCII_ESCAPED_BMP_RE = re.compile(r"[\x7f-\uffff]")
_ASTRAL_RE = re.compile(r"[\U00010000-\U0010ffff]")


def _json_string_body_size(text: str, *, ensure_ascii: bool = False) -> int:
    """Return the escaped JSON size of ``text`` without quotes, one pass per rule.

    Matches the per-character accounting used for durable bounds: short escapes
    cost 2, other control characters 6, and other characters their UTF-8 size
    (or 6/12 for escaped non-ASCII when ``ensure_ascii``).
    """

    size = len(text)
    size += sum(text.count(character) for character in _JSON_SHORT_ESCAPES)
    size += 5 * len(_JSON_OTHER_CONTROL_RE.findall(text))
    if ensure_ascii:
        size += 5 * len(_ASCII_ESCAPED_BMP_RE.findall(text))
        size += 11 * len(_ASTRAL_RE.findall(text))
    elif not text.isascii():
        size += len(text.encode("utf-8", "surrogatepass")) - len(text)
    return size


_DURABLE_ERROR_PATH_RE = re.compile(
    r"\$(?:/(?:[0-9]+|#[0-9]+)(?:/key)?)*",
    flags=re.ASCII,
)


class DurableValueError(ValueError):
    """A stable, backend-independent portable-value validation failure.

    ``field_name`` is a caller-supplied boundary label and ``path`` is an
    input-value-independent location generated by the validator. Both are
    bounded and reduced to printable ASCII before entering the exception
    message, so malformed data cannot poison logs or durable error records.
    """

    code: str
    field_name: str
    path: str

    def __init__(
        self,
        code: str,
        field_name: str,
        *,
        path: str = "$",
        limit: int | None = None,
        observed_lower_bound: int | None = None,
    ) -> None:
        try:
            detail = _DURABLE_ERROR_MESSAGES[code]
        except KeyError as exc:
            raise ValueError("Unknown durable value error code.") from exc
        self.code = code
        self.field_name = _bounded_ascii_label(
            field_name,
            limit=_MAX_DURABLE_ERROR_FIELD_CHARS,
            fallback="value",
        )
        self.path = _bounded_ascii_label(
            path,
            limit=_MAX_DURABLE_ERROR_PATH_CHARS,
            fallback="$",
        )
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("Durable limit must be a non-negative integer.")
        if observed_lower_bound is not None and (
            type(observed_lower_bound) is not int or limit is None or observed_lower_bound <= limit
        ):
            raise ValueError("Durable observed lower bound must exceed the limit.")
        self.limit = limit
        self.observed_lower_bound = observed_lower_bound
        self.dimension = {
            "json_value_too_large": "bytes",
            "nesting_too_deep": "depth",
            "too_many_json_nodes": "nodes",
            "too_many_json_entries": "entries",
        }.get(code)
        if code == "nesting_too_deep" and limit is not None:
            detail = "must not exceed the configured JSON nesting limit."
        bounds = (
            "" if limit is None else f"; limit={limit}; observed_lower_bound={observed_lower_bound}"
        )
        super().__init__(
            f"`{self.field_name}` {detail} [code={self.code}; path={self.path}{bounds}]"
        )

    def __reduce__(self):
        return _restore_durable_value_error, (
            self.code,
            self.field_name,
            self.path,
            self.limit,
            self.observed_lower_bound,
        )


def _restore_durable_value_error(
    code: str,
    field_name: str,
    path: str,
    limit: int | None,
    observed_lower_bound: int | None,
) -> DurableValueError:
    return DurableValueError(
        code, field_name, path=path, limit=limit, observed_lower_bound=observed_lower_bound
    )


def extract_durable_value_error(exc: BaseException) -> DurableValueError | None:
    """Return a trusted direct or Pydantic-wrapped durable-value failure.

    The helper reads Pydantic's structured error context without rendering the
    exception or requesting its rejected input. Public subclasses are
    provider-controlled and may override attribute access, so they collapse to
    a fresh runtime-owned fallback without reading any subclass state.
    """

    if type(exc) is DurableValueError:
        return exc
    if _is_durable_value_error_instance(exc):
        return DurableValueError("invalid_json_type", "value")
    if type(exc) is not ValidationError:
        return None
    try:
        errors = exc.errors(
            include_url=False,
            include_context=True,
            include_input=False,
        )
    except BaseException:
        return None
    if type(errors) is not list:
        return None
    for error in errors:
        if type(error) is not dict:
            continue
        context = error.get("ctx")
        if type(context) is not dict:
            continue
        wrapped = context.get("error")
        if type(wrapped) is DurableValueError:
            return wrapped
        if _is_durable_value_error_instance(wrapped):
            return DurableValueError("invalid_json_type", "value")
    return None


def _is_durable_value_error_instance(value: object) -> bool:
    """Check the actual type hierarchy without consulting ``value.__class__``."""

    try:
        hierarchy = type.__getattribute__(type(value), "__mro__")
    except BaseException:
        return False
    return any(base is DurableValueError for base in hierarchy)


def safe_durable_value_error_details(error: DurableValueError) -> tuple[str, str]:
    """Return bounded, trusted details suitable for durable diagnostics.

    ``DurableValueError`` is public and ordinary exception attributes are
    mutable. Runtime boundaries must therefore treat even an extracted error
    as caller-controlled rather than persisting its attributes verbatim.
    Subclasses and malformed base instances collapse to constant diagnostics;
    provider-overridable attribute access is never invoked.
    """

    fallback = ("invalid_json_type", "$")
    if type(error) is not DurableValueError:
        return fallback
    try:
        attributes = object.__getattribute__(error, "__dict__")
        if type(attributes) is not dict:
            return fallback
        code = dict.get(attributes, "code")
        path = dict.get(attributes, "path")
        if type(code) is not str or code not in _DURABLE_ERROR_MESSAGES:
            code = "invalid_json_type"
        if (
            type(path) is not str
            or len(path) > _MAX_DURABLE_ERROR_PATH_CHARS
            or _DURABLE_ERROR_PATH_RE.fullmatch(path) is None
        ):
            path = "$"
        return code, path
    except BaseException:
        return fallback


def safe_durable_value_error_bounds(
    error: DurableValueError,
) -> tuple[int | None, int | None]:
    """Return only validated numeric bounds for a durable diagnostic."""

    if type(error) is not DurableValueError:
        return None, None
    try:
        attributes = object.__getattribute__(error, "__dict__")
        if type(attributes) is not dict:
            return None, None
        limit = dict.get(attributes, "limit")
        observed = dict.get(attributes, "observed_lower_bound")
        if type(limit) is not int or not 0 <= limit <= MAX_DURABLE_JSON_INTEGER:
            return None, None
        if type(observed) is not int or not limit < observed <= MAX_DURABLE_JSON_INTEGER:
            observed = None
        return limit, observed
    except BaseException:
        return None, None


def parse_durable_json_integer_literal(value: str, field_name: str) -> int:
    """Parse one JSON integer literal within the shared signed-int64 contract.

    ``json.loads`` otherwise delegates arbitrarily large literals to Python's
    bigint parser. Besides accepting values that PostgreSQL JSONB cannot round
    trip through Cayu's durable contract, that can surface interpreter-specific
    digit-limit errors. Compare the short decimal representation before calling
    ``int`` so every ingress boundary rejects the same values deterministically.
    """

    if type(value) is not str:
        raise DurableValueError("invalid_text_type", field_name)
    negative = value.startswith("-")
    digits = value[1:] if negative else value
    limit = str(-MIN_DURABLE_JSON_INTEGER if negative else MAX_DURABLE_JSON_INTEGER)
    if len(digits) > len(limit) or (len(digits) == len(limit) and digits > limit):
        raise DurableValueError("integer_out_of_range", field_name)
    # The JSON decoder guarantees integer syntax. Keep this helper safe for
    # direct callers too, without ever delegating malformed text to ``int``.
    if not digits or not digits.isascii() or not digits.isdecimal():
        raise DurableValueError("invalid_json_type", field_name)
    return int(value)


def reject_nonportable_json_constant(value: str, field_name: str) -> Never:
    """Reject JSON's non-standard NaN/Infinity spellings without echoing one."""

    del value
    raise DurableValueError("non_finite_number", field_name)


def durable_json_object_from_pairs(
    pairs: list[tuple[str, Any]],
    field_name: str,
) -> dict[str, Any]:
    """Build a JSON object while rejecting duplicate or non-portable keys."""

    result: dict[str, Any] = {}
    for key, value in pairs:
        if type(key) is not str:
            raise DurableValueError("invalid_json_key", field_name)
        require_durable_text(key, field_name)
        if key in result:
            # Never echo the caller-controlled key: it can be a secret and JSON
            # duplicate handling otherwise varies between parsers/backends.
            raise DurableValueError("duplicate_json_key", field_name)
        result[key] = value
    return result


def _bounded_ascii_label(value: object, *, limit: int, fallback: str) -> str:
    if type(value) is not str or not value:
        return fallback
    truncated = len(value) > limit
    prefix = value[: limit - 3] if truncated else value
    # Generated JSON paths are already printable ASCII. Avoid a Python
    # character walk at every node, and never scan an omitted label suffix.
    safe = (
        prefix
        if prefix.isascii() and prefix.isprintable()
        else "".join(char if 0x20 <= ord(char) <= 0x7E else "?" for char in prefix)
    )
    return safe + "..." if truncated else safe


class FrozenJsonDict(Mapping[str, Any]):
    """An immutable JSON object with mapping-compatible reads."""

    _data: Mapping[str, Any]
    __slots__ = ("_data",)

    def __init__(self, values: Mapping[str, Any] | Iterable[tuple[str, Any]] = ()) -> None:
        object.__setattr__(self, "_data", MappingProxyType(dict(values)))

    def __setattr__(self, name: str, value: Any) -> Never:
        _raise_frozen_json_mutation()

    def __delattr__(self, name: str) -> Never:
        _raise_frozen_json_mutation()

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return repr(dict(self._data))

    def __delitem__(self, key: str, /) -> None:
        _raise_frozen_json_mutation()

    def __ior__(self, value: Any, /) -> Never:
        _raise_frozen_json_mutation()

    def __setitem__(self, key: str, value: Any, /) -> None:
        _raise_frozen_json_mutation()

    def clear(self) -> None:
        _raise_frozen_json_mutation()

    def pop(self, key: str, default: Any = None, /) -> Any:
        _raise_frozen_json_mutation()

    def popitem(self) -> tuple[str, Any]:
        _raise_frozen_json_mutation()

    def setdefault(self, key: str, default: Any = None, /) -> Any:
        _raise_frozen_json_mutation()

    def update(self, *args: Any, **kwargs: Any) -> None:
        _raise_frozen_json_mutation()

    def __copy__(self) -> FrozenJsonDict:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> FrozenJsonDict:
        return self

    def __reduce__(self):
        return type(self), (tuple(self._data.items()),)


class FrozenJsonList(Sequence[Any]):
    """An immutable JSON array with sequence-compatible reads."""

    _items: tuple[Any, ...]
    __slots__ = ("_items",)

    def __init__(self, values: Iterable[Any] = ()) -> None:
        object.__setattr__(self, "_items", tuple(values))

    def __setattr__(self, name: str, value: Any) -> Never:
        _raise_frozen_json_mutation()

    def __delattr__(self, name: str) -> Never:
        _raise_frozen_json_mutation()

    def __getitem__(self, index: int | slice) -> Any:
        value = self._items[index]
        if isinstance(index, slice):
            return type(self)(value)
        return value

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def __repr__(self) -> str:
        return repr(list(self._items))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Sequence) or isinstance(other, str | bytes | bytearray):
            return False
        return tuple(self._items) == tuple(other)

    def __delitem__(self, key: Any, /) -> None:
        _raise_frozen_json_mutation()

    def __iadd__(self, value: Any, /) -> Never:
        _raise_frozen_json_mutation()

    def __imul__(self, value: Any, /) -> Never:
        _raise_frozen_json_mutation()

    def __setitem__(self, key: Any, value: Any, /) -> None:
        _raise_frozen_json_mutation()

    def append(self, value: Any, /) -> None:
        _raise_frozen_json_mutation()

    def clear(self) -> None:
        _raise_frozen_json_mutation()

    def extend(self, values: Any, /) -> None:
        _raise_frozen_json_mutation()

    def insert(self, index: Any, value: Any, /) -> None:
        _raise_frozen_json_mutation()

    def pop(self, index: Any = -1, /) -> Any:
        _raise_frozen_json_mutation()

    def remove(self, value: Any, /) -> None:
        _raise_frozen_json_mutation()

    def reverse(self) -> None:
        _raise_frozen_json_mutation()

    def sort(self, *, key: Any = None, reverse: bool = False) -> None:
        _raise_frozen_json_mutation()

    def __copy__(self) -> FrozenJsonList:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> FrozenJsonList:
        return self

    def __reduce__(self):
        return type(self), (self._items,)


def _raise_frozen_json_mutation() -> Never:
    raise TypeError("Frozen JSON values cannot be mutated.")


def require_nonblank(value: str, field_name: str) -> str:
    if type(value) is not str:
        raise ValueError(f"`{field_name}` must be a string.")
    if not value.strip():
        raise ValueError(f"`{field_name}` cannot be blank.")
    return value


def require_clean_nonblank(value: str, field_name: str) -> str:
    value = require_nonblank(value, field_name)
    if value != value.strip():
        raise ValueError(f"`{field_name}` must not start or end with whitespace.")
    return value


def _contains_surrogate(value: str) -> bool:
    return not value.isascii() and _SURROGATE_RE.search(value) is not None


def require_unicode_scalar_text(value: str, field_name: str) -> str:
    """Reject lone UTF-16 surrogate code points from a validated string."""

    if type(value) is not str:
        raise ValueError(f"`{field_name}` must be a string.")
    if _contains_surrogate(value):
        raise ValueError(f"`{field_name}` must not contain Unicode surrogate code points.")
    return value


def require_durable_text(value: str, field_name: str) -> str:
    """Return text that can cross every supported durable JSON boundary."""

    return _require_durable_text(value, field_name, path="$")


def require_durable_nonblank(value: str, field_name: str) -> str:
    """Return portable durable text that is not blank."""

    return require_nonblank(require_durable_text(value, field_name), field_name)


def require_durable_clean_nonblank(value: str, field_name: str) -> str:
    """Return portable durable text without surrounding whitespace."""

    return require_clean_nonblank(require_durable_text(value, field_name), field_name)


#: The ISO 8601 date forms `datetime.fromisoformat` reads, and what may follow one: nothing, or
#: a time, but not one of 3, 5 or 7 digits without colons, whose last digit it would drop.
_ISO_DATE = re.compile(
    r"(?:[0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{8}|[0-9]{4}-W[0-9]{2}(?:-[0-9])?|[0-9]{4}W[0-9]{2,3})"
    r"(?:[Tt _](?!(?:[0-9]{3}|[0-9]{5}|[0-9]{7})(?![0-9:]))|\Z)"
)


def parse_iso_time(value: str) -> datetime:
    """``value`` read by `datetime.fromisoformat`, or ``ValueError`` where that misreads it.

    It takes any character for the one between date and time, so `20260630120000Z` loses a
    digit and becomes 20:00. It drops the last digit of `T13000Z`, and ignores what follows a
    NUL.
    """

    value = value.strip()
    if _ISO_DATE.match(value) is None or "\x00" in value:
        raise ValueError("Not an ISO 8601 time.")
    return datetime.fromisoformat(value)


def require_zoned_time(value: str, field_name: str) -> datetime:
    """``value``, an ISO 8601 time with a timezone, as a person or a client writes one."""

    try:
        parsed = parse_iso_time(value)
    except ValueError:
        raise ValueError(f"{field_name} must be an ISO 8601 time.") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must include a timezone, such as Z or +00:00.")
    return parsed


def require_execution_unit_id(value: str, field_name: str) -> str:
    """Return one canonical, portable Cayu execution-unit identifier."""

    pattern = _EXECUTION_UNIT_ID_PATTERNS.get(field_name)
    if pattern is None:
        raise ValueError("Unknown execution-unit identity field.")
    value = require_durable_clean_nonblank(value, field_name)
    if pattern.fullmatch(value) is None:
        raise ValueError(f"{field_name} is not a valid Cayu execution-unit identifier.")
    return value


def _require_durable_text(value: Any, field_name: str, *, path: str) -> str:
    if type(value) is not str:
        raise DurableValueError("invalid_text_type", field_name, path=path)
    if "\x00" in value:
        raise DurableValueError("nul_character", field_name, path=path)
    if _contains_surrogate(value):
        raise DurableValueError("unicode_surrogate", field_name, path=path)
    return value


def require_unicode_scalar_json(value: Any, field_name: str) -> Any:
    """Reject lone UTF-16 surrogates recursively from a JSON-compatible value."""

    if type(value) is str:
        return require_unicode_scalar_text(value, field_name)
    if type(value) is list:
        for index, item in enumerate(value):
            require_unicode_scalar_json(item, f"{field_name}[{index}]")
        return value
    if type(value) is dict:
        for key, item in value.items():
            require_unicode_scalar_text(key, f"{field_name} key")
            require_unicode_scalar_json(item, f"{field_name}.{key}")
        return value
    return value


def require_durable_json_text(value: Any, field_name: str) -> Any:
    """Reject strings that cannot round-trip through every durable JSON store."""

    if type(value) is str:
        require_unicode_scalar_text(value, field_name)
        if "\x00" in value:
            raise ValueError(f"`{field_name}` must not contain NUL characters.")
        return value
    if type(value) is list:
        for index, item in enumerate(value):
            require_durable_json_text(item, f"{field_name}[{index}]")
        return value
    if type(value) is dict:
        for key, item in value.items():
            require_durable_json_text(key, f"{field_name} key")
            require_durable_json_text(item, f"{field_name}.{key}")
        return value
    return value


def freeze_json_value(value: Any) -> Any:
    """Recursively freeze an already validated JSON-compatible value."""

    if type(value) is FrozenJsonDict or type(value) is FrozenJsonList:
        return value
    if type(value) is dict:
        return FrozenJsonDict({key: freeze_json_value(item) for key, item in value.items()})
    if type(value) is list:
        return FrozenJsonList(freeze_json_value(item) for item in value)
    return value


def thaw_json_value(value: Any) -> Any:
    """Return ordinary JSON containers from recursively frozen JSON data."""

    if type(value) is FrozenJsonDict:
        return {key: thaw_json_value(item) for key, item in value.items()}
    if type(value) is FrozenJsonList:
        return [thaw_json_value(item) for item in value]
    if type(value) is dict:
        return {key: thaw_json_value(item) for key, item in value.items()}
    if type(value) is list:
        return [thaw_json_value(item) for item in value]
    return value


class JsonUtf8SizeCounter:
    """Count compact JSON UTF-8 bytes without building the serialized value."""

    def __init__(
        self,
        limit: int,
        *,
        ensure_ascii: bool = False,
        canonical_durable_numbers: bool = False,
    ) -> None:
        if type(limit) is not int or limit < 0:
            raise ValueError("limit must be a non-negative integer.")
        if type(ensure_ascii) is not bool:
            raise TypeError("ensure_ascii must be a boolean.")
        if type(canonical_durable_numbers) is not bool:
            raise TypeError("canonical_durable_numbers must be a boolean.")
        self.remaining = limit
        self.ensure_ascii = ensure_ascii
        self.canonical_durable_numbers = canonical_durable_numbers
        self.exceeded_limit = False
        self.encountered_unsupported_value = False

    def _consume(self, count: int) -> bool:
        self.remaining -= count
        if self.remaining < 0:
            self.exceeded_limit = True
            return False
        return True

    def _string(self, value: str) -> bool:
        if not self._consume(2):  # opening and closing quotes
            return False
        # Bound temporary allocation and stop sizing after the budget is spent.
        # Keep scalar accounting for the crossing chunk so remaining stays exact.
        for offset in range(0, len(value), 4096):
            chunk = value[offset : offset + 4096]
            size = _json_string_body_size(chunk, ensure_ascii=self.ensure_ascii)
            if size <= self.remaining:
                self._consume(size)
                continue
            for character in chunk:
                codepoint = ord(character)
                if character in {'"', "\\"} or character in "\b\f\n\r\t":
                    size = 2
                elif codepoint < 0x20 or (self.ensure_ascii and 0x7F <= codepoint < 0x10000):
                    size = 6
                elif self.ensure_ascii and codepoint >= 0x10000:
                    size = 12
                elif codepoint < 0x80:
                    size = 1
                elif codepoint < 0x800:
                    size = 2
                elif codepoint < 0x10000:
                    size = 3
                else:
                    size = 4
                if not self._consume(size):
                    return False
        return True

    def value(self, value: Any) -> bool:
        if value is None:
            return self._consume(4)
        if value is True:
            return self._consume(4)
        if value is False:
            return self._consume(5)
        if isinstance(value, str):
            return self._string(value)
        if isinstance(value, datetime):
            # ``+00:00`` is five bytes longer than Pydantic's UTC ``Z`` form, so
            # this intentionally provides a conservative upper bound.
            return self._string(value.isoformat())
        if isinstance(value, date):
            return self._string(value.isoformat())
        if type(value) in {int, float}:
            try:
                rendered = (
                    _canonical_durable_json_text(value)
                    if self.canonical_durable_numbers
                    else str(value)
                )
            except (AssertionError, OverflowError, ValueError):
                # CPython bounds decimal conversion of very large integers. A
                # size preflight must fail closed instead of leaking that raw
                # interpreter error past a caller expecting a bounded result.
                self.encountered_unsupported_value = True
                return False
            return self._consume(len(rendered.encode("utf-8")))
        if isinstance(value, Decimal):
            try:
                rendered = str(value)
            except (OverflowError, ValueError):
                self.encountered_unsupported_value = True
                return False
            # Pydantic JSON serializes Decimals as strings.
            return self._string(rendered)
        if isinstance(value, BaseModel):
            fields = type(value).model_fields
            if not self._consume(2):
                return False
            retained_fields: list[tuple[str, Any, Any]] = []
            for name, field in fields.items():
                field_value = getattr(value, name)
                exclude_if = getattr(field, "exclude_if", None)
                if field.exclude is True or (exclude_if is not None and exclude_if(field_value)):
                    continue
                retained_fields.append((name, field, field_value))
            for index, (name, field, field_value) in enumerate(retained_fields):
                if index and not self._consume(1):
                    return False
                key = field.serialization_alias or field.alias or name
                if not self._string(key) or not self._consume(1):
                    return False
                if not self.value(field_value):
                    return False
            return True
        if isinstance(value, Mapping):
            if not self._consume(2):
                return False
            for index, (key, item) in enumerate(value.items()):
                if index and not self._consume(1):
                    return False
                if not self._string(str(key)) or not self._consume(1):
                    return False
                if not self.value(item):
                    return False
            return True
        if isinstance(value, (list, tuple)) or type(value) is FrozenJsonList:
            if not self._consume(2):
                return False
            for index, item in enumerate(value):
                if index and not self._consume(1):
                    return False
                if not self.value(item):
                    return False
            return True
        self.encountered_unsupported_value = True
        return False


_DURABLE_JSON_CONTAINER_TYPES = frozenset({dict, FrozenJsonDict, FrozenJsonList})
_DURABLE_JSON_OBJECT_TYPES = frozenset({dict, FrozenJsonDict})


@dataclass(slots=True)
class _BoundedDurableJsonFrame:
    value_id: int
    items: Iterator[Any]
    is_object: bool
    path: str
    item_count: int = 0
    copied: Any = None
    key: str | None = None


def inspect_bounded_durable_json(
    value: Any,
    field_name: str,
    *,
    max_bytes: int,
    max_nodes: int,
    max_nesting: int = MAX_DURABLE_JSON_NESTING,
    max_object_entries: int | None = None,
    max_array_entries: int | None = None,
    canonical_numbers: bool = True,
    allow_models: bool = False,
    allow_tuples: bool = False,
) -> None:
    """Validate and size one durable JSON value without recursively copying it.

    The iterative walk is used before process-boundary serialization so deeply
    nested or oversized caller data cannot first allocate a complete defensive
    copy or exhaust Python's recursion limit.
    """

    _walk_bounded_durable_json(
        value,
        field_name,
        max_bytes=max_bytes,
        max_nodes=max_nodes,
        max_nesting=max_nesting,
        max_object_entries=max_object_entries,
        max_array_entries=max_array_entries,
        detach=False,
        canonical_numbers=canonical_numbers,
        allow_tuples=allow_tuples,
        allow_models=allow_models,
    )


def measure_durable_json(
    value: Any,
    field_name: str,
    *,
    limits: DurableJsonLimits = DURABLE_DOCUMENT_LIMITS,
) -> tuple[int, int]:
    """Validate one durable JSON value and return its size and node count as the walk counts them.

    These are the numbers ``limits`` bounds, so parts measured apart can be
    checked against one whole document's limits.
    """

    measured: list[int] = []
    _walk_bounded_durable_json(
        value,
        field_name,
        max_bytes=limits.max_bytes,
        max_nodes=limits.max_nodes,
        max_nesting=limits.max_nesting,
        max_object_entries=None,
        max_array_entries=None,
        detach=False,
        canonical_numbers=False,
        measured=measured,
    )
    return measured[0], measured[1]


def _walk_bounded_durable_json(
    value: Any,
    field_name: str,
    *,
    max_bytes: int,
    max_nodes: int,
    max_nesting: int,
    max_object_entries: int | None,
    max_array_entries: int | None,
    detach: bool,
    canonical_numbers: bool,
    allow_tuples: bool = False,
    allow_models: bool = False,
    fractional_floats: list[float] | None = None,
    measured: list[int] | None = None,
) -> Any:
    """Validate one value, and copy it when ``detach``.

    Almost every record is a plain, valid tree of exact dicts and lists, and is
    admitted in one quick pass. The ordered walk decides everything else, so
    every refusal and its path come from there.
    """

    if (
        type(value) in _PLAIN_JSON_CONTAINER_TYPES
        and max_object_entries is None
        and max_array_entries is None
        and type(max_bytes) is int
        and type(max_nodes) is int
        and type(max_nesting) is int
        and 0 < max_nesting <= MAX_DURABLE_JSON_ENVELOPE_NESTING
    ):
        plain = _PlainJsonPass(
            # Every node takes at least one byte, so a small byte limit also
            # bounds how much of a large value this pass looks at.
            max_nodes=min(max_nodes, max_bytes),
            max_nesting=max_nesting,
            detach=detach,
            canonical_numbers=canonical_numbers,
        )
        try:
            copied = plain.container(value, 1)
        except RuntimeError:
            # Too deep for the caller's stack, or changed while it was read.
            copied = _NOT_PLAIN_JSON
        if copied is not _NOT_PLAIN_JSON:
            size = plain.size_within(max_bytes)
            if size is not None:
                if fractional_floats is not None:
                    fractional_floats.extend(plain.fractional_floats)
                if measured is not None:
                    measured[:] = (size, plain.node_count)
                return copied
    return _walk_ordered_durable_json(
        value,
        field_name,
        max_bytes=max_bytes,
        max_nodes=max_nodes,
        max_nesting=max_nesting,
        max_object_entries=max_object_entries,
        max_array_entries=max_array_entries,
        detach=detach,
        canonical_numbers=canonical_numbers,
        allow_tuples=allow_tuples,
        allow_models=allow_models,
        fractional_floats=fractional_floats,
        measured=measured,
    )


_NOT_PLAIN_JSON = object()
_PLAIN_JSON_CONTAINER_TYPES = frozenset({dict, list})


class _PlainJsonPass:
    """One pass over exact dicts, lists and scalars that gives up on anything else.

    It counts nodes and bytes as the ordered walk does, but sizes the strings at the end,
    many short ones at a time. It reads every container from a copy of its own, so what it
    counts and returns stays the same when another thread changes the source meanwhile.
    """

    __slots__ = (
        "canonical_numbers",
        "detach",
        "fractional_floats",
        "max_nesting",
        "max_nodes",
        "node_count",
        "size",
        "strings",
    )

    def __init__(
        self, *, max_nodes: int, max_nesting: int, detach: bool, canonical_numbers: bool
    ) -> None:
        self.max_nodes = max_nodes
        self.max_nesting = max_nesting
        self.detach = detach
        self.canonical_numbers = canonical_numbers
        self.node_count = 1
        self.size = 0
        self.strings: list[str] = []
        self.fractional_floats: list[float] = []

    def container(self, value: Any, depth: int) -> Any:
        """Return the copy (``None`` without ``detach``) or ``_NOT_PLAIN_JSON``."""

        # Before copying it: a refused value isn't copied to its end.
        if self.node_count + len(value) > self.max_nodes or depth > self.max_nesting:
            return _NOT_PLAIN_JSON
        copied: Any = value.copy()
        count = len(copied)
        self.node_count += count
        if self.node_count > self.max_nodes:
            return _NOT_PLAIN_JSON
        # The brackets and commas, and in an object the colons.
        size = 2 + max(count - 1, 0)
        add_string = self.strings.append
        is_object = type(copied) is dict
        if is_object:
            size += count
        entries: Iterable[tuple[Any, Any]] = copied.items() if is_object else enumerate(copied)
        for key, item in entries:
            if is_object:
                if type(key) is not str:
                    return _NOT_PLAIN_JSON
                add_string(key)
            item_type = type(item)
            if item_type is str:
                add_string(item)
            elif item is None:
                size += 4
            elif item_type is bool:
                size += 4 if item else 5
            elif item_type is int:
                if not MIN_DURABLE_JSON_INTEGER <= item <= MAX_DURABLE_JSON_INTEGER:
                    return _NOT_PLAIN_JSON
                size += len(str(item))
            elif item_type in _PLAIN_JSON_CONTAINER_TYPES:
                item = self.container(item, depth + 1)
                if item is _NOT_PLAIN_JSON:
                    return item
                # An entry keeps its key, so this doesn't disturb the iteration.
                copied[key] = item
            elif item_type is float and isfinite(item):
                if item.is_integer():
                    if not MIN_DURABLE_JSON_INTEGER <= item <= MAX_DURABLE_JSON_INTEGER:
                        return _NOT_PLAIN_JSON
                    item = int(item)
                    copied[key] = item
                else:
                    self.fractional_floats.append(item)
                size += len(
                    _canonical_durable_json_text(item)
                    if self.canonical_numbers
                    else json.dumps(item)
                )
            else:
                return _NOT_PLAIN_JSON
        self.size += size
        return copied if self.detach else None

    def size_within(self, max_bytes: int) -> int | None:
        """The whole value's size, or ``None`` when a string or the size is refused."""

        strings = self.strings
        size = self.size + 2 * len(strings)
        # A character takes at least one byte.
        if size + sum(map(len, strings)) > max_bytes:
            return None
        # As in the ordered walk, no more text than this is joined or searched at a time.
        # It has room for as many strings of one character.
        chunk = _DURABLE_STRING_CHUNK_CHARS
        for first in range(0, len(strings), chunk):
            some = strings[first : first + chunk]
            ends = list(accumulate(map(len, some)))
            start = done = 0
            while start < len(some):
                stop = bisect_right(ends, done + chunk, start)
                if stop > start:
                    joined = "".join(some[start:stop])
                else:
                    # Longer than a chunk by itself.
                    joined, stop = some[start], start + 1
                for offset in range(0, len(joined), chunk):
                    text = joined[offset : offset + chunk]
                    if _JSON_ESCAPED_OR_NONPORTABLE_RE.search(text) is None:
                        size += len(text) if text.isascii() else len(text.encode("utf-8"))
                    elif _NONPORTABLE_STRING_RE.search(text) is None:
                        size += _json_string_body_size(text)
                    else:
                        return None
                    if size > max_bytes:
                        return None
                start, done = stop, ends[stop - 1]
        return size if size <= max_bytes else None


def _walk_ordered_durable_json(
    value: Any,
    field_name: str,
    *,
    max_bytes: int,
    max_nodes: int,
    max_nesting: int,
    max_object_entries: int | None,
    max_array_entries: int | None,
    detach: bool,
    canonical_numbers: bool,
    allow_tuples: bool = False,
    allow_models: bool = False,
    fractional_floats: list[float] | None = None,
    measured: list[int] | None = None,
) -> Any:
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("max_bytes must be a non-negative integer.")
    if type(max_nodes) is not int or max_nodes <= 0:
        raise ValueError("max_nodes must be a positive integer.")
    if type(max_nesting) is not int or not 0 < max_nesting <= MAX_DURABLE_JSON_ENVELOPE_NESTING:
        raise ValueError(f"max_nesting must be between 1 and {MAX_DURABLE_JSON_ENVELOPE_NESTING}.")
    for ceiling in (max_object_entries, max_array_entries):
        if ceiling is not None and (type(ceiling) is not int or ceiling < 0):
            raise ValueError("Container entry limits must be non-negative integers.")

    remaining = max_bytes
    node_count = 0
    active_container_ids: set[int] = set()
    frames: list[_BoundedDurableJsonFrame] = []
    current = value
    # Most nodes are valid scalars whose path is never reported. Format a
    # child path only when an error or a nested container frame needs it.
    current_path: str | None = "$"
    pending_parent_path = "$"
    pending_index = 0
    pending_object = False
    result: Any = None
    value = None
    # Nested authority envelopes repeat short field names and exact immutable
    # identifiers. Reuse only successful string sizing within this one walk,
    # never validation/authority decisions across inputs or calls. Both entry
    # count and retained text length are bounded independently of input size.
    string_sizes: dict[str, int] = {}

    def path_now() -> str:
        nonlocal current_path
        if current_path is None:
            current_path = _durable_child_path(
                pending_parent_path,
                pending_index,
                object_value=pending_object,
            )
        return current_path

    def string_path(is_key: bool) -> str:
        return f"{path_now()}/key" if is_key else path_now()

    def too_large(path: str) -> DurableValueError:
        return DurableValueError(
            "json_value_too_large",
            field_name,
            path=path,
            limit=max_bytes,
            observed_lower_bound=max_bytes - remaining,
        )

    def consume(count: int, path: str) -> None:
        nonlocal remaining
        remaining -= count
        if remaining < 0:
            raise too_large(path)

    def consume_string(text: str, is_key: bool) -> None:
        nonlocal remaining
        remaining -= 2
        if remaining < 0:
            raise too_large(string_path(is_key))
        before = remaining
        short = len(text) <= 256
        if short:
            cached_size = string_sizes.get(text)
            if cached_size is not None and cached_size <= remaining:
                remaining -= cached_size
                return
            if _JSON_ESCAPED_OR_NONPORTABLE_RE.search(text) is None:
                # Most durable fields are short identifiers. Avoid creating a
                # chunk iterator and repeating length tests for a single chunk.
                size = len(text) if text.isascii() else len(text.encode("utf-8"))
                remaining -= size
                if remaining < 0:
                    raise too_large(string_path(is_key))
                if len(string_sizes) < 128:
                    string_sizes[text] = size
                return
        # Bound temporary allocation and avoid Python work per character for
        # ordinary text. Special characters retain the ordered scalar checks
        # below, so a later invalid scalar cannot hide an exhausted byte bound.
        for offset in range(0, len(text), _DURABLE_STRING_CHUNK_CHARS):
            chunk = (
                text
                if len(text) <= _DURABLE_STRING_CHUNK_CHARS
                else text[offset : offset + _DURABLE_STRING_CHUNK_CHARS]
            )
            if _JSON_ESCAPED_OR_NONPORTABLE_RE.search(chunk) is None:
                remaining -= len(chunk) if chunk.isascii() else len(chunk.encode("utf-8"))
                if remaining < 0:
                    raise too_large(string_path(is_key))
                continue
            # Ordinary escapes (newlines, quotes) are sized in C. Only a chunk
            # holding a rejected character or crossing the byte bound takes the
            # ordered per-character path, which keeps error codes and order.
            if _NONPORTABLE_STRING_RE.search(chunk) is None:
                size = _json_string_body_size(chunk)
                if size <= remaining:
                    remaining -= size
                    continue
            consume_special_string(chunk, string_path(is_key))
        # A crossing string always takes the original ordered path, preserving
        # the error location, first invalid scalar and observed lower bound.
        if short and len(string_sizes) < 128:
            string_sizes[text] = before - remaining

    def consume_special_string(text: str, path: str) -> None:
        for character in text:
            codepoint = ord(character)
            # Validate only the prefix reached by the byte budget. Scanning the
            # complete string first defeats bounded admission for large inputs.
            if codepoint == 0:
                raise DurableValueError("nul_character", field_name, path=path)
            if 0xD800 <= codepoint <= 0xDFFF:
                raise DurableValueError("unicode_surrogate", field_name, path=path)
            if character in {'"', "\\"} or character in "\b\f\n\r\t":
                count = 2
            elif codepoint < 0x20:
                count = 6
            elif codepoint < 0x80:
                count = 1
            elif codepoint < 0x800:
                count = 2
            elif codepoint < 0x10000:
                count = 3
            else:
                count = 4
            consume(count, path)

    try:
        while True:
            parent = frames[-1] if frames else None
            copied = current
            node_count += 1
            if node_count > max_nodes:
                raise DurableValueError(
                    "too_many_json_nodes",
                    field_name,
                    path=path_now(),
                    limit=max_nodes,
                    observed_lower_bound=node_count,
                )

            current_type = type(current)
            if current is None:
                remaining -= 4
                if remaining < 0:
                    raise too_large(path_now())
            elif current_type is bool:
                remaining -= 4 if current else 5
                if remaining < 0:
                    raise too_large(path_now())
            elif current_type is str:
                consume_string(current, False)
            elif allow_models and isinstance(current, Enum) and type(current.value) is str:
                consume_string(current.value, False)
            elif current_type is int:
                if not MIN_DURABLE_JSON_INTEGER <= current <= MAX_DURABLE_JSON_INTEGER:
                    raise DurableValueError(
                        "integer_out_of_range",
                        field_name,
                        path=path_now(),
                    )
                remaining -= len(str(current))
                if remaining < 0:
                    raise too_large(path_now())
            elif current_type is float:
                if not isfinite(current):
                    raise DurableValueError(
                        "non_finite_number",
                        field_name,
                        path=path_now(),
                    )
                if current.is_integer() and not (
                    MIN_DURABLE_JSON_INTEGER <= current <= MAX_DURABLE_JSON_INTEGER
                ):
                    raise DurableValueError(
                        "integral_float_out_of_range",
                        field_name,
                        path=path_now(),
                    )
                if current.is_integer():
                    copied = int(current)
                elif fractional_floats is not None:
                    fractional_floats.append(current)
                rendered = (
                    _canonical_durable_json_text(copied)
                    if canonical_numbers
                    else json.dumps(copied)
                )
                consume(len(rendered), path_now())
            elif (
                (
                    current_type is list
                    or (allow_tuples and isinstance(current, tuple))
                    or (allow_models and isinstance(current, BaseModel))
                )
                and (allow_tuples or not isinstance(current, tuple))
            ) or current_type in _DURABLE_JSON_CONTAINER_TYPES:
                if len(frames) >= max_nesting:
                    raise DurableValueError(
                        "nesting_too_deep",
                        field_name,
                        path=path_now(),
                        limit=max_nesting,
                        observed_lower_bound=len(frames) + 1,
                    )
                value_id = id(current)
                if value_id in active_container_ids:
                    raise DurableValueError(
                        "circular_reference",
                        field_name,
                        path=path_now(),
                    )
                consume(2, path_now())
                is_model = allow_models and isinstance(current, BaseModel)
                is_object = is_model or current_type in _DURABLE_JSON_OBJECT_TYPES
                copied = ({} if is_object else []) if detach else None
                if is_model:
                    model_items = []
                    for name, field in current_type.model_fields.items():
                        field_value = getattr(current, name)
                        exclude_if = getattr(field, "exclude_if", None)
                        if field.exclude is True or (
                            exclude_if is not None and exclude_if(field_value)
                        ):
                            continue
                        key = field.serialization_alias or field.alias or name
                        model_items.append((key, field_value))
                    items = iter(model_items)
                else:
                    items = iter(current.items()) if is_object else iter(current)
                active_container_ids.add(value_id)
                frames.append(
                    _BoundedDurableJsonFrame(
                        value_id=value_id,
                        items=items,
                        is_object=is_object,
                        path=path_now(),
                        copied=copied,
                    )
                )
            else:
                raise DurableValueError(
                    "invalid_json_type",
                    field_name,
                    path=path_now(),
                )

            if detach:
                if parent is None:
                    result = copied
                elif parent.is_object:
                    parent.copied[parent.key] = copied
                else:
                    parent.copied.append(copied)
            while frames:
                frame = frames[-1]
                try:
                    entry = next(frame.items)
                except StopIteration:
                    active_container_ids.remove(frame.value_id)
                    frames.pop()
                    continue
                if frame.item_count:
                    remaining -= 1
                    if remaining < 0:
                        raise too_large(frame.path)
                item_index = frame.item_count
                frame.item_count += 1
                entry_limit = max_object_entries if frame.is_object else max_array_entries
                if entry_limit is not None and frame.item_count > entry_limit:
                    raise DurableValueError(
                        "too_many_json_entries",
                        field_name,
                        path=frame.path,
                        limit=entry_limit,
                        observed_lower_bound=frame.item_count,
                    )
                pending_parent_path = frame.path
                pending_index = item_index
                pending_object = frame.is_object
                current_path = None
                if frame.is_object:
                    key, current = entry
                    if type(key) is not str:
                        raise DurableValueError(
                            "invalid_json_key",
                            field_name,
                            path=f"{path_now()}/key",
                        )
                    consume_string(key, True)
                    remaining -= 1
                    if remaining < 0:
                        raise too_large(path_now())
                    frame.key = key
                else:
                    current = entry
                break
            else:
                break
        if measured is not None:
            measured[:] = (max_bytes - remaining, node_count)
        return result
    finally:
        current = None
        copied = None
        result = None
        parent = None
        frames.clear()
        active_container_ids.clear()
        string_sizes.clear()


def copy_bounded_durable_json_value(
    value: Any,
    field_name: str,
    *,
    max_bytes: int,
    max_nodes: int,
    max_nesting: int = MAX_DURABLE_JSON_NESTING,
    max_object_entries: int | None = None,
    max_array_entries: int | None = None,
    canonical_numbers: bool = True,
) -> Any:
    """Preflight, validate, and defensively copy one bounded durable JSON value."""

    return _walk_bounded_durable_json(
        value,
        field_name,
        max_bytes=max_bytes,
        max_nodes=max_nodes,
        max_nesting=max_nesting,
        max_object_entries=max_object_entries,
        max_array_entries=max_array_entries,
        detach=True,
        canonical_numbers=canonical_numbers,
    )


def canonical_bounded_durable_json_bytes(
    value: Any,
    field_name: str,
    *,
    max_bytes: int,
    max_nodes: int,
    max_nesting: int = MAX_DURABLE_JSON_NESTING,
) -> bytes:
    """Return canonical bytes only after iterative size and nesting preflight."""

    encoded = _canonical_walked_durable_json_bytes(
        value,
        field_name,
        max_bytes=max_bytes,
        max_nodes=max_nodes,
        max_nesting=max_nesting,
        canonical_numbers=True,
    )
    if len(encoded) > max_bytes:  # pragma: no cover - counter/encoder invariant
        raise AssertionError("Bounded durable JSON counter underestimated canonical encoding.")
    return encoded


def copy_durable_record(
    value: Any,
    field_name: str,
    *,
    limits: DurableJsonLimits = DURABLE_DOCUMENT_LIMITS,
) -> Any:
    """Validate and detach one record under the shared durability policy."""

    return copy_bounded_durable_json_value(
        value,
        field_name,
        max_bytes=limits.max_bytes,
        max_nodes=limits.max_nodes,
        max_nesting=limits.max_nesting,
        canonical_numbers=False,
    )


def copy_durable_metadata(value: Any, field_name: str = "metadata") -> dict[str, Any]:
    copied = copy_durable_record(value, field_name, limits=DURABLE_METADATA_LIMITS)
    if type(copied) is not dict:
        raise DurableValueError("invalid_json_object", field_name)
    return copied


def copy_session_metadata(value: Any) -> dict[str, Any]:
    """Validate the complete user plus runtime metadata inside its write owner."""

    copied = copy_durable_record(value, "session.metadata", limits=SESSION_METADATA_LIMITS)
    if type(copied) is not dict:
        raise DurableValueError("invalid_json_object", "session.metadata")
    return copied


def json_utf8_size_within_limit(
    value: Any,
    max_bytes: int,
    *,
    ensure_ascii: bool = False,
) -> bool:
    """Whether compact, unescaped JSON for ``value`` fits ``max_bytes``.

    The walk stops as soon as the limit is exceeded and never allocates a
    serialized copy. Pydantic models, dates, and datetimes are supported for
    internal response-size guards; ordinary JSON containers cover transport
    payloads.
    """
    return JsonUtf8SizeCounter(max_bytes, ensure_ascii=ensure_ascii).value(value)


def compact_json_utf8_size(value: Any) -> int:
    """Exact UTF-8 size of Cayu's canonical compact JSON representation."""
    return len(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )


def require_nonblank_keys(value: dict[str, Any], field_name: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise ValueError(f"`{field_name}` must be a dictionary.")
    for key in value:
        if type(key) is not str:
            raise ValueError(f"`{field_name}` keys must be strings.")
        require_nonblank(key, f"{field_name} key")
    return value


def require_clean_nonblank_keys(value: dict[str, Any], field_name: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise ValueError(f"`{field_name}` must be a dictionary.")
    for key in value:
        if type(key) is not str:
            raise ValueError(f"`{field_name}` keys must be strings.")
        require_clean_nonblank(key, f"{field_name} key")
    return value


def copy_label_map(
    value: Any,
    field_name: str,
    *,
    allow_reserved: bool = True,
) -> dict[str, str]:
    if value is None:
        return {}
    value = copy_bounded_durable_json_value(
        value,
        field_name,
        max_bytes=SESSION_LABEL_LIMITS.max_bytes,
        max_nodes=SESSION_LABEL_LIMITS.max_nodes,
        max_nesting=SESSION_LABEL_LIMITS.max_nesting,
        max_object_entries=SESSION_LABEL_MAX_ENTRIES,
    )
    if type(value) is not dict:
        raise DurableValueError("invalid_json_object", field_name)
    copied: dict[str, str] = {}
    for key, item in value.items():
        if type(key) is not str:
            raise ValueError(f"`{field_name}` keys must be strings.")
        clean_key = require_clean_nonblank(
            require_durable_text(key, f"{field_name} key"),
            f"{field_name} key",
        )
        if len(clean_key) > LABEL_MAX_KEY_CHARS:
            raise ValueError(
                f"`{field_name}` keys must be at most {LABEL_MAX_KEY_CHARS} characters."
            )
        if not allow_reserved and clean_key.startswith(_RESERVED_LABEL_PREFIX):
            raise ValueError(
                f"`{field_name}` keys starting with `{_RESERVED_LABEL_PREFIX}` "
                "are reserved for Cayu."
            )
        if type(item) is not str:
            raise ValueError(f"`{field_name}` values must be strings.")
        clean_value = require_clean_nonblank(
            require_durable_text(item, f"{field_name} value"),
            f"{field_name} value",
        )
        if len(clean_value) > LABEL_MAX_VALUE_CHARS:
            raise ValueError(
                f"`{field_name}` values must be at most {LABEL_MAX_VALUE_CHARS} characters."
            )
        copied[clean_key] = clean_value
    return copied


def require_finite(value: float, field_name: str) -> float:
    if not isfinite(value):
        raise ValueError(f"`{field_name}` must be finite.")
    return value


def require_positive_timedelta_seconds(
    value: Any,
    field_name: str,
    *,
    relative_to: datetime | None = None,
) -> float:
    """Return positive seconds whose duration and resulting expiry are representable."""

    if type(value) not in {int, float}:
        raise ValueError(f"`{field_name}` must be a finite positive number of seconds.")
    try:
        validated = float(value)
    except OverflowError as exc:
        raise ValueError(f"`{field_name}` must be representable as a timedelta.") from exc
    if not isfinite(validated) or validated <= 0:
        raise ValueError(f"`{field_name}` must be a finite positive number of seconds.")
    try:
        duration = timedelta(seconds=validated)
    except OverflowError as exc:
        raise ValueError(f"`{field_name}` must be representable as a timedelta.") from exc
    if duration <= timedelta(0):
        raise ValueError(f"`{field_name}` must produce a positive timedelta.")
    try:
        (relative_to or datetime.now(UTC)) + duration
    except OverflowError as exc:
        raise ValueError(f"`{field_name}` must produce a representable expiry datetime.") from exc
    return validated


def require_positive_finite_seconds(value: object, field_name: str) -> float:
    """Return one numeric seconds value after exact finite/positive validation."""

    if type(value) not in {int, float}:
        raise TypeError(f"{field_name} must be numeric.")
    normalized = float(cast("int | float", value))
    if not isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{field_name} must be finite and greater than zero.")
    return normalized


def escape_json_pointer_segment(key: str) -> str:
    """Escape one JSON-pointer reference token per RFC 6901 (`~`→`~0`, `/`→`~1`).

    Used to build the `$`-rooted, `/`-separated error paths shared by the
    runtime's structured-output validation and provider schema preflights.
    """
    return key.replace("~", "~0").replace("/", "~1")


def unescape_json_pointer_segment(segment: str) -> str:
    """Decode one JSON-pointer reference token per RFC 6901 (`~1`→`/`, `~0`→`~`).

    The replace order is load-bearing: `~1` must be decoded before `~0` so
    that `~01` becomes `~1`, not `/` (RFC 6901 section 4).
    """
    return segment.replace("~1", "/").replace("~0", "~")


def copy_durable_json_value(value: Any, field_name: str) -> Any:
    """Validate and detach one portable JSON document under the hard ceiling."""

    return copy_durable_record(value, field_name)


def copy_durable_json_object(value: Any, field_name: str) -> dict[str, Any]:
    copied = copy_durable_json_value(value, field_name)
    if type(copied) is not dict:
        raise DurableValueError("invalid_json_object", field_name)
    return copied


def canonical_durable_json_bytes(
    value: Any,
    field_name: str,
    *,
    max_bytes: int | None = None,
    max_nodes: int | None = None,
    max_nesting: int = MAX_DURABLE_JSON_NESTING,
) -> bytes:
    """Return one backend-stable canonical encoding of a durable JSON value.

    PostgreSQL JSONB preserves a JSON number's value but may normalize its
    spelling and decoded Python type (for example, ``1e18`` can load as an
    ``int``). Hashes and idempotency keys must therefore canonicalize numeric
    value semantics instead of hashing Python's input spelling.
    """

    return _canonical_walked_durable_json_bytes(
        value,
        field_name,
        max_bytes=(max_bytes if max_bytes is not None else DURABLE_DOCUMENT_LIMITS.max_bytes),
        max_nodes=(max_nodes if max_nodes is not None else DURABLE_DOCUMENT_LIMITS.max_nodes),
        max_nesting=max_nesting,
        # An unbounded call keeps the document policy's plain number sizing.
        canonical_numbers=max_bytes is not None or max_nodes is not None,
    )


def copy_json_value(value: Any, field_name: str) -> Any:
    return _copy_json_value(value, field_name, set())


def copy_json_object(value: Any, field_name: str) -> dict[str, Any]:
    copied = copy_json_value(value, field_name)
    if type(copied) is not dict:
        raise ValueError(f"`{field_name}` must be a JSON object.")
    return copied


def validate_json_value(value: Any, field_name: str) -> None:
    _copy_json_value(value, field_name, set())


def collision_safe_json_object(
    items: Iterable[tuple[str, Any]],
    *,
    preserve_input_order: bool,
) -> dict[str, Any]:
    """Build a deterministic JSON object without dropping transformed key collisions."""

    indexed_items = [
        (
            index,
            key,
            json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
            value,
        )
        for index, (key, value) in enumerate(items)
    ]
    assigned: list[tuple[int, str, Any]] = []
    counts: dict[str, int] = {}
    used_keys: set[str] = set()
    for index, key, _, value in sorted(indexed_items, key=lambda item: (item[1], item[2])):
        count = counts.get(key, 0) + 1
        candidate = key if count == 1 else f"{key}_{count}"
        while candidate in used_keys:
            count += 1
            candidate = f"{key}_{count}"
        counts[key] = count
        used_keys.add(candidate)
        assigned.append((index, candidate, value))

    if preserve_input_order:
        assigned.sort(key=lambda item: item[0])
    return {key: value for _, key, value in assigned}


def _canonical_walked_durable_json_bytes(
    value: Any,
    field_name: str,
    *,
    max_bytes: int,
    max_nodes: int,
    max_nesting: int,
    canonical_numbers: bool,
) -> bytes:
    """Copy one value under its bounds, then encode the copy canonically.

    The walk rejects every non-JSON type, non-finite number and unpaired
    surrogate, and rewrites integral floats as ints. Only a remaining fractional
    float has a canonical spelling that differs from Python's; without one the
    canonical text is exactly sorted compact JSON, which C encodes.
    """

    fractional_floats: list[float] = []
    owned = _walk_bounded_durable_json(
        value,
        field_name,
        max_bytes=max_bytes,
        max_nodes=max_nodes,
        max_nesting=max_nesting,
        max_object_entries=None,
        max_array_entries=None,
        detach=True,
        canonical_numbers=canonical_numbers,
        fractional_floats=fractional_floats,
    )
    if fractional_floats:
        return _canonical_durable_json_text(owned).encode("utf-8")
    return json.dumps(
        owned,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8")


def _canonical_durable_json_text(value: Any) -> str:
    if value is None:
        return "null"
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is str:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if type(value) is int:
        return str(value)
    if type(value) is float:
        if value == 0.0:
            return "0"
        if value.is_integer():
            return str(int(value))
        sign, digits, decimal_exponent = Decimal(repr(value)).as_tuple()
        if type(decimal_exponent) is not int:  # pragma: no cover - finite float invariant
            raise AssertionError("Finite float produced a non-finite Decimal exponent.")
        exponent = decimal_exponent
        while len(digits) > 1 and digits[-1] == 0:
            digits = digits[:-1]
            exponent += 1
        coefficient = "".join(str(digit) for digit in digits)
        prefix = "-" if sign else ""
        return f"{prefix}{coefficient}e{exponent}"
    if type(value) is list:
        return "[" + ",".join(_canonical_durable_json_text(item) for item in value) + "]"
    if type(value) is dict:
        entries = (
            json.dumps(key, ensure_ascii=False, separators=(",", ":"))
            + ":"
            + _canonical_durable_json_text(value[key])
            for key in sorted(value)
        )
        return "{" + ",".join(entries) + "}"
    raise TypeError("Canonical durable JSON received an unvalidated value.")


def _copy_json_value(value: Any, field_name: str, seen: set[int]) -> Any:
    if value is None or type(value) in {str, bool, int}:
        return value
    if type(value) is float:
        if isfinite(value):
            return value
        raise ValueError(f"`{field_name}` must contain finite JSON numbers.")
    if type(value) in {list, FrozenJsonList}:
        value_id = id(value)
        if value_id in seen:
            raise ValueError(f"`{field_name}` must not contain circular references.")
        seen.add(value_id)
        try:
            return [
                _copy_json_value(item, f"{field_name}[{index}]", seen)
                for index, item in enumerate(value)
            ]
        finally:
            seen.remove(value_id)
    if type(value) in {dict, FrozenJsonDict}:
        value_id = id(value)
        if value_id in seen:
            raise ValueError(f"`{field_name}` must not contain circular references.")
        seen.add(value_id)
        try:
            copied: dict[str, Any] = {}
            for key, item in value.items():
                if type(key) is not str:
                    raise ValueError(f"`{field_name}` JSON object keys must be strings.")
                copied[key] = _copy_json_value(item, f"{field_name}.{key}", seen)
            return copied
        finally:
            seen.remove(value_id)
    raise ValueError(f"`{field_name}` must contain JSON-compatible values.")


def _durable_child_path(path: str, index: int, *, object_value: bool) -> str:
    marker = f"#{index}" if object_value else str(index)
    # The walker starts at "$" and appends only numeric indices, never caller
    # keys. Re-sanitizing every ancestor character at every node is redundant.
    child = f"{path}/{marker}"
    if len(child) <= _MAX_DURABLE_ERROR_PATH_CHARS:
        return child
    return child[: _MAX_DURABLE_ERROR_PATH_CHARS - 3] + "..."
