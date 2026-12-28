"""The quick pass over plain records says exactly what the ordered walk says."""

from __future__ import annotations

import contextlib
import copy
import random
import sys
import tracemalloc
from collections import OrderedDict
from enum import Enum, IntEnum, StrEnum
from math import isfinite
from typing import Any

import pytest
from pydantic import BaseModel

from cayu import _validation
from cayu._validation import (
    MAX_DURABLE_JSON_ENVELOPE_NESTING,
    MAX_DURABLE_JSON_INTEGER,
    MAX_DURABLE_JSON_NESTING,
    MIN_DURABLE_JSON_INTEGER,
    DurableValueError,
    copy_durable_record,
)

_LIMITS: dict[str, Any] = {
    "max_bytes": 1 << 20,
    "max_nodes": 10_000,
    "max_nesting": 12,
    "max_object_entries": None,
    "max_array_entries": None,
}


class _Text(str):
    pass


class _Number(int):
    pass


class _Fraction(float):
    pass


class _Items(list):
    pass


class _Key(StrEnum):
    NAME = "name"


class _Level(IntEnum):
    LOW = 1


class _Word(Enum):
    TEXT = "text"


class _Model(BaseModel):
    name: str = "x"
    inner: list[Any] = []


def _typed(value: Any) -> Any:
    """The value with every type in it, since ``1``, ``1.0`` and ``True`` are equal."""

    if isinstance(value, dict):
        return type(value), [(_typed(key), _typed(item)) for key, item in value.items()]
    if isinstance(value, list | tuple):
        return type(value), [_typed(item) for item in value]
    return type(value), repr(value)


def _outcome(walk: Any, value: Any, options: dict[str, Any]) -> tuple[Any, ...]:
    measured: list[int] = []
    fractional: list[float] = []
    try:
        copied = walk(value, "record", **options, measured=measured, fractional_floats=fractional)
    except Exception as error:
        return type(error), str(error), {**vars(error)}
    return _typed(copied), measured, fractional, copied


def _compare(value: Any, **changed: Any) -> str:
    """Compare both walks under every way of calling them; return what they said."""

    said = "admitted"
    for detach in (True, False):
        for canonical in (True, False):
            for wide in (False, True):
                options = {
                    **_LIMITS,
                    "detach": detach,
                    "canonical_numbers": canonical,
                    "allow_tuples": wide,
                    "allow_models": wide,
                    **changed,
                }
                quick = _outcome(_validation._walk_bounded_durable_json, value, options)
                ordered = _outcome(_validation._walk_ordered_durable_json, value, options)
                assert quick[:3] == ordered[:3], options
                if len(quick) == 4:
                    if detach:
                        assert not _mutable_ids(quick[3]) & _mutable_ids(value)
                elif not wide:
                    said = quick[2].get("code", quick[0].__name__)
    return said


def _mutable_ids(value: Any, seen: set[int] | None = None) -> set[int]:
    seen = set() if seen is None else seen
    if isinstance(value, dict | list) and id(value) not in seen:
        seen.add(id(value))
        for item in value.values() if isinstance(value, dict) else value:
            _mutable_ids(item, seen)
    elif isinstance(value, tuple):
        for item in value:
            _mutable_ids(item, seen)
    return seen


def _nested(depth: int, *, objects: bool) -> Any:
    value: Any = {} if objects else []
    for _ in range(depth - 1):
        value = {"a": value} if objects else [value]
    return value


def _cycle(*, objects: bool) -> Any:
    value: Any = {} if objects else []
    if objects:
        value["again"] = [value]
    else:
        value.extend(["first", [value], [value]])
    return value


_SHARED = {"list": [1, 2], "text": "once"}

_ADMITTED = {
    "empty": {},
    "one object used twice": [_SHARED, _SHARED, {"again": _SHARED["list"]}],
    "escapes": {'"\\\n': '\x01\x1f\b\f\r\t\x7f"\\/'},
    "scripts": {"å": "漢字 \U0001f600 \u2028"},
    "integers at the bounds": [MIN_DURABLE_JSON_INTEGER, MAX_DURABLE_JSON_INTEGER, -0, 0],
    "integral floats": [1.0, -0.0, 1e15, 2.0**62, float(MIN_DURABLE_JSON_INTEGER)],
    "fractions": [0.1, -2.5e-300, 1.7976931348623157e-10, 1e-7, 123456.789, 5e-324],
    "true is not one": [True, 1, False, 0, None],
}
_REFUSED = {
    "a tuple": ({"a": [(1, 2)]}, "invalid_json_type"),
    "a set": ({"a": {1}}, "invalid_json_type"),
    "bytes": ([b"x"], "invalid_json_type"),
    "a dict subclass": ({"a": OrderedDict(a=1)}, "invalid_json_type"),
    "a dict subclass at the root": (OrderedDict(a=1), "invalid_json_type"),
    "a list subclass": ([_Items([1])], "invalid_json_type"),
    "a str subclass": ([_Text("x")], "invalid_json_type"),
    "a str subclass as key": ({_Text("x"): 1}, "invalid_json_key"),
    "an int subclass": ([_Number(1)], "invalid_json_type"),
    "a float subclass": ([_Fraction(1.5)], "invalid_json_type"),
    "enums": ([_Key.NAME, _Level.LOW], "invalid_json_type"),
    "a plain enum": ([_Word.TEXT], "invalid_json_type"),
    "an enum as key": ({_Key.NAME: 1}, "invalid_json_key"),
    "a model": ({"a": _Model(inner=[1])}, "invalid_json_type"),
    "an integer as key": ({"a": {1: 2}}, "invalid_json_key"),
    "not a number": ({"a": [float("nan")]}, "non_finite_number"),
    "infinity": ([float("inf")], "non_finite_number"),
    "minus infinity": ([float("-inf")], "non_finite_number"),
    "an integer past the bound": ([MAX_DURABLE_JSON_INTEGER + 1], "integer_out_of_range"),
    "an integer below the bound": ([MIN_DURABLE_JSON_INTEGER - 1], "integer_out_of_range"),
    "a huge integer": ([10**5000], "integer_out_of_range"),
    "a huge integral float": ([1e300], "integral_float_out_of_range"),
    # The largest integer has no float of its own and rounds up past the bound.
    "the bound as a float": ([float(MAX_DURABLE_JSON_INTEGER)], "integral_float_out_of_range"),
    "a high surrogate": (["a\ud800"], "unicode_surrogate"),
    # Joined, the two halves would sit side by side; each is still refused.
    "two halves of a pair": (["\ud83d", "\ude00"], "unicode_surrogate"),
    "a surrogate in a key": ({"ok": 1, "\udfff": 2}, "unicode_surrogate"),
    "a nul": ({"a": "b\x00"}, "nul_character"),
    "a cycle of lists": (_cycle(objects=False), "circular_reference"),
    "a cycle of objects": (_cycle(objects=True), "circular_reference"),
    "the first of two faults": ([1, "\x00", (1,), "\ud800"], "nul_character"),
}


@pytest.mark.parametrize("case", _ADMITTED)
def test_plain_values_are_admitted_alike(case: str) -> None:
    assert _compare(_ADMITTED[case]) == "admitted"
    assert _compare({"deeper": [_ADMITTED[case]]}) == "admitted"


@pytest.mark.parametrize("case", _REFUSED)
def test_refusals_are_the_ordered_walks(case: str) -> None:
    value, code = _REFUSED[case]
    assert _compare(value) == code
    # The place in the value is part of the refusal, and so is a limit met first.
    assert _compare({"before": [1, "x"], "deeper": [value]}) == code
    _compare({"before": [1, "x"], "deeper": [value]}, max_bytes=20)


@pytest.mark.parametrize("objects", [True, False])
def test_nesting_is_bounded_at_the_same_depth(objects: bool) -> None:
    for limit in (1, 2, 12, MAX_DURABLE_JSON_ENVELOPE_NESTING):
        assert _compare(_nested(limit, objects=objects), max_nesting=limit) == "admitted"
        assert _compare(_nested(limit + 1, objects=objects), max_nesting=limit) == (
            "nesting_too_deep"
        )


@pytest.mark.parametrize("case", _ADMITTED)
def test_size_and_node_limits_are_met_at_the_same_byte_and_node(case: str) -> None:
    value = {"a": _ADMITTED[case], "b": "\n", "c": "é"}
    measured: list[int] = []
    _validation._walk_ordered_durable_json(
        value, "record", **_LIMITS, detach=False, canonical_numbers=False, measured=measured
    )
    size, nodes = measured
    for limit in range(size + 2):
        _compare(value, max_bytes=limit, canonical_numbers=False)
    for limit in range(1, nodes + 2):
        assert (_compare(value, max_nodes=limit) == "admitted") is (limit >= nodes)


def test_calls_with_other_limits_are_answered_alike() -> None:
    value = {"a": [1, 2, 3], "b": {"c": 1, "d": 2}}
    for changed in (
        {"max_object_entries": 1},
        {"max_array_entries": 2},
        {"max_object_entries": 2, "max_array_entries": 3},
        {"max_object_entries": True},
        {"max_bytes": -1},
        {"max_bytes": True},
        {"max_nodes": 0},
        {"max_nodes": 1.0},
        {"max_nesting": 0},
        {"max_nesting": MAX_DURABLE_JSON_ENVELOPE_NESTING + 1},
        {"max_nesting": None},
    ):
        _compare(value, **changed)
        _compare({}, **changed)


def _scalar(rng: random.Random, odd: float) -> Any:
    if rng.random() < odd:
        return rng.choice([value for value, _code in _REFUSED.values()])
    return rng.choice(
        (
            None,
            True,
            False,
            rng.randint(-5, 5),
            rng.randint(MIN_DURABLE_JSON_INTEGER, MAX_DURABLE_JSON_INTEGER),
            rng.uniform(-10, 10),
            rng.random() * 10 ** rng.randint(-320, 14),
            float(rng.randint(-(10**9), 10**9)),
            _string(rng),
            _string(rng),
        )
    )


def _string(rng: random.Random) -> str:
    alphabet = rng.choice(("ab", 'a"\\\n\t', "a\x01\x1f\x7f", "aéß", "a漢\U0001f600"))
    length = rng.choice((0, 1, 3, 20, 300, 5000)) if rng.random() < 0.1 else rng.randint(0, 6)
    return "".join(rng.choices(alphabet, k=length))


def _value(rng: random.Random, depth: int, odd: float, made: list[Any]) -> Any:
    kind = rng.random()
    if depth == 0 or kind < 0.4:
        return _scalar(rng, odd)
    if made and kind < 0.45:
        return rng.choice(made)
    items = [_value(rng, depth - 1, odd, made) for _ in range(rng.randint(0, 5))]
    value: Any = items if kind < 0.7 else {_string(rng): item for item in items}
    made.append(value)
    return value


def test_generated_values_are_answered_alike() -> None:
    rng = random.Random(7)
    said: set[str] = set()
    for _ in range(3_000):
        value = _value(rng, rng.randint(1, 7), rng.choice((0, 0, 0.02, 0.2)), [])
        limits = {
            "max_bytes": rng.choice((1 << 20, 1 << 20, rng.randint(0, 200))),
            "max_nodes": rng.choice((10_000, 10_000, rng.randint(1, 30))),
            "max_nesting": rng.choice((12, 12, rng.randint(1, 5))),
        }
        said.add(_compare(value, **limits))
    assert said >= {
        "admitted",
        "json_value_too_large",
        "too_many_json_nodes",
        "nesting_too_deep",
        "circular_reference",
        "invalid_json_type",
    }


def test_the_copy_is_the_callers_own() -> None:
    record = {"rows": [_SHARED, _SHARED], "empty": [{}, []]}
    copied = copy_durable_record(record, "record")
    assert copied == record
    copied["rows"][0]["list"].append(3)
    copied["empty"][0]["a"] = 1
    assert copied["rows"][1]["list"] == [1, 2]
    assert record == {"rows": [_SHARED, _SHARED], "empty": [{}, []]}
    assert _SHARED["list"] == [1, 2]


def test_ordinary_records_take_the_quick_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    def ordered(*_args: Any, **_options: Any) -> None:
        raise AssertionError("The ordered walk was not needed.")

    monkeypatch.setattr(_validation, "_walk_ordered_durable_json", ordered)
    for value in _ADMITTED.values():
        assert copy_durable_record(value, "record") == value


def test_a_small_byte_limit_bounds_what_is_looked_at() -> None:
    """A large value under a small limit is given up on, not read to its end."""

    looked_at = _validation._PlainJsonPass(
        max_nodes=100, max_nesting=12, detach=True, canonical_numbers=False
    )
    assert looked_at.container([[1]] * 100_000, 1) is _validation._NOT_PLAIN_JSON
    assert looked_at.size == 0
    assert _compare([[1]] * 100_000, max_bytes=100, max_nodes=250_000) == "json_value_too_large"


_CHUNK = _validation._DURABLE_STRING_CHUNK_CHARS


@pytest.mark.parametrize("character", ["a", "\n", "\x01", "é", "\U0001f600", "\x00", "\ud800"])
def test_strings_are_sized_alike_around_a_chunk(character: str) -> None:
    refused = {"\x00": "nul_character", "\ud800": "unicode_surrogate"}.get(character, "admitted")
    for length in (_CHUNK - 1, _CHUNK, _CHUNK + 1, 3 * _CHUNK + 1):
        for text in (character * length, "a" * (length - 1) + character):
            for value in ([text], ["b", text, "", "c"], [text, text], ["b"] * length + [character]):
                assert _compare(value, max_bytes=1 << 22, max_nodes=100_000) == refused
        # The limit is met inside the last chunk.
        _compare(["b", character * length], max_bytes=length + 5)


@pytest.mark.parametrize("change", ["grows", "shrinks", "swaps", "nests"])
@pytest.mark.parametrize("objects", [True, False])
@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("detach", [True, False])
def test_a_source_that_changes_meanwhile_is_charged_as_it_was_read(
    monkeypatch: pytest.MonkeyPatch, change: str, objects: bool, nested: bool, detach: bool
) -> None:
    source: Any = {f"k{n}": n + 0.5 for n in range(20)} if objects else [n + 0.5 for n in range(20)]
    value = {"before": 1, "source": source, "after": [1.5]} if nested else source
    changed: list[str] = []

    def change_it(number: float) -> bool:
        """Runs once the pass is reading the source, as another thread could."""

        if not changed and number == 2.5:
            changed.append(change)
            if change == "grows":
                more = [0.5] * 1_000
                source.update({f"m{n}": v for n, v in enumerate(more)}) if objects else (
                    source.extend(more)
                )
            elif change == "shrinks":
                for _ in range(15):
                    source.popitem() if objects else source.pop()
            elif objects:
                del source["k19"]
                source["another"] = "longer than it was" if change == "swaps" else [[0.5] * 1_000]
            else:
                source[19] = "longer than it was" if change == "swaps" else [[0.5] * 1_000]
        return isfinite(number)

    as_it_was = copy.deepcopy(value)
    expected: list[int] = []
    ordered = _validation._walk_ordered_durable_json
    options: dict[str, Any] = {"detach": detach, "canonical_numbers": False}
    unchanged = ordered(as_it_was, "record", **_LIMITS, **options, measured=expected)
    monkeypatch.setattr(_validation, "isfinite", change_it)
    # Exactly room for what is read: anything beyond it would be over a limit.
    limits = {**_LIMITS, "max_bytes": expected[0], "max_nodes": expected[1]}
    measured: list[int] = []
    copied = _validation._walk_bounded_durable_json(
        value, "record", **limits, **options, measured=measured
    )
    assert changed and value != as_it_was
    assert measured == expected
    assert copied == unchanged


@pytest.mark.parametrize("max_bytes", [16 << 20, sys.maxsize])
@pytest.mark.parametrize("character", ["a", "\x01"])
def test_sizing_long_text_takes_little_memory(character: str, max_bytes: int) -> None:
    value = [character * 65_536] * 255

    def peak(walk: Any) -> int:
        tracemalloc.start()
        try:
            with contextlib.suppress(DurableValueError):
                walk(
                    value,
                    "record",
                    **{**_LIMITS, "max_bytes": max_bytes},
                    detach=False,
                    canonical_numbers=False,
                )
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    quick, ordered = map(
        peak, (_validation._walk_bounded_durable_json, _validation._walk_ordered_durable_json)
    )
    # Beyond the ordered walk's: the list's copy and its strings, and one chunk of text.
    assert quick <= ordered + 64 * len(value) + 4 * _CHUNK


def test_a_callers_deep_stack_does_not_refuse_a_record(monkeypatch: pytest.MonkeyPatch) -> None:
    value = _nested(MAX_DURABLE_JSON_NESTING, objects=True)
    ordered = _validation._walk_ordered_durable_json
    given_up: list[str] = []

    def walk(*args: Any, **options: Any) -> Any:
        given_up.append("quick pass")
        return ordered(*args, **options)

    monkeypatch.setattr(_validation, "_walk_ordered_durable_json", walk)

    def at_depth(left: int) -> Any:
        return at_depth(left - 1) if left else copy_durable_record(value, "record")

    frame, used = sys._getframe(), 0
    while frame is not None:
        frame, used = frame.f_back, used + 1
    copied = at_depth(sys.getrecursionlimit() - used - MAX_DURABLE_JSON_NESTING // 2)
    assert given_up == ["quick pass"]
    assert copied == value


def test_a_refusal_is_a_durable_value_error() -> None:
    with pytest.raises(DurableValueError, match="surrogate"):
        copy_durable_record({"a": "\ud800"}, "record")
