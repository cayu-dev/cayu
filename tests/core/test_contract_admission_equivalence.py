"""The fast contract path must agree with the bounded walk it replaces, case by case.

The references below spell out every step separately: one Python walk to admit,
one to encode, a field walk for secrets, and change checks at every level.
"""

from __future__ import annotations

import contextlib
import gc
import json
import random
from typing import Any

import pytest
from pydantic import StrictFloat, StrictInt, StrictStr, ValidationError, model_validator

from cayu._validation import canonical_bounded_durable_json_bytes, inspect_bounded_durable_json
from cayu.collaboration import _contracts, _preparation
from cayu.collaboration._contracts import (
    MAX_DEPTH,
    MAX_ENTRIES,
    MAX_ENVELOPE_BYTES,
    MAX_NODES,
    CollaborationContractError,
    ContractValue,
    ExactLookup,
    ObjectRef,
    OwnerRef,
    snapshot_input,
)
from cayu.vaults.redaction import REDACTED_SECRET, SecretRedactor


class Entry(ContractValue):
    name: StrictStr
    count: StrictInt | None = None
    ratio: StrictFloat | None = None


class Renamed(Entry):
    @model_validator(mode="after")
    def rename(self):
        if self.name.startswith("alias:"):
            object.__setattr__(self, "name", self.name.removeprefix("alias:"))
        return self


class Document(ContractValue):
    owner: OwnerRef
    target: ObjectRef | None
    entries: tuple[Entry, ...]
    renamed: tuple[Renamed, ...] = ()
    lookup: ExactLookup[Entry]
    unordered_fields = frozenset({"entries"})


def document() -> dict[str, Any]:
    owner = {"application_scope": "app", "owner_id": "owner", "incarnation": "one"}
    return {
        "owner": owner,
        "target": {"owner": owner, "kind": "thing", "object_id": "t", "incarnation": "i"},
        "entries": [
            {"name": "zeta", "count": 3},
            {"name": 'quote " and \\ and \n and \x01 and \x7f', "count": -(2**63)},
            {"name": "é \u2028 \U0001f600", "count": None},
        ],
        "renamed": [{"name": "alias:hidden"}],
        "lookup": {"status": "match", "receipt": {"name": "found", "count": 2**63 - 1}},
    }


def nested(levels: int) -> object:
    value: object = "leaf"
    for level in range(levels):
        value = [value] if level % 2 else {"k": value}
    return value


REPLACEMENTS: tuple[object, ...] = (
    "",
    " padded ",
    "\x00",
    "a\ud800b",
    "literal \\u0000",
    "x" * (MAX_ENVELOPE_BYTES - 400),
    "x" * MAX_ENVELOPE_BYTES,
    '"' * (MAX_ENVELOPE_BYTES // 2),
    "\x01" * (MAX_ENVELOPE_BYTES // 6),
    "é" * (MAX_ENVELOPE_BYTES // 2),
    REDACTED_SECRET,
    None,
    True,
    0,
    2**63,
    -(2**63) - 1,
    10**5000,
    1.0,
    1.5,
    -0.0,
    1e18,
    1e300,
    float("nan"),
    float("inf"),
    [],
    (),
    {},
    {1: "x"},
    {"\x00": 1},
    {"\ud800": 1},
    b"bytes",
    ["i"] * MAX_ENTRIES,
    ["i"] * (MAX_ENTRIES + 1),
    {str(index): index for index in range(MAX_ENTRIES + 1)},
    [[0] * MAX_ENTRIES] * MAX_ENTRIES,
    [[[0] * 60] * 60] * 3,
    *(nested(levels) for levels in range(MAX_DEPTH - 4, MAX_DEPTH + 3)),
)


def places(value: object) -> list[tuple[Any, Any]]:
    found = []
    if type(value) in (dict, list):
        keys = list(value) if type(value) is dict else range(len(value))
        for key in keys:
            found.append((value, key))
            found.extend(places(value[key]))
    return found


def cases():
    count = len(places(document()))
    yield document()
    yield Document.model_validate(document())
    for offset, replacement in enumerate(REPLACEMENTS):
        yield replacement
        for index in range(offset % 6, count, 6):
            changed = document()
            container, key = places(changed)[index]
            container[key] = replacement
            yield changed
    for index in range(count):
        changed = document()
        container, key = places(changed)[index]
        del container[key]
        yield changed
    for field in Document.model_fields:
        for replacement in ("\x00", 2**63, {"a": 1}, object):
            malformed = Document.model_validate(document())
            object.__setattr__(malformed, field, replacement)
            yield malformed
        incomplete = Document.model_validate(document())
        del incomplete.__dict__[field]
        yield incomplete


def reference_snapshot(value: object) -> Any:
    remaining = MAX_NODES

    def visit(item: Any, depth: int) -> Any:
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > MAX_DEPTH:
            raise CollaborationContractError("Contract traversal limit exceeded.")
        if item is None or type(item) in (bool, int, float, str):
            return item
        if isinstance(item, ContractValue):
            raw = item.__dict__
            if set(raw) != set(type(item).model_fields):
                raise CollaborationContractError("Malformed contract value.")
            item = raw
        if type(item) is dict:
            if len(item) > MAX_ENTRIES:
                raise CollaborationContractError("Contract entry limit exceeded.")
            copied = {}
            for key, child in item.items():
                if type(key) is not str:
                    raise CollaborationContractError("Contract keys must be strings.")
                copied[visit(key, depth + 1)] = visit(child, depth + 1)
            return copied
        if type(item) in (list, tuple):
            if len(item) > MAX_ENTRIES:
                raise CollaborationContractError("Contract entry limit exceeded.")
            return [visit(child, depth + 1) for child in item]
        raise CollaborationContractError("Unsupported contract value.")

    result = visit(value, 0)
    inspect_bounded_durable_json(
        result,
        "contract",
        max_bytes=MAX_ENVELOPE_BYTES,
        max_nodes=MAX_NODES,
        max_nesting=MAX_DEPTH,
        max_object_entries=MAX_ENTRIES,
        max_array_entries=MAX_ENTRIES,
        canonical_numbers=False,
    )
    return result


def reference_prepare(schema, value, redactor) -> tuple[ContractValue, bytes]:
    try:
        plain = reference_snapshot(value)
        _preparation._require_raw_secret_free(schema, plain, redactor)
        result = schema.model_validate(plain)
        _preparation._require_secret_free(schema, result, redactor)
        encoded = canonical_bounded_durable_json_bytes(
            reference_snapshot(result),
            "contract",
            max_bytes=MAX_ENVELOPE_BYTES,
            max_nodes=MAX_NODES,
            max_nesting=MAX_DEPTH,
        )
    except (ValueError, TypeError, AttributeError):
        raise CollaborationContractError("Invalid or unsafe collaboration contract.") from None
    return result, encoded


def outcome(call) -> object:
    """The value with its exact types, or the complete refusal."""
    try:
        return repr_exact(call())
    except ValidationError as error:
        return "refused", [
            (item["loc"], item["type"], item["msg"], repr_exact(item["input"]))
            for item in error.errors(include_url=False, include_context=False)
        ]
    except (ValueError, TypeError, AttributeError) as error:
        return "refused", type(error), str(error), dict(sorted(error.__dict__.items()))


def repr_exact(value: Any) -> object:
    if isinstance(value, ContractValue):
        return type(value), repr_exact(value.__dict__)
    if type(value) is dict:
        return dict, [(key, repr_exact(item)) for key, item in value.items()]
    if type(value) in (list, tuple):
        return type(value), [repr_exact(item) for item in value]
    # An integer beyond the digit limit has no repr.
    return type(value), value if type(value) is int else repr(value)


def test_snapshots_and_canonical_bytes_match_the_bounded_walk():
    accepted = refused = 0
    for value in cases():
        expected = outcome(lambda value=value: reference_snapshot(value))
        assert outcome(lambda value=value: snapshot_input(value)) == expected
        if expected[0] == "refused":
            refused += 1
            continue
        accepted += 1
        admitted = _contracts.admit_input(value)

        def reference_bytes(admitted=admitted):
            return canonical_bounded_durable_json_bytes(
                admitted.plain,
                "contract",
                max_bytes=MAX_ENVELOPE_BYTES,
                max_nodes=MAX_NODES,
                max_nesting=MAX_DEPTH,
            )

        assert outcome(
            lambda admitted=admitted: _contracts.admitted_canonical_bytes(admitted)
        ) == outcome(reference_bytes)
    assert accepted > 100 and refused > 100


@pytest.mark.parametrize(
    ("secrets", "accepts_document"),
    [
        (None, True),
        ("unrelated-secret", True),
        (["hidden"], False),
        (["alias:hid", "zeta"], False),
        # Schema keys and literal controls are not caller text.
        (["owner_id", "match", "entries"], True),
        (["CTED_SEC", REDACTED_SECRET], True),
        (['" and', "\x01 and", "\U0001f600"], False),
    ],
)
def test_prepared_contracts_match_separate_checks(secrets, accepts_document, monkeypatch):
    redactor = SecretRedactor(secrets)
    sealed = _contracts.hides_raw_input
    refused = 0
    for value in cases():
        with monkeypatch.context() as patch:
            patch.setattr(_contracts, "hides_raw_input", lambda schema: False)
            expected = outcome(lambda value=value: reference_prepare(Document, value, redactor))
            direct = outcome(lambda value=value: Document.model_validate(value))
        assert _contracts.hides_raw_input is sealed and sealed(Document)
        assert (
            outcome(
                lambda value=value: _preparation._prepare_contract(
                    Document, value, redactor=redactor
                )
            )
            == expected
        )
        assert outcome(lambda value=value: Document.model_validate(value)) == direct
        refused += expected[0] == "refused"
    assert refused > 100
    unchanged = outcome(
        lambda: _preparation._prepare_contract(Document, document(), redactor=redactor)
    )
    assert (unchanged[0] is tuple) == accepts_document


def test_a_long_string_is_refused_before_it_is_encoded(monkeypatch):
    class Encoder:
        def encode(self, value):
            raise AssertionError("text beyond the bound must not be encoded")

    monkeypatch.setattr(_contracts, "_CANONICAL_ENCODER", Encoder())
    with pytest.raises(ValueError) as refused:
        snapshot_input({"text": "x" * (MAX_ENVELOPE_BYTES + 1)})
    assert (refused.value.code, refused.value.path) == ("json_value_too_large", "$/#0")


def test_text_screen_never_clears_what_redaction_changes():
    generator = random.Random(7)
    alphabet = ["a", "b", "ab", "[", "]", "RED", "_", "é", "\0", REDACTED_SECRET]
    for _ in range(3000):
        redactor = SecretRedactor(
            ["".join(generator.choices(alphabet, k=generator.randint(1, 3))) + "b"] * 2
            + ["".join(generator.choices(alphabet[4:], k=2)) + "x"]
        )
        texts = ["".join(generator.choices(alphabet, k=generator.randint(0, 5))) for _ in "abc"]
        if not redactor.may_change_text("\0".join(texts)):
            assert [redactor.redact_text(text) for text in texts] == texts
    assert not SecretRedactor().may_change_text(json.dumps(alphabet))


def test_admission_releases_its_input_without_a_garbage_collection():
    for size in (10, MAX_ENVELOPE_BYTES + 1):
        gc.collect()
        gc.disable()
        try:
            before = len(gc.get_objects())
            for _ in range(50):
                with contextlib.suppress(ValueError):
                    snapshot_input({"text": ["x" * size]})
            assert len(gc.get_objects()) - before < 50
        finally:
            gc.enable()
