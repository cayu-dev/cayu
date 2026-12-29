"""Structured output checks each distinct JSON Schema against the meta-schema once."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

import cayu.context.structured_output as structured_output
from cayu.context.structured_output import StructuredOutputSpec


def test_a_schema_is_meta_checked_once_and_invalid_ones_always_fail(monkeypatch) -> None:
    checked: list[dict] = []
    original = structured_output.Draft202012Validator.check_schema

    def counting(schema):
        checked.append(schema)
        return original(schema)

    monkeypatch.setattr(structured_output.Draft202012Validator, "check_schema", counting)
    monkeypatch.setattr(
        structured_output, "_CHECKED_SCHEMAS", type(structured_output._CHECKED_SCHEMAS)()
    )
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    for _ in range(3):
        spec = StructuredOutputSpec(json_schema=dict(schema))
        assert spec.json_schema == schema
    # The same schema with its keys in another order is the same schema.
    StructuredOutputSpec(
        json_schema={"properties": {"answer": {"type": "string"}}, "type": "object"}
    )
    assert len(checked) == 1
    for _ in range(2):
        with pytest.raises(ValidationError, match="Invalid structured output JSON Schema"):
            StructuredOutputSpec(json_schema={"type": 5})
    assert len(checked) == 3
    # A schema that differs in one value is checked on its own.
    StructuredOutputSpec(json_schema={"type": "object", "minProperties": 1})
    StructuredOutputSpec(json_schema={"type": "object", "minProperties": 2})
    assert len(checked) == 5


@pytest.mark.parametrize("keyword", ["$ref", "$dynamicRef"])
@pytest.mark.parametrize("target", ["other.json", "https://example.invalid/schema"])
def test_output_schema_rejects_external_references(keyword, target) -> None:
    for _ in range(2):
        with pytest.raises(ValidationError, match="local references"):
            StructuredOutputSpec(json_schema={"properties": {"result": {keyword: target}}})


def test_output_schema_keeps_local_references_and_literal_data() -> None:
    literal = {"$ref": "other.json"}
    spec = StructuredOutputSpec(
        json_schema={"$defs": {"answer": {"const": literal}}, "$ref": "#/$defs/answer"}
    )
    assert structured_output.validate_structured_output_value(literal, spec).valid
    assert not structured_output.validate_structured_output_value({}, spec).valid


def test_output_schema_never_fetches_an_indirect_reference(monkeypatch) -> None:
    import urllib.request

    def unexpected_fetch(*args, **kwargs):
        pytest.fail("Output validation attempted a network request")

    monkeypatch.setattr(urllib.request, "urlopen", unexpected_fetch)
    # A pointer can reach a schema outside the standard schema keywords.
    spec = StructuredOutputSpec(
        json_schema={"$ref": "#/custom", "custom": {"$ref": "https://example.invalid/schema"}}
    )
    result = structured_output.validate_structured_output_text("{}", spec)
    assert not result.valid
    assert not result.repairable
    assert "example.invalid" not in result.errors[0].message
