from __future__ import annotations

from typing import Annotated, Any

import pytest
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    StrictStr,
    Tag,
    ValidationError,
    field_validator,
    model_validator,
)

from cayu.collaboration import _contracts
from cayu.collaboration._contracts import (
    MAX_ENVELOPE_BYTES,
    ContractValue,
    hides_raw_input,
    only_reads_raw_input,
)
from cayu.collaboration._validation_snapshot import current_validation_snapshots


class Leaf(ContractValue):
    text: StrictStr


class Branch(ContractValue):
    leaves: tuple[Leaf, ...]


class Tree(ContractValue):
    branches: tuple[Branch, ...]


def test_nested_validation_admits_json_once_but_still_builds_detached_records(monkeypatch):
    calls = []
    admit = _contracts.admit_input

    def observe(value, **limits):
        calls.append(value)
        return admit(value, **limits)

    monkeypatch.setattr(_contracts, "admit_input", observe)
    raw = {"branches": [{"leaves": [{"text": "one"}, {"text": "two"}]}]}
    tree = Tree.model_validate(raw)
    assert len(calls) == 1
    raw["branches"][0]["leaves"][0]["text"] = "changed"
    assert tree.branches[0].leaves[0].text == "one"
    assert Tree.model_validate(raw).branches[0].leaves[0].text == "changed"
    assert len(calls) == 2


@pytest.mark.parametrize("invalid", ["\x00", "\ud800", "x" * MAX_ENVELOPE_BYTES])
@pytest.mark.parametrize("kind", ["before", "wrap", "annotation"])
def test_owner_mutation_cannot_reuse_parent_admission(kind, invalid):
    def mutate(value):
        assert type(value) is dict
        value["leaves"][0]["text"] = invalid
        return value

    if kind == "before":

        class MutatingBranch(Branch):
            @model_validator(mode="before")
            @classmethod
            def change(cls, value):
                return mutate(value)

        annotation = MutatingBranch
    elif kind == "wrap":

        class WrappingBranch(Branch):
            @model_validator(mode="wrap")
            @classmethod
            def change(cls, value, handler):
                handler(value)
                return handler(mutate(value))

        annotation = WrappingBranch
    else:
        annotation = Annotated[Branch, BeforeValidator(mutate)]

    class Owner(ContractValue):
        branch: annotation

    with pytest.raises(ValidationError):
        Owner.model_validate({"branch": {"leaves": [{"text": "safe"}]}})
    assert current_validation_snapshots() is None


def test_union_failure_cannot_bless_mutated_sibling_input():
    class MutatingBranch(Branch):
        @model_validator(mode="before")
        @classmethod
        def change(cls, value):
            value["leaves"][0]["text"] = "\x00"
            raise ValueError("try the next union branch")

    class Owner(ContractValue):
        branch: MutatingBranch | Branch

    with pytest.raises(ValidationError):
        Owner.model_validate({"branch": {"leaves": [{"text": "safe"}]}})


def test_owner_validators_run_again_for_each_identical_input():
    calls = []

    class Checked(Leaf):
        @model_validator(mode="after")
        def decide(self):
            calls.append(self.text)
            if len(calls) == 2:
                raise ValueError("owner decision changed")
            return self

    class Owner(ContractValue):
        leaves: tuple[Checked, ...]

    raw = {"text": "same"}
    with pytest.raises(ValidationError, match="owner decision changed"):
        Owner.model_validate({"leaves": [raw, raw]})
    assert calls == ["same", "same"]


def test_snapshot_capacity_falls_back_to_validation(monkeypatch):
    from cayu.collaboration import _validation_snapshot

    monkeypatch.setattr(_validation_snapshot, "_MAX_CONTAINERS", 1)
    assert Tree.model_validate({"branches": [{"leaves": [{"text": "safe"}]}]})
    with pytest.raises(ValidationError):
        Tree.model_validate({"branches": [{"leaves": [{"text": "\x00"}]}]})
    assert current_validation_snapshots() is None


def test_validation_scope_releases_snapshots_after_owner_failure():
    retained = []

    class Failing(Leaf):
        @model_validator(mode="after")
        def fail(self):
            retained.append(current_validation_snapshots())
            raise ValueError("failed")

    class Owner(ContractValue):
        child: Failing

    with pytest.raises(ValidationError):
        Owner.model_validate({"child": {"text": "private input"}})
    assert retained[0] is not None
    assert not retained[0].active
    assert not retained[0]._records
    assert current_validation_snapshots() is None


def test_only_schemas_without_raw_input_hooks_skip_the_change_checks():
    class Declared(Branch):
        @model_validator(mode="before")
        @classmethod
        @only_reads_raw_input
        def look(cls, value):
            return value

    class Undeclared(Branch):
        @model_validator(mode="before")
        @classmethod
        def look(cls, value):
            return value

    class Wrapped(Branch):
        @model_validator(mode="wrap")
        @classmethod
        def look(cls, value, handler):
            return handler(value)

    class FieldHook(Branch):
        @field_validator("leaves", mode="before")
        @classmethod
        def look(cls, value):
            return value

    class Untyped(ContractValue):
        anything: Any

    class KeepsExtras(BaseModel):
        model_config = ConfigDict(extra="allow")

    class Foreign(ContractValue):
        child: KeepsExtras

    class CustomInput(Branch):
        def __init__(self, **values):
            super().__init__(**values)

    class Selected(ContractValue):
        child: Annotated[
            Annotated[Leaf, Tag("leaf")] | Annotated[Branch, Tag("branch")],
            Discriminator(lambda value: "leaf" if "text" in value else "branch"),
        ]

    assert hides_raw_input(Tree) and hides_raw_input(Declared)
    for schema in (Undeclared, Wrapped, FieldHook, Untyped, Foreign, CustomInput, Selected):
        assert not hides_raw_input(schema)

        class Parent(ContractValue):
            child: schema

        assert not hides_raw_input(Parent)


@pytest.mark.parametrize("invalid", ["\x00", "\ud800", "x" * MAX_ENVELOPE_BYTES])
def test_input_from_an_after_validator_is_admitted_inside_a_sealed_tree(invalid):
    class Checked(Leaf):
        @model_validator(mode="after")
        def reads_other_input(self):
            assert current_validation_snapshots().sealed
            assert Branch.model_validate({"leaves": [{"text": self.text}]}).leaves[0].text == "safe"
            Branch.model_validate({"leaves": [{"text": invalid}]})
            return self

    class Owner(ContractValue):
        child: Checked

    assert hides_raw_input(Owner)
    with pytest.raises(ValidationError) as refused:
        Owner.model_validate({"child": {"text": "safe"}})
    assert [error["loc"] for error in refused.value.errors()] == [("child",)]


def test_sealed_input_is_checked_again_once_its_validator_returned():
    class Retry(ContractValue):
        child: Branch

        @model_validator(mode="wrap")
        @classmethod
        def retry(cls, value, handler):
            try:
                return handler(value)
            except ValidationError as error:
                raw = error.errors()[0]["input"]
                assert type(raw) is dict
                raw["leaves"] = [{"text": "\x00"}]
                return handler({"child": raw})

    with pytest.raises(ValidationError, match="Invalid or oversized contract input"):
        Retry.model_validate({"child": {"leaves": [{"text": "safe"}], "unknown": 1}})
    assert current_validation_snapshots() is None


def test_one_preparation_does_not_repeat_checks_per_level(monkeypatch):
    from cayu import _validation
    from cayu.collaboration._preparation import prepare_contract
    from cayu.collaboration._validation_snapshot import ValidationSnapshots
    from cayu.vaults.redaction import SecretRedactor

    class Forest(ContractValue):
        trees: tuple[Tree, ...]

    repeated = []

    def count(owner, name):
        original = getattr(owner, name)

        def counted(*args, **kwargs):
            repeated.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, counted)

    count(_validation, "_walk_bounded_durable_json")
    count(ValidationSnapshots, "copy")
    count(ValidationSnapshots, "remember")
    raw = {"trees": [{"branches": [{"leaves": [{"text": "one"}]}]}]}
    assert prepare_contract(Forest, raw, redactor=SecretRedactor()).model_dump(mode="json") == raw
    assert repeated == []
