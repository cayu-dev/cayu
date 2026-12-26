"""Pure preparation and comparison; no policy resolution or durable effects."""

from __future__ import annotations

from types import UnionType
from typing import Annotated, Any, Literal, TypeVar, Union, cast, get_args, get_origin

from cayu.collaboration._contracts import (
    AdmittedInput,
    CollaborationConflict,
    CollaborationContractError,
    ContractValue,
    ExactConflict,
    ExactLookup,
    ExactMatch,
    ExactNotFound,
    ExactUnavailable,
    admit_input,
    admitted_canonical_bytes,
    hides_raw_input,
)
from cayu.collaboration._validation_snapshot import validation_snapshot_scope
from cayu.vaults.redaction import SecretRedactor

ValueT = TypeVar("ValueT", bound=ContractValue)


# Both annotation helpers are pure functions of trusted, immutable schema
# annotations. Unhashable annotations fall back to the direct computation.
_LITERAL_CONTROLS: dict[object, tuple[object, ...] | None] = {}
_STRUCTURAL_ANNOTATIONS: dict[object, object] = {}


def _literal_controls(annotation: object) -> tuple[object, ...] | None:
    """Only closed literal/None unions are controls; a text branch is not."""
    try:
        return _LITERAL_CONTROLS[annotation]
    except KeyError:
        controls = _compute_literal_controls(annotation)
        if len(_LITERAL_CONTROLS) < 4096:
            _LITERAL_CONTROLS[annotation] = controls
        return controls
    except TypeError:
        return _compute_literal_controls(annotation)


def _compute_literal_controls(annotation: object) -> tuple[object, ...] | None:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Annotated:
        return _literal_controls(args[0])
    if origin is Literal:
        return args
    if annotation is type(None):
        return (None,)
    if origin in (Union, UnionType):
        controls = []
        for branch in args:
            members = _literal_controls(branch)
            if members is None:
                return None
            controls.extend(members)
        return tuple(controls)
    return None


def _structural_annotation(annotation: object) -> object:
    """Unwrap metadata and a single nullable branch, never choose a text union."""
    try:
        return _STRUCTURAL_ANNOTATIONS[annotation]
    except KeyError:
        structural = _compute_structural_annotation(annotation)
        if len(_STRUCTURAL_ANNOTATIONS) < 4096:
            _STRUCTURAL_ANNOTATIONS[annotation] = structural
        return structural
    except TypeError:
        return _compute_structural_annotation(annotation)


def _compute_structural_annotation(annotation: object) -> object:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Annotated:
        return _structural_annotation(args[0])
    if origin in (Union, UnionType):
        members = tuple(branch for branch in args if branch is not type(None))
        if len(members) == 1:
            return _structural_annotation(members[0])
    return annotation


def _tuple_member_annotation(annotation: object, index: int) -> object:
    annotation = _structural_annotation(annotation)
    args = get_args(annotation)
    if get_origin(annotation) is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return args[0]
        if index < len(args):
            return args[index]
    return object


def _require_raw_secret_free(
    annotation: object,
    value: object,
    redactor: SecretRedactor,
) -> None:
    """Inspect original bounded values before owner validators can transform them."""
    controls = _literal_controls(annotation)
    if controls is not None and any(
        type(value) is type(item) and value == item for item in controls
    ):
        return
    annotation = _structural_annotation(annotation)
    origin = get_origin(annotation)
    args = get_args(annotation)
    if type(value) is str:
        if redactor.redact_text(value) != value:
            raise CollaborationContractError("Contract contains a workload secret.")
        return
    if type(value) is dict:
        value = cast("dict[str, Any]", value)
        # Pydantic's generic models do not retain a free TypeVar inside an
        # ordinary runtime union. The named lookup alias preserves that binding;
        # expand its trusted schema here without invoking receipt validators.
        candidates = (
            (
                ExactMatch.__class_getitem__(args[0]),
                ExactNotFound,
                ExactConflict,
                ExactUnavailable,
            )
            if origin is ExactLookup
            else (annotation, *args)
        )
        # Tagged union branches carry schema metadata, not another input shape.
        # Inspect their underlying schema before applying literal/key exemptions.
        candidates = tuple(
            _structural_annotation(candidate) if get_origin(candidate) is Annotated else candidate
            for candidate in candidates
        )
        compatible = tuple(
            candidate
            for candidate in candidates
            if isinstance(candidate, type)
            and issubclass(candidate, ContractValue)
            and set(value) <= candidate.model_fields.keys()
            and all(
                name in value or not field.is_required()
                for name, field in candidate.model_fields.items()
            )
            and all(
                name not in value
                or (field_controls := _literal_controls(field.annotation)) is None
                or any(
                    type(value[name]) is type(control) and value[name] == control
                    for control in field_controls
                )
                for name, field in candidate.model_fields.items()
            )
        )
        # Never run owner validators to select a branch before inspecting raw
        # secrets. Only an unambiguous structural match grants schema-key and
        # literal-control exemptions; ambiguity is inspected as untrusted data.
        schema = compatible[0] if len(compatible) == 1 else None
        for key, item in value.items():
            if schema is None:
                _require_raw_secret_free(str, key, redactor)
                child_annotation = object
            else:
                child_annotation = schema.model_fields[key].annotation
            _require_raw_secret_free(child_annotation, item, redactor)
    elif type(value) is list or type(value) is tuple:
        for index, item in enumerate(value):
            _require_raw_secret_free(_tuple_member_annotation(annotation, index), item, redactor)


def _require_secret_free(
    annotation: object,
    value: object,
    redactor: SecretRedactor | None,
) -> None:
    """Check a validated value; no redactor means its text already screened clean."""
    controls = _literal_controls(annotation)
    if controls is not None:
        # After-validators can replace a value after its literal validation.
        if not any(type(value) is type(control) and value == control for control in controls):
            raise CollaborationContractError("Invalid contract control.")
        return
    if isinstance(value, ContractValue):
        for name, field in type(value).model_fields.items():
            child = object.__getattribute__(value, "__dict__")[name]
            _require_secret_free(field.annotation, child, redactor)
    elif type(value) is str:
        if redactor is not None and redactor.redact_text(value) != value:
            raise CollaborationContractError("Contract contains a workload secret.")
    elif type(value) is tuple:
        for index, child in enumerate(value):
            _require_secret_free(_tuple_member_annotation(annotation, index), child, redactor)
    elif type(value) in (dict, list):
        # Owner schemas must not admit mutable payloads as frozen authority.
        raise CollaborationContractError("Contract requires immutable typed fields.")
    elif value is not None and type(value) not in (bool, int, float):
        raise CollaborationContractError("Unsupported contract field.")


def _may_contain_secret(admitted: AdmittedInput, redactor: SecretRedactor) -> bool:
    """Screen every key and text at once; a hit still needs the exact field walk.

    A secret inside one string is also inside the joined text. A match across
    two strings only costs the walk, which alone decides a refusal.
    """
    return redactor.may_change_text("\0".join(admitted.strings))


def prepare_contract(
    schema: type[ValueT],
    value: object,
    *,
    redactor: SecretRedactor,
) -> ValueT:
    """Revalidate before encoding; never return raw framework validation errors.

    The supplied schema/redactor are trusted application code. This returns a
    detached value, not authorization. No external operation is called here.
    """
    checked, _encoded = _prepare_contract(schema, value, redactor=redactor)
    return checked


def _prepare_contract(
    schema: type[ValueT],
    value: object,
    *,
    redactor: SecretRedactor,
) -> tuple[ValueT, bytes]:
    """Keep the encoding from this validation call; never cache across inputs."""
    if not isinstance(schema, type) or not issubclass(schema, ContractValue):
        raise TypeError("A collaboration contract schema is required.")
    if type(redactor) is not SecretRedactor:
        raise TypeError("A trusted secret redactor is required.")
    failed = False
    result: ValueT | None = None
    try:
        raw = admit_input(value, max_bytes=schema.max_input_bytes)
        if _may_contain_secret(raw, redactor):
            _require_raw_secret_free(schema, raw.plain, redactor)
        with validation_snapshot_scope() as snapshots:
            if hides_raw_input(schema):
                snapshots.seal(raw.containers)
            else:
                snapshots.remember(raw.plain)
            result = schema.model_validate(raw.plain)
        # Owner validators can replace text, so the result is screened on its own.
        final = admit_input(result, max_bytes=schema.max_input_bytes)
        _require_secret_free(
            schema, result, redactor if _may_contain_secret(final, redactor) else None
        )
        encoded = admitted_canonical_bytes(final, max_bytes=schema.max_input_bytes)
    except (ValueError, TypeError, AttributeError):
        failed = True
    if failed:
        raise CollaborationContractError("Invalid or unsafe collaboration contract.") from None
    assert result is not None
    return result, encoded


def contract_bytes(value: ValueT, *, redactor: SecretRedactor) -> bytes:
    """Canonical complete material; callers must retain it, not only a digest."""
    if not isinstance(value, ContractValue):
        raise CollaborationContractError("A typed collaboration contract is required.")
    _checked, encoded = _prepare_contract(type(value), value, redactor=redactor)
    return encoded


def checked_contract_bytes(checked: ContractValue) -> bytes:
    """Canonical bytes of a value, or a field of a value, that the caller prepared.

    ``checked`` must come from ``prepare_contract`` with the caller's redactor,
    within the same operation, and nothing else may have held it since. Its
    validators and secret checks have then just run on this content, so only the
    encoding is left. A value from anywhere else needs ``contract_bytes``.
    """
    if not isinstance(checked, ContractValue):
        raise CollaborationContractError("A typed collaboration contract is required.")
    # Encoded from the current fields: a changed value never gets its old bytes.
    return admitted_canonical_bytes(admit_input(checked))


def _same_content(expected: ContractValue, observed: ContractValue) -> bool:
    """Whether one preparation answers for both; False only means "not proven".

    Canonical bytes write ``1.0`` as ``1``, which a strict integer field tells
    apart, so content with a float or anything else that needs the walk proves nothing.
    """
    if not isinstance(expected, ContractValue) or not isinstance(observed, ContractValue):
        return False
    try:
        encoded = admit_input(expected).canonical
        return encoded is not None and encoded == admit_input(observed).canonical
    except (ValueError, TypeError, AttributeError):
        return False


def require_exact_contract(
    expected: ValueT,
    observed: ValueT,
    *,
    redactor: SecretRedactor,
) -> None:
    """Full expected equality, not authentication or a current permission check."""
    if type(expected) is not type(observed):
        raise CollaborationConflict("Contract schema conflicts with expected input.")
    if _same_content(expected, observed):
        # Same schema and same content: a second preparation can't differ.
        contract_bytes(expected, redactor=redactor)
        return
    if contract_bytes(expected, redactor=redactor) != contract_bytes(observed, redactor=redactor):
        raise CollaborationConflict("Contract conflicts with expected input.")


def require_checked_contract(
    expected: ValueT,
    checked: ValueT,
    *,
    redactor: SecretRedactor,
) -> None:
    """``require_exact_contract`` for an observed value that the caller prepared.

    ``checked`` has the conditions of ``checked_contract_bytes``. Nothing is
    assumed about ``expected``: content equal to checked content is checked, and
    anything else is prepared in full, which decides the refusal.
    """
    if type(expected) is type(checked) and _same_content(expected, checked):
        return
    require_exact_contract(expected, checked, redactor=redactor)
