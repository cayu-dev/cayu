"""Bounded values, not authorization tokens or a collaboration state machine."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Annotated, Any, ClassVar, Generic, Literal, NamedTuple, TypeVar, cast
from weakref import WeakKeyDictionary

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    model_validator,
)
from typing_extensions import TypeAliasType

from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    MAX_PORTABLE_JSON_INTEGER,
    MIN_DURABLE_JSON_INTEGER,
    canonical_bounded_durable_json_bytes,
    inspect_bounded_durable_json,
    require_durable_clean_nonblank,
)
from cayu.collaboration._validation_snapshot import (
    SnapshotChanged,
    current_validation_snapshots,
    validation_snapshot_scope,
)

MAX_ENVELOPE_BYTES = 64 * 1024
#: The most text one participant hands another, in UTF-8 bytes: an exported answer, the
#: source text selected for it, reviewed text and peer text. Text that doesn't fit a
#: contract's envelope is stored beside the contract, which names it by digest.
MAX_EXCHANGED_TEXT_BYTES = 128 * 1024
MAX_NODES = 8192
MAX_DEPTH = 64
MAX_ENTRIES = 64
MAX_ID_BYTES = 512
MAX_CODE_BYTES = 128


class CollaborationContractError(ValueError):
    """Content-free rejection of malformed collaboration contract material."""


class CollaborationConflict(ValueError):
    """An operation key was reused with different expected material."""


def _identifier(value: str) -> str:
    require_durable_clean_nonblank(value, "identity")
    if len(value.encode("utf-8")) > MAX_ID_BYTES:
        raise ValueError("Identity exceeds the byte limit.")
    return value


def _code(value: str) -> str:
    _identifier(value)
    if (
        not value.isascii()
        or len(value) > MAX_CODE_BYTES
        or any(not (char.isalnum() or char in "_.:-") for char in value)
    ):
        raise ValueError("Code must contain bounded ASCII identifier characters.")
    return value


#: Only ``measuring_contracts`` raises this: a refusal can name the size it needs.
_MEASURED_BYTES: ContextVar[int] = ContextVar("cayu_contract_measured_bytes", default=0)


@contextmanager
def measuring_contracts() -> Iterator[None]:
    """Let probes grow past the envelope, so their exact size can be reported.

    For synchronous size projections only. Nothing built inside may be stored or
    returned; the caller compares each size with the real limit.
    """
    token = _MEASURED_BYTES.set(16 * MAX_ENVELOPE_BYTES)
    try:
        yield
    finally:
        _MEASURED_BYTES.reset(token)


Identifier = Annotated[StrictStr, AfterValidator(_identifier)]
Code = Annotated[StrictStr, AfterValidator(_code)]
Generation = Annotated[StrictInt, Field(ge=1, le=MAX_PORTABLE_JSON_INTEGER)]


class AdmittedInput(NamedTuple):
    """One detached plain tree that passed every contract input bound."""

    plain: Any
    containers: list[Any]
    strings: list[str]
    canonical: bytes | None


_CANONICAL_ENCODER = json.JSONEncoder(
    ensure_ascii=False,
    check_circular=False,
    allow_nan=False,
    sort_keys=True,
    separators=(",", ":"),
)


def _proven_canonical_bytes(plain: Any, strings: list[str], max_bytes: int) -> bytes | None:
    """Encode a detached tree in C when that proves what the bounded walk checks.

    The walk counts exactly the bytes of the compact encoding, so its length
    decides the byte bound. Text the walk would reject shows in the encoding: a
    NUL as its escape and a surrogate as an encoding failure. Text length is
    bounded before anything is encoded. None means "not proven", never "invalid".
    """
    if sum(map(len, strings)) > max_bytes:
        return None
    try:
        encoded = _CANONICAL_ENCODER.encode(plain).encode("utf-8")
    except UnicodeEncodeError:
        return None
    if len(encoded) > max_bytes or b"\\u0000" in encoded:
        return None
    return encoded


def admit_input(value: object, *, max_bytes: int = MAX_ENVELOPE_BYTES) -> AdmittedInput:
    """Detach only known model fields and primitive containers, without serializers.

    This adapter bounds model traversal before text, numbers and aggregate bytes
    are validated. It never invokes repr or model_dump on input. Only text that is
    stored beside its contract may have a larger ``max_bytes`` than the envelope.
    """
    max_bytes = max(max_bytes, _MEASURED_BYTES.get())
    remaining = MAX_NODES
    containers: list[Any] = []
    strings: list[str] = []
    # Floats have their own canonical spelling, and an out-of-range integer or a
    # container at the nesting limit is refused by the walk, with its path.
    needs_walk = False

    def visit(item: Any, depth: int) -> Any:
        nonlocal remaining, needs_walk
        remaining -= 1
        if remaining < 0 or depth > MAX_DEPTH:
            raise CollaborationContractError("Contract traversal limit exceeded.")
        kind = type(item)
        # Exact immutable scalars are borrowed, never serialized or copied. They
        # are validated with the complete envelope before this snapshot escapes.
        if kind is str:
            strings.append(item)
            return item
        if item is None or kind is bool:
            return item
        if kind is int:
            if not MIN_DURABLE_JSON_INTEGER <= item <= MAX_DURABLE_JSON_INTEGER:
                needs_walk = True
            return item
        if kind is float:
            needs_walk = True
            return item
        if kind is not dict and isinstance(item, ContractValue):
            # Fields excluded by serializers are still comparison inputs.
            raw = object.__getattribute__(item, "__dict__")
            extra = object.__getattribute__(item, "__pydantic_extra__")
            if extra or type(raw) is not dict or raw.keys() != kind.model_fields.keys():
                raise CollaborationContractError("Malformed contract value.")
            item = raw
            kind = dict
        if depth >= MAX_DEPTH:
            needs_walk = True
        if kind is dict:
            if len(item) > MAX_ENTRIES:
                raise CollaborationContractError("Contract entry limit exceeded.")
            copied = {}
            containers.append(copied)
            for key, child in item.items():
                if type(key) is not str:
                    raise CollaborationContractError("Contract keys must be strings.")
                # A key counts as one node, like its value.
                remaining -= 1
                if remaining < 0 or depth >= MAX_DEPTH:
                    raise CollaborationContractError("Contract traversal limit exceeded.")
                strings.append(key)
                copied[key] = visit(child, depth + 1)
            return copied
        if kind is list or kind is tuple:
            if len(item) > MAX_ENTRIES:
                raise CollaborationContractError("Contract entry limit exceeded.")
            copied_list = [visit(child, depth + 1) for child in item]
            containers.append(copied_list)
            return copied_list
        raise CollaborationContractError("Unsupported contract value.")

    try:
        plain = visit(value, 0)
    finally:
        # The visitor refers to itself, which would keep this input alive until
        # a full garbage collection.
        visit = cast("Any", None)
    canonical = None if needs_walk else _proven_canonical_bytes(plain, strings, max_bytes)
    if canonical is None:
        # The walk owns every refusal, with its code and path.
        inspect_bounded_durable_json(
            plain,
            "contract",
            max_bytes=max_bytes,
            max_nodes=MAX_NODES,
            max_nesting=MAX_DEPTH,
            max_object_entries=MAX_ENTRIES,
            max_array_entries=MAX_ENTRIES,
            canonical_numbers=False,
        )
    return AdmittedInput(plain, containers, strings, canonical)


def snapshot_input(value: object) -> Any:
    """Return only the detached plain tree of one admitted input."""
    return admit_input(value).plain


def admitted_canonical_bytes(
    admitted: AdmittedInput,
    field_name: str = "contract",
    *,
    max_bytes: int = MAX_ENVELOPE_BYTES,
) -> bytes:
    """Return canonical bytes within one owner's bound, reusing admission's encoding."""
    max_bytes = max(max_bytes, _MEASURED_BYTES.get())
    if admitted.canonical is not None and len(admitted.canonical) <= max_bytes:
        return admitted.canonical
    return canonical_bounded_durable_json_bytes(
        admitted.plain,
        field_name,
        max_bytes=max_bytes,
        max_nodes=MAX_NODES,
        max_nesting=MAX_DEPTH,
    )


HookT = TypeVar("HookT", bound=Callable[..., Any])


def only_reads_raw_input(hook: HookT) -> HookT:
    """Declare that a hook or discriminator neither changes nor keeps its raw input.

    It may return a new value, which is admitted like any other input.
    """
    cast("Any", hook)._only_reads_raw_input = True
    return hook


def _declared_reader(hook: object) -> bool:
    return getattr(hook, "_only_reads_raw_input", False) is True


_HIDES_RAW_INPUT: WeakKeyDictionary[type[ContractValue], bool] = WeakKeyDictionary()


def hides_raw_input(schema: type[ContractValue]) -> bool:
    """Report whether no owner code can change this schema's raw input dicts and lists.

    Owner ``after`` validators receive typed values. Anything else that is not
    listed here, such as an undeclared ``before`` or ``wrap`` hook, a callable
    discriminator or an untyped field, may reach raw input and makes this False.
    """
    hidden = _HIDES_RAW_INPUT.get(schema)
    if hidden is None:
        core = schema.__pydantic_core_schema__
        if type(core) is not dict:
            # Pydantic has not resolved this class yet; its hooks are unknown.
            return False
        hidden = _HIDES_RAW_INPUT[schema] = _core_schema_hides_input(core, set())
    return hidden


def _core_schema_hides_input(core: Any, seen: set[int]) -> bool:
    if type(core) is not dict:
        return False
    if id(core) in seen:
        return True
    seen.add(id(core))
    children: list[Any]
    match core.get("type"):
        case "str" | "int" | "float" | "bool" | "none" | "literal" | "definition-ref":
            return True
        case "model":
            if (
                core.get("custom_init")
                or core.get("config", {}).get("extra_fields_behavior") == "allow"
            ):
                return False
            children = [core["schema"]]
        case "model-field" | "nullable" | "default" | "function-after":
            children = [core["schema"]]
        case "function-before" | "function-wrap":
            if not _declared_reader(core["function"]["function"]):
                return False
            children = [core["schema"]]
        case "model-fields":
            if (
                core.get("extra_behavior") == "allow"
                or "extras_schema" in core
                or "extras_keys_schema" in core
            ):
                return False
            children = list(core["fields"].values())
        case "tuple":
            children = core["items_schema"]
        case "union":
            children = [item[0] if type(item) is tuple else item for item in core["choices"]]
        case "tagged-union":
            discriminator = core["discriminator"]
            if type(discriminator) is not str and not _declared_reader(discriminator):
                return False
            children = list(core["choices"].values())
        case "definitions":
            children = [core["schema"], *core["definitions"]]
        case _:
            return False
    return all(_core_schema_hides_input(child, seen) for child in children)


class ContractValue(BaseModel):
    """Internal owner schemas extend this value base; they do not inherit trust.

    Use typed scalar/model/tuple fields, never mutable arbitrary metadata. Owner
    schemas define their own complete intent and explicit-absence semantics.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
        validate_default=True,
    )
    unordered_fields: ClassVar[frozenset[str]] = frozenset()
    #: Raised only by a value that carries text across a call and is never stored whole.
    max_input_bytes: ClassVar[int] = MAX_ENVELOPE_BYTES

    @model_validator(mode="wrap")
    @classmethod
    @only_reads_raw_input
    def validation_scope(cls, value: Any, handler: Any) -> Any:
        try:
            with validation_snapshot_scope():
                return handler(value)
        finally:
            value = None

    @model_validator(mode="before")
    @classmethod
    @only_reads_raw_input
    def bounded_input(cls, value: object) -> Any:
        failed = False
        try:
            snapshots = current_validation_snapshots()
            sealed = snapshots is not None and snapshots.is_sealed(value)
            containers: list[Any] = []
            if not sealed:
                admitted = False
                if snapshots is not None and type(value) is dict:
                    try:
                        value = snapshots.copy(value, containers)
                        admitted = True
                    except SnapshotChanged:
                        pass
                if not admitted:
                    value, containers, _strings, _canonical = admit_input(
                        value, max_bytes=cls.max_input_bytes
                    )
            if type(value) is not dict or not value.keys() <= cls.model_fields.keys():
                failed = True
            elif snapshots is not None and not sealed:
                if hides_raw_input(cls):
                    snapshots.seal(containers)
                else:
                    snapshots.remember(value)
        except (ValueError, TypeError, AttributeError):
            failed = True
        if failed:
            raise CollaborationContractError("Invalid or oversized contract input.") from None
        return value

    @model_validator(mode="after")
    def immutable_fields(self) -> ContractValue:
        def require_immutable(value: object) -> None:
            if (
                isinstance(value, ContractValue)
                or value is None
                or type(value)
                in (
                    str,
                    int,
                    float,
                    bool,
                )
            ):
                return
            if type(value) is tuple:
                for child in value:
                    require_immutable(child)
                return
            raise CollaborationContractError("Contract fields must be immutable typed values.")

        for value in self.__dict__.values():
            require_immutable(value)
        if not self.unordered_fields:
            return self
        if not self.unordered_fields <= type(self).model_fields.keys():
            raise CollaborationContractError("Unknown unordered contract field.")
        for name in self.unordered_fields:
            values = self.__dict__[name]
            if type(values) is not tuple:
                raise CollaborationContractError("Unordered fields must be tuples.")
            indexed = [
                (
                    admitted_canonical_bytes(admit_input(item)),
                    item,
                )
                for item in values
            ]
            if len({key for key, _ in indexed}) != len(indexed):
                raise CollaborationContractError("Unordered contract entries must be unique.")
            object.__setattr__(
                self, name, tuple(item for _, item in sorted(indexed, key=lambda x: x[0]))
            )
        return self


class OperationRef(ContractValue):
    application_scope: Identifier
    namespace_incarnation: Identifier
    generation: Generation
    caller_key: Identifier


class OwnerRef(ContractValue):
    application_scope: Identifier
    owner_id: Identifier
    incarnation: Identifier


class ObjectRef(ContractValue):
    owner: OwnerRef
    kind: Code
    object_id: Identifier
    incarnation: Identifier
    revision: Generation | None = None


class InitiatorBinding(ContractValue):
    issuer: OwnerRef
    principal: Identifier
    participant: ObjectRef | None
    mandate: ObjectRef | None
    invocation_id: Identifier | None
    interaction_id: Identifier | None


class TransportClaimRef(ContractValue):
    """Current servicing reference, not business identity or a live lease proof."""

    owner: OwnerRef
    worker_id: Identifier
    claim_id: Identifier
    generation: Generation


class HandoffSlot(ContractValue):
    source: OwnerRef
    parent: OperationRef
    slot: Identifier


IntentT = TypeVar("IntentT", bound=ContractValue)
ReceiptT = TypeVar("ReceiptT", bound=ContractValue)


class ExpectedOperation(ContractValue, Generic[IntentT]):
    """Owner-typed intent includes all operands and already-frozen selections.

    Unknown owner-generated selections are validated from the original receipt,
    not filled with fresh defaults during lookup. Transport claims are separate.
    """

    operation: OperationRef
    kind: Code
    schema_version: Generation
    mode: Code
    source: OwnerRef
    destination: OwnerRef
    initiator: InitiatorBinding
    receipt_stage: Code
    intent: IntentT

    @model_validator(mode="after")
    def operation_scope(self) -> ExpectedOperation[IntentT]:
        if self.operation.application_scope != self.source.application_scope:
            raise ValueError("Operation namespace conflicts with its source scope.")
        return self


class HandoffIntent(ContractValue, Generic[IntentT]):
    slot: HandoffSlot
    child: ExpectedOperation[IntentT]

    @model_validator(mode="after")
    def consistent_source(self) -> HandoffIntent[IntentT]:
        if self.slot.source != self.child.source:
            raise ValueError("Handoff source conflicts with its child command.")
        if self.slot.parent.application_scope != self.slot.source.application_scope:
            raise ValueError("Handoff parent conflicts with its source scope.")
        return self


class ExactMatch(ContractValue, Generic[ReceiptT]):
    """The receiving owner must authenticate and compare this receipt."""

    status: Literal["match"] = "match"
    receipt: ReceiptT


class ExactNotFound(ContractValue):
    status: Literal["not_found"] = "not_found"


class ExactConflict(ContractValue):
    status: Literal["conflict"] = "conflict"


class ExactUnavailable(ContractValue):
    status: Literal["unavailable"] = "unavailable"


ExactLookup = TypeAliasType(
    "ExactLookup",
    "ExactMatch[ReceiptT] | ExactNotFound | ExactConflict | ExactUnavailable",
    type_params=(ReceiptT,),
)
